"""Groq Chat Completions API client for quiz generation fallback.

Official endpoint specification:
- Endpoint: POST https://api.groq.com/openai/v1/chat/completions
- Auth header: Authorization: Bearer <GROQ_API_KEY>
- Verified active flagship model: openai/gpt-oss-120b (131K context window)
"""

from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Any

import httpx

from backend.core.config import Settings
from backend.core.exceptions import (
    ExternalModelConfigurationError,
    ExternalModelInferenceError,
    ValidationError,
)
from backend.core.logging import get_logger, redact_secrets
from backend.integrations.speech.http_utils import (
    extract_safe_error_message,
    is_quota_error_payload,
)

logger = get_logger(__name__)

_RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}


@dataclass(slots=True)
class GroqChatResult:
    """Validated response payload and token accounting from Groq Chat Completions."""

    text: str
    model_id: str
    token_usage: dict[str, Any] = field(default_factory=dict)
    finish_reason: str | None = None
    latency_ms: int = 0
    provider: str = "groq"


class GroqChatClient:
    """Bounded, secret-safe Groq Chat Completions REST client."""

    def __init__(
        self,
        settings: Settings,
        *,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.settings = settings
        self.http_client = http_client

    @property
    def base_url(self) -> str:
        return self.settings.groq_base_url.rstrip("/")

    @property
    def model_id(self) -> str:
        return self.settings.groq_chat_model

    @property
    def timeout_seconds(self) -> float:
        return float(self.settings.groq_chat_timeout_seconds)

    @property
    def max_retries(self) -> int:
        return int(self.settings.quiz_http_max_retries)

    def _raw_api_key(self) -> str:
        raw = self.settings.groq_api_key
        if raw is None:
            return ""
        if hasattr(raw, "get_secret_value"):
            return raw.get_secret_value().strip()
        return str(raw).strip()

    def is_configured(self) -> bool:
        """Return True when GROQ_API_KEY is populated."""
        return bool(self._raw_api_key())

    def _require_api_key(self) -> str:
        key = self._raw_api_key()
        if not key:
            raise ExternalModelConfigurationError(
                "Groq fallback requires GROQ_API_KEY in backend .env or environment variables.",
                code="groq_not_configured",
                details={"provider": "groq"},
            )
        return key

    @staticmethod
    def _scrub_secret(text: str, api_key: str) -> str:
        cleaned = redact_secrets(text)
        if api_key and api_key in cleaned:
            cleaned = cleaned.replace(api_key, "[REDACTED]")
        return cleaned

    def generate_chat(
        self,
        *,
        prompt: str,
        system_prompt: str | None = None,
        max_tokens: int = 1800,
        temperature: float = 0.2,
        json_mode: bool = True,
    ) -> GroqChatResult:
        """Execute a bounded Groq Chat Completions request with exponential backoff for 429/5xx/network."""
        api_key = self._require_api_key()
        url = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        capped_tokens = max(256, min(int(max_tokens), 4096))
        is_gpt_oss = "gpt-oss" in self.model_id.lower()
        if is_gpt_oss:
            # gpt-oss reasoning tokens count against max_completion_tokens; keep reasoning concise and reserve room for JSON output.
            capped_tokens = max(1400, capped_tokens)
        payload: dict[str, Any] = {
            "model": self.model_id,
            "messages": messages,
            "temperature": float(temperature),
            "max_completion_tokens": capped_tokens,
        }
        if is_gpt_oss:
            payload["reasoning_effort"] = "low"
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        attempts = max(1, 1 + max(0, self.max_retries))
        owns_client = self.http_client is None
        client = self.http_client or httpx.Client(timeout=self.timeout_seconds)
        t_start = time.perf_counter()

        try:
            response: httpx.Response | None = None
            for attempt in range(attempts):
                try:
                    response = client.request(
                        method="POST",
                        url=url,
                        headers=headers,
                        json=payload,
                        timeout=self.timeout_seconds,
                    )
                except httpx.TimeoutException as exc:
                    if attempt + 1 < attempts:
                        time.sleep(min(0.4 * (2**attempt), 4.0))
                        continue
                    raise ExternalModelInferenceError(
                        "Groq Chat Completions request timed out before returning a quiz response.",
                        code="groq_timeout",
                        status_code=504,
                        details={"provider": "groq", "failure_category": "timeout"},
                    ) from exc
                except httpx.RequestError as exc:
                    if attempt + 1 < attempts:
                        time.sleep(min(0.4 * (2**attempt), 4.0))
                        continue
                    safe_msg = self._scrub_secret(str(exc), api_key)
                    raise ExternalModelInferenceError(
                        f"Groq network error: {safe_msg}",
                        code="groq_transport_error",
                        status_code=502,
                        details={"provider": "groq", "failure_category": "temporary_outage"},
                    ) from exc

                if response.status_code == 429:
                    msg_429 = extract_safe_error_message(response, fallback="Rate limit exceeded")
                    if is_quota_error_payload(response, msg_429):
                        break  # Do not retry confirmed quota exhaustion
                    if attempt + 1 < attempts:
                        time.sleep(min(0.5 * (2**attempt), 5.0))
                        continue
                    break

                if (
                    response.status_code == 400
                    and "response_format" in payload
                    and (
                        "json_validate_failed" in (response.text or "")
                        or "Failed to validate JSON" in (response.text or "")
                    )
                    and attempt + 1 < attempts
                ):
                    payload.pop("response_format", None)
                    logger.warning("Groq json_validate_failed on response_format=json_object; retrying without strict json_object")
                    continue

                if response.status_code in _RETRYABLE_STATUS_CODES and attempt + 1 < attempts:
                    time.sleep(min(0.4 * (2**attempt), 4.0))
                    continue
                break

            assert response is not None
            if response.status_code != 200:
                self._raise_for_error_response(response, api_key=api_key)

            try:
                data = response.json()
            except ValueError as exc:
                raise ExternalModelInferenceError(
                    "Groq returned non-JSON chat completions payload.",
                    code="groq_malformed_response",
                    status_code=502,
                    details={"provider": "groq", "failure_category": "malformed_response"},
                ) from exc

            if not isinstance(data, dict) or not isinstance(data.get("choices"), list) or not data["choices"]:
                raise ExternalModelInferenceError(
                    "Groq chat completions payload lacked choices.",
                    code="groq_malformed_response",
                    status_code=502,
                    details={"provider": "groq", "failure_category": "malformed_response"},
                )

            first = data["choices"][0] if isinstance(data["choices"][0], dict) else {}
            message = first.get("message") if isinstance(first.get("message"), dict) else {}
            content = message.get("content")
            if not isinstance(content, str) or not content.strip():
                raise ExternalModelInferenceError(
                    "Groq returned an empty quiz generation response.",
                    code="groq_malformed_response",
                    status_code=502,
                    details={"provider": "groq", "failure_category": "malformed_response"},
                )

            usage_raw = data.get("usage") if isinstance(data.get("usage"), dict) else {}
            token_usage: dict[str, Any] = {
                "provider": "groq",
                "prompt_tokens": usage_raw.get("prompt_tokens"),
                "completion_tokens": usage_raw.get("completion_tokens"),
                "total_tokens": usage_raw.get("total_tokens"),
            }
            finish_reason = first.get("finish_reason")
            elapsed_ms = int((time.perf_counter() - t_start) * 1000)
            used_model = str(data.get("model") or self.model_id)

            logger.info(
                "Groq chat completion succeeded",
                extra={
                    "extra_fields": {
                        "provider": "groq",
                        "model_id": used_model,
                        "latency_ms": elapsed_ms,
                        "finish_reason": finish_reason,
                        "total_tokens": token_usage.get("total_tokens"),
                    }
                },
            )
            return GroqChatResult(
                text=content.strip(),
                model_id=used_model,
                token_usage=token_usage,
                finish_reason=str(finish_reason) if finish_reason is not None else None,
                latency_ms=elapsed_ms,
            )
        finally:
            if owns_client:
                client.close()

    def _raise_for_error_response(self, response: httpx.Response, *, api_key: str) -> None:
        status = response.status_code
        msg = self._scrub_secret(
            extract_safe_error_message(response, fallback=f"Groq Chat Completions failed with HTTP {status}."),
            api_key,
        )
        if status in {401, 403}:
            raise ExternalModelInferenceError(
                f"Groq authentication failed: {msg}",
                code="groq_auth_error",
                status_code=status,
                details={"provider": "groq", "failure_category": "auth_error", "http_status": status},
            )
        if status == 402 or is_quota_error_payload(response, msg):
            raise ExternalModelInferenceError(
                f"Groq quota exhausted: {msg}",
                code="groq_quota_exhausted",
                status_code=429 if status == 429 else 402,
                details={"provider": "groq", "failure_category": "quota_exhausted", "http_status": status},
            )
        if status == 429:
            raise ExternalModelInferenceError(
                f"Groq rate limit exceeded: {msg}",
                code="groq_rate_limited",
                status_code=429,
                details={"provider": "groq", "failure_category": "rate_limited", "http_status": 429},
            )
        if status in {400, 404, 422}:
            raise ValidationError(
                f"Groq rejected quiz generation request: {msg}",
                code="groq_bad_request",
                details={"provider": "groq", "http_status": status},
            )
        if status >= 500:
            raise ExternalModelInferenceError(
                f"Groq service is temporarily unavailable (HTTP {status}): {msg}",
                code="groq_outage",
                status_code=502,
                details={"provider": "groq", "failure_category": "temporary_outage", "http_status": status},
            )
        raise ExternalModelInferenceError(
            f"Groq API error (HTTP {status}): {msg}",
            code="groq_api_error",
            status_code=502,
            details={"provider": "groq", "failure_category": "api_error", "http_status": status},
        )
