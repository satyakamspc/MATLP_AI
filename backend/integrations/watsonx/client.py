"""IBM watsonx.ai Granite client using ibm-watsonx-ai SDK with retries and strict validation."""

import re
import time
from dataclasses import dataclass
from typing import Any

import httpx

from backend.core.logging import get_logger, redact_secrets
from backend.integrations.watsonx.config import WatsonxConfig
from backend.integrations.watsonx.exceptions import (
    WatsonxAuthenticationError,
    WatsonxConfigurationError,
    WatsonxConnectionError,
    WatsonxModelUnavailableError,
    WatsonxPermissionError,
    WatsonxQuotaExhaustedError,
    WatsonxRateLimitError,
    WatsonxResponseError,
    WatsonxServerError,
    WatsonxTimeoutError,
)

logger = get_logger(__name__)


@dataclass(frozen=True)
class GraniteGenerationResult:
    """Validated text generation output and token accounting from watsonx.ai."""

    text: str
    model_id: str
    token_usage: dict[str, Any]
    finish_reason: str | None = None
    is_truncated: bool = False


class WatsonxGraniteClient:
    """Production IBM watsonx.ai Granite client (never fakes inference when unconfigured)."""

    def __init__(self, config: WatsonxConfig) -> None:
        self.config = config
        self._model_instance: Any = None

    @property
    def model_id(self) -> str:
        return self.config.model_id or "unconfigured"

    def is_configured(self) -> bool:
        """Return True only when API key, project ID, service URL, and model ID are set."""
        return self.config.is_configured()

    def validate_configured(self) -> None:
        """Raise WatsonxConfigurationError if any credential or endpoint field is missing."""
        missing = self.config.missing_fields()
        if missing:
            raise WatsonxConfigurationError(missing)

    def generate(self, prompt: str, *, parameters: dict[str, Any] | None = None) -> str:
        """Implement TranslationModelProtocol.generate returning validated generated text."""
        return self.generate_with_metadata(prompt, parameters=parameters).text

    def _build_http_config(self) -> Any:
        from ibm_watsonx_ai.utils.utils import HttpClientConfig

        read_s = max(1.0, float(self.config.timeout_seconds))
        connect_s = min(10.0, read_s)
        write_s = min(30.0, read_s)
        pool_s = min(10.0, read_s)
        return HttpClientConfig(
            timeout=httpx.Timeout(connect=connect_s, read=read_s, write=write_s, pool=pool_s)
        )

    def verify_connectivity(self) -> dict[str, Any]:
        """Verify IAM authentication, project/WML access, and model availability without exposing secrets."""
        self.validate_configured()
        stage = "iam_auth"
        t_start = time.perf_counter()
        try:
            from ibm_watsonx_ai import APIClient, Credentials

            assert self.config.api_key is not None
            assert self.config.url is not None
            assert self.config.project_id is not None

            t_iam = time.perf_counter()
            credentials = Credentials(
                url=self.config.url,
                api_key=self.config.api_key.get_secret_value(),
            )
            api_client = APIClient(
                credentials,
                project_id=self.config.project_id,
                httpx_client=self._build_http_config(),
            )
            token = getattr(api_client, "token", None)
            iam_authenticated = bool(token and str(token).strip())
            iam_ms = round((time.perf_counter() - t_iam) * 1000, 1)
            logger.info(
                "watsonx.ai IAM authentication succeeded",
                extra={"extra_fields": {"stage": "iam_auth", "duration_ms": iam_ms, "endpoint": self.config.url}},
            )

            stage = "model_catalog"
            t_cat = time.perf_counter()
            specs = api_client.foundation_models.get_model_specs()
            cat_ms = round((time.perf_counter() - t_cat) * 1000, 1)
            resources = (specs or {}).get("resources", []) if isinstance(specs, dict) else []
            model_ids = [m.get("model_id") for m in resources if isinstance(m, dict) and m.get("model_id")]
            model_available = self.config.model_id in model_ids
            logger.info(
                "watsonx.ai model catalog check succeeded",
                extra={
                    "extra_fields": {
                        "stage": "model_catalog",
                        "duration_ms": cat_ms,
                        "http_status": 200,
                        "model_id": self.config.model_id,
                        "model_available": model_available,
                    }
                },
            )
            return {
                "iam_authenticated": iam_authenticated,
                "iam_duration_ms": iam_ms,
                "catalog_duration_ms": cat_ms,
                "endpoint": self.config.url,
                "model_id": self.config.model_id,
                "model_available": model_available,
                "available_model_count": len(model_ids),
            }
        except (
            WatsonxConfigurationError,
            WatsonxAuthenticationError,
            WatsonxPermissionError,
            WatsonxModelUnavailableError,
            WatsonxRateLimitError,
            WatsonxTimeoutError,
            WatsonxServerError,
            WatsonxConnectionError,
            WatsonxResponseError,
        ):
            raise
        except Exception as exc:
            total_ms = round((time.perf_counter() - t_start) * 1000, 1)
            mapped = self._classify_exception(exc, stage=stage, duration_ms=total_ms)
            raise mapped from exc

    def generate_with_metadata(
        self,
        prompt: str,
        *,
        parameters: dict[str, Any] | None = None,
    ) -> GraniteGenerationResult:
        """Invoke IBM watsonx.ai ModelInference.chat with per-request HTTP timeout and bounded retry."""
        self.validate_configured()
        chat_params = self._build_chat_params(parameters)
        messages = [{"role": "user", "content": prompt}]

        last_exc: Exception | None = None
        max_attempts = max(1, min(self.config.max_retries, 5) + 1)

        for attempt in range(1, max_attempts + 1):
            stage = "model_init"
            t_attempt = time.perf_counter()
            try:
                model = self._get_or_create_model()
                stage = "chat_inference"
                raw_resp = model.chat(messages=messages, params=chat_params)
                parsed = self._parse_response(raw_resp)
                duration_ms = round((time.perf_counter() - t_attempt) * 1000, 1)
                logger.info(
                    "watsonx.ai chat inference succeeded",
                    extra={
                        "extra_fields": {
                            "stage": stage,
                            "attempt": attempt,
                            "duration_ms": duration_ms,
                            "http_status": 200,
                            "model_id": parsed.model_id,
                            "token_usage": parsed.token_usage,
                        }
                    },
                )
                return parsed
            except (
                WatsonxConfigurationError,
                WatsonxAuthenticationError,
                WatsonxPermissionError,
                WatsonxModelUnavailableError,
                WatsonxResponseError,
            ):
                raise
            except Exception as exc:
                duration_ms = round((time.perf_counter() - t_attempt) * 1000, 1)
                mapped = self._classify_exception(exc, stage=stage, duration_ms=duration_ms)
                last_exc = mapped
                retryable = isinstance(
                    mapped,
                    (WatsonxRateLimitError, WatsonxTimeoutError, WatsonxConnectionError, WatsonxServerError),
                ) and not isinstance(mapped, WatsonxQuotaExhaustedError)
                if not retryable or attempt >= max_attempts:
                    raise mapped from exc
                sleep_s = min(self.config.retry_backoff_seconds * (2 ** (attempt - 1)), 10.0)
                logger.warning(
                    "watsonx.ai %s attempt %s/%s failed (%s) in %.1fms; retrying in %.2fs",
                    stage,
                    attempt,
                    max_attempts,
                    mapped.code,
                    duration_ms,
                    sleep_s,
                )
                time.sleep(sleep_s)

        assert last_exc is not None
        raise last_exc

    @staticmethod
    def _build_chat_params(parameters: dict[str, Any] | None) -> dict[str, Any]:
        """Normalize caller parameters into valid watsonx.ai chat parameters without suppressing output."""
        chat_params: dict[str, Any] = {
            "max_tokens": 1024,
            "temperature": 0.1,
        }
        if not parameters:
            return chat_params

        if "max_tokens" in parameters and parameters["max_tokens"] is not None:
            chat_params["max_tokens"] = max(1, int(parameters["max_tokens"]))
        elif "max_completion_tokens" in parameters and parameters["max_completion_tokens"] is not None:
            chat_params["max_completion_tokens"] = max(1, int(parameters["max_completion_tokens"]))
            chat_params.pop("max_tokens", None)
        elif "max_new_tokens" in parameters and parameters["max_new_tokens"] is not None:
            chat_params["max_tokens"] = max(1, int(parameters["max_new_tokens"]))

        if "temperature" in parameters and parameters["temperature"] is not None:
            chat_params["temperature"] = float(parameters["temperature"])

        raw_stop = parameters.get("stop") if "stop" in parameters else parameters.get("stop_sequences")
        if isinstance(raw_stop, (list, tuple)):
            cleaned_stop = [str(s) for s in raw_stop if isinstance(s, str) and s]
            if cleaned_stop:
                chat_params["stop"] = cleaned_stop

        for optional_key in (
            "top_p",
            "frequency_penalty",
            "presence_penalty",
            "repetition_penalty",
            "response_format",
            "seed",
            "time_limit",
        ):
            if optional_key in parameters and parameters[optional_key] is not None:
                chat_params[optional_key] = parameters[optional_key]

        return chat_params

    def _get_or_create_model(self) -> Any:
        if self._model_instance is not None:
            return self._model_instance

        from ibm_watsonx_ai import APIClient, Credentials
        from ibm_watsonx_ai.foundation_models import ModelInference

        assert self.config.api_key is not None
        assert self.config.url is not None
        assert self.config.project_id is not None
        assert self.config.model_id is not None

        credentials = Credentials(
            url=self.config.url,
            api_key=self.config.api_key.get_secret_value(),
        )
        api_client = APIClient(
            credentials,
            project_id=self.config.project_id,
            httpx_client=self._build_http_config(),
        )

        # Disable SDK-level retries (max_retries=0) so retry budget stays bounded in one place.
        instance = ModelInference(
            model_id=self.config.model_id,
            api_client=api_client,
            params={"max_tokens": 1024, "temperature": 0.1},
            max_retries=0,
        )
        self._model_instance = instance
        return instance

    @staticmethod
    def _extract_content_text(raw_content: Any) -> str:
        """Extract text from either a plain string or a list of SDK content blocks."""
        if isinstance(raw_content, str):
            return raw_content.strip()
        if isinstance(raw_content, list):
            parts: list[str] = []
            for block in raw_content:
                if isinstance(block, str):
                    if block.strip():
                        parts.append(block.strip())
                elif isinstance(block, dict):
                    txt = block.get("text")
                    if txt is None:
                        txt = block.get("content")
                    if isinstance(txt, str) and txt.strip():
                        parts.append(txt.strip())
            return "\n".join(parts).strip()
        return ""

    def _parse_response(self, raw_resp: Any) -> GraniteGenerationResult:
        if isinstance(raw_resp, str):
            text = raw_resp.strip()
            logger.info(
                "watsonx.ai response diagnostics",
                extra={
                    "extra_fields": {
                        "response_type": "str",
                        "content_type": "str",
                        "content_length": len(text),
                    }
                },
            )
            if not text:
                raise WatsonxResponseError(
                    f"watsonx.ai returned an empty string response for model '{self.model_id}'.",
                    details={"model_id": self.model_id, "content_type": "str", "content_length": 0},
                )
            return GraniteGenerationResult(text=text, model_id=self.model_id, token_usage={})

        if not isinstance(raw_resp, dict):
            raise WatsonxResponseError(
                f"Unexpected watsonx.ai response type: {type(raw_resp).__name__}",
                details={"response_type": type(raw_resp).__name__},
            )

        top_keys = sorted(str(k) for k in raw_resp.keys())
        resolved_model = str(raw_resp.get("model_id") or raw_resp.get("model") or self.model_id)

        # Primary: IBM /ml/v1/text/chat response format (choices[0].message.content)
        if "choices" in raw_resp:
            choices = raw_resp.get("choices")
            choice_count = len(choices) if isinstance(choices, list) else 0
            raw_usage = raw_resp.get("usage")
            usage: dict[str, Any] = dict(raw_usage) if isinstance(raw_usage, dict) else {}

            if not isinstance(choices, list) or not choices:
                logger.warning(
                    "watsonx.ai chat response missing choices",
                    extra={
                        "extra_fields": {
                            "top_level_keys": top_keys,
                            "choice_count": choice_count,
                            "usage": usage,
                            "model_id": resolved_model,
                        }
                    },
                )
                raise WatsonxResponseError(
                    f"watsonx.ai chat response for '{resolved_model}' contained no choices "
                    f"(top_level_keys={top_keys}).",
                    details={
                        "model_id": resolved_model,
                        "top_level_keys": top_keys,
                        "choice_count": choice_count,
                    },
                )

            first = choices[0] if isinstance(choices[0], dict) else {}
            finish_reason = first.get("finish_reason")
            message = first.get("message") if isinstance(first.get("message"), dict) else {}
            raw_content = message.get("content")
            if raw_content is None and "text" in first:
                raw_content = first.get("text")

            content_type = type(raw_content).__name__
            extracted_text = self._extract_content_text(raw_content)

            logger.info(
                "watsonx.ai chat response diagnostics",
                extra={
                    "extra_fields": {
                        "top_level_keys": top_keys,
                        "choice_count": choice_count,
                        "finish_reason": finish_reason,
                        "usage": usage,
                        "content_type": content_type,
                        "content_length": len(extracted_text),
                        "model_id": resolved_model,
                    }
                },
            )

            if not extracted_text:
                raise WatsonxResponseError(
                    f"watsonx.ai chat response returned empty content for '{resolved_model}' "
                    f"(finish_reason={finish_reason!r}, content_type={content_type}, choice_count={choice_count}).",
                    details={
                        "model_id": resolved_model,
                        "top_level_keys": top_keys,
                        "choice_count": choice_count,
                        "finish_reason": finish_reason,
                        "usage": usage,
                        "content_type": content_type,
                        "content_length": 0,
                    },
                )

            token_usage: dict[str, Any] = {}
            if "prompt_tokens" in usage:
                token_usage["input_token_count"] = usage["prompt_tokens"]
            if "completion_tokens" in usage:
                token_usage["generated_token_count"] = usage["completion_tokens"]
            if "total_tokens" in usage:
                token_usage["total_tokens"] = usage["total_tokens"]
            if finish_reason is not None:
                token_usage["finish_reason"] = finish_reason

            is_truncated = str(finish_reason or "").strip().lower() == "length"
            if is_truncated:
                logger.warning(
                    "watsonx.ai chat response truncated at token limit",
                    extra={
                        "extra_fields": {
                            "model_id": resolved_model,
                            "finish_reason": finish_reason,
                            "generated_token_count": token_usage.get("generated_token_count"),
                            "content_length": len(extracted_text),
                        }
                    },
                )

            return GraniteGenerationResult(
                text=extracted_text,
                model_id=resolved_model,
                token_usage=token_usage,
                finish_reason=str(finish_reason) if finish_reason is not None else None,
                is_truncated=is_truncated,
            )

        # Fallback: legacy /ml/v1/text/generation payload if ever returned
        results = raw_resp.get("results")
        if not isinstance(results, list) or not results:
            logger.warning(
                "watsonx.ai response missing choices and results",
                extra={"extra_fields": {"top_level_keys": top_keys, "model_id": resolved_model}},
            )
            raise WatsonxResponseError(
                f"watsonx.ai response for '{resolved_model}' did not include 'choices' or 'results' "
                f"(top_level_keys={top_keys}).",
                details={"model_id": resolved_model, "top_level_keys": top_keys},
            )

        first_res = results[0] or {}
        stop_reason = first_res.get("stop_reason")
        raw_gen = first_res.get("generated_text")
        generated_text = self._extract_content_text(raw_gen)
        usage_legacy = {
            "input_token_count": first_res.get("input_token_count"),
            "generated_token_count": first_res.get("generated_token_count"),
            "stop_reason": stop_reason,
        }
        logger.info(
            "watsonx.ai legacy generation response diagnostics",
            extra={
                "extra_fields": {
                    "top_level_keys": top_keys,
                    "choice_count": len(results),
                    "finish_reason": stop_reason,
                    "usage": {k: v for k, v in usage_legacy.items() if v is not None},
                    "content_type": type(raw_gen).__name__,
                    "content_length": len(generated_text),
                    "model_id": resolved_model,
                }
            },
        )
        if not generated_text:
            raise WatsonxResponseError(
                f"watsonx.ai returned empty generated_text for '{resolved_model}' (stop_reason={stop_reason!r}).",
                details={
                    "model_id": resolved_model,
                    "top_level_keys": top_keys,
                    "finish_reason": stop_reason,
                    "content_type": type(raw_gen).__name__,
                    "content_length": 0,
                },
            )

        is_truncated_legacy = str(stop_reason or "").strip().lower() in {"max_tokens", "length"}
        if is_truncated_legacy:
            logger.warning(
                "watsonx.ai legacy response truncated at token limit",
                extra={"extra_fields": {"model_id": resolved_model, "finish_reason": stop_reason}},
            )

        return GraniteGenerationResult(
            text=generated_text,
            model_id=resolved_model,
            token_usage={k: v for k, v in usage_legacy.items() if v is not None},
            finish_reason=str(stop_reason) if stop_reason is not None else None,
            is_truncated=is_truncated_legacy,
        )

    @staticmethod
    def _extract_http_status(exc: Exception, msg: str) -> int | None:
        status_code = getattr(exc, "status_code", None)
        if isinstance(status_code, int):
            return status_code
        match = re.search(r"(?:status(?:\s+code)?|http)\D{0,6}(\d{3})", msg, re.IGNORECASE)
        if match:
            return int(match.group(1))
        return None

    @staticmethod
    def is_confirmed_quota_exhaustion(message: str) -> bool:
        """Return True strictly for confirmed IBM watsonx.ai token/allowance quota exhaustion."""
        lower = (message or "").lower()
        return any(
            marker in lower
            for marker in (
                "token_quota_reached",
                "token_quota",
                "exhausted inference token allowance",
                "inference token allowance",
                "exhausted your monthly",
                "token allowance",
                "quota_exhausted",
                "quota exceeded",
                "quota reached",
                "quota_limit_reached",
                "insufficient_quota",
                "exceeded your current quota",
                "credit_balance",
            )
        )

    @classmethod
    def _classify_exception(
        cls,
        exc: Exception,
        *,
        stage: str = "inference",
        duration_ms: float | None = None,
    ) -> Exception:
        msg = redact_secrets(str(exc))
        lower = msg.lower()
        http_status = cls._extract_http_status(exc, msg)
        details: dict[str, Any] = {"stage": stage}
        if duration_ms is not None:
            details["duration_ms"] = duration_ms
        if http_status is not None:
            details["http_status"] = http_status

        logger.warning(
            "watsonx.ai request failed",
            extra={
                "extra_fields": {
                    "stage": stage,
                    "duration_ms": duration_ms,
                    "http_status": http_status,
                    "exception_type": type(exc).__name__,
                }
            },
        )

        if isinstance(exc, httpx.ConnectTimeout) or "connecttimeout" in lower or "connect timeout" in lower:
            return WatsonxTimeoutError(
                f"watsonx.ai connection timed out during {stage}: {msg}",
                timeout_type="connect_timeout",
                details=details,
            )
        if (
            isinstance(exc, (httpx.ReadTimeout, httpx.WriteTimeout, httpx.PoolTimeout, httpx.TimeoutException))
            or "timeout" in lower
            or "timed out" in lower
        ):
            return WatsonxTimeoutError(
                f"watsonx.ai read/response timed out during {stage}: {msg}",
                timeout_type="read_timeout",
                details=details,
            )
        if cls.is_confirmed_quota_exhaustion(lower):
            quota_details = {**details, "quota_exhausted": True}
            return WatsonxQuotaExhaustedError(
                f"watsonx.ai inference token quota exhausted: {msg}",
                status_code=http_status if http_status in {402, 403, 429} else 403,
                details=quota_details,
            )
        if http_status == 429 or "429" in lower or "rate limit" in lower or "too many requests" in lower:
            return WatsonxRateLimitError(f"watsonx.ai rate limit exceeded: {msg}", details=details)
        if (
            http_status == 403
            or "no_associated_service_instance_error" in lower
            or "403" in lower
            or "forbidden" in lower
            or "permission" in lower
            or "not authorized" in lower
        ):
            return WatsonxPermissionError(
                f"watsonx.ai project access or runtime association denied (HTTP 403): {msg}",
                details=details,
            )
        if (
            http_status == 401
            or "401" in lower
            or "invalid_apikey" in lower
            or "bxnim" in lower
            or "iam" in lower
            or "authentication" in lower
            or "unauthorized" in lower
        ):
            return WatsonxAuthenticationError(f"IBM Cloud IAM authentication failed: {msg}", details=details)
        if (
            http_status == 404
            or "404" in lower
            or "model_not_supported" in lower
            or "withdrawn" in lower
            or "does not exist" in lower
            or "model not found" in lower
            or "unsupported model" in lower
        ):
            return WatsonxModelUnavailableError(f"Configured watsonx.ai Granite model is unavailable: {msg}", details=details)
        if (
            http_status in {400, 422}
            or "invalid_request_entity" in lower
            or "missing_required_property" in lower
            or "malformed" in lower
            or "bad request" in lower
        ):
            return WatsonxResponseError(
                f"watsonx.ai rejected malformed request: {msg}",
                status_code=400 if http_status == 400 else 422 if http_status == 422 else 400,
                details=details,
            )
        if (http_status is not None and 500 <= http_status < 600) or any(
            code in lower for code in ("500", "502", "503", "504", "internal server error", "bad gateway", "service unavailable")
        ):
            return WatsonxServerError(f"watsonx.ai upstream server error: {msg}", details=details)
        if (
            isinstance(exc, httpx.ConnectError)
            or "connection" in lower
            or "dns" in lower
            or "unreachable" in lower
            or "name resolution" in lower
            or "network" in lower
            or "ssl" in lower
            or "socket" in lower
        ):
            return WatsonxConnectionError(f"watsonx.ai connection failed: {msg}", details=details)
        return WatsonxResponseError(f"watsonx.ai inference error: {msg}", details=details)
