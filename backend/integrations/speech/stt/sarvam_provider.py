"""Sarvam AI Speech-to-Text (`saaras:v4`) adapter."""

from __future__ import annotations

from typing import Any

import httpx

from backend.core.exceptions import ValidationError
from backend.integrations.speech.http_utils import (
    build_fallback_details,
    execute_with_bounded_retry,
    extract_safe_error_message,
    is_quota_error_payload,
)
from backend.integrations.speech.stt.base import (
    SttAuthError,
    SttInferenceError,
    SttLanguageUnsupportedError,
    SttQuotaError,
    SttTimeoutError,
    SttUnavailableError,
)

# Sarvam Saaras v4 supports 22 Indian languages + English using BCP-47 tags.
# Odia uses `od-IN` in Sarvam Speech-to-Text REST documentation.
_MATLP_TO_SARVAM_LANG: dict[str, str] = {
    "en": "en-IN",
    "hi": "hi-IN",
    "or": "od-IN",
    "bn": "bn-IN",
    "as": "as-IN",
    "mr": "mr-IN",
    "gu": "gu-IN",
    "ta": "ta-IN",
    "te": "te-IN",
    "kn": "kn-IN",
    "ml": "ml-IN",
    "pa": "pa-IN",
}

_SARVAM_TO_MATLP_LANG: dict[str, str] = {
    **{v.lower(): k for k, v in _MATLP_TO_SARVAM_LANG.items()},
    "or-in": "or",
    "od": "or",
    "en-us": "en",
    "en-gb": "en",
}

SUPPORTED_SARVAM_STT_MODES = frozenset({"transcribe", "translate", "verbatim", "translit", "codemix"})
_SUPPORTED_FORMATS = {"wav", "mp3", "m4a", "flac", "webm", "ogg", "aac"}


class SarvamSttProvider:
    """Sarvam AI Saaras v4 REST STT adapter with Indian-language & code-mix support."""

    provider_name = "sarvam"
    is_local = False

    def __init__(
        self,
        *,
        api_key: str | None,
        model_id: str = "saaras:v4",
        base_url: str = "https://api.sarvam.ai",
        timeout_seconds: float = 60.0,
        max_retries: int = 1,
        http_client: httpx.Client | None = None,
        fallback_provider_configured: bool = False,
    ) -> None:
        self._api_key = (api_key or "").strip() or None
        self.model_id = model_id
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self._http_client = http_client
        self.fallback_provider_configured = fallback_provider_configured

    def is_available(self) -> bool:
        """Return True only when SARVAM_API_KEY is configured."""
        return self._api_key is not None

    @staticmethod
    def supported_languages() -> tuple[str, ...]:
        """Return MATLP ISO codes supported by Sarvam Saaras STT."""
        return tuple(_MATLP_TO_SARVAM_LANG.keys())

    @staticmethod
    def supported_modes() -> tuple[str, ...]:
        """Return Sarvam Saaras v4 transcription modes."""
        return ("transcribe", "translate", "verbatim", "translit", "codemix")

    @staticmethod
    def map_language_code(language: str | None) -> str:
        """Translate MATLP language code to Sarvam BCP-47 code (`unknown` for auto-detect)."""
        norm = (language or "").strip().lower()
        if not norm or norm == "auto":
            return "unknown"
        if norm in _MATLP_TO_SARVAM_LANG:
            return _MATLP_TO_SARVAM_LANG[norm]
        raise SttLanguageUnsupportedError(
            f"Sarvam STT ({'saaras:v4'}) supports English and Indian languages "
            f"({', '.join(_MATLP_TO_SARVAM_LANG.keys())}), not '{norm}'.",
            details=build_fallback_details(
                provider="sarvam",
                failure_category="unsupported_language",
                alternative_provider="groq",
                extra={"requested_language": norm, "supported_languages": list(_MATLP_TO_SARVAM_LANG.keys())},
            ),
        )

    @staticmethod
    def normalize_detected_language(sarvam_code: str | None) -> str | None:
        if not sarvam_code:
            return None
        cleaned = str(sarvam_code).strip().lower()
        if cleaned in _SARVAM_TO_MATLP_LANG:
            return _SARVAM_TO_MATLP_LANG[cleaned]
        prefix = cleaned.split("-", 1)[0].split("_", 1)[0]
        if prefix == "od":
            return "or"
        return prefix or None

    def transcribe(
        self,
        audio_bytes: bytes,
        *,
        language: str | None = None,
        audio_format: str = "wav",
        mode: str = "transcribe",
        keyterms: list[str] | None = None,
    ) -> dict[str, Any]:
        """Transcribe audio via POST https://api.sarvam.ai/speech-to-text."""
        if not self._api_key:
            raise SttUnavailableError(
                "Sarvam STT is not configured (missing SARVAM_API_KEY).",
                code="stt_provider_unconfigured",
                details=build_fallback_details(
                    provider=self.provider_name,
                    failure_category="missing_credentials",
                    alternative_provider="groq",
                    alternative_configured=self.fallback_provider_configured,
                ),
            )

        norm_mode = (mode or "transcribe").strip().lower()
        if norm_mode not in SUPPORTED_SARVAM_STT_MODES:
            raise ValidationError(
                f"Unsupported Sarvam STT mode '{mode}'. Supported modes: {', '.join(sorted(SUPPORTED_SARVAM_STT_MODES))}.",
                code="invalid_stt_mode",
            )

        norm_fmt = (audio_format or "wav").lower().lstrip(".")
        if norm_fmt not in _SUPPORTED_FORMATS:
            raise ValidationError(
                f"Unsupported audio format '{audio_format}' for Sarvam STT.",
                code="unsupported_format",
            )

        sarvam_lang = self.map_language_code(language)
        mime_map = {
            "wav": "audio/wav",
            "mp3": "audio/mpeg",
            "m4a": "audio/mp4",
            "flac": "audio/flac",
            "webm": "audio/webm",
            "ogg": "audio/ogg",
            "aac": "audio/aac",
        }
        form_data: dict[str, Any] = {
            "model": self.model_id,
            "mode": norm_mode,
            "language_code": sarvam_lang,
        }
        if keyterms:
            form_data["keyterms"] = ",".join(t.strip() for t in keyterms[:50] if t.strip())

        url = f"{self.base_url}/speech-to-text"
        headers = {"api-subscription-key": self._api_key}
        files = {"file": (f"audio.{norm_fmt}", audio_bytes, mime_map.get(norm_fmt, "application/octet-stream"))}

        try:
            resp = execute_with_bounded_retry(
                method="POST",
                url=url,
                headers=headers,
                timeout_seconds=self.timeout_seconds,
                max_retries=self.max_retries,
                http_client=self._http_client,
                data=form_data,
                files=files,
            )
        except httpx.TimeoutException as exc:
            raise SttTimeoutError(
                f"Sarvam STT request timed out after {self.timeout_seconds:.1f}s.",
                details=build_fallback_details(
                    provider=self.provider_name,
                    failure_category="timeout",
                    alternative_provider="groq",
                    alternative_configured=self.fallback_provider_configured,
                ),
            ) from exc
        except httpx.RequestError as exc:
            raise SttInferenceError(
                f"Unable to reach Sarvam STT service: {exc.__class__.__name__}.",
                details=build_fallback_details(
                    provider=self.provider_name,
                    failure_category="temporary_outage",
                    alternative_provider="groq",
                    alternative_configured=self.fallback_provider_configured,
                ),
            ) from exc

        return self._parse_response(resp, mode=norm_mode)

    def _parse_response(self, resp: httpx.Response, *, mode: str) -> dict[str, Any]:
        status = resp.status_code
        if status in {401, 403}:
            msg = extract_safe_error_message(resp, fallback="Sarvam API key was rejected.")
            if is_quota_error_payload(resp, msg):
                raise SttQuotaError(
                    f"Sarvam STT quota or credits exhausted: {msg}",
                    details=build_fallback_details(
                        provider=self.provider_name,
                        failure_category="quota_exhausted",
                        alternative_provider="groq",
                        alternative_configured=self.fallback_provider_configured,
                    ),
                )
            raise SttAuthError(
                f"Sarvam STT authentication failed (HTTP {status}): {msg}",
                status_code=status,
                details=build_fallback_details(
                    provider=self.provider_name,
                    failure_category="auth_error",
                    alternative_provider="groq",
                    alternative_configured=self.fallback_provider_configured,
                ),
            )
        if status in {402, 429}:
            msg = extract_safe_error_message(resp, fallback="Sarvam STT rate limit or quota exceeded.")
            code = "stt_quota_exhausted" if is_quota_error_payload(resp, msg) else "stt_rate_limited"
            retry_after = resp.headers.get("retry-after")
            raise SttQuotaError(
                f"Sarvam STT limit reached (HTTP {status}): {msg}",
                code=code,
                status_code=429 if status == 429 else 402,
                details=build_fallback_details(
                    provider=self.provider_name,
                    failure_category="quota_exhausted",
                    alternative_provider="groq",
                    alternative_configured=self.fallback_provider_configured,
                    extra={"retry_after": retry_after} if retry_after else None,
                ),
            )
        if status in {400, 422}:
            msg = extract_safe_error_message(resp, fallback="Sarvam STT rejected request parameters.")
            raise ValidationError(
                f"Sarvam STT validation error (HTTP {status}): {msg}",
                code="stt_provider_validation_error",
                details=build_fallback_details(
                    provider=self.provider_name,
                    failure_category="validation_error",
                    alternative_provider="groq",
                    alternative_configured=self.fallback_provider_configured,
                ),
            )
        if status >= 500:
            msg = extract_safe_error_message(resp, fallback="Sarvam STT service temporarily unavailable.")
            raise SttInferenceError(
                f"Sarvam STT temporary outage (HTTP {status}): {msg}",
                details=build_fallback_details(
                    provider=self.provider_name,
                    failure_category="temporary_outage",
                    alternative_provider="groq",
                    alternative_configured=self.fallback_provider_configured,
                ),
            )
        if status != 200:
            msg = extract_safe_error_message(resp, fallback=f"Unexpected Sarvam STT status {status}.")
            raise SttInferenceError(
                f"Sarvam STT error (HTTP {status}): {msg}",
                details=build_fallback_details(
                    provider=self.provider_name,
                    failure_category="provider_error",
                    alternative_provider="groq",
                    alternative_configured=self.fallback_provider_configured,
                ),
            )

        try:
            payload = resp.json()
        except Exception as exc:
            raise SttInferenceError(
                "Sarvam STT returned malformed JSON.",
                details=build_fallback_details(
                    provider=self.provider_name,
                    failure_category="malformed_response",
                    alternative_provider="groq",
                    alternative_configured=self.fallback_provider_configured,
                ),
            ) from exc

        if not isinstance(payload, dict) or "transcript" not in payload:
            raise SttInferenceError(
                "Sarvam STT response lacked expected `transcript` field.",
                details=build_fallback_details(
                    provider=self.provider_name,
                    failure_category="malformed_response",
                    alternative_provider="groq",
                    alternative_configured=self.fallback_provider_configured,
                ),
            )

        text = str(payload.get("transcript") or "").strip()
        detected_lang = self.normalize_detected_language(payload.get("language_code"))
        prob = payload.get("language_probability")
        prob_clean = round(max(0.0, min(1.0, float(prob))), 4) if isinstance(prob, (int, float)) else None

        segments: list[dict[str, Any]] = []
        raw_timestamps = payload.get("timestamps")
        if isinstance(raw_timestamps, dict) and isinstance(raw_timestamps.get("words"), list):
            words = raw_timestamps.get("words") or []
            starts = raw_timestamps.get("start_time_seconds") or []
            ends = raw_timestamps.get("end_time_seconds") or []
            if words and len(starts) == len(words) and len(ends) == len(words):
                segments.append(
                    {
                        "index": 0,
                        "start_seconds": round(float(starts[0]), 3),
                        "end_seconds": round(float(ends[-1]), 3),
                        "text": text,
                        "confidence": prob_clean,
                    }
                )
        elif text:
            segments.append(
                {
                    "index": 0,
                    "start_seconds": 0.0,
                    "end_seconds": 0.0,
                    "text": text,
                    "confidence": prob_clean,
                }
            )

        return {
            "text": text,
            "language": "en" if mode == "translate" else detected_lang,
            "language_probability": prob_clean,
            "segments": segments,
            "provider": self.provider_name,
            "model_id": self.model_id,
            "mode": mode,
        }
