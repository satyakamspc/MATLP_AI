"""Groq Whisper (`whisper-large-v3`) fallback Speech-to-Text adapter."""

from __future__ import annotations

import math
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

# Whisper Large v3 full language support across MATLP_AI catalog
_GROQ_SUPPORTED_LANGS: dict[str, str] = {
    "en": "en",
    "hi": "hi",
    "or": "or",  # Whisper ISO-639-1 for Odia/Oriya; auto-detect also supported
    "bn": "bn",
    "as": "as",
    "mr": "mr",
    "gu": "gu",
    "ta": "ta",
    "te": "te",
    "kn": "kn",
    "ml": "ml",
    "pa": "pa",
    "es": "es",
    "fr": "fr",
    "de": "de",
    "ja": "ja",
}

_WHISPER_LANG_NAME_TO_CODE: dict[str, str] = {
    "english": "en",
    "hindi": "hi",
    "odia": "or",
    "oriya": "or",
    "bengali": "bn",
    "assamese": "as",
    "marathi": "mr",
    "gujarati": "gu",
    "tamil": "ta",
    "telugu": "te",
    "kannada": "kn",
    "malayalam": "ml",
    "punjabi": "pa",
    "panjabi": "pa",
    "spanish": "es",
    "french": "fr",
    "german": "de",
    "japanese": "ja",
}

_SUPPORTED_FORMATS = {"wav", "mp3", "m4a", "flac", "webm", "ogg", "mpeg", "mpga"}


class GroqSttProvider:
    """Groq OpenAI-compatible `whisper-large-v3` STT adapter (transcriptions & explicit translations)."""

    provider_name = "groq"
    is_local = False

    def __init__(
        self,
        *,
        api_key: str | None,
        model_id: str = "whisper-large-v3",
        base_url: str = "https://api.groq.com/openai/v1",
        timeout_seconds: float = 60.0,
        max_retries: int = 1,
        http_client: httpx.Client | None = None,
    ) -> None:
        self._api_key = (api_key or "").strip() or None
        self.model_id = model_id
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self._http_client = http_client

    def is_available(self) -> bool:
        """Return True only when GROQ_API_KEY is configured."""
        return self._api_key is not None

    @staticmethod
    def supported_languages() -> tuple[str, ...]:
        return tuple(_GROQ_SUPPORTED_LANGS.keys())

    @staticmethod
    def supported_modes() -> tuple[str, ...]:
        """Groq supports standard transcription and explicit audio-to-English translation."""
        return ("transcribe", "translate")

    @staticmethod
    def normalize_detected_language(lang_value: str | None) -> str | None:
        if not lang_value:
            return None
        cleaned = str(lang_value).strip().lower()
        if cleaned in _GROQ_SUPPORTED_LANGS:
            return cleaned
        if cleaned in _WHISPER_LANG_NAME_TO_CODE:
            return _WHISPER_LANG_NAME_TO_CODE[cleaned]
        prefix = cleaned.split("-", 1)[0].split("_", 1)[0]
        return prefix if prefix in _GROQ_SUPPORTED_LANGS else (cleaned or None)

    def transcribe(
        self,
        audio_bytes: bytes,
        *,
        language: str | None = None,
        audio_format: str = "wav",
        mode: str = "transcribe",
        keyterms: list[str] | None = None,
    ) -> dict[str, Any]:
        """Transcribe or explicitly translate audio via Groq `/audio/transcriptions` or `/audio/translations`."""
        if not self._api_key:
            raise SttUnavailableError(
                "Groq STT is not configured (missing GROQ_API_KEY).",
                code="stt_provider_unconfigured",
                details=build_fallback_details(
                    provider=self.provider_name,
                    failure_category="missing_credentials",
                    alternative_provider=None,
                ),
            )

        norm_mode = (mode or "transcribe").strip().lower()
        if norm_mode not in {"transcribe", "translate"}:
            raise ValidationError(
                f"Groq STT supports 'transcribe' or 'translate' mode, not '{mode}'. "
                "Use Sarvam AI (`saaras:v4`) for verbatim, translit, or codemix modes.",
                code="invalid_stt_mode",
            )

        norm_lang = (language or "").strip().lower() or None
        if norm_lang == "auto":
            norm_lang = None
        if norm_lang and norm_lang not in _GROQ_SUPPORTED_LANGS:
            raise SttLanguageUnsupportedError(
                f"Language '{norm_lang}' is not supported by Groq STT.",
                details=build_fallback_details(
                    provider=self.provider_name,
                    failure_category="unsupported_language",
                    alternative_provider=None,
                ),
            )

        norm_fmt = (audio_format or "wav").lower().lstrip(".")
        if norm_fmt not in _SUPPORTED_FORMATS:
            raise ValidationError(
                f"Unsupported audio format '{audio_format}' for Groq STT.",
                code="unsupported_format",
            )

        mime_map = {
            "wav": "audio/wav",
            "mp3": "audio/mpeg",
            "m4a": "audio/mp4",
            "flac": "audio/flac",
            "webm": "audio/webm",
            "ogg": "audio/ogg",
        }
        endpoint = "/audio/translations" if norm_mode == "translate" else "/audio/transcriptions"
        url = f"{self.base_url}{endpoint}"
        headers = {"Authorization": f"Bearer {self._api_key}"}

        form_data: dict[str, Any] = {
            "model": self.model_id,
            "response_format": "verbose_json",
        }
        # Only `/audio/transcriptions` accepts `language`; `/audio/translations` always outputs English.
        if norm_mode == "transcribe" and norm_lang:
            form_data["language"] = _GROQ_SUPPORTED_LANGS[norm_lang]
        if keyterms:
            form_data["prompt"] = ", ".join(t.strip() for t in keyterms[:30] if t.strip())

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
                f"Groq STT request timed out after {self.timeout_seconds:.1f}s.",
                details=build_fallback_details(
                    provider=self.provider_name,
                    failure_category="timeout",
                    alternative_provider=None,
                ),
            ) from exc
        except httpx.RequestError as exc:
            raise SttInferenceError(
                f"Unable to reach Groq STT service: {exc.__class__.__name__}.",
                details=build_fallback_details(
                    provider=self.provider_name,
                    failure_category="temporary_outage",
                    alternative_provider=None,
                ),
            ) from exc

        return self._parse_response(resp, mode=norm_mode)

    def _parse_response(self, resp: httpx.Response, *, mode: str) -> dict[str, Any]:
        status = resp.status_code
        if status in {401, 403}:
            msg = extract_safe_error_message(resp, fallback="Groq API key was rejected.")
            raise SttAuthError(
                f"Groq STT authentication failed (HTTP {status}): {msg}",
                status_code=status,
                details=build_fallback_details(
                    provider=self.provider_name,
                    failure_category="auth_error",
                    alternative_provider=None,
                ),
            )
        if status in {402, 429}:
            msg = extract_safe_error_message(resp, fallback="Groq STT rate limit or quota exceeded.")
            code = "stt_quota_exhausted" if is_quota_error_payload(resp, msg) else "stt_rate_limited"
            retry_after = resp.headers.get("retry-after")
            raise SttQuotaError(
                f"Groq STT limit reached (HTTP {status}): {msg}",
                code=code,
                status_code=429 if status == 429 else 402,
                details=build_fallback_details(
                    provider=self.provider_name,
                    failure_category="quota_exhausted",
                    alternative_provider=None,
                    extra={"retry_after": retry_after} if retry_after else None,
                ),
            )
        if status in {400, 422}:
            msg = extract_safe_error_message(resp, fallback="Groq STT rejected request parameters.")
            raise ValidationError(
                f"Groq STT validation error (HTTP {status}): {msg}",
                code="stt_provider_validation_error",
            )
        if status >= 500:
            msg = extract_safe_error_message(resp, fallback="Groq STT service temporarily unavailable.")
            raise SttInferenceError(
                f"Groq STT temporary outage (HTTP {status}): {msg}",
                details=build_fallback_details(
                    provider=self.provider_name,
                    failure_category="temporary_outage",
                    alternative_provider=None,
                ),
            )
        if status != 200:
            msg = extract_safe_error_message(resp, fallback=f"Unexpected Groq STT status {status}.")
            raise SttInferenceError(f"Groq STT error (HTTP {status}): {msg}")

        try:
            payload = resp.json()
        except Exception as exc:
            raise SttInferenceError("Groq STT returned malformed JSON.") from exc

        if not isinstance(payload, dict) or "text" not in payload:
            raise SttInferenceError("Groq STT response lacked expected `text` field.")

        text = str(payload.get("text") or "").strip()
        detected = "en" if mode == "translate" else self.normalize_detected_language(payload.get("language"))
        raw_segments = payload.get("segments") or []
        segments: list[dict[str, Any]] = []
        if isinstance(raw_segments, list):
            for idx, seg in enumerate(raw_segments):
                if not isinstance(seg, dict):
                    continue
                seg_text = str(seg.get("text") or "").strip()
                avg_logprob = seg.get("avg_logprob")
                conf = None
                if isinstance(avg_logprob, (int, float)) and not math.isnan(avg_logprob):
                    conf = round(max(0.0, min(1.0, math.exp(float(avg_logprob)))), 4)
                segments.append(
                    {
                        "index": idx,
                        "start_seconds": round(float(seg.get("start", 0.0) or 0.0), 3),
                        "end_seconds": round(float(seg.get("end", 0.0) or 0.0), 3),
                        "text": seg_text,
                        "confidence": conf,
                    }
                )

        return {
            "text": text,
            "language": detected,
            "language_probability": None,
            "segments": segments,
            "provider": self.provider_name,
            "model_id": self.model_id,
            "mode": mode,
        }
