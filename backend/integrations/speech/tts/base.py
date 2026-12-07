"""TTS error hierarchy and provider-neutral synthesis result structures."""

from dataclasses import dataclass
from typing import Any

from backend.core.exceptions import AppError


class TtsUnavailableError(AppError):
    """Raised when the configured TTS engine or voice model is not installed locally."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "tts_engine_unavailable",
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message, code=code, status_code=503, details=details)


class TtsLanguageUnavailableError(AppError):
    """Raised when no local TTS voice supports the requested language (never falls back silently)."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "tts_language_unavailable",
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message, code=code, status_code=422, details=details)


class TtsVoiceUnsupportedError(AppError):
    """Raised when an explicit voice_id does not exist or mismatches the target language."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "tts_voice_unsupported",
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message, code=code, status_code=422, details=details)


class TtsSynthesisError(AppError):
    """Raised when TTS synthesis fails or produces invalid/empty audio."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "tts_synthesis_error",
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message, code=code, status_code=502, details=details)


class TtsAuthError(AppError):
    """Raised when a TTS provider rejects credentials (HTTP 401/403)."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "tts_auth_error",
        status_code: int = 401,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message, code=code, status_code=status_code, details=details)


class TtsQuotaError(AppError):
    """Raised on TTS HTTP 429 rate limits or exhausted credits."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "tts_quota_exhausted",
        status_code: int = 429,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message, code=code, status_code=status_code, details=details)


@dataclass(frozen=True)
class TtsSynthesisResult:
    """Provider-neutral synthesis binary output."""

    audio_bytes: bytes
    mime_type: str
    voice_id: str
    provider: str
    language_code: str
