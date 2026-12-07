"""STT error hierarchy and normalized transcription transfer structures."""

from dataclasses import dataclass, field
from typing import Any

from backend.core.exceptions import AppError


class SttUnavailableError(AppError):
    """Raised when the configured STT package, binary, or local model is unavailable."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "stt_engine_unavailable",
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message, code=code, status_code=503, details=details)


class SttModelLoadError(AppError):
    """Raised when an STT model fails to load into memory."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "stt_model_load_failed",
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message, code=code, status_code=503, details=details)


class SttTimeoutError(AppError):
    """Raised when STT inference exceeds the configured timeout."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "stt_timeout",
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message, code=code, status_code=504, details=details)


class SttInferenceError(AppError):
    """Raised when STT decoding or transcription fails unexpectedly."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "stt_inference_error",
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message, code=code, status_code=502, details=details)


class SttAuthError(AppError):
    """Raised when an STT provider rejects credentials (HTTP 401/403)."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "stt_auth_error",
        status_code: int = 401,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message, code=code, status_code=status_code, details=details)


class SttQuotaError(AppError):
    """Raised on STT HTTP 429 rate limits or exhausted credits."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "stt_quota_exhausted",
        status_code: int = 429,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message, code=code, status_code=status_code, details=details)


class SttLanguageUnsupportedError(AppError):
    """Raised when an STT provider does not support the requested spoken language or mode."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "stt_language_unsupported",
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message, code=code, status_code=422, details=details)


@dataclass(frozen=True)
class SttSegmentResult:
    """Provider-neutral speech recognition segment."""

    start_seconds: float
    end_seconds: float
    text: str
    confidence: float | None = None
    language: str | None = None


@dataclass(frozen=True)
class SttTranscriptionResult:
    """Provider-neutral full recognition output."""

    text: str
    detected_language: str | None
    language_probability: float | None
    segments: list[SttSegmentResult] = field(default_factory=list)
    provider: str = "unknown"
    model_id: str = "unknown"
    warnings: list[str] = field(default_factory=list)
