"""Domain exception hierarchy for API and service error handling."""

from typing import Any


class AppError(Exception):
    """Base exception carrying an HTTP status code and machine-readable error code."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "internal_error",
        status_code: int = 500,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.status_code = status_code
        self.details = details or {}


class ValidationError(AppError):
    """Raised when input validation fails."""

    def __init__(self, message: str, *, code: str = "validation_error", details: dict[str, Any] | None = None) -> None:
        super().__init__(message, code=code, status_code=422, details=details)


class UnsupportedFormatError(AppError):
    """Raised when an uploaded file format is unsupported or mismatched."""

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message, code="unsupported_format", status_code=415, details=details)


class FileTooLargeError(AppError):
    """Raised when an uploaded file exceeds the configured limit."""

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message, code="file_too_large", status_code=413, details=details)


class CorruptedDocumentError(AppError):
    """Raised when a document cannot be parsed or is structurally damaged."""

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message, code="corrupted_document", status_code=422, details=details)


class EncryptedDocumentError(AppError):
    """Raised when a PDF is password-protected or encrypted without user credentials."""

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message, code="encrypted_document", status_code=422, details=details)


class ResourceNotFoundError(AppError):
    """Raised when a requested document, page, or asset does not exist."""

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message, code="not_found", status_code=404, details=details)


class StorageError(AppError):
    """Raised on local or cloud storage failures."""

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message, code="storage_error", status_code=500, details=details)


class ExtractionError(AppError):
    """Raised when document content extraction fails unexpectedly."""

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message, code="extraction_error", status_code=500, details=details)


class AuthorizationError(AppError):
    """Raised when a user attempts to access or modify another user's resource."""

    def __init__(self, message: str = "Not authorized to access this resource", *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message, code="forbidden", status_code=403, details=details)


class AuthenticationError(AppError):
    """Raised when authentication credentials are missing, invalid, or expired."""

    def __init__(
        self,
        message: str = "Authentication required.",
        *,
        code: str = "unauthorized",
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message, code=code, status_code=401, details=details)


class RateLimitExceededError(AppError):
    """Raised when a client exceeds configured API rate limits."""

    def __init__(
        self,
        message: str = "Too many requests. Please slow down.",
        *,
        retry_after_seconds: int = 60,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(
            message,
            code="rate_limit_exceeded",
            status_code=429,
            details={"retry_after_seconds": retry_after_seconds, **(details or {})},
        )


class DatabaseUnavailableError(AppError):
    """Raised when PostgreSQL cannot be reached or is misconfigured."""

    def __init__(
        self,
        message: str = "Database service is temporarily unavailable.",
        *,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message, code="database_unavailable", status_code=503, details=details)


class ConflictError(AppError):
    """Raised on uniqueness conflicts such as duplicate email registration."""

    def __init__(
        self,
        message: str = "Resource conflict.",
        *,
        code: str = "conflict",
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message, code=code, status_code=409, details=details)


class ExternalModelConfigurationError(AppError):
    """Raised when an external LLM integration lacks required runtime credentials."""

    def __init__(self, message: str, *, code: str = "model_not_configured", details: dict[str, Any] | None = None) -> None:
        super().__init__(message, code=code, status_code=503, details=details)


class ExternalModelInferenceError(AppError):
    """Raised when an external LLM API call fails after retries."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "inference_error",
        status_code: int = 502,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message, code=code, status_code=status_code, details=details)
