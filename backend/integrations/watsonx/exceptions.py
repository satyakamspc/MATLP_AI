"""Typed exceptions for IBM watsonx.ai integration failures."""

from typing import Any

from backend.core.exceptions import (
    ExternalModelConfigurationError,
    ExternalModelInferenceError,
)


class WatsonxConfigurationError(ExternalModelConfigurationError):
    """Raised when IBM Cloud API key, project ID, URL, or model ID is missing/invalid."""

    def __init__(self, missing_fields: list[str]) -> None:
        msg = (
            "IBM watsonx.ai Granite inference is not configured. Missing environment variables: "
            f"{', '.join(missing_fields)}."
        )
        super().__init__(
            msg,
            code="watsonx_not_configured",
            details={"missing_fields": missing_fields},
        )


class WatsonxRateLimitError(ExternalModelInferenceError):
    """Raised when watsonx.ai returns HTTP 429 transient rate-limit errors."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "watsonx_rate_limited",
        status_code: int = 429,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message, code=code, status_code=status_code, details=details)


class WatsonxQuotaExhaustedError(WatsonxRateLimitError):
    """Raised ONLY when watsonx.ai confirms token quota / allowance exhaustion."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int = 403,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(
            message,
            code="watsonx_quota_exhausted",
            status_code=status_code,
            details=details,
        )


class WatsonxAuthenticationError(ExternalModelInferenceError):
    """Raised when IBM Cloud IAM authentication fails (invalid/expired API key)."""

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message, code="watsonx_auth_failed", status_code=401, details=details)


class WatsonxPermissionError(ExternalModelInferenceError):
    """Raised when project access is denied or no WML runtime instance is associated."""

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message, code="watsonx_permission_denied", status_code=403, details=details)


class WatsonxModelUnavailableError(ExternalModelInferenceError):
    """Raised when the configured Granite model ID is unavailable, withdrawn, or unsupported."""

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message, code="watsonx_model_unavailable", status_code=404, details=details)


class WatsonxTimeoutError(ExternalModelInferenceError):
    """Raised when a watsonx.ai connection or read operation times out."""

    def __init__(
        self,
        message: str,
        *,
        timeout_type: str = "read_timeout",
        details: dict[str, Any] | None = None,
    ) -> None:
        merged = {"timeout_type": timeout_type, **(details or {})}
        super().__init__(message, code="watsonx_timeout", status_code=504, details=merged)


class WatsonxServerError(ExternalModelInferenceError):
    """Raised when watsonx.ai returns an upstream HTTP 5xx server error."""

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message, code="watsonx_server_error", status_code=502, details=details)


class WatsonxConnectionError(ExternalModelInferenceError):
    """Raised when connecting to the watsonx.ai endpoint fails."""

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message, code="watsonx_connection_error", status_code=502, details=details)


class WatsonxResponseError(ExternalModelInferenceError):
    """Raised when watsonx.ai returns an empty, malformed request, or malformed response error."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int = 502,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message, code="watsonx_invalid_response", status_code=status_code, details=details)
