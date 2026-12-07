"""Centralized AI error classification and fallback-eligibility policy."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from backend.core.exceptions import (
    ExternalModelConfigurationError,
    ExternalModelInferenceError,
    ValidationError,
)
from backend.core.logging import redact_secrets
from backend.integrations.speech.stt.base import (
    SttAuthError,
    SttInferenceError,
    SttLanguageUnsupportedError,
    SttQuotaError,
    SttTimeoutError,
    SttUnavailableError,
)
from backend.integrations.speech.tts.base import (
    TtsAuthError,
    TtsLanguageUnavailableError,
    TtsQuotaError,
    TtsSynthesisError,
    TtsUnavailableError,
    TtsVoiceUnsupportedError,
)
from backend.integrations.watsonx.client import WatsonxGraniteClient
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


class AIErrorCategory(StrEnum):
    """Normalized failure taxonomy shared across every AI capability."""

    QUOTA_EXHAUSTED = "quota_exhausted"
    RATE_LIMITED = "rate_limited"
    TEMPORARY_UNAVAILABLE = "temporary_unavailable"
    MODEL_UNAVAILABLE = "model_unavailable"
    PROVIDER_UNCONFIGURED = "provider_unconfigured"
    AUTHENTICATION_ERROR = "authentication_error"
    PERMISSION_OR_PROJECT_ERROR = "permission_or_project_error"
    VALIDATION_OR_REQUEST_ERROR = "validation_or_request_error"
    UNSUPPORTED_OPERATION = "unsupported_operation"
    PROGRAMMING_OR_INTERNAL_ERROR = "programming_or_internal_error"


@dataclass(frozen=True, slots=True)
class ClassifiedAIError:
    """Sanitized error classification driving retry, cooldown, fallback, and UI alert severity."""

    category: AIErrorCategory
    provider: str
    code: str
    message: str
    http_status: int | None
    fallback_eligible: bool
    retryable: bool
    marks_quota_exhausted: bool


def _safe_message(exc: Exception) -> str:
    raw = getattr(exc, "message", None) or str(exc) or type(exc).__name__
    cleaned = redact_secrets(str(raw)).strip()
    return cleaned[:400] if len(cleaned) > 400 else cleaned


class AIErrorClassifier:
    """Classifies upstream AI failures cleanly without hiding auth, permission, or coding bugs."""

    @classmethod
    def classify(
        cls,
        exc: Exception,
        *,
        provider: str = "unknown",
        allow_unavailable_fallback: bool = False,
        allow_rate_limit_fallback: bool = False,
    ) -> ClassifiedAIError:
        msg = _safe_message(exc)
        code = str(getattr(exc, "code", "") or type(exc).__name__)
        status = getattr(exc, "status_code", None)

        # 1. Internal programming errors MUST never be hidden by provider fallback
        if isinstance(exc, (TypeError, KeyError, AttributeError, AssertionError, ZeroDivisionError, NameError)):
            return ClassifiedAIError(
                category=AIErrorCategory.PROGRAMMING_OR_INTERNAL_ERROR,
                provider=provider,
                code="internal_programming_error",
                message=msg,
                http_status=500,
                fallback_eligible=False,
                retryable=False,
                marks_quota_exhausted=False,
            )

        # 2. Validation / unsupported input errors MUST surface to the caller
        if isinstance(exc, (ValidationError, SttLanguageUnsupportedError, TtsLanguageUnavailableError, TtsVoiceUnsupportedError)):
            return ClassifiedAIError(
                category=AIErrorCategory.UNSUPPORTED_OPERATION
                if isinstance(exc, (SttLanguageUnsupportedError, TtsLanguageUnavailableError, TtsVoiceUnsupportedError))
                else AIErrorCategory.VALIDATION_OR_REQUEST_ERROR,
                provider=provider,
                code=code,
                message=msg,
                http_status=status or 422,
                fallback_eligible=False,
                retryable=False,
                marks_quota_exhausted=False,
            )

        # 3. Authentication & permission / project association errors MUST NOT trigger fallback
        if isinstance(exc, (WatsonxAuthenticationError, SttAuthError, TtsAuthError)):
            return ClassifiedAIError(
                category=AIErrorCategory.AUTHENTICATION_ERROR,
                provider=provider,
                code=code,
                message=msg,
                http_status=status or 401,
                fallback_eligible=False,
                retryable=False,
                marks_quota_exhausted=False,
            )

        if isinstance(exc, WatsonxPermissionError):
            return ClassifiedAIError(
                category=AIErrorCategory.PERMISSION_OR_PROJECT_ERROR,
                provider=provider,
                code=code,
                message=msg,
                http_status=status or 403,
                fallback_eligible=False,
                retryable=False,
                marks_quota_exhausted=False,
            )

        if isinstance(exc, WatsonxResponseError) and status == 400:
            return ClassifiedAIError(
                category=AIErrorCategory.VALIDATION_OR_REQUEST_ERROR,
                provider=provider,
                code=code,
                message=msg,
                http_status=400,
                fallback_eligible=False,
                retryable=False,
                marks_quota_exhausted=False,
            )

        # 4. Confirmed inference quota exhaustion (eligible immediately; never retry primary)
        if isinstance(exc, WatsonxQuotaExhaustedError) or (
            isinstance(exc, ExternalModelInferenceError)
            and (
                code in {"watsonx_quota_exhausted", "groq_quota_exhausted", "sarvam_quota_exhausted"}
                or WatsonxGraniteClient.is_confirmed_quota_exhaustion(msg)
            )
        ):
            return ClassifiedAIError(
                category=AIErrorCategory.QUOTA_EXHAUSTED,
                provider=provider,
                code=code,
                message=msg,
                http_status=status or 403,
                fallback_eligible=True,
                retryable=False,
                marks_quota_exhausted=True,
            )

        if isinstance(exc, (SttQuotaError, TtsQuotaError)):
            lower_msg = msg.lower()
            confirmed_quota = status == 402 or any(
                tok in lower_msg for tok in ("quota", "credit", "insufficient", "exhausted", "billing")
            )
            return ClassifiedAIError(
                category=AIErrorCategory.QUOTA_EXHAUSTED if confirmed_quota else AIErrorCategory.RATE_LIMITED,
                provider=provider,
                code=code,
                message=msg,
                http_status=status or 429,
                fallback_eligible=True,
                retryable=not confirmed_quota,
                marks_quota_exhausted=confirmed_quota,
            )

        # 5. Explicitly configured model or provider unavailability
        if isinstance(exc, WatsonxModelUnavailableError):
            return ClassifiedAIError(
                category=AIErrorCategory.MODEL_UNAVAILABLE,
                provider=provider,
                code=code,
                message=msg,
                http_status=status or 404,
                fallback_eligible=True,
                retryable=False,
                marks_quota_exhausted=False,
            )

        if isinstance(exc, (WatsonxConfigurationError, ExternalModelConfigurationError, SttUnavailableError, TtsUnavailableError)):
            return ClassifiedAIError(
                category=AIErrorCategory.PROVIDER_UNCONFIGURED,
                provider=provider,
                code=code,
                message=msg,
                http_status=status or 503,
                fallback_eligible=allow_unavailable_fallback,
                retryable=False,
                marks_quota_exhausted=False,
            )

        # 6. Transient rate limits & temporary upstream outages (5xx / timeout / connection)
        if isinstance(exc, WatsonxRateLimitError):
            return ClassifiedAIError(
                category=AIErrorCategory.RATE_LIMITED,
                provider=provider,
                code=code,
                message=msg,
                http_status=status or 429,
                fallback_eligible=allow_rate_limit_fallback,
                retryable=True,
                marks_quota_exhausted=False,
            )

        if isinstance(
            exc,
            (
                WatsonxServerError,
                WatsonxTimeoutError,
                WatsonxConnectionError,
                SttTimeoutError,
                SttInferenceError,
                TtsSynthesisError,
            ),
        ):
            return ClassifiedAIError(
                category=AIErrorCategory.TEMPORARY_UNAVAILABLE,
                provider=provider,
                code=code,
                message=msg,
                http_status=status or 502,
                fallback_eligible=True,
                retryable=True,
                marks_quota_exhausted=False,
            )

        if isinstance(exc, ExternalModelInferenceError):
            failure_cat = str((getattr(exc, "details", None) or {}).get("failure_category") or "")
            if failure_cat in {"auth_error", "permission_denied", "malformed_request", "model_error"}:
                cat = (
                    AIErrorCategory.AUTHENTICATION_ERROR
                    if failure_cat == "auth_error"
                    else AIErrorCategory.VALIDATION_OR_REQUEST_ERROR
                )
                return ClassifiedAIError(
                    category=cat,
                    provider=provider,
                    code=code,
                    message=msg,
                    http_status=status or 400,
                    fallback_eligible=False,
                    retryable=False,
                    marks_quota_exhausted=False,
                )
            if failure_cat == "rate_limited":
                return ClassifiedAIError(
                    category=AIErrorCategory.RATE_LIMITED,
                    provider=provider,
                    code=code,
                    message=msg,
                    http_status=status or 429,
                    fallback_eligible=allow_rate_limit_fallback,
                    retryable=True,
                    marks_quota_exhausted=False,
                )
            return ClassifiedAIError(
                category=AIErrorCategory.TEMPORARY_UNAVAILABLE,
                provider=provider,
                code=code,
                message=msg,
                http_status=status or 502,
                fallback_eligible=failure_cat in {"temporary_outage", "timeout", "network_error", "malformed_output"},
                retryable=failure_cat in {"temporary_outage", "timeout", "network_error"},
                marks_quota_exhausted=False,
            )

        # Fallback catch-all: unknown RuntimeError / ValueError -> do NOT hide internal errors
        return ClassifiedAIError(
            category=AIErrorCategory.PROGRAMMING_OR_INTERNAL_ERROR,
            provider=provider,
            code=code,
            message=msg,
            http_status=500,
            fallback_eligible=False,
            retryable=False,
            marks_quota_exhausted=False,
        )
