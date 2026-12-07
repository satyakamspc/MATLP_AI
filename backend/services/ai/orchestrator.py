"""Centralized AI request orchestrator handling primary execution, health tracking, and compatible fallbacks."""

from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Any

from backend.core.exceptions import (
    ExternalModelConfigurationError,
    ExternalModelInferenceError,
    ValidationError,
)
from backend.core.logging import get_logger
from backend.services.ai.error_classifier import AIErrorClassifier
from backend.services.ai.health_manager import AIProviderHealthManager
from backend.services.ai.registry import (
    AITextProviderInterface,
    FeatureProviderRegistry,
    ProviderTextOutput,
)

logger = get_logger(__name__)


@dataclass(slots=True)
class AIExecutionResult:
    """Normalized execution output and provider attribution returned to feature services."""

    feature_key: str
    provider: str
    model_id: str
    text: str
    fallback_triggered: bool = False
    fallback_reason: str | None = None
    primary_provider_attempted: str | None = None
    token_usage: dict[str, Any] = field(default_factory=dict)
    is_truncated: bool = False
    latency_ms: float = 0.0


class AIRequestOrchestrator:
    """Coordinates IBM-Granite-primary text/reasoning requests with automatic compatible Groq fallback."""

    def __init__(
        self,
        *,
        granite_provider: AITextProviderInterface,
        groq_provider: AITextProviderInterface | None = None,
        health_manager: AIProviderHealthManager | None = None,
    ) -> None:
        self.granite = granite_provider
        self.groq = groq_provider
        self.health = health_manager or AIProviderHealthManager()
        self.sync_configured_flags()

    def sync_configured_flags(self) -> None:
        self.health.set_configured("granite", self.granite.is_configured())
        if self.groq is not None:
            self.health.set_configured("groq_llm", self.groq.is_configured())

    def resolve_requested_provider(self, requested_provider: str | None) -> tuple[str, bool]:
        if requested_provider is None or not requested_provider.strip():
            return "granite", True
        norm = requested_provider.strip().lower()
        if norm == "auto":
            return "granite", True
        if norm in {"granite", "watsonx", "ibm"}:
            return "granite", False
        if norm == "groq":
            return "groq", False
        raise ValidationError(
            f"Unsupported AI provider '{requested_provider}'. Allowed values: 'granite', 'groq', 'auto'.",
            code="unsupported_ai_provider",
            details={"provider": requested_provider, "allowed_providers": ["granite", "groq", "auto"]},
        )

    def execute_text_generation(
        self,
        *,
        feature_key: str,
        prompt: str,
        system_prompt: str | None = None,
        max_tokens: int = 1200,
        temperature: float = 0.1,
        json_mode: bool = False,
        requested_provider: str | None = None,
        allow_rate_limit_fallback: bool = True,
    ) -> AIExecutionResult:
        """Execute a generative text feature via IBM Granite primary -> Groq fallback when eligible."""
        self.sync_configured_flags()
        spec = FeatureProviderRegistry.get(feature_key)
        if spec is not None and spec.fallback_provider not in {None, "groq_llm"}:
            raise ValidationError(
                f"Feature '{feature_key}' uses '{spec.fallback_provider}', not text-LLM fallback.",
                code="incompatible_fallback_provider",
            )

        target_provider, allow_fallback = self.resolve_requested_provider(requested_provider)
        if target_provider == "groq":
            return self._run_groq(
                feature_key=feature_key,
                prompt=prompt,
                system_prompt=system_prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                json_mode=json_mode,
                fallback_triggered=False,
                fallback_reason=None,
                primary_provider_attempted="groq",
            )

        if allow_fallback and self.health.is_quota_exhausted("granite") and self._can_use_groq():
            _, _, last_reason = self.health.quota_snapshot("granite")
            logger.info(
                "IBM Granite inside quota cooldown; routing feature directly to Groq",
                extra={"extra_fields": {"feature": feature_key, "primary_provider": "granite", "fallback_provider": "groq"}},
            )
            return self._run_groq(
                feature_key=feature_key,
                prompt=prompt,
                system_prompt=system_prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                json_mode=json_mode,
                fallback_triggered=True,
                fallback_reason="IBM quota exhausted. Automatically switched to Groq.",
                primary_provider_attempted="granite",
                quota_reason=last_reason or "IBM watsonx.ai inference token quota exhausted.",
            )

        t0 = time.perf_counter()
        try:
            raw: ProviderTextOutput = self.granite.generate_text(
                prompt,
                system_prompt=system_prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                json_mode=json_mode,
            )
            latency_ms = round((time.perf_counter() - t0) * 1000, 1)
            self.health.record_success("granite")
            return AIExecutionResult(
                feature_key=feature_key,
                provider="granite",
                model_id=raw.model_id,
                text=raw.text,
                fallback_triggered=False,
                fallback_reason=None,
                primary_provider_attempted="granite",
                token_usage=dict(raw.token_usage),
                is_truncated=raw.is_truncated,
                latency_ms=latency_ms,
            )
        except Exception as exc:
            classified = AIErrorClassifier.classify(
                exc,
                provider="granite",
                allow_unavailable_fallback=False,
                allow_rate_limit_fallback=allow_rate_limit_fallback,
            )
            self.health.record_failure(
                "granite",
                category=classified.category.value,
                reason=classified.message,
                mark_quota_exhausted=classified.marks_quota_exhausted,
            )
            if allow_fallback and classified.fallback_eligible:
                logger.warning(
                    "Primary IBM Granite failed (%s); switching %s to Groq",
                    classified.category.value,
                    feature_key,
                    extra={
                        "extra_fields": {
                            "feature": feature_key,
                            "failure_category": classified.category.value,
                            "primary_provider": "granite",
                            "fallback_provider": "groq",
                        }
                    },
                )
                return self._run_groq(
                    feature_key=feature_key,
                    prompt=prompt,
                    system_prompt=system_prompt,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    json_mode=json_mode,
                    fallback_triggered=True,
                    fallback_reason=(
                        "IBM quota exhausted. Automatically switched to Groq."
                        if classified.marks_quota_exhausted
                        else f"IBM Granite temporarily unavailable ({classified.code}). Automatically switched to Groq."
                    ),
                    primary_provider_attempted="granite",
                    quota_reason=classified.message,
                )
            raise

    def _can_use_groq(self) -> bool:
        return bool(self.groq is not None and self.groq.is_configured())

    def _run_groq(
        self,
        *,
        feature_key: str,
        prompt: str,
        system_prompt: str | None,
        max_tokens: int,
        temperature: float,
        json_mode: bool,
        fallback_triggered: bool,
        fallback_reason: str | None,
        primary_provider_attempted: str,
        quota_reason: str | None = None,
    ) -> AIExecutionResult:
        if not self._can_use_groq():
            if fallback_triggered:
                raise ExternalModelConfigurationError(
                    "IBM Granite fallback requires GROQ_API_KEY in backend .env.",
                    code="groq_fallback_not_configured",
                    details={
                        "feature": feature_key,
                        "primary_provider": "granite",
                        "fallback_provider": "groq",
                        "quota_reason": (quota_reason or "")[:200],
                    },
                )
            raise ExternalModelConfigurationError(
                "Groq LLM requires GROQ_API_KEY in backend .env.",
                code="groq_not_configured",
                details={"feature": feature_key, "provider": "groq"},
            )

        assert self.groq is not None
        t0 = time.perf_counter()
        try:
            raw = self.groq.generate_text(
                prompt,
                system_prompt=system_prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                json_mode=json_mode,
            )
            latency_ms = round((time.perf_counter() - t0) * 1000, 1)
            self.health.record_success("groq_llm")
            tok = dict(raw.token_usage)
            tok["fallback_triggered"] = fallback_triggered
            tok["primary_provider_attempted"] = primary_provider_attempted
            return AIExecutionResult(
                feature_key=feature_key,
                provider="groq",
                model_id=raw.model_id,
                text=raw.text,
                fallback_triggered=fallback_triggered,
                fallback_reason=fallback_reason,
                primary_provider_attempted=primary_provider_attempted,
                token_usage=tok,
                is_truncated=raw.is_truncated,
                latency_ms=latency_ms,
            )
        except Exception as groq_exc:
            classified = AIErrorClassifier.classify(groq_exc, provider="groq_llm")
            self.health.record_failure(
                "groq_llm",
                category=classified.category.value,
                reason=classified.message,
                mark_quota_exhausted=classified.marks_quota_exhausted,
            )
            if fallback_triggered:
                raise ExternalModelInferenceError(
                    f"IBM Granite unavailable and Groq fallback failed for {feature_key}: {classified.message}",
                    code=getattr(groq_exc, "code", f"{feature_key}_both_providers_failed"),
                    status_code=getattr(groq_exc, "status_code", classified.http_status or 502),
                    details={
                        "feature": feature_key,
                        "primary_provider": "granite",
                        "fallback_provider": "groq",
                        "primary_error": (quota_reason or "")[:200],
                        "fallback_error": classified.message[:200],
                    },
                ) from groq_exc
            raise

    def status_snapshot(self) -> dict[str, Any]:
        """Return safe non-secret health and feature-registry status across the whole app."""
        self.sync_configured_flags()
        granite_exhausted, cooldown_remaining, last_reason = self.health.quota_snapshot("granite")
        return {
            "primary_text_provider": "granite",
            "granite_model_id": self.granite.model_id,
            "groq_model_id": self.groq.model_id if self.groq is not None else "openai/gpt-oss-120b",
            "granite_quota_exhausted": granite_exhausted,
            "cooldown_remaining_seconds": cooldown_remaining,
            "last_quota_reason": last_reason,
            "providers": self.health.snapshot_all(),
            "features": [spec.to_dict() for spec in FeatureProviderRegistry.list_all()],
        }
