"""Provider abstraction, IBM quota-exhaustion detection, and automatic Sarvam fallback manager."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import re
import threading
import time
from typing import Any

from backend.core.exceptions import (
    ExternalModelConfigurationError,
    ExternalModelInferenceError,
    ValidationError,
)
from backend.core.interfaces import TranslationModelProtocol
from backend.core.logging import get_logger
from backend.integrations.sarvam import (
    SarvamTranslateClient,
    is_language_supported_by_sarvam,
    to_sarvam_language_code,
)
from backend.integrations.watsonx.client import WatsonxGraniteClient
from backend.integrations.watsonx.exceptions import (
    WatsonxConfigurationError,
    WatsonxQuotaExhaustedError,
)
from backend.services.ai.error_classifier import AIErrorClassifier
from backend.services.ai.health_manager import AIProviderHealthManager
from backend.services.translation.context_builder import TranslationContext
from backend.services.translation.prompt_builder import TranslationPromptBuilder
from backend.services.translation.validator import TranslationValidator

logger = get_logger(__name__)

_NUMERIC_OR_SYMBOL_ONLY_RE = re.compile(r"^[\d\s.,%+\-*/=<>()\[\]°±×÷:;!?$€₹£¥]+$")


def is_quota_exhaustion_error(exc: Exception) -> bool:
    """Return True strictly when an exception reflects confirmed IBM token/allowance quota exhaustion."""
    return AIErrorClassifier.classify(exc, provider="granite").marks_quota_exhausted


def is_translation_fallback_eligible(exc: Exception) -> bool:
    """Return True for confirmed IBM quota exhaustion or temporary service outage/model unavailability after retries."""
    return AIErrorClassifier.classify(
        exc,
        provider="granite",
        allow_unavailable_fallback=False,
        allow_rate_limit_fallback=False,
    ).fallback_eligible


@dataclass(slots=True)
class ProviderTranslationOutput:
    """Normalized translation output from a single translation provider."""

    provider: str
    model_id: str
    translated_text: str
    structured_ok: bool
    parse_issues: list[str] = field(default_factory=list)
    token_usage: dict[str, Any] = field(default_factory=dict)
    is_truncated: bool = False
    fallback_triggered: bool = False
    fallback_reason: str | None = None
    primary_provider_attempted: str | None = None


@dataclass(slots=True)
class ProviderBatchOutput:
    """Normalized batch translation output from a grouped provider call."""

    provider: str
    model_id: str
    segments: list[str] | None
    structured_ok: bool
    parse_issues: list[str] = field(default_factory=list)
    token_usage: dict[str, Any] = field(default_factory=dict)
    is_truncated: bool = False


class TranslationProvider(ABC):
    """Abstract base interface for text translation providers."""

    provider_name: str

    @property
    @abstractmethod
    def model_id(self) -> str:
        """Return configured model identifier for attribution and caching."""

    @abstractmethod
    def is_configured(self) -> bool:
        """Return True when required backend credentials are available."""

    @abstractmethod
    def translate_text(
        self,
        *,
        text: str,
        source_language: str,
        target_language: str,
        context: TranslationContext | None = None,
        tone: str = "academic",
        prompt_builder: TranslationPromptBuilder | None = None,
        validator: TranslationValidator | None = None,
        is_table: bool = False,
    ) -> ProviderTranslationOutput:
        """Translate a single text segment preserving order and protected placeholders."""


class IBMGraniteTranslationProvider(TranslationProvider):
    """Primary translation provider backed by IBM watsonx.ai Granite."""

    provider_name = "granite"

    def __init__(
        self,
        *,
        model_client: TranslationModelProtocol | None,
        prompt_builder: TranslationPromptBuilder | None = None,
        validator: TranslationValidator | None = None,
    ) -> None:
        self.model_client = model_client
        self.prompt_builder = prompt_builder or TranslationPromptBuilder()
        self.validator = validator or TranslationValidator()

    @property
    def model_id(self) -> str:
        return getattr(self.model_client, "model_id", "ibm/granite-4-h-small")

    def is_configured(self) -> bool:
        return bool(self.model_client is not None and self.model_client.is_configured())

    def _require_configured(self) -> TranslationModelProtocol:
        if self.model_client is None or not self.model_client.is_configured():
            missing = (
                self.model_client.config.missing_fields()
                if self.model_client is not None and hasattr(self.model_client, "config")
                else ["IBM_CLOUD_API_KEY", "WATSONX_PROJECT_ID", "WATSONX_URL", "WATSONX_MODEL_ID"]
            )
            raise WatsonxConfigurationError(missing)
        return self.model_client

    def translate_prompt(self, prompt: str) -> tuple[str, str, dict[str, Any], bool]:
        """Execute a pre-built Granite prompt returning `(raw_text, model_id, token_usage, is_truncated)`."""
        client = self._require_configured()
        if hasattr(client, "generate_with_metadata"):
            gen_res = client.generate_with_metadata(prompt)
            tok_usage = dict(gen_res.token_usage or {})
            truncated = bool(
                getattr(gen_res, "is_truncated", False)
                or tok_usage.get("finish_reason") == "length"
            )
            return gen_res.text, gen_res.model_id, tok_usage, truncated

        raw_out = client.generate(prompt)
        return raw_out, self.model_id, {}, False

    def translate_text(
        self,
        *,
        text: str,
        source_language: str,
        target_language: str,
        context: TranslationContext | None = None,
        tone: str = "academic",
        prompt_builder: TranslationPromptBuilder | None = None,
        validator: TranslationValidator | None = None,
        is_table: bool = False,
    ) -> ProviderTranslationOutput:
        pb = prompt_builder or self.prompt_builder
        val = validator or self.validator
        ctx = context or TranslationContext(
            document_title="Document",
            subject="general",
            chapter_or_section=None,
            previous_paragraph=None,
            following_paragraph=None,
            current_text=text,
            related_equations=[],
            glossary_entries=[],
            glossary_version="none",
        )
        prompt = pb.build_prompt(
            protected_text=text,
            source_language=source_language,
            target_language=target_language,
            context=ctx,
            tone=tone,
        )
        raw_output, used_model_id, tok_usage, is_truncated = self.translate_prompt(prompt)
        extracted, structured_ok, parse_issues = val.extract_translated_text(raw_output)
        return ProviderTranslationOutput(
            provider="granite",
            model_id=used_model_id,
            translated_text=extracted,
            structured_ok=structured_ok,
            parse_issues=parse_issues,
            token_usage={**tok_usage, "provider": "granite"},
            is_truncated=is_truncated,
            fallback_triggered=False,
        )

    def translate_batch(
        self,
        *,
        protected_blocks: list[str],
        source_language: str,
        target_language: str,
        context: TranslationContext,
        tone: str = "academic",
    ) -> ProviderBatchOutput:
        """Translate a grouped page chunk of ordered blocks via IBM Granite."""
        batch_prompt = self.prompt_builder.build_batch_prompt(
            protected_blocks=protected_blocks,
            source_language=source_language,
            target_language=target_language,
            context=context,
            tone=tone,
        )
        raw_output, used_model_id, tok_usage, is_truncated = self.translate_prompt(batch_prompt)
        if is_truncated:
            return ProviderBatchOutput(
                provider="granite",
                model_id=used_model_id,
                segments=None,
                structured_ok=False,
                parse_issues=["response_truncated_max_tokens"],
                token_usage={**tok_usage, "provider": "granite"},
                is_truncated=True,
            )
        segments, structured_ok, parse_issues = self.validator.extract_batch_segments(
            raw_output,
            expected_count=len(protected_blocks),
        )
        return ProviderBatchOutput(
            provider="granite",
            model_id=used_model_id,
            segments=segments,
            structured_ok=structured_ok,
            parse_issues=parse_issues,
            token_usage={**tok_usage, "provider": "granite"},
            is_truncated=False,
        )


class SarvamTranslationProvider(TranslationProvider):
    """Fallback translation provider backed by Sarvam AI Text Translation (`sarvam-translate:v1`)."""

    provider_name = "sarvam"

    def __init__(self, *, client: SarvamTranslateClient) -> None:
        self.client = client

    @property
    def model_id(self) -> str:
        return self.client.model_id

    def is_configured(self) -> bool:
        return self.client.is_configured()

    @staticmethod
    def supports_language_pair(source_language: str, target_language: str) -> bool:
        if not is_language_supported_by_sarvam(target_language):
            return False
        src = (source_language or "").strip().lower()
        return src == "auto" or is_language_supported_by_sarvam(src)

    def translate_text(
        self,
        *,
        text: str,
        source_language: str,
        target_language: str,
        context: TranslationContext | None = None,
        tone: str = "academic",
        prompt_builder: TranslationPromptBuilder | None = None,
        validator: TranslationValidator | None = None,
        is_table: bool = False,
    ) -> ProviderTranslationOutput:
        # Validate language codes upfront
        to_sarvam_language_code(target_language)
        if (source_language or "").strip().lower() != "auto":
            to_sarvam_language_code(source_language)

        if is_table and "|" in text:
            translated_text, tok_usage = self._translate_markdown_table(
                text=text,
                source_language=source_language,
                target_language=target_language,
            )
        else:
            res = self.client.translate_text(
                text=text,
                source_language=source_language,
                target_language=target_language,
                mode="formal",
            )
            translated_text = res.translated_text
            tok_usage = {
                "provider": "sarvam",
                "chunk_count": res.chunk_count,
                "latency_ms": res.latency_ms,
                "request_ids": res.request_ids,
            }

        return ProviderTranslationOutput(
            provider="sarvam",
            model_id=self.model_id,
            translated_text=translated_text,
            structured_ok=True,
            parse_issues=[],
            token_usage=tok_usage,
            is_truncated=False,
            fallback_triggered=False,
        )

    def _translate_markdown_table(
        self,
        *,
        text: str,
        source_language: str,
        target_language: str,
    ) -> tuple[str, dict[str, Any]]:
        """Translate Markdown table cells safely while preserving pipes, row alignment, and numeric cells."""
        cell_cache: dict[str, str] = {}
        total_chunks = 0
        total_latency = 0
        request_ids: list[str] = []
        out_lines: list[str] = []

        for line in text.splitlines():
            stripped = line.strip()
            if not stripped.startswith("|"):
                if not stripped:
                    out_lines.append("")
                    continue
                if stripped in cell_cache:
                    out_lines.append(cell_cache[stripped])
                else:
                    res = self.client.translate_text(
                        text=stripped,
                        source_language=source_language,
                        target_language=target_language,
                        mode="formal",
                    )
                    cell_cache[stripped] = res.translated_text
                    total_chunks += res.chunk_count
                    total_latency += res.latency_ms
                    request_ids.extend(res.request_ids)
                    out_lines.append(res.translated_text)
                continue

            raw_cells = [c.strip() for c in stripped.strip("|").split("|")]
            if raw_cells and all(set(c) <= {"-", ":"} for c in raw_cells if c):
                out_lines.append("| " + " | ".join(["---"] * len(raw_cells)) + " |")
                continue

            translated_cells: list[str] = []
            for cell in raw_cells:
                if not cell or _NUMERIC_OR_SYMBOL_ONLY_RE.match(cell) or re.fullmatch(r"\[\[MATH_\d+\]\]|\[\[PRIV_\d+\]\]", cell):
                    translated_cells.append(cell)
                    continue
                if cell in cell_cache:
                    translated_cells.append(cell_cache[cell])
                    continue
                res = self.client.translate_text(
                    text=cell,
                    source_language=source_language,
                    target_language=target_language,
                    mode="formal",
                )
                cleaned_cell = res.translated_text.replace("|", "/").replace("\n", " ").strip()
                cell_cache[cell] = cleaned_cell
                total_chunks += res.chunk_count
                total_latency += res.latency_ms
                request_ids.extend(res.request_ids)
                translated_cells.append(cleaned_cell)
            out_lines.append("| " + " | ".join(translated_cells) + " |")

        return "\n".join(out_lines), {
            "provider": "sarvam",
            "chunk_count": total_chunks,
            "latency_ms": total_latency,
            "request_ids": request_ids,
            "table_preserved": True,
        }


class GraniteQuotaTracker:
    """Thread-safe temporary cooldown tracker backed by AIProviderHealthManager when supplied."""

    def __init__(
        self,
        cooldown_seconds: float = 300.0,
        *,
        health_manager: AIProviderHealthManager | None = None,
    ) -> None:
        self.cooldown_seconds = max(10.0, float(cooldown_seconds))
        self.health_manager = health_manager
        self._lock = threading.Lock()
        self._exhausted_until: float | None = None
        self._last_reason: str | None = None

    def is_exhausted(self) -> bool:
        if self.health_manager is not None:
            return self.health_manager.is_quota_exhausted("granite")
        with self._lock:
            if self._exhausted_until is None:
                return False
            if time.monotonic() >= self._exhausted_until:
                self._exhausted_until = None
                self._last_reason = None
                return False
            return True

    def mark_exhausted(self, reason: str, *, cooldown_seconds: float | None = None) -> None:
        duration = max(10.0, float(cooldown_seconds if cooldown_seconds is not None else self.cooldown_seconds))
        if self.health_manager is not None:
            self.health_manager.record_failure(
                "granite",
                category="quota_exhausted",
                reason=reason,
                mark_quota_exhausted=True,
                cooldown_seconds=duration,
            )
            return
        with self._lock:
            self._exhausted_until = time.monotonic() + duration
            self._last_reason = reason

    def reset(self) -> None:
        if self.health_manager is not None:
            self.health_manager.reset_quota("granite")
            return
        with self._lock:
            self._exhausted_until = None
            self._last_reason = None

    def snapshot(self) -> tuple[bool, int, str | None]:
        if self.health_manager is not None:
            return self.health_manager.quota_snapshot("granite")
        with self._lock:
            if self._exhausted_until is None:
                return False, 0, None
            now = time.monotonic()
            if now >= self._exhausted_until:
                self._exhausted_until = None
                self._last_reason = None
                return False, 0, None
            remaining = max(0, int(round(self._exhausted_until - now)))
            return True, remaining, self._last_reason


class TranslationProviderManager:
    """Coordinates IBM Granite primary execution, confirmed quota cooldown state, and Sarvam fallback."""

    def __init__(
        self,
        *,
        granite_provider: IBMGraniteTranslationProvider,
        sarvam_provider: SarvamTranslationProvider,
        default_provider: str = "granite",
        quota_cooldown_seconds: float = 300.0,
        quota_tracker: GraniteQuotaTracker | None = None,
        health_manager: AIProviderHealthManager | None = None,
    ) -> None:
        self.granite = granite_provider
        self.sarvam = sarvam_provider
        self.default_provider = (default_provider or "granite").strip().lower()
        self.quota_cooldown_seconds = max(10.0, float(quota_cooldown_seconds))
        resolved_hm = health_manager or (quota_tracker.health_manager if quota_tracker is not None else None)
        self.health_manager = resolved_hm or AIProviderHealthManager(quota_cooldown_seconds=self.quota_cooldown_seconds)
        self.quota_tracker = quota_tracker or GraniteQuotaTracker(
            cooldown_seconds=self.quota_cooldown_seconds,
            health_manager=self.health_manager,
        )
        self.health_manager.set_configured("granite", self.granite.is_configured())
        self.health_manager.set_configured("sarvam_translate", self.sarvam.is_configured())

    def is_granite_in_quota_cooldown(self) -> bool:
        """Return True while IBM Granite is inside an active quota-exhaustion cooldown window."""
        return self.quota_tracker.is_exhausted()

    def mark_granite_quota_exhausted(self, reason: str) -> None:
        """Record temporary IBM quota exhaustion so subsequent calls switch to Sarvam without wasting retries."""
        self.quota_tracker.mark_exhausted(reason, cooldown_seconds=self.quota_cooldown_seconds)
        logger.warning(
            "IBM watsonx.ai token quota exhausted; switching translation fallback to Sarvam AI",
            extra={
                "extra_fields": {
                    "primary_provider": "granite",
                    "fallback_provider": "sarvam",
                    "cooldown_seconds": self.quota_cooldown_seconds,
                    "reason": reason[:200],
                }
            },
        )

    def reset_granite_quota_state(self) -> None:
        """Clear temporary IBM quota cooldown so IBM Granite resumes immediately as primary."""
        self.quota_tracker.reset()

    def status_snapshot(self) -> dict[str, Any]:
        """Return non-sensitive live provider hierarchy and quota cooldown metadata for UI/diagnostics."""
        exhausted, remaining, last_reason = self.quota_tracker.snapshot()

        active = "sarvam" if (self.default_provider == "sarvam" or exhausted) else "granite"
        return {
            "primary_provider": "granite",
            "fallback_provider": "sarvam",
            "configured_default": self.default_provider,
            "active_provider": active,
            "granite_model_id": self.granite.model_id,
            "sarvam_model_id": self.sarvam.model_id,
            "granite_configured": self.granite.is_configured(),
            "sarvam_configured": self.sarvam.is_configured(),
            "granite_quota_exhausted": exhausted,
            "cooldown_remaining_seconds": remaining,
            "last_quota_reason": last_reason,
        }

    def resolve_requested_mode(self, requested_provider: str | None) -> tuple[str, bool]:
        """Return `(target_provider, allow_sarvam_fallback)` for a request."""
        if requested_provider is None or not requested_provider.strip():
            base = self.default_provider
            if base == "sarvam":
                return "sarvam", False
            return "granite", True

        norm = requested_provider.strip().lower()
        if norm == "auto":
            return ("sarvam", False) if self.default_provider == "sarvam" else ("granite", True)
        if norm in {"sarvam", "sarvam-translate", "sarvam_translate"}:
            return "sarvam", False
        if norm in {"granite", "watsonx", "ibm"}:
            # Explicit 'granite' honors primary Granite strictly without silent fallback
            return "granite", False
        raise ValidationError(
            f"Unsupported translation provider '{requested_provider}'. Allowed values: 'granite', 'sarvam', 'auto'.",
            code="unsupported_translation_provider",
            details={"provider": requested_provider, "allowed_providers": ["granite", "sarvam", "auto"]},
        )

    def translate_text(
        self,
        *,
        text: str,
        source_language: str,
        target_language: str,
        context: TranslationContext | None = None,
        tone: str = "academic",
        requested_provider: str | None = None,
        is_table: bool = False,
    ) -> ProviderTranslationOutput:
        """Translate text selecting IBM Granite first, switching to Sarvam ONLY on confirmed quota exhaustion."""
        target_provider, allow_fallback = self.resolve_requested_mode(requested_provider)

        if target_provider == "sarvam":
            return self.sarvam.translate_text(
                text=text,
                source_language=source_language,
                target_language=target_language,
                context=context,
                tone=tone,
                is_table=is_table,
            )

        # Granite primary path
        if allow_fallback and self.is_granite_in_quota_cooldown():
            _, _, quota_reason = self.quota_tracker.snapshot()
            return self._execute_sarvam_fallback(
                text=text,
                source_language=source_language,
                target_language=target_language,
                context=context,
                tone=tone,
                is_table=is_table,
                quota_reason=quota_reason or "IBM watsonx.ai inference token quota exhausted.",
            )

        try:
            out = self.granite.translate_text(
                text=text,
                source_language=source_language,
                target_language=target_language,
                context=context,
                tone=tone,
                is_table=is_table,
            )
            self.health_manager.record_success("granite")
            return out
        except Exception as exc:
            classified = AIErrorClassifier.classify(
                exc,
                provider="granite",
                allow_unavailable_fallback=False,
                allow_rate_limit_fallback=False,
            )
            self.health_manager.record_failure(
                "granite",
                category=classified.category.value,
                reason=classified.message,
                mark_quota_exhausted=classified.marks_quota_exhausted,
                cooldown_seconds=self.quota_cooldown_seconds,
            )
            if allow_fallback and classified.fallback_eligible:
                return self._execute_sarvam_fallback(
                    text=text,
                    source_language=source_language,
                    target_language=target_language,
                    context=context,
                    tone=tone,
                    is_table=is_table,
                    quota_reason=classified.message,
                    custom_fallback_reason=(
                        None
                        if classified.marks_quota_exhausted
                        else f"IBM Granite unavailable ({classified.code}). Automatically switched to Sarvam AI."
                    ),
                )
            raise

    def _execute_sarvam_fallback(
        self,
        *,
        text: str,
        source_language: str,
        target_language: str,
        context: TranslationContext | None,
        tone: str,
        is_table: bool,
        quota_reason: str,
        custom_fallback_reason: str | None = None,
    ) -> ProviderTranslationOutput:
        if not self.sarvam.supports_language_pair(source_language, target_language):
            raise ValidationError(
                f"IBM Granite quota is exhausted, and fallback provider Sarvam AI does not support '{source_language}' -> '{target_language}'.",
                code="fallback_unsupported_language_pair",
                details={
                    "primary_provider": "granite",
                    "fallback_provider": "sarvam",
                    "source_language": source_language,
                    "target_language": target_language,
                },
            )
        if not self.sarvam.is_configured():
            raise ExternalModelConfigurationError(
                "IBM Granite quota is exhausted and Sarvam fallback requires SARVAM_API_KEY in backend .env.",
                code="sarvam_fallback_not_configured",
                details={
                    "primary_provider": "granite",
                    "fallback_provider": "sarvam",
                    "quota_reason": quota_reason[:200],
                },
            )
        try:
            out = self.sarvam.translate_text(
                text=text,
                source_language=source_language,
                target_language=target_language,
                context=context,
                tone=tone,
                is_table=is_table,
            )
            self.health_manager.record_success("sarvam_translate")
        except Exception as sarvam_exc:
            if isinstance(sarvam_exc, ValidationError):
                raise
            classified_fb = AIErrorClassifier.classify(sarvam_exc, provider="sarvam_translate")
            self.health_manager.record_failure(
                "sarvam_translate",
                category=classified_fb.category.value,
                reason=classified_fb.message,
                mark_quota_exhausted=classified_fb.marks_quota_exhausted,
            )
            sarvam_msg = classified_fb.message
            raise ExternalModelInferenceError(
                f"IBM Granite quota exhausted and Sarvam AI fallback failed: {sarvam_msg}",
                code=getattr(sarvam_exc, "code", "translation_both_providers_failed"),
                status_code=getattr(sarvam_exc, "status_code", 502),
                details={
                    "primary_provider": "granite",
                    "fallback_provider": "sarvam",
                    "quota_reason": quota_reason[:200],
                    "fallback_error": sarvam_msg[:200],
                },
            ) from sarvam_exc

        out.fallback_triggered = True
        out.primary_provider_attempted = "granite"
        out.fallback_reason = custom_fallback_reason or "IBM quota exhausted. Automatically switched to Sarvam AI."
        out.token_usage["fallback_triggered"] = True
        out.token_usage["primary_provider_attempted"] = "granite"
        return out
