"""Module 4 Academic Translation Engine service."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import hashlib
import json
import time
from typing import Any
from uuid import uuid4

from backend.core.config import Settings
from backend.core.exceptions import (
    AuthorizationError,
    ExternalModelConfigurationError,
    ExternalModelInferenceError,
    ResourceNotFoundError,
    ValidationError,
)
from backend.core.interfaces import TranslationModelProtocol
from backend.core.logging import get_correlation_id, get_logger, reset_correlation_id, set_correlation_id
from backend.db.session import DatabaseManager, get_database_manager
from backend.integrations.groq import GroqChatClient
from backend.integrations.sarvam import SarvamTranslateClient, to_sarvam_language_code
from backend.integrations.watsonx.client import WatsonxGraniteClient
from backend.repositories.document_repo import ProcessingJobRepository
from backend.repositories.helpers import ensure_legacy_owner_if_allowed
from backend.repositories.privacy_translation_repo import TranslationRepository
from backend.schemas.common import BlockType, JobStatus
from backend.schemas.document import Block, Document, ProcessingJob, utc_now
from backend.schemas.privacy import PrivacyRestoreRequest
from backend.schemas.translation import (
    BlockTranslationRecord,
    DeletePageTranslationResponse,
    DeleteTranslationResponse,
    DocumentTranslationsResponse,
    LanguagesResponse,
    PageTranslationGroup,
    RecentTranslationsResponse,
    RestoreTranslationsRequest,
    RestoreTranslationsResponse,
    TranslateBlockRequest,
    TranslateDocumentRequest,
    TranslateSectionRequest,
    TranslationCorrectionRequest,
    TranslationHistoryResponse,
    TranslationJobResponse,
    TranslationPreferences,
    TranslationProviderStatusResponse,
    TranslationReviewRequest,
    TranslationStatus,
    TranslationValidationReport,
)
from backend.services.ai import (
    AIErrorClassifier,
    AIProviderHealthManager,
    AIRequestOrchestrator,
    GroqLLMProvider,
    IBMGraniteLLMProvider,
)
from backend.services.auth.authorization import assert_resource_access
from backend.services.document_processing.service import DocumentProcessingService
from backend.services.privacy.service import PrivacyService
from backend.services.translation.cache import TranslationCache
from backend.services.translation.context_builder import AcademicContextBuilder, TranslationContext
from backend.services.translation.glossary_service import GlossaryService
from backend.services.translation.language_registry import LanguageCapabilityRegistry
from backend.services.translation.math_protector import ProtectedSpanManager
from backend.services.translation.prompt_builder import TranslationPromptBuilder
from backend.services.translation.providers import (
    GraniteQuotaTracker,
    IBMGraniteTranslationProvider,
    SarvamTranslationProvider,
    TranslationProviderManager,
    is_quota_exhaustion_error,
    is_translation_fallback_eligible,
)
from backend.services.translation.validator import TranslationValidator
from backend.storage.base import StorageBackend

logger = get_logger(__name__)


class TranslationService:
    """Orchestrates privacy-safe, glossary-aware, context-enriched academic translation."""

    def __init__(
        self,
        *,
        settings: Settings,
        storage: StorageBackend,
        document_service: DocumentProcessingService,
        privacy_service: PrivacyService,
        glossary_service: GlossaryService,
        model_client: TranslationModelProtocol | None = None,
        sarvam_translator: SarvamTranslateClient | None = None,
        groq_chat_client: GroqChatClient | None = None,
        default_provider: str | None = None,
        quota_tracker: GraniteQuotaTracker | None = None,
        health_manager: AIProviderHealthManager | None = None,
        db: DatabaseManager | None = None,
    ) -> None:
        self.settings = settings
        self.storage = storage
        self.document_service = document_service
        self.privacy_service = privacy_service
        self.glossary_service = glossary_service
        self.model_client = model_client
        self.sarvam_translator = sarvam_translator or SarvamTranslateClient(settings)
        self.groq_chat_client = groq_chat_client or GroqChatClient(settings)
        self.default_provider = (default_provider or settings.translation_provider or "granite").strip().lower()
        self.db = db or document_service.db or get_database_manager(settings)
        self.context_builder = AcademicContextBuilder()
        self.prompt_builder = TranslationPromptBuilder()
        self.math_protector = ProtectedSpanManager()
        self.validator = TranslationValidator()
        self.cache = TranslationCache(storage=storage)
        self.provider_manager = TranslationProviderManager(
            granite_provider=IBMGraniteTranslationProvider(
                model_client=model_client,
                prompt_builder=self.prompt_builder,
                validator=self.validator,
            ),
            sarvam_provider=SarvamTranslationProvider(client=self.sarvam_translator),
            default_provider=self.default_provider,
            quota_cooldown_seconds=settings.watsonx_quota_cooldown_seconds,
            quota_tracker=quota_tracker,
            health_manager=health_manager,
        )
        self.ai_orchestrator = AIRequestOrchestrator(
            granite_provider=IBMGraniteLLMProvider(model_client=model_client),
            groq_provider=GroqLLMProvider(client=self.groq_chat_client),
            health_manager=self.provider_manager.health_manager,
        )

    def get_provider_status(self) -> TranslationProviderStatusResponse:
        """Return safe non-secret translation provider hierarchy and IBM quota cooldown state."""
        return TranslationProviderStatusResponse(**self.provider_manager.status_snapshot())

    def reset_quota_cooldown(self) -> TranslationProviderStatusResponse:
        """Clear temporary IBM quota cooldown so IBM Granite resumes immediately as primary."""
        self.provider_manager.reset_granite_quota_state()
        return self.get_provider_status()

    def _resolve_provider(self, requested_provider: str | None = None) -> tuple[str, bool]:
        return self.provider_manager.resolve_requested_mode(requested_provider)

    def _model_id_for_provider(self, provider: str) -> str:
        if provider == "sarvam":
            return self.provider_manager.sarvam.model_id
        return self.provider_manager.granite.model_id

    @staticmethod
    def _validate_provider_languages(
        *,
        provider: str,
        source_language: str,
        target_language: str,
    ) -> None:
        norm_tgt = LanguageCapabilityRegistry.normalize_code(target_language)
        LanguageCapabilityRegistry.get(norm_tgt)
        norm_src = LanguageCapabilityRegistry.normalize_code(source_language or "auto")
        if norm_src != "auto":
            LanguageCapabilityRegistry.get(norm_src)

        if provider == "sarvam":
            to_sarvam_language_code(norm_tgt)
            if norm_src != "auto":
                to_sarvam_language_code(norm_src)

    @staticmethod
    def _summarize_provider_attribution(
        records: list[BlockTranslationRecord],
    ) -> tuple[str | None, str | None, bool, str | None]:
        """Summarize actual provider attribution across a list of block translation records."""
        active_recs = [
            r for r in records if r.model_id not in {"preserved_equation", "identity_same_language"}
        ]
        if not active_recs:
            return None, None, False, None

        providers_seen: list[str] = []
        models_seen: list[str] = []
        fallback_triggered = False
        fallback_reason: str | None = None
        for r in active_recs:
            prov = r.provider
            if not prov:
                if "sarvam" in (r.model_id or "").lower():
                    prov = "sarvam"
                elif r.model_id and r.model_id != "unconfigured":
                    prov = "granite"
            if prov and prov not in providers_seen:
                providers_seen.append(prov)
            if r.model_id and r.model_id not in models_seen:
                models_seen.append(r.model_id)
            if r.fallback_triggered:
                fallback_triggered = True
                if not fallback_reason and r.fallback_reason:
                    fallback_reason = r.fallback_reason

        if len(providers_seen) > 1:
            agg_provider: str | None = "sarvam" if fallback_triggered else "mixed"
        elif providers_seen:
            agg_provider = providers_seen[0]
        else:
            agg_provider = None

        agg_model = models_seen[-1] if models_seen else None
        return agg_provider, agg_model, fallback_triggered, fallback_reason

    @staticmethod
    def list_languages() -> LanguagesResponse:
        langs = LanguageCapabilityRegistry.list_languages()
        return LanguagesResponse(languages=langs, total=len(langs))

    def translate_text(
        self,
        *,
        text: str,
        target_language: str,
        source_language: str = "auto",
        subject: str = "general",
        tone: str = "academic",
        use_glossary: bool = True,
        provider: str | None = None,
        current_user_id: str | None = None,
    ) -> dict[str, Any]:
        """Translate standalone confirmed text using IBM Granite primary + automatic Sarvam quota fallback."""
        clean_text = (text or "").strip()
        if not clean_text:
            raise ValidationError("Translation input text cannot be empty.", code="empty_translation_text")

        active_provider, _ = self._resolve_provider(provider)
        tgt_lang = LanguageCapabilityRegistry.normalize_code(target_language)
        LanguageCapabilityRegistry.get(tgt_lang)
        resolved_src = LanguageCapabilityRegistry.resolve_source_language(clean_text, source_language or "auto")
        self._validate_provider_languages(
            provider=active_provider,
            source_language=resolved_src,
            target_language=tgt_lang,
        )

        if resolved_src == tgt_lang:
            return {
                "source_language": resolved_src,
                "target_language": tgt_lang,
                "original_text": clean_text,
                "translated_text": clean_text,
                "model_id": "identity_same_language",
                "provider": "identity",
                "fallback_triggered": False,
                "fallback_reason": None,
                "needs_review": False,
                "issues": [],
            }

        if use_glossary and hasattr(self.glossary_service, "lookup_relevant_entries"):
            glossary_entries, glossary_ver = self.glossary_service.lookup_relevant_entries(
                text=clean_text,
                source_language=resolved_src,
                target_language=tgt_lang,
                subject=subject,
                owner_id=current_user_id,
            )
        else:
            glossary_entries, glossary_ver = [], "disabled"
        context = TranslationContext(
            document_title="Voice Transcription",
            subject=subject,
            chapter_or_section=None,
            previous_paragraph=None,
            following_paragraph=None,
            current_text=clean_text,
            related_equations=[],
            glossary_entries=glossary_entries,
            glossary_version=glossary_ver,
        )
        protected = self.math_protector.protect(clean_text)

        out = self.provider_manager.translate_text(
            text=protected.masked_text,
            source_language=resolved_src,
            target_language=tgt_lang,
            context=context,
            tone=tone,
            requested_provider=provider,
            is_table=False,
        )

        final_text, missing_placeholders = self.math_protector.restore(out.translated_text, protected.segments)
        report = self.validator.validate(
            source_text=clean_text,
            translated_text=final_text,
            source_language=resolved_src,
            target_language=tgt_lang,
            structured_ok=out.structured_ok,
            parse_issues=out.parse_issues,
            missing_placeholders=missing_placeholders,
            glossary_entries=glossary_entries,
        )
        return {
            "source_language": resolved_src,
            "target_language": tgt_lang,
            "original_text": clean_text,
            "translated_text": final_text,
            "model_id": out.model_id,
            "provider": out.provider,
            "fallback_triggered": out.fallback_triggered,
            "fallback_reason": out.fallback_reason,
            "needs_review": report.needs_review,
            "issues": list(report.issues),
        }

    def translate_block(
        self,
        document_id: str,
        block_id: str,
        request: TranslateBlockRequest,
        *,
        current_user_id: str | None = None,
    ) -> BlockTranslationRecord:
        """Translate a single block with context, glossary, privacy sanitization, and validation."""
        active_provider, _ = self._resolve_provider(request.provider)
        target_lang = LanguageCapabilityRegistry.normalize_code(request.target_language)
        self._validate_provider_languages(
            provider=active_provider,
            source_language=request.source_language,
            target_language=target_lang,
        )

        document = self._load_authorized_document(document_id, current_user_id=current_user_id)
        target_block = self._find_block(document, block_id)
        sanitized_map, has_sensitive, block_mappings, sanitization_id = self._prepare_sanitized_map(
            document=document,
            preferences=request.preferences,
            current_user_id=current_user_id,
        )

        record = self._translate_single_block(
            document=document,
            block=target_block,
            sanitized_map=sanitized_map,
            has_sensitive_detections=has_sensitive,
            block_mappings=block_mappings,
            sanitization_id=sanitization_id,
            source_language=request.source_language,
            target_language=target_lang,
            subject=request.subject.strip().lower() or "general",
            preferences=request.preferences,
            provider=request.provider,
            current_user_id=current_user_id,
            raise_on_unconfigured=True,
        )
        self._persist_records(document_id, [record])
        return record

    def translate_section(
        self,
        document_id: str,
        section_id: str,
        request: TranslateSectionRequest,
        *,
        current_user_id: str | None = None,
    ) -> TranslationJobResponse:
        """Translate all text blocks belonging to a specific document section."""
        document = self._load_authorized_document(document_id, current_user_id=current_user_id)
        section = next((s for s in document.sections if s.section_id == section_id), None)
        if section is None:
            raise ResourceNotFoundError(
                f"Section '{section_id}' not found in document '{document_id}'",
                details={"document_id": document_id, "section_id": section_id},
            )
        doc_req = TranslateDocumentRequest(
            target_language=request.target_language,
            source_language=request.source_language,
            subject=request.subject,
            provider=request.provider,
            block_ids=list(section.block_ids),
            run_in_background=False,
            preferences=request.preferences,
        )
        return self.translate_document(document_id, doc_req, current_user_id=current_user_id)

    def create_translation_job(
        self,
        document_id: str,
        request: TranslateDocumentRequest,
        *,
        current_user_id: str | None = None,
    ) -> ProcessingJob:
        """Create and persist a pending translation job for background execution."""
        active_provider, _ = self._resolve_provider(request.provider)
        target_lang = LanguageCapabilityRegistry.normalize_code(request.target_language)
        self._validate_provider_languages(
            provider=active_provider,
            source_language=request.source_language,
            target_language=target_lang,
        )
        document = self._load_authorized_document(document_id, current_user_id=current_user_id)

        blocks = self._select_translatable_blocks(document, request.block_ids)
        if not blocks:
            raise ValidationError("No translatable text blocks matched the request.", code="no_translatable_blocks")

        job = ProcessingJob(
            job_id=f"job_tx_{uuid4().hex[:10]}",
            document_id=document_id,
            owner_id=document.owner_id,
            stage="translation",
            status=JobStatus.PENDING,
            metadata={
                "provider": active_provider,
                "target_language": target_lang,
                "source_language": LanguageCapabilityRegistry.normalize_code(request.source_language),
                "total_blocks": len(blocks),
                "completed_blocks": 0,
            },
        )
        self._save_job(document_id, job)
        return job

    def translate_document(
        self,
        document_id: str,
        request: TranslateDocumentRequest,
        *,
        current_user_id: str | None = None,
        existing_job: ProcessingJob | None = None,
    ) -> TranslationJobResponse:
        """Translate selected blocks or all translatable blocks with dedup, bounded concurrency, and stage timing."""
        t_total_start = time.perf_counter()
        active_provider, allow_fallback = self._resolve_provider(request.provider)
        target_lang = LanguageCapabilityRegistry.normalize_code(request.target_language)
        self._validate_provider_languages(
            provider=active_provider,
            source_language=request.source_language,
            target_language=target_lang,
        )
        initial_cooldown_fallback = bool(
            active_provider == "granite"
            and allow_fallback
            and self.provider_manager.is_granite_in_quota_cooldown()
        )
        effective_run_provider = "sarvam" if initial_cooldown_fallback else active_provider

        document = self._load_authorized_document(document_id, current_user_id=current_user_id)
        blocks = self._select_translatable_blocks(document, request.block_ids)
        if not blocks:
            raise ValidationError("No translatable text blocks found in document.", code="no_translatable_blocks")

        job = existing_job or ProcessingJob(
            job_id=f"job_tx_{uuid4().hex[:10]}",
            document_id=document_id,
            owner_id=document.owner_id,
            stage="translation",
            status=JobStatus.PROCESSING,
        )
        job.status = JobStatus.PROCESSING
        job.updated_at = utc_now()
        self._save_job(document_id, job)

        t_priv = time.perf_counter()
        sanitized_map, has_sensitive, block_mappings, sanitization_id = self._prepare_sanitized_map(
            document=document,
            preferences=request.preferences,
            current_user_id=current_user_id,
        )
        privacy_ms = round((time.perf_counter() - t_priv) * 1000, 1)

        subject = request.subject.strip().lower() or "general"
        model_id = self._model_id_for_provider(effective_run_provider)

        t_prep = time.perf_counter()
        preloaded_glossary = (
            self.glossary_service.list_entries(
                target_language=target_lang,
                owner_id=document.owner_id,
            ).entries
            if request.preferences.use_glossary
            else []
        )
        section_by_id = {s.section_id: s for s in document.sections}
        ordered_blocks = [
            blk
            for page in document.pages
            for blk in page.blocks
            if blk.block_type != BlockType.IMAGE and (blk.content or "").strip()
        ]
        existing_by_block: dict[str, BlockTranslationRecord] = {}
        if request.preferences.use_cache and request.block_ids is None:
            for existing_rec in self._load_latest_records(document_id):
                if (
                    existing_rec.target_language == target_lang
                    and existing_rec.translation_status == TranslationStatus.COMPLETED
                    and not existing_rec.stale
                    and existing_rec.translated_content
                ):
                    existing_by_block[existing_rec.block_id] = existing_rec

        records_by_idx: dict[int, BlockTranslationRecord] = {}
        pending_work: list[dict[str, Any]] = []
        cache_hits = 0
        dedup_hits = 0
        skipped_completed = 0
        cache_lookup_ms_acc = 0.0

        for idx, blk in enumerate(blocks):
            raw_or_sanitized = sanitized_map.get(blk.block_id, blk.content or "")
            resolved_src = LanguageCapabilityRegistry.resolve_source_language(
                raw_or_sanitized,
                request.source_language,
            )

            if blk.block_type == BlockType.EQUATION and request.preferences.preserve_equations:
                records_by_idx[idx] = BlockTranslationRecord(
                    translation_id=f"tx_{uuid4().hex[:12]}",
                    document_id=document.document_id,
                    owner_id=document.owner_id,
                    block_id=blk.block_id,
                    page_number=blk.page_number,
                    source_language=resolved_src,
                    target_language=target_lang,
                    subject=subject,
                    original_content_ref=blk.to_source_reference(),
                    sanitized_source_text=raw_or_sanitized,
                    translated_content=raw_or_sanitized,
                    model_id="preserved_equation",
                    prompt_version=self.prompt_builder.prompt_version,
                    glossary_version="n/a",
                    protected_segments={"EQUATION_BLOCK": raw_or_sanitized},
                    translation_status=TranslationStatus.COMPLETED,
                    validation_report=TranslationValidationReport(
                        is_valid=True,
                        needs_review=False,
                        issues=["equation_preserved_verbatim"],
                        length_ratio=1.0,
                    ),
                )
                continue

            context = self.context_builder.build(
                document=document,
                target_block=blk,
                sanitized_map=sanitized_map,
                glossary_service=self.glossary_service,
                source_language=resolved_src,
                target_language=target_lang,
                subject=subject,
                use_glossary=request.preferences.use_glossary,
                preloaded_glossary=preloaded_glossary,
                section_by_id=section_by_id,
                ordered_blocks=ordered_blocks,
            )
            protected = (
                self.math_protector.protect(context.current_text)
                if request.preferences.preserve_equations
                else None
            )
            text_to_translate = protected.masked_text if protected else context.current_text
            segments = protected.segments if protected else {}

            ctx_digest = self._context_digest(context)
            effective_privacy_mode = self._effective_privacy_mode(request.preferences)
            allow_cache = request.preferences.use_cache and (
                (request.preferences.apply_privacy_masking and not request.preferences.restore_anonymized_values)
                or not has_sensitive
            )
            cache_key = self.cache.build_key(
                owner_id=current_user_id or document.owner_id,
                source_text=context.current_text,
                source_language=resolved_src,
                target_language=target_lang,
                context_digest=ctx_digest,
                glossary_version=context.glossary_version,
                model_id=model_id,
                prompt_version=self.prompt_builder.prompt_version,
                preferences=request.preferences,
            )

            t_cache = time.perf_counter()
            cached = self.cache.get(cache_key) if allow_cache else None
            cache_lookup_ms_acc += (time.perf_counter() - t_cache) * 1000
            if cached is not None:
                translated_final = str(cached["translated_content"])
                val_report = self.validator.validate(
                    source_text=context.current_text,
                    translated_text=translated_final,
                    source_language=resolved_src,
                    target_language=target_lang,
                    structured_ok=True,
                    parse_issues=[],
                    missing_placeholders=[],
                    glossary_entries=context.glossary_entries,
                )
                status = (
                    TranslationStatus.NEEDS_REVIEW
                    if val_report.needs_review
                    else TranslationStatus.COMPLETED
                )
                cache_hits += 1
                records_by_idx[idx] = BlockTranslationRecord(
                    translation_id=f"tx_{uuid4().hex[:12]}",
                    document_id=document.document_id,
                    owner_id=document.owner_id,
                    block_id=blk.block_id,
                    page_number=blk.page_number,
                    source_language=resolved_src,
                    target_language=target_lang,
                    subject=subject,
                    original_content_ref=blk.to_source_reference(),
                    sanitized_source_text=context.current_text,
                    translated_content=translated_final,
                    model_id=str(cached.get("model_id", model_id)),
                    prompt_version=str(cached.get("prompt_version", self.prompt_builder.prompt_version)),
                    glossary_version=context.glossary_version,
                    glossary_entry_ids=[e.glossary_entry_id for e in context.glossary_entries],
                    protected_segments=segments,
                    translation_status=status,
                    validation_report=val_report,
                    token_usage=dict(cached.get("token_usage") or {}),
                    cache_hit=True,
                )
                continue

            existing_rec = existing_by_block.get(blk.block_id)
            if (
                existing_rec is not None
                and existing_rec.privacy_mode == effective_privacy_mode
                and existing_rec.sanitized_source_text == context.current_text
                and existing_rec.subject == subject
                and existing_rec.glossary_version == context.glossary_version
                and existing_rec.prompt_version == self.prompt_builder.prompt_version
                and existing_rec.model_id == model_id
            ):
                skipped_completed += 1
                cache_hits += 1
                records_by_idx[idx] = existing_rec.model_copy(update={"cache_hit": True})
                continue

            prompt = self.prompt_builder.build_prompt(
                protected_text=text_to_translate,
                source_language=resolved_src,
                target_language=target_lang,
                context=context,
                tone=request.preferences.tone,
            )
            pending_work.append(
                {
                    "idx": idx,
                    "block": blk,
                    "resolved_src": resolved_src,
                    "context": context,
                    "text_to_translate": text_to_translate,
                    "segments": segments,
                    "allow_cache": allow_cache,
                    "cache_key": cache_key,
                    "prompt": prompt,
                }
            )

        context_prepare_ms = round((time.perf_counter() - t_prep) * 1000, 1)

        page_chunks, dedup_hits = self._pack_page_chunks(pending_work, provider=effective_run_provider)

        t_inf = time.perf_counter()
        parent_cid = get_correlation_id()
        granite_calls = 0

        def _run_chunk(chunk_items: list[dict[str, Any]]) -> tuple[dict[int, BlockTranslationRecord], int]:
            token = set_correlation_id(parent_cid)
            try:
                return self._translate_chunk(
                    chunk_items,
                    document=document,
                    target_lang=target_lang,
                    subject=subject,
                    preferences=request.preferences,
                    provider=effective_run_provider,
                    allow_fallback=allow_fallback,
                    initial_cooldown_fallback=initial_cooldown_fallback,
                    block_mappings=block_mappings,
                    sanitization_id=sanitization_id,
                )
            finally:
                reset_correlation_id(token)

        chunk_outputs: list[tuple[dict[int, BlockTranslationRecord], int]] = []
        if page_chunks:
            max_workers = max(1, min(self.settings.translation_max_concurrency, len(page_chunks)))
            if max_workers == 1:
                for chunk_items in page_chunks:
                    chunk_outputs.append(_run_chunk(chunk_items))
            else:
                with ThreadPoolExecutor(max_workers=max_workers) as pool_exec:
                    futures = [pool_exec.submit(_run_chunk, chunk_items) for chunk_items in page_chunks]
                    for fut in futures:
                        chunk_outputs.append(fut.result())

        inference_ms = round((time.perf_counter() - t_inf) * 1000, 1)

        t_post = time.perf_counter()
        for chunk_rec_map, calls_used in chunk_outputs:
            granite_calls += calls_used
            records_by_idx.update(chunk_rec_map)

        # Fill any deduplicated identical single-block items using the already computed primary record
        completed_by_ckey: dict[str, BlockTranslationRecord] = {}
        for item in pending_work:
            rec = records_by_idx.get(item["idx"])
            if rec is not None and item["cache_key"] not in completed_by_ckey:
                completed_by_ckey[item["cache_key"]] = rec
        for item in pending_work:
            if item["idx"] not in records_by_idx:
                primary = completed_by_ckey[item["cache_key"]]
                records_by_idx[item["idx"]] = primary.model_copy(
                    update={
                        "translation_id": f"tx_{uuid4().hex[:12]}",
                        "block_id": item["block"].block_id,
                        "page_number": item["block"].page_number,
                        "original_content_ref": item["block"].to_source_reference(),
                        "cache_hit": True,
                    }
                )

        records = [records_by_idx[i] for i in range(len(blocks))]
        postprocess_ms = round((time.perf_counter() - t_post) * 1000, 1)

        t_db = time.perf_counter()
        self._persist_records(document_id, records)

        page_groups = self._build_page_groups(document, records)

        completed = sum(1 for r in records if r.translation_status == TranslationStatus.COMPLETED)
        needs_review = sum(1 for r in records if r.translation_status == TranslationStatus.NEEDS_REVIEW)
        failed = sum(1 for r in records if r.translation_status == TranslationStatus.FAILED)

        if failed == len(records):
            job.status = JobStatus.FAILED
            job.error_message = records[0].error_message if records else "Translation failed"
        elif failed > 0 or needs_review > 0:
            job.status = JobStatus.COMPLETED_WITH_WARNINGS
        else:
            job.status = JobStatus.COMPLETED
        job.progress_percent = 100
        job.completed_at = utc_now()
        job.updated_at = job.completed_at
        total_ms = round((time.perf_counter() - t_total_start) * 1000, 1)
        db_persist_ms = round((time.perf_counter() - t_db) * 1000, 1)
        stage_timings = {
            "privacy_ms": privacy_ms,
            "context_prepare_ms": context_prepare_ms,
            "cache_lookup_ms": round(cache_lookup_ms_acc, 1),
            "inference_ms": inference_ms,
            "postprocess_ms": postprocess_ms,
            "db_persist_ms": db_persist_ms,
            "total_ms": total_ms,
            "granite_calls": granite_calls,
            "page_chunks": len(page_chunks),
            "total_pages": len(page_groups),
            "dedup_hits": dedup_hits,
            "skipped_completed": skipped_completed,
            "correlation_id": parent_cid,
        }
        agg_provider, agg_model, agg_fallback, agg_fallback_reason = self._summarize_provider_attribution(records)
        job.metadata = {
            "provider": agg_provider or effective_run_provider,
            "model_id": agg_model or model_id,
            "fallback_triggered": agg_fallback,
            "fallback_reason": agg_fallback_reason,
            "target_language": target_lang,
            "total_blocks": len(blocks),
            "total_pages": len(page_groups),
            "completed_blocks": completed,
            "needs_review_blocks": needs_review,
            "failed_blocks": failed,
            "cache_hits": cache_hits,
            **stage_timings,
        }
        self._save_job(document_id, job)

        logger.info(
            "Document translation pipeline completed",
            extra={
                "extra_fields": {
                    "document_id": document_id,
                    "target_language": target_lang,
                    "provider": agg_provider or effective_run_provider,
                    "fallback_triggered": agg_fallback,
                    "total_blocks": len(blocks),
                    "total_pages": len(page_groups),
                    "cache_hits": cache_hits,
                    **stage_timings,
                }
            },
        )

        return TranslationJobResponse(
            job_id=job.job_id,
            document_id=document_id,
            target_language=target_lang,
            source_language=request.source_language,
            status=job.status.value,
            provider=agg_provider or effective_run_provider,
            model_id=agg_model or model_id,
            fallback_triggered=agg_fallback,
            fallback_reason=agg_fallback_reason,
            total_blocks=len(records),
            completed_blocks=completed,
            needs_review_blocks=needs_review,
            failed_blocks=failed,
            cache_hits=cache_hits,
            total_pages=len(page_groups),
            translations=records,
            page_groups=page_groups,
        )

    def get_job(self, document_id: str, job_id: str, *, current_user_id: str | None = None) -> ProcessingJob:
        self._load_authorized_document(document_id, current_user_id=current_user_id)
        with self.db.session_scope() as session:
            job = ProcessingJobRepository(session).get(job_id)
        if job is None or job.document_id != document_id:
            raise ResourceNotFoundError(f"Translation job '{job_id}' not found")
        return job

    def get_translations(
        self,
        document_id: str,
        *,
        target_language: str | None = None,
        sort: str = "newest",
        current_user_id: str | None = None,
    ) -> DocumentTranslationsResponse:
        """Retrieve latest translations for a document, marking entries stale if OCR or glossary changed."""
        document = self._load_authorized_document(document_id, current_user_id=current_user_id)
        latest = self._load_latest_records(document_id, sort=sort)
        if target_language:
            tgt_l = target_language.strip().lower()
            latest = [r for r in latest if r.target_language == tgt_l]

        # Re-evaluate staleness against current document blocks and glossary state
        block_by_id = {
            blk.block_id: blk
            for page in document.pages
            for blk in page.blocks
        }
        stale_count = 0
        for rec in latest:
            blk = block_by_id.get(rec.block_id)
            if blk is None:
                rec.stale = True
                rec.stale_reason = "source_block_removed"
            elif blk.ocr_metadata and blk.ocr_metadata.corrected_at and blk.ocr_metadata.corrected_at > rec.created_at:
                rec.stale = True
                rec.stale_reason = "ocr_block_corrected_after_translation"
            elif rec.glossary_entry_ids:
                # Check if glossary entries referenced or overall glossary changed
                _, current_ver = self.glossary_service.lookup_relevant_entries(
                    text=rec.sanitized_source_text,
                    source_language=rec.source_language,
                    target_language=rec.target_language,
                    subject=rec.subject,
                    owner_id=document.owner_id,
                )
                if rec.glossary_version not in {"disabled", current_ver}:
                    rec.stale = True
                    rec.stale_reason = "glossary_updated_after_translation"
            if rec.stale:
                stale_count += 1

        page_groups = self._build_page_groups(document, latest)
        agg_provider, agg_model, agg_fallback, agg_fallback_reason = self._summarize_provider_attribution(latest)

        return DocumentTranslationsResponse(
            document_id=document_id,
            target_language=target_language,
            provider=agg_provider,
            model_id=agg_model,
            fallback_triggered=agg_fallback,
            fallback_reason=agg_fallback_reason,
            total=len(latest),
            total_pages=len(page_groups),
            stale_count=stale_count,
            translations=latest,
            page_groups=page_groups,
        )

    def get_history(
        self,
        document_id: str,
        *,
        block_id: str | None = None,
        sort: str = "newest",
        current_user_id: str | None = None,
    ) -> TranslationHistoryResponse:
        self._load_authorized_document(document_id, current_user_id=current_user_id)
        history = self._load_history_records(document_id, sort=sort)
        if block_id:
            history = [r for r in history if r.block_id == block_id]
        return TranslationHistoryResponse(
            document_id=document_id,
            block_id=block_id,
            history=history,
            total=len(history),
        )

    def delete_translation_record(
        self,
        translation_id: str,
        *,
        current_user_id: str | None = None,
    ) -> DeleteTranslationResponse:
        """Permanently delete a single translated answer while preserving the parent document and sibling records."""
        with self.db.session_scope() as session:
            repo = TranslationRepository(session)
            row = repo.get_orm(translation_id)
            if row is None:
                raise ResourceNotFoundError(
                    f"Translation record '{translation_id}' not found",
                    details={"translation_id": translation_id},
                )
            owner_id = row.owner_id
            if owner_id is None:
                from backend.repositories.document_repo import DocumentRepository

                doc_row = DocumentRepository(session).get_document_orm(row.document_id)
                owner_id = doc_row.owner_id if doc_row is not None else None

            assert_resource_access(
                resource_owner_id=owner_id,
                current_user_id=current_user_id,
                resource_name="Translation",
                hide_inaccessible_as_404=self.settings.hide_inaccessible_as_404,
            )
            document_id = row.document_id
            block_id = row.block_id
            repo.delete_orm(row)

        return DeleteTranslationResponse(
            translation_id=translation_id,
            document_id=document_id,
            block_id=block_id,
            deleted=True,
        )

    def delete_page_translations(
        self,
        document_id: str,
        page_number: int,
        *,
        target_language: str | None = None,
        current_user_id: str | None = None,
    ) -> DeletePageTranslationResponse:
        """Delete all translated records belonging to one page while leaving the document and other pages intact."""
        self._load_authorized_document(document_id, current_user_id=current_user_id)
        with self.db.session_scope() as session:
            deleted_ids = TranslationRepository(session).delete_for_page(
                document_id,
                page_number,
                target_language=target_language,
            )
        return DeletePageTranslationResponse(
            document_id=document_id,
            page_number=page_number,
            target_language=target_language,
            deleted_count=len(deleted_ids),
            deleted_translation_ids=deleted_ids,
        )

    def correct_translation(
        self,
        document_id: str,
        block_id: str,
        target_language: str,
        request: TranslationCorrectionRequest,
        *,
        current_user_id: str | None = None,
    ) -> BlockTranslationRecord:
        """Apply a user translation correction while preserving previous history."""
        self._load_authorized_document(document_id, current_user_id=current_user_id)
        latest = self._load_latest_records(document_id)
        tgt_l = target_language.strip().lower()
        target_rec = next(
            (r for r in latest if r.block_id == block_id and r.target_language == tgt_l),
            None,
        )
        if target_rec is None:
            raise ResourceNotFoundError(
                f"No translation found for block '{block_id}' in '{tgt_l}'"
            )

        updated = target_rec.model_copy(
            update={
                "translation_id": f"tx_{uuid4().hex[:12]}",
                "translated_content": request.corrected_content.strip(),
                "translation_status": TranslationStatus.COMPLETED,
                "stale": False,
                "stale_reason": None,
                "updated_at": utc_now(),
                "validation_report": TranslationValidationReport(
                    is_valid=True,
                    needs_review=False,
                    issues=[f"user_corrected:{request.note}"] if request.note else ["user_corrected"],
                ),
            }
        )
        self._persist_records(document_id, [updated])
        return updated

    def review_translation(
        self,
        document_id: str,
        block_id: str,
        request: TranslationReviewRequest,
        *,
        current_user_id: str | None = None,
    ) -> BlockTranslationRecord:
        """Explicitly approve or reject a block translation without overwriting text."""
        self._load_authorized_document(document_id, current_user_id=current_user_id)
        latest = self._load_latest_records(document_id)
        tgt_l = request.target_language.strip().lower()
        target_rec = next(
            (r for r in latest if r.block_id == block_id and r.target_language == tgt_l),
            None,
        )
        if target_rec is None:
            raise ResourceNotFoundError(
                f"No translation found for block '{block_id}' in '{tgt_l}'"
            )

        approved = request.action == "approve"
        issue_tag = (
            f"user_approved:{request.note}" if approved and request.note else
            "user_approved" if approved else
            f"user_rejected:{request.note}" if request.note else
            "user_rejected"
        )
        updated = target_rec.model_copy(
            update={
                "translation_id": f"tx_{uuid4().hex[:12]}",
                "translation_status": TranslationStatus.COMPLETED if approved else TranslationStatus.NEEDS_REVIEW,
                "stale": False if approved else target_rec.stale,
                "stale_reason": None if approved else target_rec.stale_reason,
                "updated_at": utc_now(),
                "validation_report": TranslationValidationReport(
                    is_valid=approved,
                    needs_review=not approved,
                    issues=[issue_tag],
                ),
            }
        )
        self._persist_records(document_id, [updated])
        return updated

    def list_recent_translations(
        self,
        *,
        current_user_id: str | None = None,
        limit: int = 20,
        sort: str = "newest",
    ) -> RecentTranslationsResponse:
        """List latest active translations across all documents owned by the caller."""
        with self.db.session_scope() as session:
            items = TranslationRepository(session).list_recent_active_for_user(
                owner_id=current_user_id,
                limit=max(1, min(limit, 50)),
                sort=sort,
            )
        return RecentTranslationsResponse(translations=items, total=len(items))

    def _translate_single_block(
        self,
        *,
        document: Document,
        block: Block,
        sanitized_map: dict[str, str],
        has_sensitive_detections: bool,
        block_mappings: dict[str, list[dict[str, str]]] | None = None,
        sanitization_id: str | None = None,
        source_language: str,
        target_language: str,
        subject: str,
        preferences: TranslationPreferences,
        provider: str | None = None,
        current_user_id: str | None,
        prior_translations: dict[str, str] | None = None,
        raise_on_unconfigured: bool = True,
    ) -> BlockTranslationRecord:
        requested_provider = provider
        active_provider, _ = self._resolve_provider(requested_provider)
        target_language = LanguageCapabilityRegistry.normalize_code(target_language)
        raw_or_sanitized = sanitized_map.get(block.block_id, block.content or "")
        resolved_src = LanguageCapabilityRegistry.resolve_source_language(
            raw_or_sanitized,
            source_language,
        )
        self._validate_provider_languages(
            provider=active_provider,
            source_language=resolved_src,
            target_language=target_language,
        )
        model_id = self._model_id_for_provider(active_provider)

        # Never translate isolated mathematical equation blocks through ordinary prose translation
        if block.block_type == BlockType.EQUATION and preferences.preserve_equations:
            return BlockTranslationRecord(
                translation_id=f"tx_{uuid4().hex[:12]}",
                document_id=document.document_id,
                owner_id=document.owner_id,
                block_id=block.block_id,
                page_number=block.page_number,
                source_language=resolved_src,
                target_language=target_language,
                subject=subject,
                original_content_ref=block.to_source_reference(),
                sanitized_source_text=raw_or_sanitized,
                translated_content=raw_or_sanitized,
                model_id="preserved_equation",
                prompt_version=self.prompt_builder.prompt_version,
                glossary_version="n/a",
                protected_segments={"EQUATION_BLOCK": raw_or_sanitized},
                translation_status=TranslationStatus.COMPLETED,
                validation_report=TranslationValidationReport(
                    is_valid=True,
                    needs_review=False,
                    issues=["equation_preserved_verbatim"],
                    length_ratio=1.0,
                ),
            )

        context = self.context_builder.build(
            document=document,
            target_block=block,
            sanitized_map=sanitized_map,
            glossary_service=self.glossary_service,
            source_language=resolved_src,
            target_language=target_language,
            subject=subject,
            use_glossary=preferences.use_glossary,
            prior_translations=prior_translations,
        )

        protected = (
            self.math_protector.protect(context.current_text)
            if preferences.preserve_equations
            else None
        )
        text_to_translate = protected.masked_text if protected else context.current_text
        segments = protected.segments if protected else {}

        ctx_digest = self._context_digest(context)
        allow_cache = preferences.use_cache and (
            (preferences.apply_privacy_masking and not preferences.restore_anonymized_values)
            or not has_sensitive_detections
        )
        cache_key = self.cache.build_key(
            owner_id=current_user_id or document.owner_id,
            source_text=context.current_text,
            source_language=resolved_src,
            target_language=target_language,
            context_digest=ctx_digest,
            glossary_version=context.glossary_version,
            model_id=model_id,
            prompt_version=self.prompt_builder.prompt_version,
            preferences=preferences,
        )

        cached = self.cache.get(cache_key) if allow_cache else None
        if cached is not None:
            translated_final = str(cached["translated_content"])
            val_report = self.validator.validate(
                source_text=context.current_text,
                translated_text=translated_final,
                source_language=resolved_src,
                target_language=target_language,
                structured_ok=True,
                parse_issues=[],
                missing_placeholders=[],
                glossary_entries=context.glossary_entries,
            )
            status = (
                TranslationStatus.NEEDS_REVIEW
                if val_report.needs_review
                else TranslationStatus.COMPLETED
            )
            return BlockTranslationRecord(
                translation_id=f"tx_{uuid4().hex[:12]}",
                document_id=document.document_id,
                owner_id=document.owner_id,
                block_id=block.block_id,
                page_number=block.page_number,
                source_language=resolved_src,
                target_language=target_language,
                subject=subject,
                original_content_ref=block.to_source_reference(),
                sanitized_source_text=context.current_text,
                translated_content=translated_final,
                model_id=str(cached.get("model_id", model_id)),
                prompt_version=str(cached.get("prompt_version", self.prompt_builder.prompt_version)),
                glossary_version=context.glossary_version,
                glossary_entry_ids=[e.glossary_entry_id for e in context.glossary_entries],
                protected_segments=segments,
                translation_status=status,
                validation_report=val_report,
                token_usage=dict(cached.get("token_usage") or {}),
                cache_hit=True,
                provider=cached.get("provider"),
                fallback_triggered=bool(cached.get("fallback_triggered", False)),
                fallback_reason=cached.get("fallback_reason"),
                primary_provider_attempted=cached.get("primary_provider_attempted"),
            )

        t_inf = time.perf_counter()
        out = self.provider_manager.translate_text(
            text=text_to_translate,
            source_language=resolved_src,
            target_language=target_language,
            context=context,
            tone=preferences.tone,
            requested_provider=requested_provider,
            is_table=(block.block_type == BlockType.TABLE),
        )
        inference_ms = round((time.perf_counter() - t_inf) * 1000, 1)
        extracted_text = out.translated_text
        structured_ok = out.structured_ok
        parse_issues = list(out.parse_issues)
        used_model_id = out.model_id
        token_usage = dict(out.token_usage or {})
        is_truncated = out.is_truncated
        actual_provider = out.provider
        fallback_triggered = out.fallback_triggered
        fallback_reason = out.fallback_reason
        primary_provider_attempted = out.primary_provider_attempted

        t_post = time.perf_counter()
        restored_text, missing_placeholders = self.math_protector.restore(extracted_text, segments)
        if preferences.apply_privacy_masking and preferences.restore_anonymized_values and block_mappings:
            blk_entries = block_mappings.get(block.block_id, [])
            if blk_entries:
                restored_text, _ = self.privacy_service.masker.restore_text(restored_text, blk_entries)
        validation_source = (
            block.content or context.current_text
            if (preferences.apply_privacy_masking and preferences.restore_anonymized_values)
            else context.current_text
        )
        if is_truncated:
            parse_issues = list(parse_issues) + ["response_truncated_max_tokens"]
        val_report = self.validator.validate(
            source_text=validation_source,
            translated_text=restored_text,
            source_language=resolved_src,
            target_language=target_language,
            structured_ok=structured_ok and not is_truncated,
            parse_issues=parse_issues,
            missing_placeholders=missing_placeholders,
            glossary_entries=context.glossary_entries,
        )
        if is_truncated and not structured_ok:
            val_report.is_valid = False
        postprocess_ms = round((time.perf_counter() - t_post) * 1000, 1)
        logger.info(
            "Single block translation completed",
            extra={
                "extra_fields": {
                    "document_id": document.document_id,
                    "block_id": block.block_id,
                    "inference_ms": inference_ms,
                    "postprocess_ms": postprocess_ms,
                    "is_truncated": is_truncated,
                }
            },
        )

        tx_status = (
            TranslationStatus.FAILED
            if not val_report.is_valid
            else (TranslationStatus.NEEDS_REVIEW if (val_report.needs_review or is_truncated) else TranslationStatus.COMPLETED)
        )

        if val_report.is_valid and not is_truncated:
            effective_cache_key = (
                cache_key
                if used_model_id == model_id
                else self.cache.build_key(
                    owner_id=current_user_id or document.owner_id,
                    source_text=context.current_text,
                    source_language=resolved_src,
                    target_language=target_language,
                    context_digest=ctx_digest,
                    glossary_version=context.glossary_version,
                    model_id=used_model_id,
                    prompt_version=self.prompt_builder.prompt_version,
                    preferences=preferences,
                )
            )
            self.cache.put(
                effective_cache_key,
                translated_content=restored_text,
                model_id=used_model_id,
                prompt_version=self.prompt_builder.prompt_version,
                glossary_version=context.glossary_version,
                token_usage=token_usage,
                allow_cache=allow_cache,
                provider=actual_provider,
                fallback_triggered=fallback_triggered,
                fallback_reason=fallback_reason,
                primary_provider_attempted=primary_provider_attempted,
            )

        return BlockTranslationRecord(
            translation_id=f"tx_{uuid4().hex[:12]}",
            document_id=document.document_id,
            owner_id=document.owner_id,
            block_id=block.block_id,
            page_number=block.page_number,
            source_language=resolved_src,
            target_language=target_language,
            subject=subject,
            original_content_ref=block.to_source_reference(),
            sanitized_source_text=context.current_text,
            translated_content=restored_text,
            model_id=used_model_id,
            prompt_version=self.prompt_builder.prompt_version,
            glossary_version=context.glossary_version,
            glossary_entry_ids=[e.glossary_entry_id for e in context.glossary_entries],
            protected_segments=segments,
            privacy_mode=self._effective_privacy_mode(preferences),
            sanitization_id=sanitization_id,
            translation_status=tx_status,
            validation_report=val_report,
            token_usage=token_usage,
            cache_hit=False,
            provider=actual_provider,
            fallback_triggered=fallback_triggered,
            fallback_reason=fallback_reason,
            primary_provider_attempted=primary_provider_attempted,
        )

    @staticmethod
    def _effective_privacy_mode(preferences: TranslationPreferences) -> str:
        if not preferences.apply_privacy_masking:
            return "preserve"
        return "anonymize_restored" if preferences.restore_anonymized_values else "anonymize"

    def restore_document_translations(
        self,
        document_id: str,
        request: RestoreTranslationsRequest,
        *,
        current_user_id: str | None = None,
    ) -> RestoreTranslationsResponse:
        """Restore anonymized placeholders in translated outputs strictly for authorized owners."""
        document = self._load_authorized_document(document_id, current_user_id=current_user_id)
        latest = self._load_latest_records(document_id, sort="newest")
        if request.target_language:
            tgt = request.target_language.strip().lower()
            latest = [r for r in latest if r.target_language == tgt]
        if not latest:
            raise ResourceNotFoundError(
                f"No translated records found for document '{document_id}'.",
                details={"document_id": document_id},
            )

        san_id = request.sanitization_id or next((r.sanitization_id for r in latest if r.sanitization_id), None)
        block_texts = {
            r.block_id: r.translated_content or ""
            for r in latest
            if r.translated_content
        }
        restored_res = self.privacy_service.restore_sanitized_outputs(
            document_id,
            PrivacyRestoreRequest(sanitization_id=san_id, block_texts=block_texts),
            current_user_id=current_user_id,
        )

        orig_by_block = {
            blk.block_id: blk.content or ""
            for page in document.pages
            for blk in page.blocks
        }
        updated_records: list[BlockTranslationRecord] = []
        changed_blocks = 0
        for rec in latest:
            new_text = restored_res.restored_blocks.get(rec.block_id, rec.translated_content)
            if new_text != rec.translated_content:
                changed_blocks += 1
                updated_records.append(
                    rec.model_copy(
                        update={
                            "translation_id": f"tx_{uuid4().hex[:12]}",
                            "sanitized_source_text": orig_by_block.get(rec.block_id, rec.sanitized_source_text),
                            "translated_content": new_text,
                            "privacy_mode": "anonymize_restored",
                            "sanitization_id": restored_res.sanitization_id,
                            "updated_at": utc_now(),
                        }
                    )
                )

        if updated_records:
            self._persist_records(document_id, updated_records)

        refreshed = self.get_translations(
            document_id,
            target_language=request.target_language,
            current_user_id=current_user_id,
        )
        return RestoreTranslationsResponse(
            document_id=document_id,
            sanitization_id=restored_res.sanitization_id,
            restored_blocks_count=changed_blocks,
            restored_placeholders_count=restored_res.restored_count,
            translations=refreshed.translations,
            page_groups=refreshed.page_groups,
        )

    def _prepare_sanitized_map(
        self,
        *,
        document: Document,
        preferences: TranslationPreferences,
        current_user_id: str | None,
    ) -> tuple[dict[str, str], bool, dict[str, list[dict[str, str]]], str | None]:
        if not preferences.apply_privacy_masking:
            # Privacy preservation mode: never mutate, mask, or strip names/identifiers.
            existing = self.privacy_service._load_existing_report(document.document_id)
            has_sensitive = bool(existing and existing.total_detections > 0)
            return {}, has_sensitive, {}, None

        san_resp, block_mappings = self.privacy_service.sanitize_document_with_mappings(
            document.document_id,
            include_pending=preferences.include_pending_privacy_masks,
            current_user_id=current_user_id,
        )
        return (
            san_resp.record.sanitized_blocks,
            san_resp.record.total_masked_spans > 0,
            block_mappings,
            san_resp.record.sanitization_id,
        )

    def _load_authorized_document(self, document_id: str, *, current_user_id: str | None) -> Document:
        document = self.document_service.get_document(document_id)
        assert_resource_access(
            resource_owner_id=document.owner_id,
            current_user_id=current_user_id,
            resource_name="Document",
            hide_inaccessible_as_404=self.settings.hide_inaccessible_as_404,
        )
        return document

    @staticmethod
    def _find_block(document: Document, block_id: str) -> Block:
        for page in document.pages:
            for block in page.blocks:
                if block.block_id == block_id:
                    if block.block_type == BlockType.IMAGE or not (block.content or "").strip():
                        raise ValidationError(
                            f"Block '{block_id}' has no translatable text content.",
                            code="non_translatable_block",
                        )
                    return block
        raise ResourceNotFoundError(
            f"Block '{block_id}' not found in document '{document.document_id}'"
        )

    @staticmethod
    def _select_translatable_blocks(document: Document, block_ids: list[str] | None) -> list[Block]:
        wanted = set(block_ids) if block_ids is not None else None
        selected: list[Block] = []
        for page in document.pages:
            for block in page.blocks:
                if wanted is not None and block.block_id not in wanted:
                    continue
                if block.block_type in {BlockType.IMAGE, BlockType.HEADER, BlockType.FOOTER}:
                    continue
                if not (block.content or "").strip():
                    continue
                selected.append(block)
        return selected

    PAGE_CHUNK_MAX_CHARS = 2200
    PAGE_CHUNK_MAX_BLOCKS = 12
    OVERSIZED_BLOCK_CHARS = 2200

    def _invoke_sarvam(
        self,
        *,
        text: str,
        source_language: str,
        target_language: str,
        is_table: bool = False,
    ) -> tuple[str, str, dict[str, Any], str | None]:
        """Execute a single Sarvam Translate request without silent fallback or source echo."""
        model_id = self.sarvam_translator.model_id
        try:
            out = self.provider_manager.sarvam.translate_text(
                text=text,
                source_language=source_language,
                target_language=target_language,
                is_table=is_table,
            )
            self.provider_manager.health_manager.record_success("sarvam_translate")
            return out.translated_text, out.model_id, dict(out.token_usage), None
        except (ExternalModelConfigurationError, ExternalModelInferenceError, ValidationError) as exc:
            classified = AIErrorClassifier.classify(exc, provider="sarvam_translate")
            self.provider_manager.health_manager.record_failure(
                "sarvam_translate",
                category=classified.category.value,
                reason=classified.message,
                mark_quota_exhausted=classified.marks_quota_exhausted,
            )
            return "", model_id, {}, classified.message

    def _invoke_granite(self, prompt: str) -> tuple[str, str, dict[str, Any], bool, str | None, Exception | None]:
        """Execute a single Granite request preserving typed exception for quota-fallback classification."""
        model_id = self.provider_manager.granite.model_id
        try:
            raw_out, used_mid, tok_usage, truncated = self.provider_manager.granite.translate_prompt(prompt)
            self.provider_manager.health_manager.record_success("granite")
            return raw_out, used_mid, tok_usage, truncated, None, None
        except (ExternalModelConfigurationError, ExternalModelInferenceError) as exc:
            classified = AIErrorClassifier.classify(
                exc,
                provider="granite",
                allow_unavailable_fallback=False,
                allow_rate_limit_fallback=False,
            )
            self.provider_manager.health_manager.record_failure(
                "granite",
                category=classified.category.value,
                reason=classified.message,
                mark_quota_exhausted=classified.marks_quota_exhausted,
                cooldown_seconds=self.settings.watsonx_quota_cooldown_seconds,
            )
            return "", model_id, {}, False, classified.message, exc

    def _pack_page_chunks(
        self,
        pending_work: list[dict[str, Any]],
        *,
        provider: str = "granite",
    ) -> tuple[list[list[dict[str, Any]]], int]:
        """Pack pending blocks per page into ordered model-safe chunks while deduplicating exact repeats."""
        seen_ckeys: set[str] = set()
        dedup_hits = 0
        # Keep only primary occurrence of an identical cache key; duplicates reuse its result later.
        unique_items: list[dict[str, Any]] = []
        for item in sorted(
            pending_work,
            key=lambda it: (
                it["block"].page_number,
                it["block"].reading_order,
                it["block"].global_reading_order,
                it["idx"],
            ),
        ):
            ckey = item["cache_key"]
            if ckey in seen_ckeys:
                dedup_hits += 1
                continue
            seen_ckeys.add(ckey)
            unique_items.append(item)

        if provider == "sarvam":
            # Sarvam Translate is a block-by-block NMT endpoint; keep 1:1 block identity & ordering without prompt batching.
            return [[item] for item in unique_items], dedup_hits

        chunks: list[list[dict[str, Any]]] = []
        current_chunk: list[dict[str, Any]] = []
        current_chars = 0
        current_page: int | None = None
        current_src: str | None = None

        for item in unique_items:
            blk = item["block"]
            item_chars = len(item["text_to_translate"])
            same_group = (
                current_chunk
                and blk.page_number == current_page
                and item["resolved_src"] == current_src
            )
            fits_budget = (
                same_group
                and len(current_chunk) < self.PAGE_CHUNK_MAX_BLOCKS
                and (current_chars + item_chars) <= self.PAGE_CHUNK_MAX_CHARS
            )
            if fits_budget:
                current_chunk.append(item)
                current_chars += item_chars
            else:
                if current_chunk:
                    chunks.append(current_chunk)
                current_chunk = [item]
                current_chars = item_chars
                current_page = blk.page_number
                current_src = item["resolved_src"]

        if current_chunk:
            chunks.append(current_chunk)
        return chunks, dedup_hits

    @staticmethod
    def _split_oversized_text(text: str, max_chars: int = 1800) -> list[tuple[str, str]]:
        """Split oversized single-block text on paragraph/line/sentence boundaries without dropping content."""
        if len(text) <= max_chars:
            return [(text, "")]

        paragraphs = text.split("\n\n")
        parts: list[tuple[str, str]] = []
        buf = ""

        def _flush_buf(sep: str) -> None:
            nonlocal buf
            if buf:
                parts.append((buf, sep))
                buf = ""

        for p_idx, para in enumerate(paragraphs):
            sep = "\n\n" if p_idx < len(paragraphs) - 1 else ""
            if len(para) <= max_chars:
                if buf and len(buf) + 2 + len(para) > max_chars:
                    _flush_buf("\n\n")
                buf = f"{buf}\n\n{para}" if buf else para
                if not sep:
                    _flush_buf("")
            else:
                _flush_buf("\n\n")
                sentences = [s for s in para.splitlines(keepends=False)]
                sub = ""
                for s_idx, line in enumerate(sentences):
                    line_sep = "\n" if s_idx < len(sentences) - 1 else sep
                    if len(line) <= max_chars:
                        if sub and len(sub) + 1 + len(line) > max_chars:
                            parts.append((sub, "\n"))
                            sub = ""
                        sub = f"{sub}\n{line}" if sub else line
                        if not line_sep or line_sep == sep:
                            parts.append((sub, line_sep))
                            sub = ""
                    else:
                        if sub:
                            parts.append((sub, "\n"))
                            sub = ""
                        words = line.split(" ")
                        wbuf = ""
                        for w in words:
                            if wbuf and len(wbuf) + 1 + len(w) > max_chars:
                                parts.append((wbuf, " "))
                                wbuf = w
                            else:
                                wbuf = f"{wbuf} {w}" if wbuf else w
                        if wbuf:
                            parts.append((wbuf, line_sep))
        if buf:
            parts.append((buf, ""))
        return parts

    def _finalize_block_record(
        self,
        *,
        document: Document,
        item: dict[str, Any],
        target_lang: str,
        subject: str,
        extracted_text: str,
        used_model_id: str,
        token_usage: dict[str, Any],
        structured_ok: bool,
        parse_issues: list[str],
        is_truncated: bool,
        preferences: TranslationPreferences,
        provider: str = "granite",
        fallback_triggered: bool = False,
        fallback_reason: str | None = None,
        primary_provider_attempted: str | None = None,
        block_mappings: dict[str, list[dict[str, str]]] | None = None,
        sanitization_id: str | None = None,
    ) -> BlockTranslationRecord:
        active_provider = provider
        """Restore placeholders, validate output, update cache, and construct BlockTranslationRecord."""
        blk = item["block"]
        context = item["context"]
        resolved_src = item["resolved_src"]
        segments = item["segments"]
        restored_text, missing_placeholders = self.math_protector.restore(extracted_text, segments)
        if preferences.apply_privacy_masking and preferences.restore_anonymized_values and block_mappings:
            blk_entries = block_mappings.get(blk.block_id, [])
            if blk_entries:
                restored_text, _ = self.privacy_service.masker.restore_text(restored_text, blk_entries)
        validation_source = (
            blk.content or context.current_text
            if (preferences.apply_privacy_masking and preferences.restore_anonymized_values)
            else context.current_text
        )
        issues = list(parse_issues)
        if is_truncated:
            issues.append("response_truncated_max_tokens")
        val_report = self.validator.validate(
            source_text=validation_source,
            translated_text=restored_text,
            source_language=resolved_src,
            target_language=target_lang,
            structured_ok=structured_ok and not is_truncated,
            parse_issues=issues,
            missing_placeholders=missing_placeholders,
            glossary_entries=context.glossary_entries,
        )
        if is_truncated and not structured_ok:
            val_report.is_valid = False
        tx_status = (
            TranslationStatus.FAILED
            if not val_report.is_valid
            else (
                TranslationStatus.NEEDS_REVIEW
                if (val_report.needs_review or is_truncated)
                else TranslationStatus.COMPLETED
            )
        )
        if val_report.is_valid and not is_truncated:
            model_cache_key = item["cache_key"]
            expected_model = self._model_id_for_provider(active_provider)
            if used_model_id != expected_model or fallback_triggered:
                model_cache_key = self.cache.build_key(
                    owner_id=document.owner_id,
                    source_text=context.current_text,
                    source_language=resolved_src,
                    target_language=target_lang,
                    context_digest=self._context_digest(context),
                    glossary_version=context.glossary_version,
                    model_id=used_model_id,
                    prompt_version=self.prompt_builder.prompt_version,
                    preferences=preferences,
                )
            self.cache.put(
                model_cache_key,
                translated_content=restored_text,
                model_id=used_model_id,
                prompt_version=self.prompt_builder.prompt_version,
                glossary_version=context.glossary_version,
                token_usage=token_usage,
                allow_cache=item["allow_cache"],
                provider=active_provider,
                fallback_triggered=fallback_triggered,
                fallback_reason=fallback_reason,
                primary_provider_attempted=primary_provider_attempted,
            )

        return BlockTranslationRecord(
            translation_id=f"tx_{uuid4().hex[:12]}",
            document_id=document.document_id,
            owner_id=document.owner_id,
            block_id=blk.block_id,
            page_number=blk.page_number,
            source_language=resolved_src,
            target_language=target_lang,
            subject=subject,
            original_content_ref=blk.to_source_reference(),
            sanitized_source_text=context.current_text,
            translated_content=restored_text,
            model_id=used_model_id,
            prompt_version=self.prompt_builder.prompt_version,
            glossary_version=context.glossary_version,
            glossary_entry_ids=[e.glossary_entry_id for e in context.glossary_entries],
            protected_segments=segments,
            privacy_mode=self._effective_privacy_mode(preferences),
            sanitization_id=sanitization_id,
            translation_status=tx_status,
            validation_report=val_report,
            token_usage=token_usage,
            cache_hit=False,
            provider=active_provider,
            fallback_triggered=fallback_triggered,
            fallback_reason=fallback_reason,
            primary_provider_attempted=primary_provider_attempted,
        )

    def _translate_chunk_via_sarvam(
        self,
        chunk: list[dict[str, Any]],
        *,
        document: Document,
        target_lang: str,
        subject: str,
        preferences: TranslationPreferences,
        fallback_triggered: bool = False,
        fallback_reason: str | None = None,
        primary_provider_attempted: str | None = None,
        block_mappings: dict[str, list[dict[str, str]]] | None = None,
        sanitization_id: str | None = None,
    ) -> tuple[dict[int, BlockTranslationRecord], int]:
        """Translate ordered chunk items block-by-block with Sarvam without delimiter corruption."""
        result_map: dict[int, BlockTranslationRecord] = {}
        calls_used = 0
        for item in chunk:
            blk = item["block"]
            translated_text, used_mid, tok_usage, err_msg = self._invoke_sarvam(
                text=item["text_to_translate"],
                source_language=item["resolved_src"],
                target_language=target_lang,
                is_table=(blk.block_type == BlockType.TABLE),
            )
            calls_used += max(1, int(tok_usage.get("chunk_count", 1)))
            if err_msg is not None:
                err_detail = (
                    f"IBM Granite quota exhausted and Sarvam AI fallback failed: {err_msg}"
                    if fallback_triggered
                    else err_msg
                )
                result_map[item["idx"]] = self._build_failed_record(
                    document=document,
                    block=blk,
                    sanitized_text=item["context"].current_text,
                    source_language=item["resolved_src"],
                    target_language=target_lang,
                    subject=subject,
                    error_message=err_detail,
                    model_id=used_mid,
                    provider="sarvam",
                    fallback_triggered=fallback_triggered,
                    fallback_reason=fallback_reason,
                    primary_provider_attempted=primary_provider_attempted,
                )
                continue
            if fallback_triggered:
                tok_usage["fallback_triggered"] = True
                tok_usage["primary_provider_attempted"] = primary_provider_attempted or "granite"
            result_map[item["idx"]] = self._finalize_block_record(
                document=document,
                item=item,
                target_lang=target_lang,
                subject=subject,
                extracted_text=translated_text,
                used_model_id=used_mid,
                token_usage=tok_usage,
                structured_ok=True,
                parse_issues=[],
                is_truncated=False,
                preferences=preferences,
                provider="sarvam",
                fallback_triggered=fallback_triggered,
                fallback_reason=fallback_reason,
                primary_provider_attempted=primary_provider_attempted,
                block_mappings=block_mappings,
                sanitization_id=sanitization_id,
            )
        return result_map, calls_used

    def _translate_chunk(
        self,
        chunk: list[dict[str, Any]],
        *,
        document: Document,
        target_lang: str,
        subject: str,
        preferences: TranslationPreferences,
        provider: str = "granite",
        allow_fallback: bool = True,
        initial_cooldown_fallback: bool = False,
        block_mappings: dict[str, list[dict[str, str]]] | None = None,
        sanitization_id: str | None = None,
    ) -> tuple[dict[int, BlockTranslationRecord], int]:
        """Translate an ordered page chunk via IBM Granite first, with Sarvam fallback ONLY on quota exhaustion."""
        if provider == "sarvam":
            return self._translate_chunk_via_sarvam(
                chunk,
                document=document,
                target_lang=target_lang,
                subject=subject,
                preferences=preferences,
                fallback_triggered=initial_cooldown_fallback,
                fallback_reason=(
                    "IBM quota exhausted. Automatically switched to Sarvam AI."
                    if initial_cooldown_fallback
                    else None
                ),
                primary_provider_attempted="granite" if initial_cooldown_fallback else None,
                block_mappings=block_mappings,
                sanitization_id=sanitization_id,
            )

        if allow_fallback and self.provider_manager.is_granite_in_quota_cooldown():
            return self._translate_chunk_via_sarvam(
                chunk,
                document=document,
                target_lang=target_lang,
                subject=subject,
                preferences=preferences,
                fallback_triggered=True,
                fallback_reason="IBM quota exhausted. Automatically switched to Sarvam AI.",
                primary_provider_attempted="granite",
                block_mappings=block_mappings,
                sanitization_id=sanitization_id,
            )

        def _handle_granite_failure(
            target_items: list[dict[str, Any]],
            err_msg: str,
            exc_obj: Exception | None,
            calls_so_far: int,
        ) -> tuple[dict[int, BlockTranslationRecord], int]:
            if allow_fallback and exc_obj is not None and is_translation_fallback_eligible(exc_obj):
                quota_hit = is_quota_exhaustion_error(exc_obj)
                if quota_hit:
                    self.provider_manager.mark_granite_quota_exhausted(err_msg)
                fb_reason = (
                    "IBM quota exhausted. Automatically switched to Sarvam AI."
                    if quota_hit
                    else f"IBM Granite unavailable ({getattr(exc_obj, 'code', 'unavailable')}). Automatically switched to Sarvam AI."
                )
                fb_map, fb_calls = self._translate_chunk_via_sarvam(
                    target_items,
                    document=document,
                    target_lang=target_lang,
                    subject=subject,
                    preferences=preferences,
                    fallback_triggered=True,
                    fallback_reason=fb_reason,
                    primary_provider_attempted="granite",
                    block_mappings=block_mappings,
                    sanitization_id=sanitization_id,
                )
                return fb_map, calls_so_far + fb_calls
            return {
                it["idx"]: self._build_failed_record(
                    document=document,
                    block=it["block"],
                    sanitized_text=it["context"].current_text,
                    source_language=it["resolved_src"],
                    target_language=target_lang,
                    subject=subject,
                    error_message=err_msg,
                    provider="granite",
                )
                for it in target_items
            }, calls_so_far

        if len(chunk) == 1:
            item = chunk[0]
            blk = item["block"]
            text_to_translate = item["text_to_translate"]
            if len(text_to_translate) > self.OVERSIZED_BLOCK_CHARS:
                pieces = self._split_oversized_text(text_to_translate, max_chars=1800)
                combined_parts: list[str] = []
                total_calls = 0
                last_model_id = self.provider_manager.granite.model_id
                any_truncated = False
                all_structured = True
                agg_issues: list[str] = []
                for sub_text, joiner in pieces:
                    sub_prompt = self.prompt_builder.build_prompt(
                        protected_text=sub_text,
                        source_language=item["resolved_src"],
                        target_language=target_lang,
                        context=item["context"],
                        tone=preferences.tone,
                    )
                    raw_out, used_mid, _, truncated, err_msg, exc_obj = self._invoke_granite(sub_prompt)
                    total_calls += 1
                    last_model_id = used_mid
                    if err_msg is not None:
                        return _handle_granite_failure([item], err_msg, exc_obj, total_calls)
                    seg_txt, seg_ok, seg_issues = self.validator.extract_translated_text(raw_out)
                    if truncated:
                        any_truncated = True
                    all_structured = all_structured and seg_ok
                    agg_issues.extend(seg_issues)
                    combined_parts.append(seg_txt + (joiner if joiner in {"\n\n", "\n", " "} else ""))
                rec = self._finalize_block_record(
                    document=document,
                    item=item,
                    target_lang=target_lang,
                    subject=subject,
                    extracted_text="".join(combined_parts).strip(),
                    used_model_id=last_model_id,
                    token_usage={"provider": "granite"},
                    structured_ok=all_structured,
                    parse_issues=agg_issues,
                    is_truncated=any_truncated,
                    preferences=preferences,
                    provider="granite",
                    block_mappings=block_mappings,
                    sanitization_id=sanitization_id,
                )
                return {item["idx"]: rec}, total_calls

            raw_output, used_mid, tok_usage, is_truncated, err_msg, exc_obj = self._invoke_granite(item["prompt"])
            if err_msg is not None:
                return _handle_granite_failure([item], err_msg, exc_obj, 1)
            extracted_text, structured_ok, parse_issues = self.validator.extract_translated_text(raw_output)
            rec = self._finalize_block_record(
                document=document,
                item=item,
                target_lang=target_lang,
                subject=subject,
                extracted_text=extracted_text,
                used_model_id=used_mid,
                token_usage={**tok_usage, "provider": "granite"},
                structured_ok=structured_ok,
                parse_issues=parse_issues,
                is_truncated=is_truncated,
                preferences=preferences,
                provider="granite",
                block_mappings=block_mappings,
                sanitization_id=sanitization_id,
            )
            return {item["idx"]: rec}, 1

        # Multi-block grouped call within the same page
        first_ctx = chunk[0]["context"]
        last_ctx = chunk[-1]["context"]
        seen_glossary_ids: set[str] = set()
        merged_glossary = []
        merged_eqs: list[str] = []
        for it in chunk:
            for g in it["context"].glossary_entries:
                if g.glossary_entry_id not in seen_glossary_ids:
                    seen_glossary_ids.add(g.glossary_entry_id)
                    merged_glossary.append(g)
            for eq in it["context"].related_equations:
                if eq not in merged_eqs:
                    merged_eqs.append(eq)

        merged_ctx = replace(
            first_ctx,
            following_paragraph=last_ctx.following_paragraph,
            glossary_entries=merged_glossary,
            related_equations=merged_eqs,
        )
        batch_prompt = self.prompt_builder.build_batch_prompt(
            protected_blocks=[it["text_to_translate"] for it in chunk],
            source_language=chunk[0]["resolved_src"],
            target_language=target_lang,
            context=merged_ctx,
            tone=preferences.tone,
        )
        raw_output, used_mid, tok_usage, is_truncated, err_msg, exc_obj = self._invoke_granite(batch_prompt)
        if err_msg is not None:
            return _handle_granite_failure(chunk, err_msg, exc_obj, 1)

        if not is_truncated:
            parsed_segments, structured_ok, parse_issues = self.validator.extract_batch_segments(
                raw_output,
                expected_count=len(chunk),
            )
            if parsed_segments is not None:
                result_map: dict[int, BlockTranslationRecord] = {}
                for it, seg_out in zip(chunk, parsed_segments):
                    result_map[it["idx"]] = self._finalize_block_record(
                        document=document,
                        item=it,
                        target_lang=target_lang,
                        subject=subject,
                        extracted_text=seg_out,
                        used_model_id=used_mid,
                        token_usage={**tok_usage, "provider": "granite"},
                        structured_ok=structured_ok,
                        parse_issues=parse_issues,
                        is_truncated=False,
                        preferences=preferences,
                        provider="granite",
                        block_mappings=block_mappings,
                        sanitization_id=sanitization_id,
                    )
                return result_map, 1

        # Chunk overflowed token budget or omitted batch delimiters -> split recursively without losing content
        mid = len(chunk) // 2
        left_map, left_calls = self._translate_chunk(
            chunk[:mid],
            document=document,
            target_lang=target_lang,
            subject=subject,
            preferences=preferences,
            provider=provider,
            allow_fallback=allow_fallback,
            block_mappings=block_mappings,
            sanitization_id=sanitization_id,
        )
        right_map, right_calls = self._translate_chunk(
            chunk[mid:],
            document=document,
            target_lang=target_lang,
            subject=subject,
            preferences=preferences,
            provider=provider,
            allow_fallback=allow_fallback,
            block_mappings=block_mappings,
            sanitization_id=sanitization_id,
        )
        return {**left_map, **right_map}, 1 + left_calls + right_calls

    @staticmethod
    def _combine_ordered_texts(
        entries: list[tuple[str, BlockType]],
    ) -> str:
        """Join ordered page blocks preserving headings/paragraphs (double newline) and lists (single newline)."""
        non_empty = [(txt.strip(), btype) for txt, btype in entries if txt and txt.strip()]
        if not non_empty:
            return ""
        chunks: list[str] = [non_empty[0][0]]
        prev_type = non_empty[0][1]
        for txt, btype in non_empty[1:]:
            sep = "\n" if (prev_type == BlockType.LIST_ITEM and btype == BlockType.LIST_ITEM) else "\n\n"
            chunks.append(f"{sep}{txt}")
            prev_type = btype
        return "".join(chunks)

    def _build_page_groups(
        self,
        document: Document,
        records: list[BlockTranslationRecord],
    ) -> list[PageTranslationGroup]:
        """Aggregate block translations by page number in original document reading order."""
        block_order_meta: dict[str, tuple[int, int, int, BlockType]] = {
            blk.block_id: (page.page_number, blk.reading_order, blk.global_reading_order, blk.block_type)
            for page in document.pages
            for blk in page.blocks
        }

        grouped: dict[tuple[int, str], list[BlockTranslationRecord]] = {}
        for rec in records:
            grouped.setdefault((rec.page_number, rec.target_language), []).append(rec)

        groups: list[PageTranslationGroup] = []
        for (page_number, target_lang), recs in sorted(grouped.items(), key=lambda kv: (kv[0][0], kv[0][1])):
            ordered_recs = sorted(
                recs,
                key=lambda r: (
                    block_order_meta.get(r.block_id, (page_number, 10**9, 10**9, BlockType.PARAGRAPH))[1],
                    block_order_meta.get(r.block_id, (page_number, 10**9, 10**9, BlockType.PARAGRAPH))[2],
                    r.created_at,
                    r.block_id,
                ),
            )
            src_entries: list[tuple[str, BlockType]] = []
            tgt_entries: list[tuple[str, BlockType]] = []
            for r in ordered_recs:
                btype = block_order_meta.get(r.block_id, (page_number, 0, 0, BlockType.PARAGRAPH))[3]
                src_entries.append((r.sanitized_source_text, btype))
                if r.translated_content:
                    tgt_entries.append((r.translated_content, btype))

            completed = sum(1 for r in ordered_recs if r.translation_status == TranslationStatus.COMPLETED)
            needs_review = sum(1 for r in ordered_recs if r.translation_status == TranslationStatus.NEEDS_REVIEW)
            failed = sum(1 for r in ordered_recs if r.translation_status == TranslationStatus.FAILED)
            stale = sum(1 for r in ordered_recs if r.stale)

            if failed == len(ordered_recs):
                group_status = TranslationStatus.FAILED
            elif failed > 0 or needs_review > 0:
                group_status = TranslationStatus.NEEDS_REVIEW
            else:
                group_status = TranslationStatus.COMPLETED

            pg_provider, pg_model, pg_fallback, pg_fallback_reason = self._summarize_provider_attribution(ordered_recs)
            groups.append(
                PageTranslationGroup(
                    page_number=page_number,
                    target_language=target_lang,
                    source_language=ordered_recs[0].source_language,
                    block_count=len(ordered_recs),
                    completed_blocks=completed,
                    needs_review_blocks=needs_review,
                    failed_blocks=failed,
                    stale_count=stale,
                    combined_source_text=self._combine_ordered_texts(src_entries),
                    combined_translated_text=self._combine_ordered_texts(tgt_entries),
                    status=group_status,
                    provider=pg_provider,
                    model_id=pg_model,
                    fallback_triggered=pg_fallback,
                    fallback_reason=pg_fallback_reason,
                    created_at=max(r.created_at for r in ordered_recs),
                    updated_at=max(r.updated_at for r in ordered_recs),
                    blocks=ordered_recs,
                )
            )
        return groups

    @staticmethod
    def _context_digest(context: TranslationContext) -> str:
        payload = {
            "subject": context.subject,
            "section": context.chapter_or_section,
            "prev": context.previous_paragraph,
            "next": context.following_paragraph,
            "glossary": [
                (e.glossary_entry_id, e.version, e.preferred_translation)
                for e in context.glossary_entries
            ],
            "equations": context.related_equations,
        }
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()[:16]

    def _build_failed_record(
        self,
        *,
        document: Document,
        block: Block,
        sanitized_text: str,
        source_language: str,
        target_language: str,
        subject: str,
        error_message: str,
        model_id: str | None = None,
        provider: str | None = None,
        fallback_triggered: bool = False,
        fallback_reason: str | None = None,
        primary_provider_attempted: str | None = None,
    ) -> BlockTranslationRecord:
        return BlockTranslationRecord(
            translation_id=f"tx_{uuid4().hex[:12]}",
            document_id=document.document_id,
            owner_id=document.owner_id,
            block_id=block.block_id,
            page_number=block.page_number,
            source_language=source_language,
            target_language=target_language,
            subject=subject,
            original_content_ref=block.to_source_reference(),
            sanitized_source_text=sanitized_text,
            translated_content=None,
            model_id=model_id or getattr(self.model_client, "model_id", "unconfigured"),
            prompt_version=self.prompt_builder.prompt_version,
            glossary_version="unknown",
            translation_status=TranslationStatus.FAILED,
            error_message=error_message,
            provider=provider,
            fallback_triggered=fallback_triggered,
            fallback_reason=fallback_reason,
            primary_provider_attempted=primary_provider_attempted,
        )

    def _save_job(self, document_id: str, job: ProcessingJob) -> None:
        with self.db.session_scope() as session:
            ensure_legacy_owner_if_allowed(session, self.settings, job.owner_id)
            ProcessingJobRepository(session).upsert(job)

    def _load_latest_records(self, document_id: str, *, sort: str = "newest") -> list[BlockTranslationRecord]:
        with self.db.session_scope() as session:
            return TranslationRepository(session).get_active_for_document(document_id, sort=sort)

    def _load_history_records(self, document_id: str, *, sort: str = "newest") -> list[BlockTranslationRecord]:
        with self.db.session_scope() as session:
            return TranslationRepository(session).get_history_for_document(document_id, sort=sort)

    def review_translation_quality(
        self,
        document_id: str,
        *,
        target_language: str,
        requested_provider: str | None = None,
        current_user_id: str | None = None,
    ) -> dict[str, Any]:
        """Evaluate translated document quality via IBM Granite primary -> Groq LLM fallback."""
        doc = self._load_authorized_document(document_id, current_user_id=current_user_id)
        norm_tgt = LanguageCapabilityRegistry.normalize_code(target_language)
        LanguageCapabilityRegistry.get(norm_tgt)
        records = [
            r
            for r in self._load_latest_records(document_id, sort="page")
            if r.target_language == norm_tgt and (r.translated_content or "").strip()
        ]
        if not records:
            raise ValidationError(
                f"No completed translations found for document '{document_id}' in '{norm_tgt}'.",
                code="no_translations_to_review",
            )

        sample_pairs = []
        for rec in records[:6]:
            sample_pairs.append(
                {
                    "page": rec.page_number,
                    "block_id": rec.block_id,
                    "source": rec.sanitized_source_text[:400],
                    "translation": (rec.translated_content or "")[:400],
                    "validator_issues": list(rec.validation_report.issues) if rec.validation_report else [],
                }
            )
        prompt = (
            f"You are an academic translation quality reviewer evaluating '{doc.title or doc.filename}' "
            f"translated into {norm_tgt}.\n"
            "Inspect terminology accuracy, mathematical symbol preservation, and completeness across these samples.\n"
            'Respond ONLY with JSON: {"overall_score": <1-10>, "terminology_accuracy": "...", '
            '"recommendations": ["..."], "flagged_blocks": ["..."]}.\n\n'
            f"SAMPLES:\n{json.dumps(sample_pairs, ensure_ascii=False)}"
        )
        exec_res = self.ai_orchestrator.execute_text_generation(
            feature_key="translation_quality_review",
            prompt=prompt,
            max_tokens=900,
            temperature=0.1,
            json_mode=True,
            requested_provider=requested_provider,
            allow_rate_limit_fallback=True,
        )
        parsed = {}
        try:
            raw_clean = exec_res.text.strip()
            if raw_clean.startswith("```"):
                lines = raw_clean.splitlines()
                if len(lines) >= 3:
                    raw_clean = "\n".join(lines[1:-1]).strip()
            parsed = json.loads(raw_clean) if raw_clean else {}
        except Exception:
            parsed = {"summary": exec_res.text.strip()}

        return {
            "document_id": document_id,
            "target_language": norm_tgt,
            "reviewed_blocks": len(sample_pairs),
            "review": parsed if isinstance(parsed, dict) else {"summary": str(parsed)},
            "provider": exec_res.provider,
            "model_id": exec_res.model_id,
            "fallback_triggered": exec_res.fallback_triggered,
            "fallback_reason": exec_res.fallback_reason,
            "latency_ms": exec_res.latency_ms,
        }

    def _persist_records(self, document_id: str, new_records: list[BlockTranslationRecord]) -> None:
        with self.db.session_scope() as session:
            repo = TranslationRepository(session)
            for rec in new_records:
                ensure_legacy_owner_if_allowed(session, self.settings, rec.owner_id)
                repo.upsert_active_record(rec, owner_id=rec.owner_id, archive_previous=True)
