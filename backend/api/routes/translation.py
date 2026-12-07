"""Module 4 REST API endpoints for Languages, Academic Translation, History, and Corrections."""

from typing import Literal

from fastapi import APIRouter, BackgroundTasks, Depends, Query

from backend.api.dependencies import get_current_user_id, get_translation_pipeline, rate_limit_ai_dep
from backend.core.security_middleware import validate_identifier
from backend.orchestration.translation_pipeline import TranslationPipeline
from backend.schemas.document import ProcessingJob
from backend.schemas.translation import (
    BlockTranslationRecord,
    DeletePageTranslationResponse,
    DeleteTranslationResponse,
    DocumentTranslationsResponse,
    LanguageCapability,
    LanguagesResponse,
    RecentTranslationsResponse,
    RestoreTranslationsRequest,
    RestoreTranslationsResponse,
    TranslateBlockRequest,
    TranslateDocumentRequest,
    TranslateSectionRequest,
    TranslationCorrectionRequest,
    TranslationHistoryResponse,
    TranslationJobResponse,
    TranslationProviderStatusResponse,
    TranslationReviewRequest,
)
from backend.services.translation.language_registry import LanguageCapabilityRegistry

router = APIRouter(prefix="/api/v1/translation", tags=["translation"])


@router.get("/languages", response_model=LanguagesResponse)
def list_languages(
    pipeline: TranslationPipeline = Depends(get_translation_pipeline),
) -> LanguagesResponse:
    """List supported/registered languages and their live-evaluation status."""
    return pipeline.list_languages()


@router.get("/languages/{language_code}", response_model=LanguageCapability)
def get_language_capability(language_code: str) -> LanguageCapability:
    """Retrieve capability metadata and known limitations for a language."""
    return LanguageCapabilityRegistry.get(language_code)


@router.get("/providers/status", response_model=TranslationProviderStatusResponse)
def get_translation_provider_status(
    pipeline: TranslationPipeline = Depends(get_translation_pipeline),
) -> TranslationProviderStatusResponse:
    """Return active translation provider hierarchy and IBM quota cooldown status."""
    return pipeline.get_provider_status()


@router.post("/providers/reset-quota", response_model=TranslationProviderStatusResponse)
def reset_translation_quota_state(
    _user_id: str | None = Depends(get_current_user_id),
    pipeline: TranslationPipeline = Depends(get_translation_pipeline),
) -> TranslationProviderStatusResponse:
    """Reset temporary IBM Granite quota cooldown so IBM Granite resumes immediately as primary."""
    return pipeline.reset_quota_cooldown()


@router.get("/recent", response_model=RecentTranslationsResponse)
def list_recent_translations(
    limit: int = Query(default=20, ge=1, le=50),
    sort: Literal["newest", "oldest"] = Query(default="newest"),
    user_id: str | None = Depends(get_current_user_id),
    pipeline: TranslationPipeline = Depends(get_translation_pipeline),
) -> RecentTranslationsResponse:
    """List recent active block translations across the authenticated user's documents."""
    return pipeline.translation_service.list_recent_translations(
        current_user_id=user_id,
        limit=limit,
        sort=sort,
    )


@router.post(
    "/documents/{document_id}/blocks/{block_id}",
    response_model=BlockTranslationRecord,
    dependencies=[Depends(rate_limit_ai_dep)],
)
def translate_single_block(
    document_id: str,
    block_id: str,
    request: TranslateBlockRequest,
    user_id: str | None = Depends(get_current_user_id),
    pipeline: TranslationPipeline = Depends(get_translation_pipeline),
) -> BlockTranslationRecord:
    """Translate a single document block using bounded context, glossary, and privacy sanitization."""
    doc_id = validate_identifier(document_id, field_name="document_id")
    blk_id = validate_identifier(block_id, field_name="block_id")
    return pipeline.translate_block(doc_id, blk_id, request, current_user_id=user_id)


@router.post(
    "/documents/{document_id}/sections/{section_id}",
    response_model=TranslationJobResponse,
    dependencies=[Depends(rate_limit_ai_dep)],
)
def translate_section(
    document_id: str,
    section_id: str,
    request: TranslateSectionRequest,
    user_id: str | None = Depends(get_current_user_id),
    pipeline: TranslationPipeline = Depends(get_translation_pipeline),
) -> TranslationJobResponse:
    """Translate all text blocks within a logical document section."""
    doc_id = validate_identifier(document_id, field_name="document_id")
    sec_id = validate_identifier(section_id, field_name="section_id")
    return pipeline.translate_section(doc_id, sec_id, request, current_user_id=user_id)


@router.post(
    "/documents/{document_id}",
    response_model=TranslationJobResponse,
    dependencies=[Depends(rate_limit_ai_dep)],
)
def translate_document(
    document_id: str,
    request: TranslateDocumentRequest,
    background_tasks: BackgroundTasks,
    user_id: str | None = Depends(get_current_user_id),
    pipeline: TranslationPipeline = Depends(get_translation_pipeline),
) -> TranslationJobResponse:
    """Translate an entire document or selected blocks (synchronously or as a background job)."""
    doc_id = validate_identifier(document_id, field_name="document_id")
    if request.run_in_background:
        job = pipeline.create_job(doc_id, request, current_user_id=user_id)
        background_tasks.add_task(
            pipeline.translate_document,
            doc_id,
            request,
            current_user_id=user_id,
            existing_job=job,
        )
        return TranslationJobResponse(
            job_id=job.job_id,
            document_id=doc_id,
            target_language=request.target_language.strip().lower(),
            source_language=request.source_language.strip().lower(),
            status=job.status.value,
            total_blocks=int(job.metadata.get("total_blocks", 0)),
        )

    return pipeline.translate_document(doc_id, request, current_user_id=user_id)


@router.get("/documents/{document_id}/jobs/{job_id}", response_model=ProcessingJob)
def get_translation_job_status(
    document_id: str,
    job_id: str,
    user_id: str | None = Depends(get_current_user_id),
    pipeline: TranslationPipeline = Depends(get_translation_pipeline),
) -> ProcessingJob:
    """Check progress and status of a document translation job."""
    doc_id = validate_identifier(document_id, field_name="document_id")
    j_id = validate_identifier(job_id, field_name="job_id")
    return pipeline.get_job(doc_id, j_id, current_user_id=user_id)


@router.get("/documents/{document_id}", response_model=DocumentTranslationsResponse)
def get_document_translations(
    document_id: str,
    target_language: str | None = Query(default=None),
    sort: Literal["newest", "oldest"] = Query(default="newest"),
    user_id: str | None = Depends(get_current_user_id),
    pipeline: TranslationPipeline = Depends(get_translation_pipeline),
) -> DocumentTranslationsResponse:
    """Retrieve latest translations for a document including staleness flags and timestamp sort order."""
    doc_id = validate_identifier(document_id, field_name="document_id")
    return pipeline.get_translations(
        doc_id,
        target_language=target_language,
        sort=sort,
        current_user_id=user_id,
    )


@router.get("/documents/{document_id}/history", response_model=TranslationHistoryResponse)
def get_translation_history(
    document_id: str,
    block_id: str | None = Query(default=None),
    sort: Literal["newest", "oldest"] = Query(default="newest"),
    user_id: str | None = Depends(get_current_user_id),
    pipeline: TranslationPipeline = Depends(get_translation_pipeline),
) -> TranslationHistoryResponse:
    """Retrieve historical translation versions for a document or block sorted by creation time."""
    doc_id = validate_identifier(document_id, field_name="document_id")
    blk_id = validate_identifier(block_id, field_name="block_id") if block_id else None
    return pipeline.get_history(doc_id, block_id=blk_id, sort=sort, current_user_id=user_id)


@router.delete("/records/{translation_id}", response_model=DeleteTranslationResponse)
def delete_translation_record(
    translation_id: str,
    user_id: str | None = Depends(get_current_user_id),
    pipeline: TranslationPipeline = Depends(get_translation_pipeline),
) -> DeleteTranslationResponse:
    """Permanently delete a single translated answer without removing the original document or sibling records."""
    tx_id = validate_identifier(translation_id, field_name="translation_id")
    return pipeline.delete_translation(tx_id, current_user_id=user_id)


@router.delete(
    "/documents/{document_id}/pages/{page_number}",
    response_model=DeletePageTranslationResponse,
)
def delete_page_translations(
    document_id: str,
    page_number: int,
    target_language: str | None = Query(default=None),
    user_id: str | None = Depends(get_current_user_id),
    pipeline: TranslationPipeline = Depends(get_translation_pipeline),
) -> DeletePageTranslationResponse:
    """Permanently delete all translations for one document page while keeping the document and other pages intact."""
    doc_id = validate_identifier(document_id, field_name="document_id")
    return pipeline.delete_page_translations(
        doc_id,
        page_number,
        target_language=target_language,
        current_user_id=user_id,
    )


@router.post("/documents/{document_id}/restore", response_model=RestoreTranslationsResponse)
def restore_translated_document_values(
    document_id: str,
    request: RestoreTranslationsRequest = RestoreTranslationsRequest(),
    user_id: str | None = Depends(get_current_user_id),
    pipeline: TranslationPipeline = Depends(get_translation_pipeline),
) -> RestoreTranslationsResponse:
    """Restore anonymized placeholder tokens inside translated outputs for authorized document owners."""
    doc_id = validate_identifier(document_id, field_name="document_id")
    return pipeline.restore_translations(doc_id, request, current_user_id=user_id)


@router.patch("/documents/{document_id}/blocks/{block_id}", response_model=BlockTranslationRecord)
def correct_translation(
    document_id: str,
    block_id: str,
    request: TranslationCorrectionRequest,
    target_language: str = Query(...),
    user_id: str | None = Depends(get_current_user_id),
    pipeline: TranslationPipeline = Depends(get_translation_pipeline),
) -> BlockTranslationRecord:
    """Submit a user correction for a translated block."""
    doc_id = validate_identifier(document_id, field_name="document_id")
    blk_id = validate_identifier(block_id, field_name="block_id")
    return pipeline.correct_translation(
        doc_id,
        blk_id,
        target_language,
        request,
        current_user_id=user_id,
    )


@router.post("/documents/{document_id}/blocks/{block_id}/review", response_model=BlockTranslationRecord)
def review_translation(
    document_id: str,
    block_id: str,
    request: TranslationReviewRequest,
    user_id: str | None = Depends(get_current_user_id),
    pipeline: TranslationPipeline = Depends(get_translation_pipeline),
) -> BlockTranslationRecord:
    """Explicitly approve or reject a translated block without re-entering text."""
    doc_id = validate_identifier(document_id, field_name="document_id")
    blk_id = validate_identifier(block_id, field_name="block_id")
    return pipeline.review_translation(
        doc_id,
        blk_id,
        request,
        current_user_id=user_id,
    )


@router.post(
    "/documents/{document_id}/quality-review",
    dependencies=[Depends(rate_limit_ai_dep)],
)
def ai_review_translation_quality(
    document_id: str,
    target_language: str = Query(..., min_length=2),
    provider: str | None = Query(default=None),
    user_id: str | None = Depends(get_current_user_id),
    pipeline: TranslationPipeline = Depends(get_translation_pipeline),
) -> dict[str, object]:
    """Run AI-assisted academic translation quality review via IBM Granite primary -> Groq fallback."""
    doc_id = validate_identifier(document_id, field_name="document_id")
    return pipeline.review_quality(
        doc_id,
        target_language=target_language,
        requested_provider=provider,
        current_user_id=user_id,
    )
