"""Module 4 Academic Translation Engine schemas."""

from datetime import datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

from backend.schemas.document import SourceReference, utc_now


class TranslationStatus(StrEnum):
    """Lifecycle status of a block translation."""

    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"
    NEEDS_REVIEW = "needs_review"


class LanguageCapability(BaseModel):
    """Explicit capability and evaluation status for a language."""

    code: str
    name: str
    native_name: str
    script: str
    model_support_status: str
    ocr_support_status: str
    translation_evaluation_status: str
    known_limitations: list[str] = Field(default_factory=list)


class LanguagesResponse(BaseModel):
    """Available languages and capability registry response."""

    languages: list[LanguageCapability]
    total: int


class TranslationValidationReport(BaseModel):
    """Post-inference validation summary for a translated block."""

    is_valid: bool
    needs_review: bool = False
    issues: list[str] = Field(default_factory=list)
    missing_placeholders: list[str] = Field(default_factory=list)
    missing_glossary_terms: list[str] = Field(default_factory=list)
    length_ratio: float | None = None
    checked_at: datetime = Field(default_factory=utc_now)


class BlockTranslationRecord(BaseModel):
    """Persisted block-level academic translation retaining full traceability."""

    translation_id: str
    document_id: str
    owner_id: str | None = None
    block_id: str
    page_number: int = Field(..., ge=1)
    source_language: str
    target_language: str
    subject: str = "general"
    original_content_ref: SourceReference
    sanitized_source_text: str
    translated_content: str | None = None
    model_id: str
    prompt_version: str
    glossary_version: str
    glossary_entry_ids: list[str] = Field(default_factory=list)
    protected_segments: dict[str, str] = Field(default_factory=dict)
    privacy_mode: str = "preserve"
    sanitization_id: str | None = None
    translation_status: TranslationStatus = TranslationStatus.PENDING
    validation_report: TranslationValidationReport | None = None
    token_usage: dict[str, Any] = Field(default_factory=dict)
    cache_hit: bool = False
    stale: bool = False
    stale_reason: str | None = None
    error_message: str | None = None
    provider: str | None = None
    fallback_triggered: bool = False
    fallback_reason: str | None = None
    primary_provider_attempted: str | None = None
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)


class TranslationPreferences(BaseModel):
    """Optional translation behavior controls."""

    preserve_equations: bool = True
    use_glossary: bool = True
    use_cache: bool = True
    privacy_mode: Literal["preserve", "anonymize"] = "preserve"
    apply_privacy_masking: bool = False
    include_pending_privacy_masks: bool = False
    restore_anonymized_values: bool = False
    tone: str = "academic"

    @model_validator(mode="after")
    def _sync_privacy_mode(self) -> "TranslationPreferences":
        if "privacy_mode" in self.model_fields_set and "apply_privacy_masking" not in self.model_fields_set:
            self.apply_privacy_masking = self.privacy_mode == "anonymize"
        elif self.apply_privacy_masking:
            self.privacy_mode = "anonymize"
        else:
            self.privacy_mode = "preserve"
        return self


class TranslateBlockRequest(BaseModel):
    """Request to translate a single block."""

    target_language: str = Field(..., min_length=2)
    source_language: str = "auto"
    subject: str = "general"
    provider: str | None = None
    preferences: TranslationPreferences = Field(default_factory=TranslationPreferences)


class TranslateSectionRequest(BaseModel):
    """Request to translate all blocks within a section."""

    target_language: str = Field(..., min_length=2)
    source_language: str = "auto"
    subject: str = "general"
    provider: str | None = None
    preferences: TranslationPreferences = Field(default_factory=TranslationPreferences)


class TranslateDocumentRequest(BaseModel):
    """Request to translate selected blocks or an entire document."""

    target_language: str = Field(..., min_length=2)
    source_language: str = "auto"
    subject: str = "general"
    provider: str | None = None
    block_ids: list[str] | None = None
    run_in_background: bool = False
    preferences: TranslationPreferences = Field(default_factory=TranslationPreferences)


class TranslationCorrectionRequest(BaseModel):
    """User review correction for a translated block."""

    corrected_content: str = Field(..., min_length=1)
    note: str | None = None


class TranslationReviewRequest(BaseModel):
    """Explicit approve or reject action for a block translation without overwriting text."""

    target_language: str = Field(..., min_length=2)
    action: Literal["approve", "reject"]
    note: str | None = None


class RecentTranslationsResponse(BaseModel):
    """Recent active translations owned by the current user across documents."""

    translations: list[BlockTranslationRecord] = Field(default_factory=list)
    total: int = 0


class DeleteTranslationResponse(BaseModel):
    """Confirmation payload after permanently deleting an individual translated answer."""

    translation_id: str
    document_id: str
    block_id: str
    deleted: bool = True


class DeletePageTranslationResponse(BaseModel):
    """Confirmation payload after permanently deleting all translations for a single document page."""

    document_id: str
    page_number: int = Field(..., ge=1)
    target_language: str | None = None
    deleted_count: int = 0
    deleted_translation_ids: list[str] = Field(default_factory=list)


class PageTranslationGroup(BaseModel):
    """Page-level aggregated translation combining ordered blocks of one document page."""

    page_number: int = Field(..., ge=1)
    target_language: str
    source_language: str
    block_count: int = 0
    completed_blocks: int = 0
    needs_review_blocks: int = 0
    failed_blocks: int = 0
    stale_count: int = 0
    combined_source_text: str
    combined_translated_text: str
    status: TranslationStatus = TranslationStatus.COMPLETED
    provider: str | None = None
    model_id: str | None = None
    fallback_triggered: bool = False
    fallback_reason: str | None = None
    created_at: datetime
    updated_at: datetime
    blocks: list[BlockTranslationRecord] = Field(default_factory=list)


class TranslationJobResponse(BaseModel):
    """Status and progress summary of a translation run."""

    job_id: str
    document_id: str
    target_language: str
    source_language: str
    status: str
    provider: str | None = None
    model_id: str | None = None
    fallback_triggered: bool = False
    fallback_reason: str | None = None
    total_blocks: int = 0
    completed_blocks: int = 0
    needs_review_blocks: int = 0
    failed_blocks: int = 0
    cache_hits: int = 0
    total_pages: int = 0
    translations: list[BlockTranslationRecord] = Field(default_factory=list)
    page_groups: list[PageTranslationGroup] = Field(default_factory=list)


class DocumentTranslationsResponse(BaseModel):
    """All current translations for a document, including page-level aggregated outputs."""

    document_id: str
    target_language: str | None = None
    provider: str | None = None
    model_id: str | None = None
    fallback_triggered: bool = False
    fallback_reason: str | None = None
    total: int = 0
    total_pages: int = 0
    stale_count: int = 0
    translations: list[BlockTranslationRecord] = Field(default_factory=list)
    page_groups: list[PageTranslationGroup] = Field(default_factory=list)


class TranslationProviderStatusResponse(BaseModel):
    """Non-sensitive translation provider hierarchy and IBM quota cooldown status."""

    primary_provider: str = "granite"
    fallback_provider: str = "sarvam"
    configured_default: str = "granite"
    active_provider: str = "granite"
    granite_model_id: str
    sarvam_model_id: str
    granite_configured: bool = False
    sarvam_configured: bool = False
    granite_quota_exhausted: bool = False
    cooldown_remaining_seconds: int = 0
    last_quota_reason: str | None = None


class TranslationHistoryResponse(BaseModel):
    """Historical translation versions for a document or block."""

    document_id: str
    block_id: str | None = None
    history: list[BlockTranslationRecord] = Field(default_factory=list)
    total: int = 0


class RestoreTranslationsRequest(BaseModel):
    """Authorized request to restore anonymized placeholders inside translated document outputs."""

    target_language: str | None = None
    sanitization_id: str | None = None


class RestoreTranslationsResponse(BaseModel):
    """Result after restoring original names/identifiers inside authorized translated blocks."""

    document_id: str
    sanitization_id: str
    restored_blocks_count: int = 0
    restored_placeholders_count: int = 0
    translations: list[BlockTranslationRecord] = Field(default_factory=list)
    page_groups: list[PageTranslationGroup] = Field(default_factory=list)
