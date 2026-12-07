"""Module 3 Privacy Detection, Review, Masking, and Sanitization schemas."""

from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, Field

from backend.schemas.document import utc_now


class MaskingStrategy(StrEnum):
    """Configurable strategy for handling detected sensitive spans."""

    PLACEHOLDER = "placeholder"
    PSEUDONYM = "pseudonym"
    REDACT = "redact"
    RETAIN = "retain"


class PrivacyReviewStatus(StrEnum):
    """User review decision for a detected sensitive entity."""

    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"


class MaskingRule(BaseModel):
    """Per-entity-type masking configuration."""

    entity_type: str
    strategy: MaskingStrategy = MaskingStrategy.PLACEHOLDER
    enabled: bool = True
    min_confidence: float = Field(default=0.45, ge=0.0, le=1.0)
    custom_label: str | None = None


class CustomRegexRule(BaseModel):
    """User-defined regex rule for institution/domain-specific sensitive patterns."""

    rule_id: str
    name: str
    entity_type: str
    pattern: str
    confidence: float = Field(default=0.85, ge=0.0, le=1.0)
    enabled: bool = True


class PrivacyDetection(BaseModel):
    """Single entity detection inside a content block (never stores raw sensitive text)."""

    detection_id: str
    document_id: str
    block_id: str
    page_number: int = Field(..., ge=1)
    entity_type: str
    start_offset: int = Field(..., ge=0)
    end_offset: int = Field(..., gt=0)
    value_preview: str
    value_hash: str
    recognizer: str
    confidence_score: float = Field(..., ge=0.0, le=1.0)
    context_flag: str | None = None
    review_status: PrivacyReviewStatus = PrivacyReviewStatus.PENDING
    reviewed_by: str | None = None
    reviewed_at: datetime | None = None
    review_note: str | None = None
    created_at: datetime = Field(default_factory=utc_now)


class PrivacyReview(BaseModel):
    """Audit record of a user review action on a detection."""

    review_id: str
    document_id: str
    detection_id: str
    decision: PrivacyReviewStatus
    reviewed_by: str | None = None
    note: str | None = None
    reviewed_at: datetime = Field(default_factory=utc_now)


class PrivacyReport(BaseModel):
    """Document-level summary of privacy scan findings and NLP engine health."""

    report_id: str
    document_id: str
    owner_id: str | None = None
    nlp_engine: str = "presidio"
    spacy_model: str = "en_core_web_sm"
    spacy_model_available: bool = False
    presidio_available: bool = False
    warnings: list[str] = Field(default_factory=list)
    total_blocks_scanned: int = 0
    total_detections: int = 0
    counts_by_entity_type: dict[str, int] = Field(default_factory=dict)
    counts_by_review_status: dict[str, int] = Field(default_factory=dict)
    detections: list[PrivacyDetection] = Field(default_factory=list)
    masking_rules: dict[str, MaskingRule] = Field(default_factory=dict)
    custom_rules: list[CustomRegexRule] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)


class SanitizationRecord(BaseModel):
    """Persisted record of sanitized block text prepared for external AI processing."""

    sanitization_id: str
    document_id: str
    owner_id: str | None = None
    strategy_summary: dict[str, str] = Field(default_factory=dict)
    total_masked_spans: int = 0
    pseudonym_count: int = 0
    sanitized_blocks: dict[str, str] = Field(default_factory=dict)
    disclaimer: str = (
        "Masking replaces detected spans prior to external AI inference; "
        "original content remains locally preserved for authorized users and is not irreversible anonymization."
    )
    created_at: datetime = Field(default_factory=utc_now)


class PrivacyScanRequest(BaseModel):
    """Input configuration for running privacy analysis on a document."""

    language: str = "en"
    entities: list[str] | None = None
    min_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    custom_rules: list[CustomRegexRule] | None = None


class PrivacyReviewDecisionItem(BaseModel):
    """Single detection decision inside a review request."""

    detection_id: str
    decision: PrivacyReviewStatus
    note: str | None = None


class PrivacyReviewRequest(BaseModel):
    """Request to approve or reject one or more detections."""

    decisions: list[PrivacyReviewDecisionItem] = Field(..., min_length=1)
    reviewed_by: str | None = None


class MaskingConfigRequest(BaseModel):
    """Request to update entity masking rules or custom regex patterns."""

    masking_rules: dict[str, MaskingRule] = Field(default_factory=dict)
    custom_rules: list[CustomRegexRule] | None = None


class SanitizeRequest(BaseModel):
    """Request to generate sanitized document content using approved/configured rules."""

    include_pending: bool = True
    strategy_overrides: dict[str, MaskingStrategy] = Field(default_factory=dict)


class SanitizedBlockComparison(BaseModel):
    """Authorized side-by-side view of original vs sanitized block text."""

    block_id: str
    page_number: int
    original_content: str | None = None
    sanitized_content: str
    masked_count: int = 0


class PrivacySanitizeResponse(BaseModel):
    """Response returned after generating sanitized document content."""

    record: SanitizationRecord
    blocks: list[SanitizedBlockComparison] = Field(default_factory=list)


class SanitizationHistoryResponse(BaseModel):
    """Historical sanitization records for a document."""

    document_id: str
    records: list[SanitizationRecord] = Field(default_factory=list)
    total: int = 0


class PrivacyRestoreRequest(BaseModel):
    """Authorized request to restore anonymized placeholder tokens back to original values."""

    sanitization_id: str | None = None
    block_id: str | None = None
    text: str | None = None
    block_texts: dict[str, str] | None = None


class PrivacyRestoreResponse(BaseModel):
    """Restored output after resolving secure placeholder mappings for an authorized owner."""

    document_id: str
    sanitization_id: str
    restored_text: str | None = None
    restored_blocks: dict[str, str] = Field(default_factory=dict)
    restored_count: int = 0
