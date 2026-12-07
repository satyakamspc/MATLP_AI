"""Unified document, page, block, asset, section, and traceability schemas."""

from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, Field

from backend.schemas.common import (
    AssetType,
    BlockRelationship,
    BlockType,
    BoundingBox,
    DocumentFormat,
    JobStatus,
    OcrPageStatus,
    OcrReviewStatus,
    PhysicalPosition,
    ValidationSeverity,
)


def utc_now() -> datetime:
    """Return current UTC timestamp."""
    return datetime.now(timezone.utc)


class Asset(BaseModel):
    """Extracted binary asset (image, diagram, or stored source file)."""

    asset_id: str
    document_id: str
    page_id: str | None = None
    page_number: int | None = Field(default=None, ge=1)
    asset_type: AssetType
    mime_type: str
    file_extension: str
    storage_key: str
    sha256: str
    byte_size: int = Field(..., ge=0)
    width_px: int | None = Field(default=None, ge=0)
    height_px: int | None = Field(default=None, ge=0)
    bounding_box: BoundingBox | None = None
    source_metadata: dict[str, Any] = Field(default_factory=dict)


class OcrWord(BaseModel):
    """Word-level OCR recognition output with page-space bounding box and confidence."""

    text: str
    confidence: float = Field(..., ge=0.0, le=100.0)
    bounding_box: BoundingBox


class OcrBlockMetadata(BaseModel):
    """OCR provenance, quality metrics, duplicate detection, and correction metadata on a Block."""

    ocr_applied: bool = True
    engine: str = "tesseract"
    language: str = "eng"
    confidence: float = Field(default=0.0, ge=0.0, le=100.0)
    uncertain: bool = False
    uncertainty_reasons: list[str] = Field(default_factory=list)
    words: list[OcrWord] = Field(default_factory=list)
    preprocessing: dict[str, Any] = Field(default_factory=dict)
    preprocessed_asset_id: str | None = None
    original_content: str | None = None
    duplicate_of_block_id: str | None = None
    duplicate_similarity: float | None = None
    review_status: OcrReviewStatus = OcrReviewStatus.NOT_NEEDED
    corrected_by: str | None = None
    corrected_at: datetime | None = None
    correction_note: str | None = None


class Block(BaseModel):
    """Heterogeneous ordered content block preserving coordinates, order, and traceability."""

    block_id: str
    document_id: str
    page_id: str
    page_number: int = Field(..., ge=1)
    block_type: BlockType
    content: str | None = None
    asset_id: str | None = None
    bounding_box: BoundingBox
    physical_position: PhysicalPosition
    reading_order: int = Field(..., ge=0)
    global_reading_order: int = Field(default=0, ge=0)
    section_id: str | None = None
    relationships: list[BlockRelationship] = Field(default_factory=list)
    source_metadata: dict[str, Any] = Field(default_factory=dict)
    ocr_metadata: OcrBlockMetadata | None = None

    def to_source_reference(self, *, excerpt_max_len: int = 240) -> "SourceReference":
        """Build a canonical SourceReference pointing back to this block."""
        raw_text = (self.content or "").strip()
        excerpt = raw_text[:excerpt_max_len] if raw_text else None
        return SourceReference(
            document_id=self.document_id,
            page_id=self.page_id,
            page_number=self.page_number,
            block_id=self.block_id,
            section_id=self.section_id,
            bounding_box=self.bounding_box,
            excerpt=excerpt,
        )


class Section(BaseModel):
    """Logical document section derived from heading hierarchy."""

    section_id: str
    document_id: str
    title: str
    level: int = Field(default=1, ge=1, le=6)
    parent_section_id: str | None = None
    start_page: int = Field(..., ge=1)
    end_page: int = Field(..., ge=1)
    heading_block_id: str | None = None
    block_ids: list[str] = Field(default_factory=list)


class PageExtractionMetrics(BaseModel):
    """Diagnostic metrics for extraction quality and future OCR routing."""

    block_count: int = 0
    text_block_count: int = 0
    image_block_count: int = 0
    char_count: int = 0
    word_count: int = 0
    column_count: int = 1
    text_coverage_ratio: float = 0.0
    image_coverage_ratio: float = 0.0
    needs_ocr: bool = False
    ocr_reason: str | None = None


class Page(BaseModel):
    """Single document page holding an ordered list of heterogeneous content blocks."""

    page_id: str
    document_id: str
    page_number: int = Field(..., ge=1)
    width: float = Field(..., gt=0)
    height: float = Field(..., gt=0)
    rotation: int = Field(default=0)
    blocks: list[Block] = Field(default_factory=list)
    needs_ocr: bool = Field(default=False)
    ocr_status: OcrPageStatus = Field(default=OcrPageStatus.NOT_NEEDED)
    extraction_metrics: PageExtractionMetrics = Field(default_factory=PageExtractionMetrics)
    source_metadata: dict[str, Any] = Field(default_factory=dict)


class ValidationIssue(BaseModel):
    """Individual validation warning, error, or informational finding."""

    severity: ValidationSeverity
    code: str
    message: str
    page_number: int | None = None
    block_id: str | None = None


class ValidationReport(BaseModel):
    """Summary of post-extraction integrity and quality validation."""

    is_valid: bool
    has_warnings: bool = False
    pages_needing_ocr: list[int] = Field(default_factory=list)
    total_blocks: int = 0
    total_assets: int = 0
    issues: list[ValidationIssue] = Field(default_factory=list)


class ProcessingJob(BaseModel):
    """Trackable status record for resumable document and voice processing stages."""

    job_id: str
    document_id: str | None = None
    conversation_id: str | None = None
    owner_id: str | None = None
    stage: str = "document_processing"
    status: JobStatus = JobStatus.PENDING
    progress_percent: int | None = Field(default=None, ge=0, le=100)
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)
    completed_at: datetime | None = None
    error_message: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class SourceReference(BaseModel):
    """Traceability pointer back to the original document block and page coordinates."""

    document_id: str
    page_id: str
    page_number: int = Field(..., ge=1)
    block_id: str
    section_id: str | None = None
    bounding_box: BoundingBox | None = None
    excerpt: str | None = None


class Translation(BaseModel):
    """Shared contract placeholder for future Module 4 block-level translations."""

    translation_id: str
    document_id: str
    block_id: str
    target_language: str
    translated_content: str
    source_reference: SourceReference
    metadata: dict[str, Any] = Field(default_factory=dict)


class Conversation(BaseModel):
    """Shared contract placeholder for future Module 6 grounded learning sessions."""

    conversation_id: str
    document_id: str
    owner_id: str | None = None
    target_language: str
    created_at: datetime = Field(default_factory=utc_now)
    source_references: list[SourceReference] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class Document(BaseModel):
    """Normalized representation of an uploaded academic document."""

    document_id: str
    owner_id: str | None = None
    filename: str
    content_type: str
    file_format: DocumentFormat
    file_size_bytes: int = Field(..., ge=0)
    sha256: str
    page_count: int = Field(..., ge=1)
    title: str | None = None
    author: str | None = None
    created_at: datetime = Field(default_factory=utc_now)
    processing_status: JobStatus = JobStatus.COMPLETED
    pages: list[Page] = Field(default_factory=list)
    assets: list[Asset] = Field(default_factory=list)
    sections: list[Section] = Field(default_factory=list)
    validation_report: ValidationReport | None = None
    storage_paths: dict[str, str] = Field(default_factory=dict)
    source_metadata: dict[str, Any] = Field(default_factory=dict)
