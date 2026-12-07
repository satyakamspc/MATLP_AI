"""FastAPI request and response schemas for Module 1 endpoints."""

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field

from backend.schemas.common import DocumentFormat, JobStatus, OcrPageStatus, OcrReviewStatus
from backend.schemas.document import Document, ValidationIssue, ValidationReport


class ErrorResponse(BaseModel):
    """Standardized error envelope returned by FastAPI exception handlers."""

    error_code: str
    message: str
    details: dict[str, Any] = Field(default_factory=dict)


class DocumentUploadResponse(BaseModel):
    """Response returned after uploading and processing a document."""

    document_id: str
    job_id: str
    filename: str
    file_format: DocumentFormat
    page_count: int
    processing_status: JobStatus
    validation_report: ValidationReport
    document: Document


class DocumentSummary(BaseModel):
    """Lightweight document listing entry."""

    document_id: str
    filename: str
    file_format: DocumentFormat
    page_count: int
    file_size_bytes: int
    created_at: datetime
    processing_status: JobStatus
    title: str | None = None
    total_blocks: int = 0
    total_assets: int = 0
    pages_needing_ocr: list[int] = Field(default_factory=list)


class DocumentListResponse(BaseModel):
    """Paginated/full listing of stored documents."""

    documents: list[DocumentSummary]
    total: int


class HealthResponse(BaseModel):
    """Service health response."""

    status: str = "ok"
    app_name: str
    environment: str
    version: str


class DocumentDeleteResponse(BaseModel):
    """Response returned after deleting a document and its stored artifacts."""

    document_id: str
    deleted: bool = True
    deleted_files: int = 0


class OcrPreprocessingOptions(BaseModel):
    """Configurable OpenCV preprocessing parameters for Module 2 OCR."""

    grayscale: bool = True
    denoise: bool = True
    contrast_enhance: bool = True
    threshold: bool = True
    deskew: bool = True
    target_dpi: int = Field(default=250, ge=100, le=600)


class OcrRunRequest(BaseModel):
    """Request to run selective OCR on flagged pages or explicit pages/regions."""

    language: str | None = None
    page_numbers: list[int] | None = None
    force: bool = False
    confidence_threshold: float | None = Field(default=None, ge=0.0, le=100.0)
    preprocessing: OcrPreprocessingOptions = Field(default_factory=OcrPreprocessingOptions)


class OcrPageSummary(BaseModel):
    """Per-page OCR execution summary."""

    page_number: int
    ocr_status: OcrPageStatus
    blocks_added: int = 0
    uncertain_blocks: int = 0
    duplicate_blocks: int = 0
    average_confidence: float | None = None
    skipped_reason: str | None = None


class OcrRunResponse(BaseModel):
    """Response returned after executing selective OCR on a document."""

    document_id: str
    job_id: str
    engine: str
    engine_available: bool
    language: str
    processed_pages: list[int] = Field(default_factory=list)
    skipped_pages: list[int] = Field(default_factory=list)
    page_summaries: list[OcrPageSummary] = Field(default_factory=list)
    issues: list[ValidationIssue] = Field(default_factory=list)


class OcrUncertainRegion(BaseModel):
    """OCR block flagged for human review due to low confidence or duplicate overlap."""

    block_id: str
    page_number: int
    content: str | None
    original_content: str | None = None
    confidence: float
    uncertain: bool
    uncertainty_reasons: list[str] = Field(default_factory=list)
    duplicate_of_block_id: str | None = None
    review_status: OcrReviewStatus


class OcrReviewQueueResponse(BaseModel):
    """List of OCR blocks needing or having undergone review for a document."""

    document_id: str
    total_ocr_blocks: int
    uncertain_count: int
    items: list[OcrUncertainRegion] = Field(default_factory=list)


class OcrCorrectionRequest(BaseModel):
    """User correction or acceptance for an OCR-extracted block."""

    corrected_content: str | None = None
    review_status: OcrReviewStatus = OcrReviewStatus.CORRECTED
    corrected_by: str | None = None
    correction_note: str | None = None


class OcrCorrectionResponse(BaseModel):
    """Updated OCR block state after applying a user correction."""

    document_id: str
    block_id: str
    page_number: int
    content: str | None
    original_content: str | None = None
    review_status: OcrReviewStatus
