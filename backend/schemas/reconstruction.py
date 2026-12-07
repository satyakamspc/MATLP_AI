"""Module 7 Document Reconstruction schemas: common IR, options, jobs, and validation."""

from datetime import datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field

from backend.schemas.common import BlockType, BoundingBox
from backend.schemas.document import Section, SourceReference, utc_now


class ExportFormat(StrEnum):
    """Supported downloadable document output formats."""

    PDF = "pdf"
    DOCX = "docx"
    PPTX = "pptx"


class ReconstructionMode(StrEnum):
    """Layout fidelity vs clean academic reflow mode."""

    LAYOUT_PRESERVING = "layout_preserving"
    CLEAN_ACADEMIC = "clean_academic"


class TranslationExportPolicy(StrEnum):
    """Policy governing how approved, unresolved, failed, and original blocks are exported."""

    APPROVED_ONLY = "approved_only"
    APPROVED_WITH_ORIGINAL_FALLBACK = "approved_with_original_fallback"
    ORIGINAL_ONLY = "original_only"
    BILINGUAL = "bilingual"


class ExportJobStatus(StrEnum):
    """Lifecycle states for reconstruction export jobs."""

    PENDING = "pending"
    VALIDATING = "validating"
    PROCESSING = "processing"
    COMPLETED = "completed"
    COMPLETED_WITH_WARNINGS = "completed_with_warnings"
    FAILED = "failed"
    CANCELLED = "cancelled"


class TextStyleSpec(BaseModel):
    """Normalized typography and alignment metadata for an element."""

    font_name: str = "Helvetica"
    font_size: float = Field(default=11.0, gt=0.0)
    is_bold: bool = False
    is_italic: bool = False
    is_underline: bool = False
    alignment: str = "left"
    text_color: str | None = None


class ReconstructedTable(BaseModel):
    """Normalized tabular grid ready for PDF/DOCX/PPTX rendering."""

    rows: list[list[str]] = Field(default_factory=list)
    row_count: int = 0
    col_count: int = 0
    header_row: list[str] | None = None


class ReconstructedElement(BaseModel):
    """Format-independent unit preserving block provenance, translation mapping, and styling."""

    element_id: str
    original_block_id: str
    translation_id: str | None = None
    source_reference: SourceReference
    page_number: int = Field(..., ge=1)
    reading_order: int = Field(..., ge=0)
    block_type: BlockType
    section_id: str | None = None
    section_title: str | None = None
    heading_level: int = Field(default=1, ge=1, le=6)
    original_text: str | None = None
    translated_text: str | None = None
    rendered_text: str | None = None
    translation_status: str = "original"
    is_translated: bool = False
    fallback_to_original: bool = False
    unresolved_reason: str | None = None
    style: TextStyleSpec = Field(default_factory=TextStyleSpec)
    bounding_box: BoundingBox | None = None
    table: ReconstructedTable | None = None
    asset_id: str | None = None
    asset_storage_key: str | None = None
    caption_for_block_id: str | None = None
    hyperlinks: list[str] = Field(default_factory=list)
    footnotes: list[str] = Field(default_factory=list)


class ReconstructedPage(BaseModel):
    """Single page or slide inside the format-independent reconstruction IR."""

    page_number: int = Field(..., ge=1)
    width: float = Field(..., gt=0.0)
    height: float = Field(..., gt=0.0)
    elements: list[ReconstructedElement] = Field(default_factory=list)


class ReconstructedDocumentModel(BaseModel):
    """Format-independent representation handed to PDF, DOCX, and PPTX reconstructors."""

    document_id: str
    title: str | None = None
    author: str | None = None
    source_format: str
    target_language: str | None = None
    policy: TranslationExportPolicy
    mode: ReconstructionMode
    pages: list[ReconstructedPage] = Field(default_factory=list)
    sections: list[Section] = Field(default_factory=list)
    unresolved_blocks: list[dict[str, Any]] = Field(default_factory=list)
    glossary_notes: list[dict[str, str]] = Field(default_factory=list)


class ReconstructionOptions(BaseModel):
    """User-configurable export and reconstruction options."""

    output_format: ExportFormat = ExportFormat.PDF
    mode: ReconstructionMode = ReconstructionMode.LAYOUT_PRESERVING
    translation_policy: TranslationExportPolicy = TranslationExportPolicy.APPROVED_WITH_ORIGINAL_FALLBACK
    target_language: str | None = None
    translation_ids: list[str] | None = None
    page_numbers: list[int] | None = None
    section_ids: list[str] | None = None
    include_images: bool = True
    include_captions: bool = True
    include_source_references: bool = False
    include_export_report: bool = True
    preserve_dimensions: bool = True
    include_glossary: bool = False
    run_visual_comparison: bool = False
    render_dpi: int = Field(default=120, ge=72, le=300)
    run_in_background: bool = False
    font_overrides: dict[str, str] = Field(default_factory=dict)


class ExportWarning(BaseModel):
    """Structured warning or diagnostic emitted during reconstruction or validation."""

    code: str
    message: str
    severity: str = "warning"
    page_number: int | None = None
    block_id: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)


class VisualComparisonMetric(BaseModel):
    """Per-page visual regression diagnostic between source and reconstructed rendering."""

    page_number: int
    mean_pixel_diff: float
    source_ink_ratio: float
    reconstructed_ink_ratio: float
    warnings: list[str] = Field(default_factory=list)


class ExportValidationReport(BaseModel):
    """Post-generation structural, glyph, layout, and optional visual validation report."""

    is_valid: bool
    has_warnings: bool = False
    output_format: ExportFormat
    file_size_bytes: int = 0
    expected_pages: int = 0
    actual_pages: int = 0
    expected_text_blocks: int = 0
    represented_text_blocks: int = 0
    expected_tables: int = 0
    actual_tables: int = 0
    expected_images: int = 0
    actual_images: int = 0
    target_language_present: bool = False
    missing_glyph_count: int = 0
    overflow_count: int = 0
    overlap_count: int = 0
    out_of_bounds_count: int = 0
    warnings: list[ExportWarning] = Field(default_factory=list)
    visual_comparisons: list[VisualComparisonMetric] = Field(default_factory=list)


class ExportJob(BaseModel):
    """Persistent export job record (never exposes raw server filesystem paths)."""

    job_id: str
    user_id: str | None = None
    document_id: str
    translation_ids: list[str] = Field(default_factory=list)
    output_format: ExportFormat
    mode: ReconstructionMode
    translation_policy: TranslationExportPolicy
    target_language: str | None = None
    selected_pages: list[int] | None = None
    selected_sections: list[str] | None = None
    status: ExportJobStatus = ExportJobStatus.PENDING
    progress_percent: int = Field(default=0, ge=0, le=100)
    artifact_id: str | None = None
    download_filename: str = "export.pdf"
    mime_type: str = "application/pdf"
    file_size_bytes: int | None = None
    validation_report: ExportValidationReport | None = None
    warnings: list[ExportWarning] = Field(default_factory=list)
    error_message: str | None = None
    created_at: datetime = Field(default_factory=utc_now)
    started_at: datetime | None = None
    completed_at: datetime | None = None
    cancelled_at: datetime | None = None


class ExportListResponse(BaseModel):
    """List of export jobs owned by the current user."""

    exports: list[ExportJob] = Field(default_factory=list)
    total: int = 0


class SupportedFormatsResponse(BaseModel):
    """Capabilities, formats, modes, policies, and locally discovered fonts."""

    formats: list[str]
    modes: list[str]
    translation_policies: list[str]
    available_script_fonts: dict[str, dict[str, Any]]
