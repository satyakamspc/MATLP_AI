"""Common enums, coordinate primitives, and relationship types."""

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field, model_validator


class DocumentFormat(StrEnum):
    """Supported or planned academic document formats."""

    PDF = "pdf"
    DOCX = "docx"
    PPTX = "pptx"


class BlockType(StrEnum):
    """Semantic role of an extracted content block on a page."""

    HEADING = "heading"
    PARAGRAPH = "paragraph"
    LIST_ITEM = "list_item"
    IMAGE = "image"
    CAPTION = "caption"
    TABLE = "table"
    EQUATION = "equation"
    SPEAKER_NOTES = "speaker_notes"
    HEADER = "header"
    FOOTER = "footer"
    UNKNOWN = "unknown"


class AssetType(StrEnum):
    """Binary or derived artifacts stored alongside a document."""

    ORIGINAL_DOCUMENT = "original_document"
    IMAGE = "image"
    DIAGRAM = "diagram"
    EQUATION_REGION = "equation_region"
    OCR_PREPROCESSED = "ocr_preprocessed"
    NORMALIZED_JSON = "normalized_json"


class RelationshipType(StrEnum):
    """Typed structural and semantic links between content blocks."""

    CAPTION_FOR = "caption_for"
    DESCRIBED_BY = "described_by"
    BELONGS_TO_SECTION = "belongs_to_section"
    REFERENCES = "references"
    EXPLAINS = "explains"
    FOLLOWS = "follows"
    PRECEDES = "precedes"


class JobStatus(StrEnum):
    """Execution status for document processing and voice pipeline jobs."""

    PENDING = "pending"
    VALIDATING = "validating"
    PROCESSING = "processing"
    TRANSCRIBING = "transcribing"
    AWAITING_CONFIRMATION = "awaiting_confirmation"
    GENERATING_ANSWER = "generating_answer"
    SYNTHESIZING_AUDIO = "synthesizing_audio"
    COMPLETED = "completed"
    COMPLETED_WITH_WARNINGS = "completed_with_warnings"
    FAILED = "failed"
    CANCELLED = "cancelled"


class ValidationSeverity(StrEnum):
    """Severity level for extraction validation findings."""

    INFO = "info"
    WARNING = "warning"
    ERROR = "error"


class OcrReviewStatus(StrEnum):
    """Review lifecycle status for OCR-extracted blocks."""

    NOT_NEEDED = "not_needed"
    PENDING_REVIEW = "pending_review"
    ACCEPTED = "accepted"
    CORRECTED = "corrected"


class OcrPageStatus(StrEnum):
    """OCR processing status for an individual document page."""

    NOT_NEEDED = "not_needed"
    PENDING = "pending"
    COMPLETED = "completed"
    COMPLETED_WITH_UNCERTAINTIES = "completed_with_uncertainties"
    ENGINE_UNAVAILABLE = "engine_unavailable"
    FAILED = "failed"


class BoundingBox(BaseModel):
    """Axis-aligned bounding box in top-left origin PDF points, with optional normalized [0, 1] bounds."""

    x0: float = Field(..., description="Left X coordinate in page points")
    y0: float = Field(..., description="Top Y coordinate in page points")
    x1: float = Field(..., description="Right X coordinate in page points")
    y1: float = Field(..., description="Bottom Y coordinate in page points")
    coordinate_space: str = Field(default="pdf_points_top_left")
    normalized_x0: float | None = Field(default=None, ge=0.0, le=1.0)
    normalized_y0: float | None = Field(default=None, ge=0.0, le=1.0)
    normalized_x1: float | None = Field(default=None, ge=0.0, le=1.0)
    normalized_y1: float | None = Field(default=None, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _validate_bounds(self) -> "BoundingBox":
        if self.x1 < self.x0:
            raise ValueError(f"x1 ({self.x1}) must be >= x0 ({self.x0})")
        if self.y1 < self.y0:
            raise ValueError(f"y1 ({self.y1}) must be >= y0 ({self.y0})")
        return self

    @property
    def width(self) -> float:
        return max(0.0, self.x1 - self.x0)

    @property
    def height(self) -> float:
        return max(0.0, self.y1 - self.y0)

    @property
    def center_x(self) -> float:
        return (self.x0 + self.x1) / 2.0

    @property
    def center_y(self) -> float:
        return (self.y0 + self.y1) / 2.0

    @property
    def area(self) -> float:
        return self.width * self.height

    @classmethod
    def from_page_coords(
        cls,
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        page_width: float,
        page_height: float,
    ) -> "BoundingBox":
        """Create a BoundingBox clamped to page dimensions with normalized [0, 1] coordinates."""
        cx0 = max(0.0, min(x0, page_width))
        cy0 = max(0.0, min(y0, page_height))
        cx1 = max(cx0, min(x1, page_width))
        cy1 = max(cy0, min(y1, page_height))
        return cls(
            x0=round(cx0, 3),
            y0=round(cy0, 3),
            x1=round(cx1, 3),
            y1=round(cy1, 3),
            normalized_x0=round(cx0 / page_width, 5) if page_width > 0 else 0.0,
            normalized_y0=round(cy0 / page_height, 5) if page_height > 0 else 0.0,
            normalized_x1=round(cx1 / page_width, 5) if page_width > 0 else 0.0,
            normalized_y1=round(cy1 / page_height, 5) if page_height > 0 else 0.0,
        )


class PhysicalPosition(BaseModel):
    """Physical layout coordinates and raw extractor position metadata."""

    page_number: int = Field(..., ge=1)
    x0: float
    y0: float
    x1: float
    y1: float
    column_index: int = Field(default=0, ge=0)
    raw_index: int = Field(default=0, ge=0)
    is_full_width: bool = Field(default=False)


class BlockRelationship(BaseModel):
    """Directed relationship from one content block to another."""

    target_block_id: str
    relationship_type: RelationshipType
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    metadata: dict[str, Any] = Field(default_factory=dict)
