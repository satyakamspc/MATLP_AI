"""Academic Glossary schemas for consistent domain terminology translation."""

from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, Field

from backend.schemas.document import utc_now


class GlossaryConflictPolicy(StrEnum):
    """Policy when importing or creating an entry matching an existing term/language/subject key."""

    ERROR = "error"
    OVERWRITE = "overwrite"
    SKIP = "skip"


class GlossaryEntry(BaseModel):
    """Managed academic terminology entry."""

    glossary_entry_id: str
    owner_id: str | None = None
    term: str = Field(..., min_length=1)
    source_language: str = Field(..., min_length=2)
    target_language: str = Field(..., min_length=2)
    translated_term: str = Field(..., min_length=1)
    subject: str = Field(default="general")
    definition: str | None = None
    example: str | None = None
    preferred_translation: str = Field(..., min_length=1)
    alternatives: list[str] = Field(default_factory=list)
    version: int = Field(default=1, ge=1)
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)


class GlossaryCreateRequest(BaseModel):
    """Request to add a glossary term."""

    term: str = Field(..., min_length=1)
    source_language: str = Field(..., min_length=2)
    target_language: str = Field(..., min_length=2)
    translated_term: str = Field(..., min_length=1)
    subject: str = Field(default="general")
    definition: str | None = None
    example: str | None = None
    preferred_translation: str | None = None
    alternatives: list[str] = Field(default_factory=list)
    conflict_policy: GlossaryConflictPolicy = GlossaryConflictPolicy.ERROR


class GlossaryUpdateRequest(BaseModel):
    """Request to update an existing glossary entry."""

    translated_term: str | None = None
    subject: str | None = None
    definition: str | None = None
    example: str | None = None
    preferred_translation: str | None = None
    alternatives: list[str] | None = None


class GlossaryListResponse(BaseModel):
    """Paginated/filtered list of glossary entries."""

    entries: list[GlossaryEntry] = Field(default_factory=list)
    total: int = 0
    glossary_version: str


class GlossaryImportRequest(BaseModel):
    """Bulk import payload for glossary entries."""

    entries: list[GlossaryCreateRequest] = Field(..., min_length=1)
    conflict_policy: GlossaryConflictPolicy = GlossaryConflictPolicy.OVERWRITE


class GlossaryImportResponse(BaseModel):
    """Summary of a bulk glossary import operation."""

    created: int = 0
    updated: int = 0
    skipped: int = 0
    glossary_version: str
    entries: list[GlossaryEntry] = Field(default_factory=list)


class GlossaryExportResponse(BaseModel):
    """Structured glossary export payload."""

    exported_at: datetime = Field(default_factory=utc_now)
    glossary_version: str
    total: int
    entries: list[GlossaryEntry] = Field(default_factory=list)


class GlossaryGenerateRequest(BaseModel):
    """Request to extract domain terminology and identify subject via IBM Granite / Groq fallback."""

    source_language: str = Field(default="en", min_length=2)
    target_language: str = Field(default="hi", min_length=2)
    max_terms: int = Field(default=6, ge=1, le=20)
    subject_hint: str | None = None
    save_to_glossary: bool = True
    provider: str | None = None


class GlossaryGenerateResponse(BaseModel):
    """Generated terminology entries, identified academic subject, and provider attribution."""

    document_id: str
    subject_identified: str
    entries: list[GlossaryEntry] = Field(default_factory=list)
    saved_count: int = 0
    provider: str
    model_id: str
    fallback_triggered: bool = False
    fallback_reason: str | None = None
