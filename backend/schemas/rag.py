"""Module 5 Multilingual RAG schemas for indexing, chunking, and hybrid retrieval."""

from datetime import datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field

from backend.schemas.common import BoundingBox
from backend.schemas.document import SourceReference, utc_now


class IndexStatus(StrEnum):
    """Lifecycle status of a document's vector index."""

    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"
    NEEDS_REINDEX = "needs_reindex"


class ContentProvenance(StrEnum):
    """Origin/state of indexed or cited text content."""

    ORIGINAL = "original"
    OCR_RAW = "ocr_raw"
    OCR_CORRECTED = "ocr_corrected"
    TRANSLATED = "translated"
    GLOSSARY = "glossary"


class RagChunk(BaseModel):
    """Structure-aware semantic chunk preserving full source traceability."""

    chunk_id: str
    document_id: str
    owner_id: str | None = None
    source_block_id: str
    linked_block_ids: list[str] = Field(default_factory=list)
    original_language: str = "en"
    content_language: str = "en"
    translation_id: str | None = None
    section_id: str | None = None
    section_title: str | None = None
    section_path: list[str] = Field(default_factory=list)
    page_number: int = Field(..., ge=1)
    block_type: str
    bounding_box: BoundingBox | None = None
    provenance: ContentProvenance = ContentProvenance.ORIGINAL
    text: str
    chunk_index: int = 0
    total_chunks_for_block: int = 1
    embedding_model: str
    index_version: str
    indexed_at: datetime = Field(default_factory=utc_now)


class DocumentIndexRecord(BaseModel):
    """Persisted indexing lifecycle and fingerprint record for a document."""

    document_id: str
    owner_id: str | None = None
    status: IndexStatus = IndexStatus.PENDING
    chunk_count: int = 0
    glossary_chunk_count: int = 0
    embedding_model: str
    embedding_dimension: int | None = None
    chunk_max_chars: int = 900
    chunk_overlap_chars: int = 150
    source_fingerprint: str = ""
    index_version: str = "idx_v1"
    languages_indexed: list[str] = Field(default_factory=list)
    error_message: str | None = None
    last_indexed_at: datetime | None = None
    updated_at: datetime = Field(default_factory=utc_now)


class RetrievalResultItem(BaseModel):
    """Single ranked retrieval hit with scores, provenance, and SourceReference."""

    chunk_id: str
    text: str
    relevance_score: float = Field(..., ge=0.0, le=1.0)
    semantic_score: float = Field(default=0.0, ge=0.0, le=1.0)
    keyword_score: float = Field(default=0.0, ge=0.0, le=1.0)
    source_document_id: str
    source_block_id: str
    linked_block_ids: list[str] = Field(default_factory=list)
    page_number: int = Field(..., ge=1)
    section_id: str | None = None
    section_title: str | None = None
    section_path: list[str] = Field(default_factory=list)
    content_language: str
    original_language: str
    provenance: ContentProvenance
    translation_id: str | None = None
    bounding_box: BoundingBox | None = None
    source_reference: SourceReference


class RagIndexRequest(BaseModel):
    """Options for indexing or re-indexing a document."""

    source_language: str = "en"
    include_translations: bool = True
    include_glossary: bool = True
    apply_privacy_masking: bool = False
    chunk_max_chars: int | None = Field(default=None, ge=200, le=4000)
    chunk_overlap_chars: int | None = Field(default=None, ge=0, le=1000)


class RagIndexResponse(BaseModel):
    """Result returned after indexing or re-indexing a document."""

    record: DocumentIndexRecord
    chunks_created: int = 0


class RagSearchRequest(BaseModel):
    """Hybrid semantic + keyword retrieval query."""

    query: str = Field(..., min_length=1)
    document_id: str | None = None
    document_ids: list[str] | None = None
    question_language: str = "auto"
    preferred_answer_language: str | None = None
    subject: str | None = None
    section_id: str | None = None
    content_language: str | None = None
    top_k: int = Field(default=5, ge=1, le=25)
    min_score: float = Field(default=0.10, ge=0.0, le=1.0)
    semantic_weight: float = Field(default=0.75, ge=0.0, le=1.0)
    keyword_weight: float = Field(default=0.25, ge=0.0, le=1.0)


class RagSearchResponse(BaseModel):
    """Ranked retrieval response with provenance and filter metadata."""

    query: str
    detected_question_language: str
    total_hits: int
    results: list[RetrievalResultItem] = Field(default_factory=list)


class RagChunksResponse(BaseModel):
    """Indexed chunks stored for a document."""

    document_id: str
    total: int
    chunks: list[RagChunk] = Field(default_factory=list)


class RagDiagnosticsResponse(BaseModel):
    """Diagnostic health and capability report for the local RAG subsystem."""

    record: DocumentIndexRecord | None = None
    embedding_model: str
    embedding_available: bool
    embedding_capability: dict[str, Any] = Field(default_factory=dict)
    chroma_collection: str
    stored_chunk_count: int = 0
    needs_reindex: bool = False
    stale_reason: str | None = None
