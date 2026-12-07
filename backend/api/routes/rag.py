"""Module 5 REST API endpoints for RAG indexing, retrieval, diagnostics, and lifecycle."""

from typing import Any

from fastapi import APIRouter, Body, Depends

from backend.api.dependencies import get_current_user_id, get_rag_pipeline
from backend.core.security_middleware import validate_identifier
from backend.orchestration.rag_pipeline import RagPipeline
from backend.schemas.rag import (
    DocumentIndexRecord,
    RagChunksResponse,
    RagDiagnosticsResponse,
    RagIndexRequest,
    RagIndexResponse,
    RagSearchRequest,
    RagSearchResponse,
)

router = APIRouter(prefix="/api/v1/rag", tags=["rag"])


@router.post("/documents/{document_id}/index", response_model=RagIndexResponse)
def index_document(
    document_id: str,
    request: RagIndexRequest | None = Body(default=None),
    user_id: str | None = Depends(get_current_user_id),
    pipeline: RagPipeline = Depends(get_rag_pipeline),
) -> RagIndexResponse:
    """Index a document's blocks, OCR corrections, translations, and glossary into ChromaDB."""
    doc_id = validate_identifier(document_id, field_name="document_id")
    return pipeline.index_document(doc_id, request, current_user_id=user_id)


@router.post("/documents/{document_id}/reindex", response_model=RagIndexResponse)
def reindex_document(
    document_id: str,
    request: RagIndexRequest | None = Body(default=None),
    user_id: str | None = Depends(get_current_user_id),
    pipeline: RagPipeline = Depends(get_rag_pipeline),
) -> RagIndexResponse:
    """Rebuild a document's vector index, replacing all prior chunks cleanly."""
    doc_id = validate_identifier(document_id, field_name="document_id")
    return pipeline.reindex_document(doc_id, request, current_user_id=user_id)


@router.get("/documents/{document_id}/status", response_model=DocumentIndexRecord)
def get_index_status(
    document_id: str,
    user_id: str | None = Depends(get_current_user_id),
    pipeline: RagPipeline = Depends(get_rag_pipeline),
) -> DocumentIndexRecord:
    """Get indexing status and automatic staleness/needs_reindex check."""
    doc_id = validate_identifier(document_id, field_name="document_id")
    return pipeline.get_status(doc_id, current_user_id=user_id)


@router.get("/documents/{document_id}/diagnostics", response_model=RagDiagnosticsResponse)
def get_index_diagnostics(
    document_id: str,
    user_id: str | None = Depends(get_current_user_id),
    pipeline: RagPipeline = Depends(get_rag_pipeline),
) -> RagDiagnosticsResponse:
    """Inspect embedding capabilities, ChromaDB chunk count, and re-index diagnostics."""
    doc_id = validate_identifier(document_id, field_name="document_id")
    return pipeline.get_diagnostics(doc_id, current_user_id=user_id)


@router.get("/documents/{document_id}/chunks", response_model=RagChunksResponse)
def get_indexed_chunks(
    document_id: str,
    user_id: str | None = Depends(get_current_user_id),
    pipeline: RagPipeline = Depends(get_rag_pipeline),
) -> RagChunksResponse:
    """Retrieve stored RagChunk metadata and excerpts for a document."""
    doc_id = validate_identifier(document_id, field_name="document_id")
    return pipeline.get_chunks(doc_id, current_user_id=user_id)


@router.delete("/documents/{document_id}")
def delete_document_index(
    document_id: str,
    user_id: str | None = Depends(get_current_user_id),
    pipeline: RagPipeline = Depends(get_rag_pipeline),
) -> dict[str, Any]:
    """Delete a document's indexed vectors and chunk metadata."""
    doc_id = validate_identifier(document_id, field_name="document_id")
    return pipeline.delete_index(doc_id, current_user_id=user_id)


@router.post("/search", response_model=RagSearchResponse)
def search_documents(
    request: RagSearchRequest,
    user_id: str | None = Depends(get_current_user_id),
    pipeline: RagPipeline = Depends(get_rag_pipeline),
) -> RagSearchResponse:
    """Run hybrid semantic + keyword retrieval across authorized documents."""
    return pipeline.search(request, current_user_id=user_id)
