"""Orchestration workflow for Module 5 document indexing and hybrid RAG retrieval."""

from typing import Any

from backend.schemas.rag import (
    DocumentIndexRecord,
    RagChunksResponse,
    RagDiagnosticsResponse,
    RagIndexRequest,
    RagIndexResponse,
    RagSearchRequest,
    RagSearchResponse,
)
from backend.services.rag.service import RagService


class RagPipeline:
    """Coordinates document RAG indexing, re-indexing, deletion, and hybrid retrieval."""

    def __init__(self, *, rag_service: RagService) -> None:
        self.rag_service = rag_service

    def index_document(
        self,
        document_id: str,
        request: RagIndexRequest | None = None,
        *,
        current_user_id: str | None = None,
    ) -> RagIndexResponse:
        return self.rag_service.index_document(
            document_id,
            request,
            current_user_id=current_user_id,
            force_reindex=False,
        )

    def reindex_document(
        self,
        document_id: str,
        request: RagIndexRequest | None = None,
        *,
        current_user_id: str | None = None,
    ) -> RagIndexResponse:
        return self.rag_service.index_document(
            document_id,
            request,
            current_user_id=current_user_id,
            force_reindex=True,
        )

    def get_status(self, document_id: str, *, current_user_id: str | None = None) -> DocumentIndexRecord:
        return self.rag_service.get_status(document_id, current_user_id=current_user_id)

    def get_diagnostics(self, document_id: str, *, current_user_id: str | None = None) -> RagDiagnosticsResponse:
        return self.rag_service.get_diagnostics(document_id, current_user_id=current_user_id)

    def get_chunks(self, document_id: str, *, current_user_id: str | None = None) -> RagChunksResponse:
        return self.rag_service.get_chunks(document_id, current_user_id=current_user_id)

    def delete_index(self, document_id: str, *, current_user_id: str | None = None) -> dict[str, Any]:
        return self.rag_service.delete_index(document_id, current_user_id=current_user_id)

    def search(self, request: RagSearchRequest, *, current_user_id: str | None = None) -> RagSearchResponse:
        return self.rag_service.search(request, current_user_id=current_user_id)
