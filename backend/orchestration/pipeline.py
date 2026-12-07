"""Modular monolith orchestration layer for document ingestion and future stages."""

from backend.services.document_processing.service import (
    DocumentProcessingService,
    ProcessedDocumentOutcome,
)


class DocumentPipeline:
    """Coordinates processing modules; currently executes Module 1 (Document Processing)."""

    def __init__(self, *, document_service: DocumentProcessingService) -> None:
        self.document_service = document_service

    def ingest_document(
        self,
        *,
        filename: str | None,
        content_type: str | None,
        data: bytes,
        owner_id: str | None = None,
    ) -> ProcessedDocumentOutcome:
        """Run Module 1 document validation, extraction, normalization, and persistence."""
        return self.document_service.process_upload(
            filename=filename,
            content_type=content_type,
            data=data,
            owner_id=owner_id,
        )
