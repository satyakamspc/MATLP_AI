"""Module 1 document upload and normalized content retrieval endpoints with strict ownership."""

from fastapi import APIRouter, Depends, File, Query, Response, UploadFile, status

from backend.api.dependencies import (
    get_current_user_id,
    get_document_service,
    get_is_admin,
    get_pipeline,
    get_rag_service,
    get_reconstruction_service,
    rate_limit_upload_dep,
)
from backend.core.security_middleware import validate_identifier
from backend.orchestration.pipeline import DocumentPipeline
from backend.schemas.api import (
    DocumentDeleteResponse,
    DocumentListResponse,
    DocumentUploadResponse,
)
from backend.schemas.document import Document, Page, ProcessingJob
from backend.services.document_processing.service import DocumentProcessingService
from backend.services.rag.service import RagService
from backend.services.reconstruction.service import ReconstructionService

router = APIRouter(prefix="/api/v1/documents", tags=["documents"])


@router.post(
    "/upload",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(rate_limit_upload_dep)],
)
async def upload_document(
    file: UploadFile = File(...),
    deduplicate: bool = Query(default=False),
    user_id: str | None = Depends(get_current_user_id),
    pipeline: DocumentPipeline = Depends(get_pipeline),
) -> DocumentUploadResponse:
    """Upload a PDF/DOCX/PPTX academic document, extract structured content, and persist atomically."""
    data = await file.read()
    outcome = pipeline.document_service.process_upload(
        filename=file.filename,
        content_type=file.content_type,
        data=data,
        owner_id=user_id,
        deduplicate=deduplicate,
    )
    doc = outcome.document
    assert doc.validation_report is not None
    return DocumentUploadResponse(
        document_id=doc.document_id,
        job_id=outcome.job.job_id,
        filename=doc.filename,
        file_format=doc.file_format,
        page_count=doc.page_count,
        processing_status=doc.processing_status,
        validation_report=doc.validation_report,
        document=doc,
    )


@router.get("", response_model=DocumentListResponse)
def list_documents(
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    user_id: str | None = Depends(get_current_user_id),
    service: DocumentProcessingService = Depends(get_document_service),
) -> DocumentListResponse:
    """List documents owned by the authenticated user (paginated)."""
    summaries = service.list_documents(owner_id=user_id, limit=limit, offset=offset)
    return DocumentListResponse(documents=summaries, total=len(summaries))


@router.get("/{document_id}", response_model=Document)
def get_document(
    document_id: str,
    user_id: str | None = Depends(get_current_user_id),
    is_admin: bool = Depends(get_is_admin),
    service: DocumentProcessingService = Depends(get_document_service),
) -> Document:
    """Retrieve the complete normalized Document JSON after enforcing owner authorization."""
    doc_id = validate_identifier(document_id, field_name="document_id")
    return service.get_document(
        doc_id,
        current_user_id=user_id,
        check_owner=True,
        is_admin=is_admin,
    )


@router.get("/{document_id}/pages/{page_number}", response_model=Page)
def get_document_page(
    document_id: str,
    page_number: int,
    user_id: str | None = Depends(get_current_user_id),
    is_admin: bool = Depends(get_is_admin),
    service: DocumentProcessingService = Depends(get_document_service),
) -> Page:
    """Retrieve a single 1-indexed page with ordered heterogeneous blocks after ownership check."""
    doc_id = validate_identifier(document_id, field_name="document_id")
    return service.get_page(
        doc_id,
        page_number,
        current_user_id=user_id,
        check_owner=True,
        is_admin=is_admin,
    )


@router.get("/{document_id}/assets/{asset_id}")
def get_document_asset(
    document_id: str,
    asset_id: str,
    user_id: str | None = Depends(get_current_user_id),
    is_admin: bool = Depends(get_is_admin),
    service: DocumentProcessingService = Depends(get_document_service),
) -> Response:
    """Serve an extracted image/equation asset after enforcing document ownership."""
    doc_id = validate_identifier(document_id, field_name="document_id")
    clean_asset = validate_identifier(asset_id, field_name="asset_id")
    asset, payload = service.get_asset_with_bytes(
        doc_id,
        clean_asset,
        current_user_id=user_id,
        check_owner=True,
        is_admin=is_admin,
    )
    return Response(content=payload, media_type=asset.mime_type)


@router.get("/{document_id}/job", response_model=ProcessingJob)
def get_document_job(
    document_id: str,
    user_id: str | None = Depends(get_current_user_id),
    is_admin: bool = Depends(get_is_admin),
    service: DocumentProcessingService = Depends(get_document_service),
) -> ProcessingJob:
    """Retrieve processing job status after enforcing document ownership."""
    doc_id = validate_identifier(document_id, field_name="document_id")
    return service.get_job(
        doc_id,
        current_user_id=user_id,
        check_owner=True,
        is_admin=is_admin,
    )


@router.delete("/{document_id}", response_model=DocumentDeleteResponse)
def delete_document(
    document_id: str,
    user_id: str | None = Depends(get_current_user_id),
    is_admin: bool = Depends(get_is_admin),
    service: DocumentProcessingService = Depends(get_document_service),
    rag_service: RagService = Depends(get_rag_service),
    reconstruction_service: ReconstructionService = Depends(get_reconstruction_service),
) -> DocumentDeleteResponse:
    """Safely delete a document, its DB graph, ChromaDB vectors, export files, and stored assets."""
    doc_id = validate_identifier(document_id, field_name="document_id")
    doc = service.get_document(
        doc_id,
        current_user_id=user_id,
        check_owner=True,
        is_admin=is_admin,
    )
    # Clean up ChromaDB chunks and stored export files before DB cascade removes export job rows
    rag_service.vector_store.delete_document_chunks(document_id=doc_id, owner_id=doc.owner_id)
    deleted_export_files = 0
    for exp in reconstruction_service.list_exports(current_user_id=doc.owner_id, document_id=doc_id).exports:
        deleted_export_files += reconstruction_service.storage.delete_prefix(f"exports/{exp.job_id}")
    deleted_files = service.delete_document(
        doc_id,
        current_user_id=user_id,
        check_owner=True,
        is_admin=is_admin,
    )
    return DocumentDeleteResponse(
        document_id=doc_id,
        deleted=True,
        deleted_files=deleted_files + deleted_export_files,
    )
