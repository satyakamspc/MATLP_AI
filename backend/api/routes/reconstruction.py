"""Module 7 REST API endpoints for Document Reconstruction, Validation Reports, and Export."""

from fastapi import APIRouter, BackgroundTasks, Depends, Query, Response

from backend.api.dependencies import get_current_user_id, get_reconstruction_pipeline
from backend.core.security_middleware import validate_identifier
from backend.orchestration.reconstruction_pipeline import ReconstructionPipeline
from backend.schemas.reconstruction import (
    ExportJob,
    ExportListResponse,
    ExportValidationReport,
    ReconstructionOptions,
    SupportedFormatsResponse,
)

router = APIRouter(prefix="/api/v1/reconstruction", tags=["reconstruction"])


@router.get("/formats", response_model=SupportedFormatsResponse)
def list_supported_formats(
    pipeline: ReconstructionPipeline = Depends(get_reconstruction_pipeline),
) -> SupportedFormatsResponse:
    """List supported export formats, reconstruction modes, policies, and local script fonts."""
    return pipeline.get_supported_formats()


@router.post("/documents/{document_id}/export", response_model=ExportJob)
def request_document_export(
    document_id: str,
    options: ReconstructionOptions,
    background_tasks: BackgroundTasks,
    user_id: str | None = Depends(get_current_user_id),
    pipeline: ReconstructionPipeline = Depends(get_reconstruction_pipeline),
) -> ExportJob:
    """Reconstruct and export a document as PDF, DOCX, or PPTX (synchronously or via background job)."""
    doc_id = validate_identifier(document_id, field_name="document_id")
    if options.run_in_background:
        job = pipeline.create_pending_job(doc_id, options, current_user_id=user_id)
        background_tasks.add_task(
            pipeline.export_document,
            doc_id,
            options,
            current_user_id=user_id,
            existing_job=job,
        )
        return job
    return pipeline.export_document(doc_id, options, current_user_id=user_id)


@router.get("/exports", response_model=ExportListResponse)
def list_exports(
    document_id: str | None = Query(default=None),
    user_id: str | None = Depends(get_current_user_id),
    pipeline: ReconstructionPipeline = Depends(get_reconstruction_pipeline),
) -> ExportListResponse:
    """List export jobs owned by the current user."""
    doc_id = validate_identifier(document_id, field_name="document_id") if document_id else None
    return pipeline.list_exports(current_user_id=user_id, document_id=doc_id)


@router.get("/jobs/{job_id}", response_model=ExportJob)
def get_export_job(
    job_id: str,
    user_id: str | None = Depends(get_current_user_id),
    pipeline: ReconstructionPipeline = Depends(get_reconstruction_pipeline),
) -> ExportJob:
    """Retrieve status and progress for an export job."""
    clean_job = validate_identifier(job_id, field_name="job_id")
    return pipeline.get_job(clean_job, current_user_id=user_id)


@router.get("/jobs/{job_id}/report", response_model=ExportValidationReport)
def get_export_validation_report(
    job_id: str,
    user_id: str | None = Depends(get_current_user_id),
    pipeline: ReconstructionPipeline = Depends(get_reconstruction_pipeline),
) -> ExportValidationReport:
    """Retrieve structural, glyph, overflow, and visual validation report for an export."""
    clean_job = validate_identifier(job_id, field_name="job_id")
    return pipeline.get_validation_report(clean_job, current_user_id=user_id)


@router.get("/jobs/{job_id}/download")
def download_export_artifact(
    job_id: str,
    inline: bool = Query(default=False),
    user_id: str | None = Depends(get_current_user_id),
    pipeline: ReconstructionPipeline = Depends(get_reconstruction_pipeline),
) -> Response:
    """Download or inline-preview a completed export file securely after validating ownership."""
    clean_job = validate_identifier(job_id, field_name="job_id")
    job, file_bytes = pipeline.download_export(clean_job, current_user_id=user_id)
    disposition = "inline" if inline else "attachment"
    return Response(
        content=file_bytes,
        media_type=job.mime_type,
        headers={
            "Content-Disposition": f'{disposition}; filename="{job.download_filename}"',
        },
    )


@router.post("/jobs/{job_id}/cancel", response_model=ExportJob)
def cancel_export_job(
    job_id: str,
    user_id: str | None = Depends(get_current_user_id),
    pipeline: ReconstructionPipeline = Depends(get_reconstruction_pipeline),
) -> ExportJob:
    """Cancel an in-progress or pending export job."""
    clean_job = validate_identifier(job_id, field_name="job_id")
    return pipeline.cancel_job(clean_job, current_user_id=user_id)


@router.delete("/jobs/{job_id}")
def delete_export_artifact(
    job_id: str,
    user_id: str | None = Depends(get_current_user_id),
    pipeline: ReconstructionPipeline = Depends(get_reconstruction_pipeline),
) -> dict[str, object]:
    """Delete an export artifact and job record owned by the current user."""
    clean_job = validate_identifier(job_id, field_name="job_id")
    return pipeline.delete_export(clean_job, current_user_id=user_id)
