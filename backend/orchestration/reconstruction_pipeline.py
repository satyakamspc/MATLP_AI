"""Orchestration workflow for Module 7 Document Reconstruction and Export."""

from backend.schemas.reconstruction import (
    ExportJob,
    ExportListResponse,
    ExportValidationReport,
    ReconstructionOptions,
    SupportedFormatsResponse,
)
from backend.services.reconstruction.service import ReconstructionService


class ReconstructionPipeline:
    """Coordinates document model resolution, rendering, validation, and export job lifecycle."""

    def __init__(self, *, reconstruction_service: ReconstructionService) -> None:
        self.reconstruction_service = reconstruction_service

    def get_supported_formats(self) -> SupportedFormatsResponse:
        return self.reconstruction_service.get_supported_formats()

    def create_pending_job(
        self,
        document_id: str,
        options: ReconstructionOptions,
        *,
        current_user_id: str | None = None,
    ) -> ExportJob:
        return self.reconstruction_service.create_pending_job(
            document_id, options, current_user_id=current_user_id
        )

    def export_document(
        self,
        document_id: str,
        options: ReconstructionOptions,
        *,
        current_user_id: str | None = None,
        existing_job: ExportJob | None = None,
    ) -> ExportJob:
        return self.reconstruction_service.export_document(
            document_id,
            options,
            current_user_id=current_user_id,
            existing_job=existing_job,
        )

    def get_job(self, job_id: str, *, current_user_id: str | None = None) -> ExportJob:
        return self.reconstruction_service.get_job(job_id, current_user_id=current_user_id)

    def get_validation_report(
        self,
        job_id: str,
        *,
        current_user_id: str | None = None,
    ) -> ExportValidationReport:
        return self.reconstruction_service.get_validation_report(job_id, current_user_id=current_user_id)

    def list_exports(
        self,
        *,
        current_user_id: str | None = None,
        document_id: str | None = None,
    ) -> ExportListResponse:
        return self.reconstruction_service.list_exports(
            current_user_id=current_user_id, document_id=document_id
        )

    def download_export(self, job_id: str, *, current_user_id: str | None = None) -> tuple[ExportJob, bytes]:
        return self.reconstruction_service.download_export(job_id, current_user_id=current_user_id)

    def cancel_job(self, job_id: str, *, current_user_id: str | None = None) -> ExportJob:
        return self.reconstruction_service.cancel_job(job_id, current_user_id=current_user_id)

    def delete_export(self, job_id: str, *, current_user_id: str | None = None) -> dict[str, object]:
        return self.reconstruction_service.delete_export(job_id, current_user_id=current_user_id)
