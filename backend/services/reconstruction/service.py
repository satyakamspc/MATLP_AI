"""Module 7 Document Reconstruction & Export Job Service."""

from pathlib import Path
from uuid import uuid4

from backend.core.config import Settings
from backend.core.exceptions import AuthorizationError, ResourceNotFoundError, ValidationError
from backend.core.logging import get_logger
from backend.db.session import DatabaseManager, get_database_manager
from backend.repositories.helpers import ensure_legacy_owner_if_allowed
from backend.repositories.reconstruction_voice_repo import ExportJobRepository
from backend.schemas.document import Document, utc_now
from backend.schemas.reconstruction import (
    ExportFormat,
    ExportJob,
    ExportJobStatus,
    ExportListResponse,
    ExportValidationReport,
    ReconstructionMode,
    ReconstructionOptions,
    SupportedFormatsResponse,
    TranslationExportPolicy,
)
from backend.services.auth.authorization import assert_resource_access
from backend.services.document_processing.service import DocumentProcessingService
from backend.services.reconstruction.docx_reconstructor import DocxReconstructor
from backend.services.reconstruction.font_registry import FontRegistry
from backend.services.reconstruction.model_builder import ReconstructionModelBuilder
from backend.services.reconstruction.pdf_reconstructor import PdfReconstructor, ReconstructResult
from backend.services.reconstruction.pptx_reconstructor import PptxReconstructor
from backend.services.reconstruction.validator import ExportValidator
from backend.services.translation.glossary_service import GlossaryService
from backend.services.translation.service import TranslationService
from backend.storage.base import StorageBackend

logger = get_logger(__name__)

_EXPORT_MIME = {
    ExportFormat.PDF: "application/pdf",
    ExportFormat.DOCX: "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ExportFormat.PPTX: "application/vnd.openxmlformats-officedocument.presentationml.presentation",
}


class ReconstructionService:
    """Coordinates IR assembly, PDF/DOCX/PPTX rendering, validation, export jobs, and safe downloads."""

    def __init__(
        self,
        *,
        settings: Settings,
        storage: StorageBackend,
        document_service: DocumentProcessingService,
        translation_service: TranslationService,
        glossary_service: GlossaryService,
        db: DatabaseManager | None = None,
    ) -> None:
        self.settings = settings
        self.storage = storage
        self.document_service = document_service
        self.translation_service = translation_service
        self.glossary_service = glossary_service
        self.db = db or document_service.db or get_database_manager(settings)
        self.font_registry = FontRegistry(custom_fonts_dir=settings.custom_fonts_dir)
        self.model_builder = ReconstructionModelBuilder()
        self.pdf_reconstructor = PdfReconstructor(storage=storage, font_registry=self.font_registry)
        self.docx_reconstructor = DocxReconstructor(storage=storage, font_registry=self.font_registry)
        self.pptx_reconstructor = PptxReconstructor(storage=storage, font_registry=self.font_registry)
        self.validator = ExportValidator(storage=storage)

    def get_supported_formats(self) -> SupportedFormatsResponse:
        return SupportedFormatsResponse(
            formats=[f.value for f in ExportFormat],
            modes=[m.value for m in ReconstructionMode],
            translation_policies=[p.value for p in TranslationExportPolicy],
            available_script_fonts=self.font_registry.describe_available_scripts(),
        )

    def create_pending_job(
        self,
        document_id: str,
        options: ReconstructionOptions,
        *,
        current_user_id: str | None = None,
    ) -> ExportJob:
        """Validate options upfront and create a pending ExportJob for background execution."""
        doc = self._load_authorized_document(document_id, current_user_id=current_user_id)
        translations = self.translation_service.get_translations(
            document_id,
            target_language=options.target_language,
            current_user_id=current_user_id,
        ).translations
        # Validate options & compatibility before queuing
        self.model_builder._validate_options(document=doc, options=options, translations=translations)

        job_id = f"exp_{uuid4().hex[:12]}"
        stem = Path(doc.filename).stem or "document"
        lang_suffix = f"_{options.target_language.lower()}" if options.target_language else ""
        filename = f"{stem}{lang_suffix}_reconstructed.{options.output_format.value}"

        job = ExportJob(
            job_id=job_id,
            user_id=current_user_id,
            document_id=document_id,
            translation_ids=list(options.translation_ids or []),
            output_format=options.output_format,
            mode=options.mode,
            translation_policy=options.translation_policy,
            target_language=options.target_language.strip().lower() if options.target_language else None,
            selected_pages=options.page_numbers,
            selected_sections=options.section_ids,
            status=ExportJobStatus.PENDING,
            progress_percent=0,
            download_filename=filename,
            mime_type=_EXPORT_MIME[options.output_format],
        )
        self._save_job(job)
        return job

    def export_document(
        self,
        document_id: str,
        options: ReconstructionOptions,
        *,
        current_user_id: str | None = None,
        existing_job: ExportJob | None = None,
    ) -> ExportJob:
        """Execute full reconstruction, validation, and atomic artifact storage."""
        doc = self._load_authorized_document(document_id, current_user_id=current_user_id)
        job = existing_job or self.create_pending_job(
            document_id,
            options,
            current_user_id=current_user_id,
        )

        # Respect pre-execution cancellation
        latest_job = self._load_job_raw(job.job_id)
        if latest_job and latest_job.status == ExportJobStatus.CANCELLED:
            return latest_job

        job.status = ExportJobStatus.VALIDATING
        job.started_at = utc_now()
        job.progress_percent = 15
        self._save_job(job)

        artifact_id = f"art_{uuid4().hex[:12]}"
        artifact_key = self._artifact_key(job.job_id, artifact_id, options.output_format)

        try:
            translations = self.translation_service.get_translations(
                document_id,
                target_language=options.target_language,
                current_user_id=current_user_id,
            ).translations
            glossary_entries = (
                self.glossary_service.list_entries(owner_id=doc.owner_id).entries
                if options.include_glossary
                else []
            )

            model, ir_warnings = self.model_builder.build(
                document=doc,
                options=options,
                translations=translations,
                glossary_entries=glossary_entries,
            )

            job.status = ExportJobStatus.PROCESSING
            job.progress_percent = 45
            self._save_job(job)

            result = self._dispatch_reconstructor(model=model, options=options)
            result.warnings = ir_warnings + result.warnings

            job.progress_percent = 80
            self._save_job(job)

            val_report = self.validator.validate(
                model=model,
                options=options,
                result=result,
                source_original_key=doc.storage_paths.get("original"),
            )

            if not val_report.is_valid:
                self.storage.delete_prefix(f"exports/{job.job_id}/artifacts")
                job.status = ExportJobStatus.FAILED
                job.artifact_id = None
                job.file_size_bytes = None
                job.validation_report = val_report
                job.warnings = val_report.warnings
                job.error_message = "Export failed structural validation."
                job.completed_at = utc_now()
                job.progress_percent = 100
                self._save_job(job)
                return job

            self.storage.save_bytes(artifact_key, result.file_bytes)
            job.artifact_id = artifact_id
            job.file_size_bytes = len(result.file_bytes)
            job.validation_report = val_report
            job.warnings = val_report.warnings
            job.status = (
                ExportJobStatus.COMPLETED_WITH_WARNINGS
                if val_report.has_warnings
                else ExportJobStatus.COMPLETED
            )
            job.progress_percent = 100
            job.completed_at = utc_now()
            self._save_job(job)

            logger.info(
                "Exported document %s as %s (job=%s, size=%s bytes, warnings=%s)",
                document_id,
                options.output_format.value,
                job.job_id,
                job.file_size_bytes,
                len(job.warnings),
            )
            return job
        except Exception as exc:
            # Never leave partial export artifacts behind on failure
            self.storage.delete_prefix(f"exports/{job.job_id}/artifacts")
            job.status = ExportJobStatus.FAILED
            job.artifact_id = None
            job.file_size_bytes = None
            job.error_message = str(exc)
            job.completed_at = utc_now()
            self._save_job(job)
            raise

    def get_job(self, job_id: str, *, current_user_id: str | None = None) -> ExportJob:
        job = self._load_job_raw(job_id)
        if job is None:
            raise ResourceNotFoundError(f"Export job '{job_id}' not found", details={"job_id": job_id})
        assert_resource_access(
            resource_owner_id=job.user_id,
            current_user_id=current_user_id,
            resource_name="Export job",
            hide_inaccessible_as_404=self.settings.hide_inaccessible_as_404,
        )
        # Also verify document ownership
        self._load_authorized_document(job.document_id, current_user_id=current_user_id)
        return job

    def get_validation_report(
        self,
        job_id: str,
        *,
        current_user_id: str | None = None,
    ) -> ExportValidationReport:
        job = self.get_job(job_id, current_user_id=current_user_id)
        if job.validation_report is None:
            raise ResourceNotFoundError(
                f"Validation report is not yet available for export job '{job_id}'."
            )
        return job.validation_report

    def list_exports(
        self,
        *,
        current_user_id: str | None = None,
        document_id: str | None = None,
    ) -> ExportListResponse:
        with self.db.session_scope() as session:
            jobs = ExportJobRepository(session).list_for_user(
                user_id=current_user_id,
                document_id=document_id,
            )
        return ExportListResponse(exports=jobs, total=len(jobs))

    def download_export(self, job_id: str, *, current_user_id: str | None = None) -> tuple[ExportJob, bytes]:
        job = self.get_job(job_id, current_user_id=current_user_id)
        if job.status not in {ExportJobStatus.COMPLETED, ExportJobStatus.COMPLETED_WITH_WARNINGS} or not job.artifact_id:
            raise ValidationError(
                f"Export job '{job_id}' is not ready for download (status={job.status.value}).",
                code="export_not_ready",
            )
        key = self._artifact_key(job.job_id, job.artifact_id, job.output_format)
        if not self.storage.exists(key):
            # Synchronize DB state if underlying storage file is missing
            job.status = ExportJobStatus.FAILED
            job.error_message = "Export artifact file missing from storage."
            self._save_job(job)
            raise ResourceNotFoundError(f"Export artifact for job '{job_id}' is missing.")
        return job, self.storage.read_bytes(key)

    def cancel_job(self, job_id: str, *, current_user_id: str | None = None) -> ExportJob:
        job = self.get_job(job_id, current_user_id=current_user_id)
        if job.status in {ExportJobStatus.COMPLETED, ExportJobStatus.COMPLETED_WITH_WARNINGS, ExportJobStatus.FAILED}:
            raise ValidationError(
                f"Cannot cancel export job '{job_id}' in terminal state '{job.status.value}'.",
                code="export_already_finished",
            )
        job.status = ExportJobStatus.CANCELLED
        job.cancelled_at = utc_now()
        self.storage.delete_prefix(f"exports/{job.job_id}/artifacts")
        job.artifact_id = None
        self._save_job(job)
        return job

    def delete_export(self, job_id: str, *, current_user_id: str | None = None) -> dict[str, object]:
        job = self.get_job(job_id, current_user_id=current_user_id)
        with self.db.session_scope() as session:
            ExportJobRepository(session).delete(job.job_id)
        deleted_files = self.storage.delete_prefix(f"exports/{job.job_id}")
        return {"job_id": job_id, "deleted": True, "deleted_files": deleted_files}

    def _dispatch_reconstructor(
        self,
        *,
        model,
        options: ReconstructionOptions,
    ) -> ReconstructResult:
        if options.output_format == ExportFormat.PDF:
            return self.pdf_reconstructor.reconstruct(model, options=options)
        if options.output_format == ExportFormat.DOCX:
            return self.docx_reconstructor.reconstruct(model, options=options)
        return self.pptx_reconstructor.reconstruct(model, options=options)

    def _load_authorized_document(self, document_id: str, *, current_user_id: str | None) -> Document:
        doc = self.document_service.get_document(document_id)
        assert_resource_access(
            resource_owner_id=doc.owner_id,
            current_user_id=current_user_id,
            resource_name="Document",
            hide_inaccessible_as_404=self.settings.hide_inaccessible_as_404,
        )
        return doc

    @staticmethod
    def _artifact_key(job_id: str, artifact_id: str, fmt: ExportFormat) -> str:
        return f"exports/{job_id}/artifacts/{artifact_id}.{fmt.value}"

    def _load_job_raw(self, job_id: str) -> ExportJob | None:
        with self.db.session_scope() as session:
            found = ExportJobRepository(session).get(job_id)
            return found[0] if found is not None else None

    def _save_job(self, job: ExportJob) -> None:
        artifact_key = (
            self._artifact_key(job.job_id, job.artifact_id, job.output_format)
            if job.artifact_id
            else None
        )
        with self.db.session_scope() as session:
            ensure_legacy_owner_if_allowed(session, self.settings, job.user_id)
            ExportJobRepository(session).upsert(job, artifact_storage_key=artifact_key)
