"""Module 1 coordinator: validates, extracts, structures, validates output, and persists to DB + Storage."""

from dataclasses import dataclass
from uuid import uuid4

from backend.core.config import Settings
from backend.core.exceptions import ExtractionError, ResourceNotFoundError
from backend.core.logging import get_logger
from backend.db.session import DatabaseManager, get_database_manager
from backend.repositories.document_repo import DocumentRepository, ProcessingJobRepository
from backend.repositories.helpers import ensure_legacy_owner_if_allowed
from backend.schemas.api import DocumentSummary
from backend.schemas.common import DocumentFormat, JobStatus
from backend.schemas.document import Asset, Document, Page, ProcessingJob, utc_now
from backend.services.auth.authorization import assert_resource_access
from backend.services.document_processing.docx_extractor import DocxExtractor
from backend.services.document_processing.extraction_validator import ExtractionValidator
from backend.services.document_processing.ordering import ReadingOrderResolver
from backend.services.document_processing.pdf_extractor import ExtractionResult, PdfExtractor
from backend.services.document_processing.pptx_extractor import PptxExtractor
from backend.services.document_processing.relationships import BlockClassifierAndLinker
from backend.services.document_processing.validator import FileValidator
from backend.storage.base import StorageBackend

logger = get_logger(__name__)


@dataclass(frozen=True)
class ProcessedDocumentOutcome:
    """Result bundle returned by DocumentProcessingService.process_upload."""

    document: Document
    job: ProcessingJob
    deduplicated: bool = False


class DocumentProcessingService:
    """Implements Module 1 ingestion persisted atomically in PostgreSQL + StorageBackend."""

    def __init__(
        self,
        *,
        settings: Settings,
        storage: StorageBackend,
        db: DatabaseManager | None = None,
    ) -> None:
        self.settings = settings
        self.storage = storage
        self.db = db or get_database_manager(settings)
        self.file_validator = FileValidator(max_upload_size_bytes=settings.max_upload_size_bytes)
        self.pdf_extractor = PdfExtractor(storage=storage)
        self.docx_extractor = DocxExtractor(storage=storage)
        self.pptx_extractor = PptxExtractor(storage=storage)
        self.reading_order = ReadingOrderResolver()
        self.classifier_linker = BlockClassifierAndLinker()
        self.extraction_validator = ExtractionValidator(storage=storage)

    def process_upload(
        self,
        *,
        filename: str | None,
        content_type: str | None,
        data: bytes,
        owner_id: str | None = None,
        deduplicate: bool = False,
    ) -> ProcessedDocumentOutcome:
        """Validate, extract, and persist Document graph + ProcessingJob with orphan-file cleanup."""
        validated = self.file_validator.validate(
            filename=filename,
            content_type=content_type,
            data=data,
        )

        # Optional per-owner checksum deduplication (never crosses owner boundaries)
        if deduplicate and owner_id is not None:
            with self.db.session_scope() as session:
                doc_repo = DocumentRepository(session)
                existing_row = doc_repo.find_by_owner_and_sha256(owner_id, validated.sha256)
                if existing_row is not None:
                    existing_doc = doc_repo.get_document(existing_row.id)
                    existing_job = ProcessingJobRepository(session).get_latest_for_document(existing_row.id)
                    if existing_doc is not None and existing_job is not None:
                        return ProcessedDocumentOutcome(
                            document=existing_doc,
                            job=existing_job,
                            deduplicated=True,
                        )

        document_id = f"doc_{uuid4().hex[:12]}"
        job_id = f"job_{uuid4().hex[:12]}"
        job = ProcessingJob(
            job_id=job_id,
            document_id=document_id,
            owner_id=owner_id,
            stage="document_processing",
            status=JobStatus.PROCESSING,
            progress_percent=10,
            metadata={"target_document_id": document_id},
        )

        original_key = f"documents/{document_id}/original/{validated.safe_filename}"
        normalized_key = f"documents/{document_id}/normalized/document.json"
        job_key = f"documents/{document_id}/metadata/job.json"

        # Initial pre-extraction job cannot reference documents.id until extraction succeeds
        initial_job = job.model_copy(update={"document_id": None})
        with self.db.session_scope() as session:
            ensure_legacy_owner_if_allowed(session, self.settings, owner_id)
            ProcessingJobRepository(session).upsert(initial_job)

        saved_original_key = self.storage.save_bytes(original_key, data)

        try:
            extracted = self._dispatch_extractor(
                file_format=validated.file_format,
                document_id=document_id,
                data=data,
            )
            ordered_pages = self.reading_order.resolve(extracted.pages)
            sections = self.classifier_linker.process(
                document_id=document_id,
                pages=ordered_pages,
                body_font_size=extracted.body_font_size,
            )

            document = Document(
                document_id=document_id,
                owner_id=owner_id,
                filename=validated.original_filename,
                content_type=validated.content_type,
                file_format=validated.file_format,
                file_size_bytes=validated.byte_size,
                sha256=validated.sha256,
                page_count=len(ordered_pages),
                title=extracted.title,
                author=extracted.author,
                processing_status=JobStatus.COMPLETED,
                pages=ordered_pages,
                assets=extracted.assets,
                sections=sections,
                storage_paths={
                    "original": saved_original_key,
                    "normalized_json": normalized_key,
                    "job": job_key,
                },
                source_metadata={
                    "body_font_size": extracted.body_font_size,
                    "pdf_metadata": extracted.pdf_metadata,
                },
            )

            report = self.extraction_validator.validate(
                document,
                extra_issues=extracted.extraction_warnings,
            )
            document.validation_report = report

            if not report.is_valid:
                raise ExtractionError(
                    "Extracted document failed structural integrity validation.",
                    details={"issues": [issue.model_dump() for issue in report.issues]},
                )

            final_status = JobStatus.COMPLETED_WITH_WARNINGS if report.has_warnings else JobStatus.COMPLETED
            document.processing_status = final_status
            job.status = final_status
            job.progress_percent = 100
            job.updated_at = utc_now()
            job.completed_at = job.updated_at
            job.metadata = {
                "page_count": document.page_count,
                "total_blocks": report.total_blocks,
                "total_assets": report.total_assets,
                "pages_needing_ocr": report.pages_needing_ocr,
            }

            with self.db.session_scope() as session:
                ensure_legacy_owner_if_allowed(session, self.settings, owner_id)
                DocumentRepository(session).save_document_graph(document, job=job)

            logger.info(
                "Processed document %s (%s pages, %s blocks, %s assets)",
                document_id,
                document.page_count,
                report.total_blocks,
                report.total_assets,
            )
            return ProcessedDocumentOutcome(document=document, job=job)
        except Exception as exc:
            # Cross-store consistency: clean up orphaned stored files on failure & mark job failed
            self.storage.delete_prefix(f"documents/{document_id}")
            job.status = JobStatus.FAILED
            job.progress_percent = 100
            job.updated_at = utc_now()
            job.completed_at = job.updated_at
            job.error_message = str(exc)
            try:
                with self.db.session_scope() as session:
                    ensure_legacy_owner_if_allowed(session, self.settings, owner_id)
                    row_doc = DocumentRepository(session).get_document_orm(document_id)
                    job.document_id = document_id if row_doc is not None else None
                    ProcessingJobRepository(session).upsert(job)
            except Exception:
                pass
            raise

    def persist_document(self, document: Document) -> Document:
        """Persist mutations to an existing Document graph (e.g., after OCR integration)."""
        with self.db.session_scope() as session:
            ensure_legacy_owner_if_allowed(session, self.settings, document.owner_id)
            return DocumentRepository(session).save_document_graph(document)

    def get_document(
        self,
        document_id: str,
        *,
        current_user_id: str | None = None,
        check_owner: bool = False,
        is_admin: bool = False,
    ) -> Document:
        """Load a normalized Document from PostgreSQL, optionally enforcing ownership."""
        with self.db.session_scope() as session:
            doc = DocumentRepository(session).get_document(document_id)
        if doc is None:
            raise ResourceNotFoundError(f"Document '{document_id}' not found", details={"document_id": document_id})
        if check_owner:
            assert_resource_access(
                resource_owner_id=doc.owner_id,
                current_user_id=current_user_id,
                resource_name="Document",
                is_admin=is_admin,
                hide_inaccessible_as_404=self.settings.hide_inaccessible_as_404,
            )
        return doc

    def get_page(
        self,
        document_id: str,
        page_number: int,
        *,
        current_user_id: str | None = None,
        check_owner: bool = False,
        is_admin: bool = False,
    ) -> Page:
        """Return a specific 1-indexed Page from a persisted Document."""
        document = self.get_document(
            document_id,
            current_user_id=current_user_id,
            check_owner=check_owner,
            is_admin=is_admin,
        )
        for page in document.pages:
            if page.page_number == page_number:
                return page
        raise ResourceNotFoundError(
            f"Page {page_number} not found in document '{document_id}'",
            details={"document_id": document_id, "page_number": page_number},
        )

    def get_asset_with_bytes(
        self,
        document_id: str,
        asset_id: str,
        *,
        current_user_id: str | None = None,
        check_owner: bool = False,
        is_admin: bool = False,
    ) -> tuple[Asset, bytes]:
        """Return Asset metadata and raw bytes after enforcing document ownership."""
        document = self.get_document(
            document_id,
            current_user_id=current_user_id,
            check_owner=check_owner,
            is_admin=is_admin,
        )
        for asset in document.assets:
            if asset.asset_id == asset_id:
                data = self.storage.read_bytes(asset.storage_key)
                return asset, data
        raise ResourceNotFoundError(
            f"Asset '{asset_id}' not found in document '{document_id}'",
            details={"document_id": document_id, "asset_id": asset_id},
        )

    def get_job(
        self,
        document_id: str,
        *,
        current_user_id: str | None = None,
        check_owner: bool = False,
        is_admin: bool = False,
    ) -> ProcessingJob:
        """Return the ProcessingJob record for a document from PostgreSQL."""
        if check_owner:
            self.get_document(
                document_id,
                current_user_id=current_user_id,
                check_owner=True,
                is_admin=is_admin,
            )
        with self.db.session_scope() as session:
            job = ProcessingJobRepository(session).get_latest_for_document(document_id)
        if job is None:
            raise ResourceNotFoundError(f"Job for document '{document_id}' not found")
        return job

    def list_documents(
        self,
        *,
        owner_id: str | None = None,
        include_all: bool = False,
        limit: int = 50,
        offset: int = 0,
    ) -> list[DocumentSummary]:
        """List lightweight document summaries from PostgreSQL scoped to owner_id."""
        with self.db.session_scope() as session:
            return DocumentRepository(session).list_summaries(
                owner_id=owner_id,
                include_all=include_all,
                limit=limit,
                offset=offset,
            )

    def delete_document(
        self,
        document_id: str,
        *,
        current_user_id: str | None = None,
        check_owner: bool = False,
        is_admin: bool = False,
    ) -> int:
        """Delete Document + child rows from PostgreSQL first, then clean StorageBackend artifacts."""
        doc = self.get_document(
            document_id,
            current_user_id=current_user_id,
            check_owner=check_owner,
            is_admin=is_admin,
        )
        with self.db.session_scope() as session:
            DocumentRepository(session).delete_document(doc.document_id)
        deleted_count = self.storage.delete_prefix(f"documents/{document_id}")
        logger.info("Deleted document %s (%s stored files)", document_id, deleted_count)
        return deleted_count

    def _dispatch_extractor(
        self,
        *,
        file_format: DocumentFormat,
        document_id: str,
        data: bytes,
    ) -> ExtractionResult:
        if file_format == DocumentFormat.PDF:
            return self.pdf_extractor.extract(document_id=document_id, pdf_bytes=data)
        if file_format == DocumentFormat.DOCX:
            return self.docx_extractor.extract(document_id=document_id, docx_bytes=data)
        return self.pptx_extractor.extract(document_id=document_id, pptx_bytes=data)
