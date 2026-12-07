"""Repositories for Documents, Pages, Sections, Blocks, Assets, OCR corrections, and Jobs."""

from datetime import datetime
from typing import Any
from uuid import uuid4

from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session, selectinload

from backend.models.document import (
    AssetModel,
    BlockModel,
    DocumentModel,
    OcrCorrectionModel,
    PageModel,
    ProcessingJobModel,
    SectionModel,
)
from backend.schemas.api import DocumentSummary
from backend.schemas.common import BlockRelationship, BlockType, BoundingBox, DocumentFormat, JobStatus, OcrPageStatus, PhysicalPosition
from backend.schemas.document import (
    Asset,
    Block,
    Document,
    OcrBlockMetadata,
    Page,
    PageExtractionMetrics,
    ProcessingJob,
    Section,
    ValidationReport,
)


class DocumentRepository:
    """Persists full normalized Document graphs and fast summary metadata queries."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def get_document_orm(self, document_id: str) -> DocumentModel | None:
        return self.session.get(DocumentModel, document_id)

    def find_by_owner_and_sha256(self, owner_id: str | None, sha256: str) -> DocumentModel | None:
        if owner_id is None:
            stmt = select(DocumentModel).where(
                DocumentModel.owner_id.is_(None),
                DocumentModel.sha256 == sha256,
            )
        else:
            stmt = select(DocumentModel).where(
                DocumentModel.owner_id == owner_id,
                DocumentModel.sha256 == sha256,
            )
        return self.session.execute(stmt).scalars().first()

    def save_document_graph(self, doc: Document, *, job: ProcessingJob | None = None) -> Document:
        """Persist or replace Document, Pages, Sections, Blocks, and Assets atomically."""
        existing = self.session.get(DocumentModel, doc.document_id)
        if existing is not None:
            self.session.execute(delete(BlockModel).where(BlockModel.document_id == doc.document_id))
            self.session.execute(delete(SectionModel).where(SectionModel.document_id == doc.document_id))
            self.session.execute(delete(AssetModel).where(AssetModel.document_id == doc.document_id))
            self.session.execute(delete(PageModel).where(PageModel.document_id == doc.document_id))
            doc_row = existing
        else:
            doc_row = DocumentModel(id=doc.document_id)
            self.session.add(doc_row)

        doc_row.owner_id = doc.owner_id
        doc_row.filename = doc.filename
        doc_row.stored_file_reference = doc.storage_paths.get("original", "")
        doc_row.content_type = doc.content_type
        doc_row.file_format = doc.file_format.value
        doc_row.file_size_bytes = doc.file_size_bytes
        doc_row.sha256 = doc.sha256
        doc_row.original_language = str(doc.source_metadata.get("language") or "") or None
        doc_row.page_count = doc.page_count
        doc_row.title = doc.title
        doc_row.author = doc.author
        doc_row.processing_status = doc.processing_status.value
        doc_row.validation_report_json = (
            doc.validation_report.model_dump(mode="json") if doc.validation_report else None
        )
        doc_row.storage_paths_json = dict(doc.storage_paths)
        doc_row.source_metadata_json = dict(doc.source_metadata)
        if doc.created_at:
            doc_row.created_at = doc.created_at
        self.session.flush()

        for pg in doc.pages:
            self.session.add(
                PageModel(
                    id=pg.page_id,
                    document_id=doc.document_id,
                    page_number=pg.page_number,
                    width=pg.width,
                    height=pg.height,
                    rotation=pg.rotation,
                    needs_ocr=pg.needs_ocr,
                    ocr_status=pg.ocr_status.value,
                    extraction_metrics_json=pg.extraction_metrics.model_dump(mode="json"),
                    source_metadata_json=dict(pg.source_metadata),
                )
            )
        self.session.flush()

        for order_idx, sec in enumerate(doc.sections):
            sec_payload: list[Any] = list(sec.block_ids)
            self.session.add(
                SectionModel(
                    id=sec.section_id,
                    document_id=doc.document_id,
                    title=sec.title,
                    level=sec.level,
                    parent_section_id=sec.parent_section_id,
                    start_page=sec.start_page,
                    end_page=sec.end_page,
                    block_ids_json=sec_payload,
                    section_order=order_idx,
                )
            )

        for asset in doc.assets:
            meta_payload = {
                "source_metadata": dict(asset.source_metadata),
                "file_extension": asset.file_extension,
                "byte_size": asset.byte_size,
                "page_id": asset.page_id,
                "bounding_box": asset.bounding_box.model_dump(mode="json") if asset.bounding_box else None,
            }
            self.session.add(
                AssetModel(
                    id=asset.asset_id,
                    document_id=doc.document_id,
                    page_number=asset.page_number,
                    asset_type=asset.asset_type.value,
                    mime_type=asset.mime_type,
                    storage_key=asset.storage_key,
                    width_px=asset.width_px,
                    height_px=asset.height_px,
                    sha256=asset.sha256,
                    metadata_json=meta_payload,
                )
            )

        for pg in doc.pages:
            for blk in pg.blocks:
                self.session.add(
                    BlockModel(
                        id=blk.block_id,
                        document_id=doc.document_id,
                        page_id=blk.page_id,
                        page_number=blk.page_number,
                        block_type=blk.block_type.value,
                        reading_order=blk.reading_order,
                        global_reading_order=blk.global_reading_order,
                        section_id=blk.section_id,
                        asset_id=blk.asset_id,
                        content=blk.content,
                        raw_ocr_text=(blk.ocr_metadata.original_content if blk.ocr_metadata else None),
                        corrected_text=(
                            blk.content
                            if (blk.ocr_metadata and blk.ocr_metadata.review_status.value == "corrected")
                            else None
                        ),
                        bounding_box_json=blk.bounding_box.model_dump(mode="json"),
                        physical_position_json=blk.physical_position.model_dump(mode="json"),
                        style_metadata_json={},
                        relationships_json=[r.model_dump(mode="json") for r in blk.relationships],
                        table_data_json=None,
                        ocr_metadata_json=(
                            blk.ocr_metadata.model_dump(mode="json") if blk.ocr_metadata is not None else None
                        ),
                        source_metadata_json=dict(blk.source_metadata),
                    )
                )

        if job is not None:
            ProcessingJobRepository(self.session).upsert(job)

        self.session.flush()
        return doc

    def get_document(self, document_id: str) -> Document | None:
        stmt = (
            select(DocumentModel)
            .where(DocumentModel.id == document_id)
            .options(
                selectinload(DocumentModel.pages).selectinload(PageModel.blocks),
                selectinload(DocumentModel.sections),
                selectinload(DocumentModel.assets),
            )
        )
        row = self.session.execute(stmt).scalar_one_or_none()
        if row is None:
            return None
        return self._to_schema(row)

    def list_summaries(
        self,
        *,
        owner_id: str | None = None,
        include_all: bool = False,
        limit: int = 50,
        offset: int = 0,
    ) -> list[DocumentSummary]:
        """Lightweight metadata listing avoiding loading pages/blocks into memory."""
        stmt = select(DocumentModel).order_by(DocumentModel.created_at.desc()).limit(limit).offset(offset)
        if not include_all:
            if owner_id is None:
                stmt = stmt.where(DocumentModel.owner_id.is_(None))
            else:
                stmt = stmt.where(DocumentModel.owner_id == owner_id)
        rows = self.session.execute(stmt).scalars().all()
        summaries: list[DocumentSummary] = []
        for r in rows:
            vr = r.validation_report_json or {}
            summaries.append(
                DocumentSummary(
                    document_id=r.id,
                    filename=r.filename,
                    file_format=DocumentFormat(r.file_format),
                    page_count=r.page_count,
                    file_size_bytes=r.file_size_bytes,
                    processing_status=JobStatus(r.processing_status),
                    created_at=r.created_at,
                    title=r.title,
                    total_blocks=int(vr.get("total_blocks", 0)),
                    total_assets=int(vr.get("total_assets", 0)),
                    pages_needing_ocr=list(vr.get("pages_needing_ocr") or []),
                )
            )
        return summaries

    def record_ocr_correction(
        self,
        *,
        document_id: str,
        block_id: str,
        owner_id: str | None,
        original_ocr_text: str,
        corrected_text: str,
        review_status: str,
        notes: str | None = None,
    ) -> None:
        self.session.add(
            OcrCorrectionModel(
                id=f"ocrc_{uuid4().hex[:12]}",
                document_id=document_id,
                block_id=block_id,
                owner_id=owner_id,
                original_ocr_text=original_ocr_text,
                corrected_text=corrected_text,
                review_status=review_status,
                notes=notes,
            )
        )
        self.session.flush()

    def delete_document(self, document_id: str) -> bool:
        row = self.session.get(DocumentModel, document_id)
        if row is None:
            return False
        self.session.delete(row)
        self.session.flush()
        return True

    @staticmethod
    def _to_schema(row: DocumentModel) -> Document:
        sorted_pages = sorted(row.pages, key=lambda p: p.page_number)
        pages: list[Page] = []
        for pg in sorted_pages:
            sorted_blocks = sorted(pg.blocks, key=lambda b: b.reading_order)
            blocks = [
                Block(
                    block_id=b.id,
                    document_id=b.document_id,
                    page_id=b.page_id,
                    page_number=b.page_number,
                    block_type=BlockType(b.block_type),
                    content=b.content,
                    bounding_box=BoundingBox.model_validate(b.bounding_box_json),
                    physical_position=PhysicalPosition.model_validate(b.physical_position_json),
                    reading_order=b.reading_order,
                    global_reading_order=b.global_reading_order,
                    section_id=b.section_id,
                    asset_id=b.asset_id,
                    relationships=[BlockRelationship.model_validate(r) for r in (b.relationships_json or [])],
                    ocr_metadata=(
                        OcrBlockMetadata.model_validate(b.ocr_metadata_json)
                        if b.ocr_metadata_json is not None
                        else None
                    ),
                    source_metadata=dict(b.source_metadata_json or {}),
                )
                for b in sorted_blocks
            ]
            pages.append(
                Page(
                    page_id=pg.id,
                    document_id=pg.document_id,
                    page_number=pg.page_number,
                    width=pg.width,
                    height=pg.height,
                    rotation=pg.rotation,
                    blocks=blocks,
                    needs_ocr=pg.needs_ocr,
                    ocr_status=OcrPageStatus(pg.ocr_status),
                    extraction_metrics=PageExtractionMetrics.model_validate(pg.extraction_metrics_json or {}),
                    source_metadata=dict(pg.source_metadata_json or {}),
                )
            )

        sorted_sections = sorted(row.sections, key=lambda s: s.section_order)
        sections = [
            Section(
                section_id=s.id,
                document_id=s.document_id,
                title=s.title,
                level=s.level,
                parent_section_id=s.parent_section_id,
                start_page=s.start_page,
                end_page=s.end_page,
                block_ids=list(s.block_ids_json or []),
                heading_block_id=(s.block_ids_json[0] if s.block_ids_json else None),
            )
            for s in sorted_sections
        ]
        assets: list[Asset] = []
        for a in row.assets:
            raw_meta = dict(a.metadata_json or {})
            src_meta = dict(raw_meta.get("source_metadata") or {})
            bbox_raw = raw_meta.get("bounding_box")
            assets.append(
                Asset(
                    asset_id=a.id,
                    document_id=a.document_id,
                    page_id=raw_meta.get("page_id"),
                    page_number=a.page_number,
                    asset_type=a.asset_type,
                    mime_type=a.mime_type,
                    file_extension=str(raw_meta.get("file_extension") or ".bin"),
                    storage_key=a.storage_key,
                    sha256=str(a.sha256 or ""),
                    byte_size=int(raw_meta.get("byte_size") or 0),
                    width_px=a.width_px,
                    height_px=a.height_px,
                    bounding_box=BoundingBox.model_validate(bbox_raw) if bbox_raw else None,
                    source_metadata=src_meta,
                )
            )
        val_report = (
            ValidationReport.model_validate(row.validation_report_json)
            if row.validation_report_json is not None
            else None
        )
        return Document(
            document_id=row.id,
            owner_id=row.owner_id,
            filename=row.filename,
            content_type=row.content_type,
            file_format=DocumentFormat(row.file_format),
            file_size_bytes=row.file_size_bytes,
            sha256=row.sha256,
            page_count=row.page_count,
            title=row.title,
            author=row.author,
            created_at=row.created_at,
            processing_status=JobStatus(row.processing_status),
            pages=pages,
            assets=assets,
            sections=sections,
            validation_report=val_report,
            storage_paths=dict(row.storage_paths_json or {}),
            source_metadata=dict(row.source_metadata_json or {}),
        )


class ProcessingJobRepository:
    """Unified repository for document ingestion, OCR, translation, and voice ProcessingJobs."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def upsert(self, job: ProcessingJob) -> ProcessingJob:
        row = self.session.get(ProcessingJobModel, job.job_id)
        if row is None:
            row = ProcessingJobModel(id=job.job_id, created_at=job.created_at)
            self.session.add(row)
        row.owner_id = job.owner_id
        row.document_id = job.document_id
        row.conversation_id = job.conversation_id
        row.job_type = job.stage
        row.current_stage = job.stage
        row.status = job.status.value
        row.progress_percent = job.progress_percent
        row.error_message = job.error_message
        row.metadata_json = dict(job.metadata or {})
        row.updated_at = job.updated_at
        row.completed_at = job.completed_at
        self.session.flush()
        return job

    def get(self, job_id: str) -> ProcessingJob | None:
        row = self.session.get(ProcessingJobModel, job_id)
        return self._to_schema(row) if row is not None else None

    def get_latest_for_document(self, document_id: str, *, job_type: str | None = None) -> ProcessingJob | None:
        stmt = select(ProcessingJobModel).where(ProcessingJobModel.document_id == document_id)
        if job_type:
            stmt = stmt.where(ProcessingJobModel.job_type == job_type)
        stmt = stmt.order_by(ProcessingJobModel.created_at.desc())
        row = self.session.execute(stmt).scalars().first()
        return self._to_schema(row) if row is not None else None

    def find_voice_job_by_transcription(
        self,
        transcription_id: str,
        *,
        owner_id: str | None = None,
    ) -> ProcessingJob | None:
        stmt = select(ProcessingJobModel).where(
            ProcessingJobModel.job_type.in_(
                [
                    "validating_audio",
                    "transcribing",
                    "awaiting_confirmation",
                    "generating_answer",
                    "synthesizing_audio",
                    "completed",
                    "cancelled",
                    "transcribing_failed",
                    "stt_failed",
                    "learning_assistant_failed",
                ]
            )
        )
        if owner_id is not None:
            stmt = stmt.where(ProcessingJobModel.owner_id == owner_id)
        stmt = stmt.order_by(ProcessingJobModel.created_at.desc())
        for row in self.session.execute(stmt).scalars().all():
            if (row.metadata_json or {}).get("transcription_id") == transcription_id:
                return self._to_schema(row)
        return None

    def list_voice_jobs_for_user(
        self,
        *,
        owner_id: str | None,
        limit: int = 50,
    ) -> list[ProcessingJob]:
        stmt = select(ProcessingJobModel).where(ProcessingJobModel.id.like("vjob_%"))
        if owner_id is None:
            stmt = stmt.where(ProcessingJobModel.owner_id.is_(None))
        else:
            stmt = stmt.where(ProcessingJobModel.owner_id == owner_id)
        stmt = stmt.order_by(ProcessingJobModel.created_at.desc()).limit(limit)
        return [self._to_schema(r) for r in self.session.execute(stmt).scalars().all()]

    def delete(self, job_id: str) -> bool:
        row = self.session.get(ProcessingJobModel, job_id)
        if row is None:
            return False
        self.session.delete(row)
        self.session.flush()
        return True

    @staticmethod
    def _to_schema(row: ProcessingJobModel) -> ProcessingJob:
        return ProcessingJob(
            job_id=row.id,
            document_id=row.document_id,
            conversation_id=row.conversation_id,
            owner_id=row.owner_id,
            stage=row.current_stage,
            status=JobStatus(row.status),
            progress_percent=row.progress_percent,
            created_at=row.created_at,
            updated_at=row.updated_at,
            completed_at=row.completed_at,
            error_message=row.error_message,
            metadata=dict(row.metadata_json or {}),
        )
