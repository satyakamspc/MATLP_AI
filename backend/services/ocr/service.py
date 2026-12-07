"""Module 2 service: selective OCR execution, provenance integration, and user correction workflow."""

import hashlib
from collections import defaultdict
from typing import Any
from uuid import uuid4

import pymupdf

from backend.core.config import Settings
from backend.core.exceptions import ResourceNotFoundError, ValidationError
from backend.core.interfaces import OcrEngineProtocol
from backend.core.logging import get_logger
from backend.db.session import DatabaseManager, get_database_manager
from backend.integrations.ocr.tesseract_engine import OcrEngineUnavailableError
from backend.repositories.document_repo import DocumentRepository, ProcessingJobRepository
from backend.schemas.api import (
    OcrCorrectionRequest,
    OcrCorrectionResponse,
    OcrPageSummary,
    OcrReviewQueueResponse,
    OcrRunRequest,
    OcrRunResponse,
    OcrUncertainRegion,
)
from backend.schemas.common import (
    AssetType,
    BlockType,
    BoundingBox,
    DocumentFormat,
    JobStatus,
    OcrPageStatus,
    OcrReviewStatus,
    PhysicalPosition,
    ValidationSeverity,
)
from backend.schemas.document import (
    Asset,
    Block,
    Document,
    OcrBlockMetadata,
    OcrWord,
    Page,
    ProcessingJob,
    ValidationIssue,
    utc_now,
)
from backend.services.document_processing.extraction_validator import ExtractionValidator
from backend.services.document_processing.service import DocumentProcessingService
from backend.services.ocr.detector import OcrTarget, OcrTargetDetector
from backend.services.ocr.preprocessor import OcrPreprocessor
from backend.services.ocr.validator import OcrQualityAndDuplicateValidator
from backend.storage.base import StorageBackend

logger = get_logger(__name__)


class OcrService:
    """Runs selective OCR on flagged pages/regions and manages human corrections."""

    def __init__(
        self,
        *,
        settings: Settings,
        storage: StorageBackend,
        document_service: DocumentProcessingService,
        ocr_engine: OcrEngineProtocol,
        db: DatabaseManager | None = None,
    ) -> None:
        self.settings = settings
        self.storage = storage
        self.document_service = document_service
        self.ocr_engine = ocr_engine
        self.db = db or document_service.db or get_database_manager(settings)
        self.detector = OcrTargetDetector(storage=storage)
        self.preprocessor = OcrPreprocessor()
        self.quality_validator = OcrQualityAndDuplicateValidator()
        self.extraction_validator = ExtractionValidator(storage=storage)

    def run_ocr(
        self,
        document_id: str,
        request: OcrRunRequest | None = None,
        *,
        current_user_id: str | None = None,
        check_owner: bool = False,
        is_admin: bool = False,
    ) -> OcrRunResponse:
        """Selectively run OCR on pages/regions that need it and integrate blocks into Document."""
        req = request or OcrRunRequest()
        language = req.language or self.settings.ocr_default_language
        conf_threshold = (
            req.confidence_threshold
            if req.confidence_threshold is not None
            else self.settings.ocr_confidence_threshold
        )

        document = self.document_service.get_document(
            document_id,
            current_user_id=current_user_id,
            check_owner=check_owner,
            is_admin=is_admin,
        )
        plan = self.detector.build_plan(
            document,
            page_numbers=req.page_numbers,
            force=req.force,
        )

        job_id = f"job_ocr_{uuid4().hex[:10]}"
        job = ProcessingJob(
            job_id=job_id,
            document_id=document_id,
            owner_id=document.owner_id,
            stage="ocr",
            status=JobStatus.PROCESSING,
        )
        with self.db.session_scope() as session:
            ProcessingJobRepository(session).upsert(job)

        skipped_pages = sorted(plan.skipped_pages.keys())
        summaries: list[OcrPageSummary] = [
            OcrPageSummary(
                page_number=p_num,
                ocr_status=OcrPageStatus.NOT_NEEDED,
                skipped_reason=reason,
            )
            for p_num, reason in sorted(plan.skipped_pages.items())
        ]

        if not plan.targets:
            job.status = JobStatus.COMPLETED
            job.completed_at = utc_now()
            job.updated_at = job.completed_at
            with self.db.session_scope() as session:
                ProcessingJobRepository(session).upsert(job)
            return OcrRunResponse(
                document_id=document_id,
                job_id=job_id,
                engine=self.ocr_engine.engine_name,
                engine_available=self.ocr_engine.is_available(),
                language=language,
                processed_pages=[],
                skipped_pages=skipped_pages,
                page_summaries=summaries,
                issues=[],
            )

        page_by_num = {p.page_number: p for p in document.pages}
        asset_by_id = {a.asset_id: a for a in document.assets}
        targets_by_page: dict[int, list[OcrTarget]] = defaultdict(list)
        for target in plan.targets:
            targets_by_page[target.page_number].append(target)

        if not self.ocr_engine.is_available():
            issue = ValidationIssue(
                severity=ValidationSeverity.WARNING,
                code="ocr_engine_unavailable",
                message=(
                    f"OCR engine '{self.ocr_engine.engine_name}' is not installed/available locally. "
                    "No OCR text was generated."
                ),
            )
            for p_num in sorted(targets_by_page):
                page = page_by_num[p_num]
                page.ocr_status = OcrPageStatus.ENGINE_UNAVAILABLE
                summaries.append(
                    OcrPageSummary(
                        page_number=p_num,
                        ocr_status=OcrPageStatus.ENGINE_UNAVAILABLE,
                        skipped_reason="ocr_engine_unavailable",
                    )
                )

            self._persist_document_after_ocr(document, extra_issues=[issue])
            job.status = JobStatus.COMPLETED_WITH_WARNINGS
            job.updated_at = utc_now()
            job.completed_at = job.updated_at
            job.error_message = issue.message
            with self.db.session_scope() as session:
                ProcessingJobRepository(session).upsert(job)

            return OcrRunResponse(
                document_id=document_id,
                job_id=job_id,
                engine=self.ocr_engine.engine_name,
                engine_available=False,
                language=language,
                processed_pages=[],
                skipped_pages=skipped_pages,
                page_summaries=sorted(summaries, key=lambda s: s.page_number),
                issues=[issue],
            )

        pdf_doc: pymupdf.Document | None = None
        if document.file_format == DocumentFormat.PDF and any(t.mode == "full_page" for t in plan.targets):
            original_key = document.storage_paths.get("original")
            if original_key and self.storage.exists(original_key):
                pdf_bytes = self.storage.read_bytes(original_key)
                pdf_doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")

        all_issues: list[ValidationIssue] = []
        processed_pages: list[int] = []

        try:
            for p_num in sorted(targets_by_page):
                page = page_by_num[p_num]
                page_targets = targets_by_page[p_num]
                page_ocr_blocks: list[Block] = []
                page_failed_msg: str | None = None

                # Remove any prior unedited OCR blocks for this page on re-run to avoid self-duplication
                page.blocks = [b for b in page.blocks if b.ocr_metadata is None]

                for t_idx, target in enumerate(page_targets, start=1):
                    try:
                        source_bytes, region_bbox, source_dpi = self._acquire_target_image(
                            pdf_doc=pdf_doc,
                            page=page,
                            target=target,
                            asset_by_id=asset_by_id,
                            target_dpi=req.preprocessing.target_dpi,
                        )
                        pre = self.preprocessor.preprocess(
                            source_bytes,
                            options=req.preprocessing,
                            source_dpi=source_dpi,
                        )
                        pre_asset = self._store_preprocessed_asset(
                            document=document,
                            page=page,
                            preprocessed_bytes=pre.image_bytes,
                            width_px=pre.width_px,
                            height_px=pre.height_px,
                            region_bbox=region_bbox,
                            seq=len(document.assets) + 1,
                            meta={**pre.metadata, "target_mode": target.mode, "reason": target.reason},
                        )
                        document.assets.append(pre_asset)
                        asset_by_id[pre_asset.asset_id] = pre_asset

                        raw_ocr = self.ocr_engine.recognize_image(pre.image_bytes, language=language)
                        new_blocks = self._build_ocr_blocks(
                            document=document,
                            page=page,
                            raw_ocr=raw_ocr,
                            region_bbox=region_bbox,
                            image_width_px=pre.width_px,
                            image_height_px=pre.height_px,
                            preprocessed_asset_id=pre_asset.asset_id,
                            preprocessing_meta=pre.metadata,
                            target=target,
                            seq_offset=len(page_ocr_blocks) + t_idx * 0,
                        )
                        page_ocr_blocks.extend(new_blocks)
                    except OcrEngineUnavailableError as exc:
                        page_failed_msg = exc.message
                        all_issues.append(
                            ValidationIssue(
                                severity=ValidationSeverity.WARNING,
                                code=exc.code,
                                message=exc.message,
                                page_number=p_num,
                            )
                        )
                        break

                if page_failed_msg is not None:
                    page.ocr_status = OcrPageStatus.ENGINE_UNAVAILABLE
                    summaries.append(
                        OcrPageSummary(
                            page_number=p_num,
                            ocr_status=OcrPageStatus.ENGINE_UNAVAILABLE,
                            skipped_reason=page_failed_msg,
                        )
                    )
                    continue

                page_issues = self.quality_validator.validate_page_ocr(
                    page=page,
                    ocr_blocks=page_ocr_blocks,
                    confidence_threshold=conf_threshold,
                )
                all_issues.extend(page_issues)

                # Integrate OCR blocks into the page's ordered Block collection
                page.blocks.extend(page_ocr_blocks)
                page.blocks.sort(key=lambda b: (round(b.bounding_box.y0, 1), round(b.bounding_box.x0, 1)))
                for idx, blk in enumerate(page.blocks):
                    blk.reading_order = idx

                uncertain_cnt = sum(1 for b in page_ocr_blocks if b.ocr_metadata and b.ocr_metadata.uncertain)
                dup_cnt = sum(
                    1
                    for b in page_ocr_blocks
                    if b.ocr_metadata and b.ocr_metadata.duplicate_of_block_id is not None
                )
                avg_conf = (
                    round(
                        sum(b.ocr_metadata.confidence for b in page_ocr_blocks if b.ocr_metadata)
                        / len(page_ocr_blocks),
                        2,
                    )
                    if page_ocr_blocks
                    else 0.0
                )

                if uncertain_cnt > 0 or not page_ocr_blocks:
                    page.ocr_status = OcrPageStatus.COMPLETED_WITH_UNCERTAINTIES
                else:
                    page.ocr_status = OcrPageStatus.COMPLETED

                if page_ocr_blocks:
                    page.needs_ocr = False

                processed_pages.append(p_num)
                summaries.append(
                    OcrPageSummary(
                        page_number=p_num,
                        ocr_status=page.ocr_status,
                        blocks_added=len(page_ocr_blocks),
                        uncertain_blocks=uncertain_cnt,
                        duplicate_blocks=dup_cnt,
                        average_confidence=avg_conf,
                    )
                )
        finally:
            if pdf_doc is not None:
                pdf_doc.close()

        # Recompute global reading order and persist document
        global_idx = 0
        for page in document.pages:
            for blk in page.blocks:
                blk.global_reading_order = global_idx
                global_idx += 1

        self._persist_document_after_ocr(document, extra_issues=all_issues)
        job.status = JobStatus.COMPLETED_WITH_WARNINGS if all_issues else JobStatus.COMPLETED
        job.updated_at = utc_now()
        job.completed_at = job.updated_at
        job.metadata = {
            "processed_pages": processed_pages,
            "skipped_pages": skipped_pages,
            "issue_count": len(all_issues),
        }
        with self.db.session_scope() as session:
            ProcessingJobRepository(session).upsert(job)

        logger.info("Completed OCR run for %s (processed=%s, issues=%s)", document_id, processed_pages, len(all_issues))
        return OcrRunResponse(
            document_id=document_id,
            job_id=job_id,
            engine=self.ocr_engine.engine_name,
            engine_available=True,
            language=language,
            processed_pages=processed_pages,
            skipped_pages=skipped_pages,
            page_summaries=sorted(summaries, key=lambda s: s.page_number),
            issues=all_issues,
        )

    def get_review_queue(
        self,
        document_id: str,
        *,
        current_user_id: str | None = None,
        check_owner: bool = False,
        is_admin: bool = False,
    ) -> OcrReviewQueueResponse:
        """Return all OCR-extracted blocks and uncertainty/duplicate metadata for user review."""
        document = self.document_service.get_document(
            document_id,
            current_user_id=current_user_id,
            check_owner=check_owner,
            is_admin=is_admin,
        )
        items: list[OcrUncertainRegion] = []
        uncertain_count = 0
        for page in document.pages:
            for blk in page.blocks:
                if blk.ocr_metadata is None:
                    continue
                meta = blk.ocr_metadata
                if meta.uncertain:
                    uncertain_count += 1
                items.append(
                    OcrUncertainRegion(
                        block_id=blk.block_id,
                        page_number=page.page_number,
                        content=blk.content,
                        original_content=meta.original_content,
                        confidence=meta.confidence,
                        uncertain=meta.uncertain,
                        uncertainty_reasons=meta.uncertainty_reasons,
                        duplicate_of_block_id=meta.duplicate_of_block_id,
                        review_status=meta.review_status,
                    )
                )
        return OcrReviewQueueResponse(
            document_id=document_id,
            total_ocr_blocks=len(items),
            uncertain_count=uncertain_count,
            items=items,
        )

    def apply_correction(
        self,
        document_id: str,
        block_id: str,
        request: OcrCorrectionRequest,
        *,
        current_user_id: str | None = None,
        check_owner: bool = False,
        is_admin: bool = False,
    ) -> OcrCorrectionResponse:
        """Apply a user correction or acceptance to an OCR block while keeping original provenance."""
        document = self.document_service.get_document(
            document_id,
            current_user_id=current_user_id,
            check_owner=check_owner,
            is_admin=is_admin,
        )
        target_page: Page | None = None
        target_block: Block | None = None
        for page in document.pages:
            for blk in page.blocks:
                if blk.block_id == block_id:
                    target_page = page
                    target_block = blk
                    break
            if target_block is not None:
                break

        if target_block is None or target_page is None:
            raise ResourceNotFoundError(
                f"Block '{block_id}' not found in document '{document_id}'",
                details={"document_id": document_id, "block_id": block_id},
            )
        if target_block.ocr_metadata is None:
            raise ValidationError(
                f"Block '{block_id}' is not an OCR-extracted block.",
                code="not_an_ocr_block",
            )

        meta = target_block.ocr_metadata
        if meta.original_content is None:
            meta.original_content = target_block.content

        if request.corrected_content is not None:
            target_block.content = request.corrected_content
            target_block.source_metadata["char_count"] = len(request.corrected_content)
            target_block.source_metadata["word_count"] = len(request.corrected_content.split())

        meta.review_status = request.review_status
        meta.uncertain = False
        meta.corrected_by = request.corrected_by or "user"
        meta.corrected_at = utc_now()
        meta.correction_note = request.correction_note

        # Update page OCR status if no uncertain OCR blocks remain on this page
        still_uncertain = any(
            b.ocr_metadata is not None and b.ocr_metadata.uncertain for b in target_page.blocks
        )
        if not still_uncertain:
            target_page.ocr_status = OcrPageStatus.COMPLETED

        self._persist_document_after_ocr(document)
        with self.db.session_scope() as session:
            DocumentRepository(session).record_ocr_correction(
                document_id=document_id,
                block_id=target_block.block_id,
                owner_id=document.owner_id,
                original_ocr_text=meta.original_content or "",
                corrected_text=target_block.content or "",
                review_status=meta.review_status.value,
                notes=request.correction_note,
            )
        return OcrCorrectionResponse(
            document_id=document_id,
            block_id=target_block.block_id,
            page_number=target_page.page_number,
            content=target_block.content,
            original_content=meta.original_content,
            review_status=meta.review_status,
        )

    def _acquire_target_image(
        self,
        *,
        pdf_doc: pymupdf.Document | None,
        page: Page,
        target: OcrTarget,
        asset_by_id: dict[str, Asset],
        target_dpi: int,
    ) -> tuple[bytes, BoundingBox, int | None]:
        if target.mode == "image_region" and target.asset_id and target.asset_id in asset_by_id:
            asset = asset_by_id[target.asset_id]
            img_bytes = self.storage.read_bytes(asset.storage_key)
            bbox = asset.bounding_box or BoundingBox.from_page_coords(
                0.0, 0.0, page.width, page.height, page.width, page.height
            )
            return img_bytes, bbox, None

        full_bbox = BoundingBox.from_page_coords(
            0.0, 0.0, page.width, page.height, page.width, page.height
        )
        if pdf_doc is not None and 1 <= page.page_number <= pdf_doc.page_count:
            fitz_page = pdf_doc[page.page_number - 1]
            pixmap = fitz_page.get_pixmap(dpi=target_dpi)
            return pixmap.tobytes("png"), full_bbox, target_dpi

        # Fallback: if a DOCX/PPTX page has an image asset, OCR its first asset
        for blk in page.blocks:
            if blk.asset_id and blk.asset_id in asset_by_id:
                asset = asset_by_id[blk.asset_id]
                return self.storage.read_bytes(asset.storage_key), blk.bounding_box, None

        raise ValidationError(
            f"No renderable image source available for OCR on page {page.page_number}.",
            code="missing_ocr_source",
        )

    def _store_preprocessed_asset(
        self,
        *,
        document: Document,
        page: Page,
        preprocessed_bytes: bytes,
        width_px: int,
        height_px: int,
        region_bbox: BoundingBox,
        seq: int,
        meta: dict[str, Any],
    ) -> Asset:
        asset_id = f"ast_ocr_{document.document_id}_p{page.page_number:04d}_{seq:03d}"
        storage_key = f"documents/{document.document_id}/assets/{asset_id}.png"
        saved_key = self.storage.save_bytes(storage_key, preprocessed_bytes)
        return Asset(
            asset_id=asset_id,
            document_id=document.document_id,
            page_id=page.page_id,
            page_number=page.page_number,
            asset_type=AssetType.OCR_PREPROCESSED,
            mime_type="image/png",
            file_extension="png",
            storage_key=saved_key,
            sha256=hashlib.sha256(preprocessed_bytes).hexdigest(),
            byte_size=len(preprocessed_bytes),
            width_px=width_px,
            height_px=height_px,
            bounding_box=region_bbox,
            source_metadata=meta,
        )

    def _build_ocr_blocks(
        self,
        *,
        document: Document,
        page: Page,
        raw_ocr: dict[str, Any],
        region_bbox: BoundingBox,
        image_width_px: int,
        image_height_px: int,
        preprocessed_asset_id: str,
        preprocessing_meta: dict[str, Any],
        target: OcrTarget,
        seq_offset: int,
    ) -> list[Block]:
        words_raw = raw_ocr.get("words", [])
        if not words_raw:
            return []

        scale_x = region_bbox.width / max(float(image_width_px), 1.0)
        scale_y = region_bbox.height / max(float(image_height_px), 1.0)

        grouped: dict[tuple[int, int], list[dict[str, Any]]] = defaultdict(list)
        for w in words_raw:
            grouped[(int(w.get("block_num", 1)), int(w.get("par_num", 1)))].append(w)

        blocks: list[Block] = []
        for idx, ((_, _), group_words) in enumerate(sorted(grouped.items())):
            group_words.sort(key=lambda w: (int(w.get("line_num", 0)), int(w.get("left", 0))))
            ocr_words: list[OcrWord] = []
            lines_map: dict[int, list[str]] = defaultdict(list)

            min_x0 = float("inf")
            min_y0 = float("inf")
            max_x1 = 0.0
            max_y1 = 0.0

            for w in group_words:
                wx0 = region_bbox.x0 + float(w["left"]) * scale_x
                wy0 = region_bbox.y0 + float(w["top"]) * scale_y
                wx1 = wx0 + max(1.0, float(w["width"]) * scale_x)
                wy1 = wy0 + max(1.0, float(w["height"]) * scale_y)

                w_bbox = BoundingBox.from_page_coords(wx0, wy0, wx1, wy1, page.width, page.height)
                min_x0 = min(min_x0, w_bbox.x0)
                min_y0 = min(min_y0, w_bbox.y0)
                max_x1 = max(max_x1, w_bbox.x1)
                max_y1 = max(max_y1, w_bbox.y1)

                ocr_words.append(
                    OcrWord(
                        text=w["text"],
                        confidence=float(w["confidence"]),
                        bounding_box=w_bbox,
                    )
                )
                lines_map[int(w.get("line_num", 1))].append(w["text"])

            content = "\n".join(" ".join(tokens) for _, tokens in sorted(lines_map.items())).strip()
            if not content:
                continue

            blk_bbox = BoundingBox.from_page_coords(
                min_x0, min_y0, max(min_x0, max_x1), max(min_y0, max_y1), page.width, page.height
            )
            mean_conf = round(sum(w.confidence for w in ocr_words) / len(ocr_words), 2)
            block_seq = seq_offset + idx
            block_id = f"{page.page_id}_ocr_{block_seq:04d}"

            blocks.append(
                Block(
                    block_id=block_id,
                    document_id=document.document_id,
                    page_id=page.page_id,
                    page_number=page.page_number,
                    block_type=BlockType.PARAGRAPH,
                    content=content,
                    asset_id=target.asset_id,
                    bounding_box=blk_bbox,
                    physical_position=PhysicalPosition(
                        page_number=page.page_number,
                        x0=blk_bbox.x0,
                        y0=blk_bbox.y0,
                        x1=blk_bbox.x1,
                        y1=blk_bbox.y1,
                        raw_index=len(page.blocks) + block_seq,
                    ),
                    reading_order=len(page.blocks) + block_seq,
                    source_metadata={
                        "extractor": f"ocr:{self.ocr_engine.engine_name}",
                        "ocr_target_mode": target.mode,
                        "ocr_target_reason": target.reason,
                        "line_count": len(lines_map),
                        "char_count": len(content),
                        "word_count": len(content.split()),
                    },
                    ocr_metadata=OcrBlockMetadata(
                        ocr_applied=True,
                        engine=str(raw_ocr.get("engine", self.ocr_engine.engine_name)),
                        language=str(raw_ocr.get("language", self.settings.ocr_default_language)),
                        confidence=mean_conf,
                        words=ocr_words,
                        preprocessing=preprocessing_meta,
                        preprocessed_asset_id=preprocessed_asset_id,
                        original_content=content,
                    ),
                )
            )
        return blocks

    def _persist_document_after_ocr(
        self,
        document: Document,
        *,
        extra_issues: list[ValidationIssue] | None = None,
    ) -> None:
        report = self.extraction_validator.validate(document, extra_issues=extra_issues)
        document.validation_report = report
        document.processing_status = (
            JobStatus.COMPLETED_WITH_WARNINGS if report.has_warnings else JobStatus.COMPLETED
        )
        self.document_service.persist_document(document)
