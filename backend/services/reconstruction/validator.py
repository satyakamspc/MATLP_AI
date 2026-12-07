"""Structural, content-preservation, and optional visual validation for reconstructed exports."""

from io import BytesIO

import docx
import numpy as np
import pptx
import pymupdf
from pptx.enum.shapes import MSO_SHAPE_TYPE

from backend.schemas.common import BlockType
from backend.schemas.reconstruction import (
    ExportFormat,
    ExportValidationReport,
    ExportWarning,
    ReconstructedDocumentModel,
    ReconstructionMode,
    ReconstructionOptions,
    VisualComparisonMetric,
)
from backend.services.reconstruction.pdf_reconstructor import ReconstructResult
from backend.storage.base import StorageBackend


class ExportValidator:
    """Validates generated PDF, DOCX, and PPTX files by re-parsing them independently."""

    def __init__(self, *, storage: StorageBackend) -> None:
        self.storage = storage

    def validate(
        self,
        *,
        model: ReconstructedDocumentModel,
        options: ReconstructionOptions,
        result: ReconstructResult,
        source_original_key: str | None = None,
    ) -> ExportValidationReport:
        warnings: list[ExportWarning] = list(result.warnings)
        file_bytes = result.file_bytes

        expected_pages = len(model.pages)
        expected_text_elems = [
            e
            for p in model.pages
            for e in p.elements
            if e.block_type not in {BlockType.IMAGE, BlockType.TABLE} and (e.rendered_text or "").strip()
        ]
        expected_tables = sum(1 for p in model.pages for e in p.elements if e.block_type == BlockType.TABLE)
        expected_images = result.images_rendered

        if not file_bytes:
            warnings.append(
                ExportWarning(code="empty_output_file", message="Generated export file is empty.", severity="error")
            )
            return ExportValidationReport(
                is_valid=False,
                has_warnings=True,
                output_format=options.output_format,
                file_size_bytes=0,
                expected_pages=expected_pages,
                warnings=warnings,
            )

        if options.output_format == ExportFormat.PDF:
            report = self._validate_pdf(
                file_bytes=file_bytes,
                model=model,
                options=options,
                result=result,
                expected_pages=expected_pages,
                expected_text_elems=expected_text_elems,
                expected_tables=expected_tables,
                expected_images=expected_images,
                warnings=warnings,
                source_original_key=source_original_key,
            )
        elif options.output_format == ExportFormat.DOCX:
            report = self._validate_docx(
                file_bytes=file_bytes,
                model=model,
                expected_pages=expected_pages,
                expected_text_elems=expected_text_elems,
                expected_tables=expected_tables,
                expected_images=expected_images,
                warnings=warnings,
            )
        else:
            report = self._validate_pptx(
                file_bytes=file_bytes,
                model=model,
                expected_pages=expected_pages,
                expected_text_elems=expected_text_elems,
                expected_tables=expected_tables,
                expected_images=expected_images,
                result=result,
                warnings=warnings,
            )

        return report

    def _validate_pdf(
        self,
        *,
        file_bytes: bytes,
        model: ReconstructedDocumentModel,
        options: ReconstructionOptions,
        result: ReconstructResult,
        expected_pages: int,
        expected_text_elems: list,
        expected_tables: int,
        expected_images: int,
        warnings: list[ExportWarning],
        source_original_key: str | None,
    ) -> ExportValidationReport:
        oob_count = result.out_of_bounds_count
        visual_metrics: list[VisualComparisonMetric] = []

        try:
            with pymupdf.open(stream=file_bytes, filetype="pdf") as out_pdf:
                actual_pages = out_pdf.page_count
                extracted_parts: list[str] = []
                actual_images = 0

                for p_idx in range(actual_pages):
                    p = out_pdf[p_idx]
                    extracted_parts.append(p.get_text())
                    actual_images += len(p.get_images(full=True))
                    w_pt, h_pt = float(p.rect.width), float(p.rect.height)
                    for blk in p.get_text("blocks"):
                        if len(blk) >= 4:
                            bx0, by0, bx1, by1 = blk[:4]
                            if bx0 < -2.0 or by0 < -2.0 or bx1 > w_pt + 2.0 or by1 > h_pt + 2.0:
                                oob_count += 1

                full_text = "\n".join(extracted_parts)
                if options.run_visual_comparison and source_original_key and self.storage.exists(source_original_key) and model.source_format == "pdf":
                    visual_metrics = self._compare_pdf_pages_visually(
                        src_bytes=self.storage.read_bytes(source_original_key),
                        out_pdf=out_pdf,
                        page_numbers=[pg.page_number for pg in model.pages],
                        dpi=options.render_dpi,
                        warnings=warnings,
                    )
        except Exception as exc:
            warnings.append(
                ExportWarning(code="pdf_reopen_failed", message=f"Generated PDF failed to reopen: {exc}", severity="error")
            )
            return ExportValidationReport(
                is_valid=False,
                has_warnings=True,
                output_format=ExportFormat.PDF,
                file_size_bytes=len(file_bytes),
                expected_pages=expected_pages,
                warnings=warnings,
            )

        represented, target_present = self._check_text_representation(
            full_text=full_text,
            expected_text_elems=expected_text_elems,
            target_language=model.target_language,
            warnings=warnings,
        )

        min_expected_pages = expected_pages if options.mode == ReconstructionMode.LAYOUT_PRESERVING else 1
        if actual_pages < min_expected_pages:
            warnings.append(
                ExportWarning(
                    code="missing_pages",
                    message=f"Expected at least {min_expected_pages} PDF pages, got {actual_pages}.",
                    severity="error",
                )
            )
        if oob_count > 0:
            warnings.append(
                ExportWarning(
                    code="out_of_bounds_content",
                    message=f"Detected {oob_count} block(s) extending beyond PDF page boundaries.",
                )
            )

        has_errors = any(w.severity == "error" for w in warnings)
        has_warnings = any(w.severity in {"warning", "error"} for w in warnings)
        return ExportValidationReport(
            is_valid=not has_errors,
            has_warnings=has_warnings,
            output_format=ExportFormat.PDF,
            file_size_bytes=len(file_bytes),
            expected_pages=expected_pages,
            actual_pages=actual_pages,
            expected_text_blocks=len(expected_text_elems),
            represented_text_blocks=represented,
            expected_tables=expected_tables,
            actual_tables=result.tables_rendered,
            expected_images=expected_images,
            actual_images=actual_images,
            target_language_present=target_present,
            missing_glyph_count=result.missing_glyph_count,
            overflow_count=result.overflow_count,
            overlap_count=result.overlap_count,
            out_of_bounds_count=oob_count,
            warnings=warnings,
            visual_comparisons=visual_metrics,
        )

    def _validate_docx(
        self,
        *,
        file_bytes: bytes,
        model: ReconstructedDocumentModel,
        expected_pages: int,
        expected_text_elems: list,
        expected_tables: int,
        expected_images: int,
        warnings: list[ExportWarning],
    ) -> ExportValidationReport:
        try:
            doc = docx.Document(BytesIO(file_bytes))
            para_texts = [p.text for p in doc.paragraphs if p.text.strip()]
            table_texts = [
                cell.text
                for tbl in doc.tables
                for row in tbl.rows
                for cell in row.cells
                if cell.text.strip()
            ]
            full_text = "\n".join(para_texts + table_texts)
            actual_tables = len(doc.tables)
            actual_images = sum(
                1
                for rel in doc.part.rels.values()
                if "image" in str(rel.reltype).lower()
            )
        except Exception as exc:
            warnings.append(
                ExportWarning(code="docx_reopen_failed", message=f"Generated DOCX failed to reopen: {exc}", severity="error")
            )
            return ExportValidationReport(
                is_valid=False,
                has_warnings=True,
                output_format=ExportFormat.DOCX,
                file_size_bytes=len(file_bytes),
                expected_pages=expected_pages,
                warnings=warnings,
            )

        represented, target_present = self._check_text_representation(
            full_text=full_text,
            expected_text_elems=expected_text_elems,
            target_language=model.target_language,
            warnings=warnings,
        )
        if actual_tables < expected_tables:
            warnings.append(
                ExportWarning(
                    code="missing_tables",
                    message=f"Expected {expected_tables} DOCX tables, found {actual_tables}.",
                    severity="error",
                )
            )
        if actual_images < expected_images:
            warnings.append(
                ExportWarning(
                    code="missing_images",
                    message=f"Expected {expected_images} DOCX images, found {actual_images}.",
                )
            )

        has_errors = any(w.severity == "error" for w in warnings)
        has_warnings = any(w.severity in {"warning", "error"} for w in warnings)
        return ExportValidationReport(
            is_valid=not has_errors,
            has_warnings=has_warnings,
            output_format=ExportFormat.DOCX,
            file_size_bytes=len(file_bytes),
            expected_pages=expected_pages,
            actual_pages=expected_pages,
            expected_text_blocks=len(expected_text_elems),
            represented_text_blocks=represented,
            expected_tables=expected_tables,
            actual_tables=actual_tables,
            expected_images=expected_images,
            actual_images=actual_images,
            target_language_present=target_present,
            warnings=warnings,
        )

    def _validate_pptx(
        self,
        *,
        file_bytes: bytes,
        model: ReconstructedDocumentModel,
        expected_pages: int,
        expected_text_elems: list,
        expected_tables: int,
        expected_images: int,
        result: ReconstructResult,
        warnings: list[ExportWarning],
    ) -> ExportValidationReport:
        oob_count = 0
        try:
            prs = pptx.Presentation(BytesIO(file_bytes))
            actual_slides = len(prs.slides)
            slide_w_emu = int(prs.slide_width or 0)
            slide_h_emu = int(prs.slide_height or 0)
            parts: list[str] = []
            actual_tables = 0
            actual_images = 0

            for slide in prs.slides:
                for shape in slide.shapes:
                    if shape.left is not None and shape.top is not None and shape.width is not None and shape.height is not None:
                        if (
                            shape.left < -12700 * 4
                            or shape.top < -12700 * 4
                            or (slide_w_emu and shape.left + shape.width > slide_w_emu + 12700 * 4)
                            or (slide_h_emu and shape.top + shape.height > slide_h_emu + 12700 * 4)
                        ):
                            oob_count += 1
                    if shape.shape_type == MSO_SHAPE_TYPE.PICTURE:
                        actual_images += 1
                    if getattr(shape, "has_table", False):
                        actual_tables += 1
                        for row in shape.table.rows:
                            for cell in row.cells:
                                if cell.text.strip():
                                    parts.append(cell.text)
                    if getattr(shape, "has_text_frame", False):
                        for p in shape.text_frame.paragraphs:
                            if p.text.strip():
                                parts.append(p.text)
                if slide.has_notes_slide and slide.notes_slide.notes_text_frame:
                    notes_txt = slide.notes_slide.notes_text_frame.text.strip()
                    if notes_txt:
                        parts.append(notes_txt)

            full_text = "\n".join(parts)
        except Exception as exc:
            warnings.append(
                ExportWarning(code="pptx_reopen_failed", message=f"Generated PPTX failed to reopen: {exc}", severity="error")
            )
            return ExportValidationReport(
                is_valid=False,
                has_warnings=True,
                output_format=ExportFormat.PPTX,
                file_size_bytes=len(file_bytes),
                expected_pages=expected_pages,
                warnings=warnings,
            )

        represented, target_present = self._check_text_representation(
            full_text=full_text,
            expected_text_elems=expected_text_elems,
            target_language=model.target_language,
            warnings=warnings,
        )
        if actual_slides < expected_pages:
            warnings.append(
                ExportWarning(
                    code="missing_slides",
                    message=f"Expected at least {expected_pages} slides, found {actual_slides}.",
                    severity="error",
                )
            )
        if oob_count > 0:
            warnings.append(
                ExportWarning(
                    code="slide_shape_out_of_bounds",
                    message=f"{oob_count} slide shape(s) extend outside slide boundaries.",
                )
            )

        has_errors = any(w.severity == "error" for w in warnings)
        has_warnings = any(w.severity in {"warning", "error"} for w in warnings)
        return ExportValidationReport(
            is_valid=not has_errors,
            has_warnings=has_warnings,
            output_format=ExportFormat.PPTX,
            file_size_bytes=len(file_bytes),
            expected_pages=expected_pages,
            actual_pages=actual_slides,
            expected_text_blocks=len(expected_text_elems),
            represented_text_blocks=represented,
            expected_tables=expected_tables,
            actual_tables=actual_tables,
            expected_images=expected_images,
            actual_images=actual_images,
            target_language_present=target_present,
            overflow_count=result.overflow_count,
            out_of_bounds_count=oob_count,
            warnings=warnings,
        )

    @staticmethod
    def _check_text_representation(
        *,
        full_text: str,
        expected_text_elems: list,
        target_language: str | None,
        warnings: list[ExportWarning],
    ) -> tuple[int, bool]:
        norm_out = " ".join(full_text.split()).lower()
        represented = 0
        translated_seen = False

        for elem in expected_text_elems:
            probe = " ".join((elem.rendered_text or "").split())[:36].lower()
            if probe and probe in norm_out:
                represented += 1
                if elem.is_translated:
                    translated_seen = True
            else:
                # Fallback token overlap check when line breaks or glyph decomposition shifts spacing
                tokens = [t for t in probe.split() if len(t) >= 3][:4]
                if tokens and all(t in norm_out for t in tokens):
                    represented += 1
                    if elem.is_translated:
                        translated_seen = True

        if expected_text_elems and represented < len(expected_text_elems):
            missing_cnt = len(expected_text_elems) - represented
            warnings.append(
                ExportWarning(
                    code="partial_text_representation",
                    message=f"{missing_cnt} text block(s) could not be matched verbatim in exported text.",
                    severity="warning",
                )
            )

        any_translated_expected = any(e.is_translated for e in expected_text_elems)
        target_present = (not any_translated_expected) or translated_seen
        if any_translated_expected and not translated_seen:
            warnings.append(
                ExportWarning(
                    code="target_language_content_not_detected",
                    message=f"Translated content for '{target_language}' was not detected in exported output.",
                    severity="warning",
                )
            )
        return represented, target_present

    @staticmethod
    def _compare_pdf_pages_visually(
        *,
        src_bytes: bytes,
        out_pdf: pymupdf.Document,
        page_numbers: list[int],
        dpi: int,
        warnings: list[ExportWarning],
    ) -> list[VisualComparisonMetric]:
        metrics: list[VisualComparisonMetric] = []
        with pymupdf.open(stream=src_bytes, filetype="pdf") as src_pdf:
            for idx, p_num in enumerate(page_numbers):
                if p_num - 1 >= src_pdf.page_count or idx >= out_pdf.page_count:
                    continue
                src_pix = src_pdf[p_num - 1].get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY)
                rec_pix = out_pdf[idx].get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY)

                src_arr = np.frombuffer(src_pix.samples, dtype=np.uint8).reshape(src_pix.height, src_pix.width)
                rec_arr = np.frombuffer(rec_pix.samples, dtype=np.uint8).reshape(rec_pix.height, rec_pix.width)

                min_h = min(src_arr.shape[0], rec_arr.shape[0])
                min_w = min(src_arr.shape[1], rec_arr.shape[1])
                src_crop = src_arr[:min_h, :min_w].astype(np.float32)
                rec_crop = rec_arr[:min_h, :min_w].astype(np.float32)

                mean_diff = round(float(np.mean(np.abs(src_crop - rec_crop)) / 255.0), 4)
                src_ink = round(float(np.mean(src_crop < 230.0)), 4)
                rec_ink = round(float(np.mean(rec_crop < 230.0)), 4)

                p_warns: list[str] = []
                if src_ink > 0.02 and rec_ink < src_ink * 0.25:
                    msg = f"Page {p_num} reconstructed ink coverage ({rec_ink}) is much lower than source ({src_ink})."
                    p_warns.append(msg)
                    warnings.append(
                        ExportWarning(code="visual_content_drop_suspected", message=msg, page_number=p_num)
                    )
                metrics.append(
                    VisualComparisonMetric(
                        page_number=p_num,
                        mean_pixel_diff=mean_diff,
                        source_ink_ratio=src_ink,
                        reconstructed_ink_ratio=rec_ink,
                        warnings=p_warns,
                    )
                )
        return metrics
