"""PDF reconstructor using PyMuPDF with Unicode font fallback, overflow protection, and tables."""

from dataclasses import dataclass, field
from io import BytesIO

import pymupdf
from PIL import Image

from backend.schemas.common import BlockType
from backend.schemas.reconstruction import (
    ExportWarning,
    ReconstructedDocumentModel,
    ReconstructedElement,
    ReconstructionMode,
    ReconstructionOptions,
)
from backend.services.reconstruction.font_registry import FontRegistry, ResolvedFont
from backend.storage.base import StorageBackend


@dataclass
class ReconstructResult:
    """Binary artifact plus rendering diagnostics emitted during reconstruction."""

    file_bytes: bytes
    warnings: list[ExportWarning] = field(default_factory=list)
    missing_glyph_count: int = 0
    overflow_count: int = 0
    overlap_count: int = 0
    out_of_bounds_count: int = 0
    tables_rendered: int = 0
    images_rendered: int = 0


class PdfReconstructor:
    """Reconstructs ReconstructedDocumentModel into a PDF via PyMuPDF."""

    def __init__(self, *, storage: StorageBackend, font_registry: FontRegistry) -> None:
        self.storage = storage
        self.font_registry = font_registry

    def reconstruct(
        self,
        model: ReconstructedDocumentModel,
        *,
        options: ReconstructionOptions,
    ) -> ReconstructResult:
        pdf = pymupdf.open()
        warnings: list[ExportWarning] = []
        stats = {
            "missing_glyphs": 0,
            "overflows": 0,
            "overlaps": 0,
            "oob": 0,
            "tables": 0,
            "images": 0,
        }

        if model.title:
            pdf.set_metadata({"title": model.title, "author": model.author or ""})

        try:
            if options.mode == ReconstructionMode.LAYOUT_PRESERVING:
                self._render_layout_preserving(pdf, model, options, warnings, stats)
            else:
                self._render_clean_academic(pdf, model, options, warnings, stats)

            if options.include_glossary and model.glossary_notes:
                self._append_glossary_page(pdf, model, options, warnings, stats)

            self._stamp_page_numbers(pdf)
            out_bytes = pdf.tobytes(deflate=True)
        finally:
            pdf.close()

        return ReconstructResult(
            file_bytes=out_bytes,
            warnings=warnings,
            missing_glyph_count=stats["missing_glyphs"],
            overflow_count=stats["overflows"],
            overlap_count=stats["overlaps"],
            out_of_bounds_count=stats["oob"],
            tables_rendered=stats["tables"],
            images_rendered=stats["images"],
        )

    def _render_layout_preserving(
        self,
        pdf: pymupdf.Document,
        model: ReconstructedDocumentModel,
        options: ReconstructionOptions,
        warnings: list[ExportWarning],
        stats: dict[str, int],
    ) -> None:
        for src_page in model.pages:
            page_w = src_page.width if options.preserve_dimensions else 595.0
            page_h = src_page.height if options.preserve_dimensions else 842.0
            page = pdf.new_page(width=page_w, height=page_h)
            reg_fonts: set[str] = set()
            placed_rects: list[pymupdf.Rect] = []
            margin = 24.0

            for elem in src_page.elements:
                if elem.block_type == BlockType.IMAGE:
                    self._place_image_layout(page, elem, page_w, page_h, margin, placed_rects, warnings, stats)
                    continue

                if elem.block_type == BlockType.EQUATION:
                    self._place_equation_layout(
                        pdf, page, elem, model.target_language, options, page_w, page_h, margin, reg_fonts, placed_rects, warnings, stats
                    )
                    continue

                if elem.block_type == BlockType.TABLE and elem.table is not None:
                    page, reg_fonts, placed_rects = self._place_table_flow(
                        pdf,
                        page,
                        elem,
                        model.target_language,
                        options,
                        page_w,
                        page_h,
                        margin,
                        start_y=(elem.bounding_box.y0 if elem.bounding_box else margin),
                        start_x=(elem.bounding_box.x0 if elem.bounding_box else margin),
                        target_width=(elem.bounding_box.width if elem.bounding_box and elem.bounding_box.width >= 80 else page_w - 2 * margin),
                        reg_fonts=reg_fonts,
                        placed_rects=placed_rects,
                        warnings=warnings,
                        stats=stats,
                    )
                    continue

                text = self._compose_element_text(elem)
                if not text:
                    continue

                resolved = self._resolve_and_check_font(
                    text=text,
                    target_language=model.target_language,
                    elem=elem,
                    options=options,
                    warnings=warnings,
                    stats=stats,
                )
                self._ensure_font_registered(page, resolved, reg_fonts)

                bbox = elem.bounding_box
                if bbox is not None and options.preserve_dimensions:
                    x0 = max(margin, min(bbox.x0, page_w - margin - 40.0))
                    y0 = max(margin, min(bbox.y0, page_h - margin - 20.0))
                    x1 = max(x0 + 60.0, min(bbox.x1, page_w - margin))
                    y1 = max(y0 + 18.0, min(bbox.y1, page_h - margin))
                else:
                    x0, y0, x1, y1 = margin, margin, page_w - margin, page_h - margin

                # Shift below any overlapping already-placed rectangle
                candidate = pymupdf.Rect(x0, y0, x1, y1)
                for prev in placed_rects:
                    if candidate.intersects(prev):
                        stats["overlaps"] += 1
                        warnings.append(
                            ExportWarning(
                                code="layout_overlap_shifted",
                                message=f"Block {elem.original_block_id} shifted downward to avoid overlap on page {src_page.page_number}.",
                                page_number=src_page.page_number,
                                block_id=elem.original_block_id,
                            )
                        )
                        shift = (prev.y1 + 6.0) - candidate.y0
                        candidate = pymupdf.Rect(x0, candidate.y0 + shift, x1, candidate.y1 + shift)

                if candidate.y0 >= page_h - margin - 14.0:
                    stats["overflows"] += 1
                    warnings.append(
                        ExportWarning(
                            code="page_overflow_continuation_created",
                            message=f"Block {elem.original_block_id} moved to overflow continuation page.",
                            page_number=src_page.page_number,
                            block_id=elem.original_block_id,
                        )
                    )
                    page = pdf.new_page(width=page_w, height=page_h)
                    reg_fonts = set()
                    placed_rects = []
                    self._ensure_font_registered(page, resolved, reg_fonts)
                    candidate = pymupdf.Rect(x0, margin, x1, margin + max(24.0, y1 - y0))

                fontsize = max(7.5, min(22.0, elem.style.font_size))
                rc = self._try_insert_textbox(page, candidate, text, resolved, fontsize)

                if rc < 0:
                    # Expand downward up to bottom margin
                    stats["overflows"] += 1
                    warnings.append(
                        ExportWarning(
                            code="text_overflow_reflowed",
                            message=f"Block {elem.original_block_id} expanded beyond original height on page {src_page.page_number}.",
                            page_number=src_page.page_number,
                            block_id=elem.original_block_id,
                        )
                    )
                    expanded = pymupdf.Rect(candidate.x0, candidate.y0, candidate.x1, page_h - margin)
                    rc2 = self._try_insert_textbox(page, expanded, text, resolved, fontsize)
                    if rc2 >= 0:
                        placed_rects.append(expanded)
                    else:
                        # Spill across continuation page cleanly without clipping any text
                        page, reg_fonts, placed_rects = self._spill_text_across_pages(
                            pdf=pdf,
                            page=page,
                            text=text,
                            resolved=resolved,
                            fontsize=fontsize,
                            x0=candidate.x0,
                            y0=candidate.y0,
                            x1=candidate.x1,
                            page_w=page_w,
                            page_h=page_h,
                            margin=margin,
                            reg_fonts=reg_fonts,
                            placed_rects=placed_rects,
                        )
                else:
                    placed_rects.append(candidate)

    def _render_clean_academic(
        self,
        pdf: pymupdf.Document,
        model: ReconstructedDocumentModel,
        options: ReconstructionOptions,
        warnings: list[ExportWarning],
        stats: dict[str, int],
    ) -> None:
        page_w, page_h = 595.0, 842.0
        margin = 54.0
        content_w = page_w - 2 * margin
        page = pdf.new_page(width=page_w, height=page_h)
        reg_fonts: set[str] = set()
        cursor_y = margin

        if model.title:
            title_font = self.font_registry.resolve_for_text(
                text=model.title,
                target_language=model.target_language,
                is_bold=True,
                overrides=options.font_overrides,
            )
            self._ensure_font_registered(page, title_font, reg_fonts)
            title_rect = pymupdf.Rect(margin, cursor_y, page_w - margin, cursor_y + 38.0)
            self._try_insert_textbox(page, title_rect, model.title, title_font, 17.0)
            cursor_y += 44.0

        for src_page in model.pages:
            for elem in src_page.elements:
                if elem.block_type == BlockType.IMAGE:
                    if not elem.asset_storage_key or not self.storage.exists(elem.asset_storage_key):
                        continue
                    img_bytes = self.storage.read_bytes(elem.asset_storage_key)
                    target_w, target_h = self._fit_image_dimensions(img_bytes, max_w=content_w, max_h=240.0)
                    if cursor_y + target_h > page_h - margin:
                        page = pdf.new_page(width=page_w, height=page_h)
                        reg_fonts = set()
                        cursor_y = margin
                    rect = pymupdf.Rect(margin, cursor_y, margin + target_w, cursor_y + target_h)
                    page.insert_image(rect, stream=img_bytes, keep_proportion=True)
                    stats["images"] += 1
                    cursor_y += target_h + 10.0
                    continue

                if elem.block_type == BlockType.TABLE and elem.table is not None:
                    if cursor_y + 80.0 > page_h - margin:
                        page = pdf.new_page(width=page_w, height=page_h)
                        reg_fonts = set()
                        cursor_y = margin
                    page, reg_fonts, placed = self._place_table_flow(
                        pdf,
                        page,
                        elem,
                        model.target_language,
                        options,
                        page_w,
                        page_h,
                        margin,
                        start_y=cursor_y,
                        start_x=margin,
                        target_width=content_w,
                        reg_fonts=reg_fonts,
                        placed_rects=[],
                        warnings=warnings,
                        stats=stats,
                    )
                    cursor_y = (placed[-1].y1 + 12.0) if placed else margin + 12.0
                    continue

                text = self._compose_element_text(elem)
                if not text:
                    continue

                resolved = self._resolve_and_check_font(
                    text=text,
                    target_language=model.target_language,
                    elem=elem,
                    options=options,
                    warnings=warnings,
                    stats=stats,
                )
                fontsize = self._clean_fontsize(elem)
                est_h = self._estimate_text_height(text, content_w, fontsize)

                if cursor_y + min(est_h, 60.0) > page_h - margin:
                    page = pdf.new_page(width=page_w, height=page_h)
                    reg_fonts = set()
                    cursor_y = margin

                self._ensure_font_registered(page, resolved, reg_fonts)
                if cursor_y + est_h <= page_h - margin:
                    rect = pymupdf.Rect(margin, cursor_y, page_w - margin, page_h - margin)
                    rc = self._try_insert_textbox(page, rect, text, resolved, fontsize)
                    if rc >= 0:
                        used_h = max(fontsize * 1.4, (page_h - margin - cursor_y) - rc + 4.0)
                        cursor_y += used_h + 6.0
                        continue

                page, reg_fonts, placed = self._spill_text_across_pages(
                    pdf=pdf,
                    page=page,
                    text=text,
                    resolved=resolved,
                    fontsize=fontsize,
                    x0=margin,
                    y0=cursor_y,
                    x1=page_w - margin,
                    page_w=page_w,
                    page_h=page_h,
                    margin=margin,
                    reg_fonts=reg_fonts,
                    placed_rects=[],
                )
                cursor_y = (placed[-1].y1 + 8.0) if placed else margin

    def _place_image_layout(
        self,
        page: pymupdf.Page,
        elem: ReconstructedElement,
        page_w: float,
        page_h: float,
        margin: float,
        placed_rects: list[pymupdf.Rect],
        warnings: list[ExportWarning],
        stats: dict[str, int],
    ) -> None:
        if not elem.asset_storage_key or not self.storage.exists(elem.asset_storage_key):
            warnings.append(
                ExportWarning(
                    code="missing_image_asset_skipped",
                    message=f"Image asset missing for block {elem.original_block_id}.",
                    page_number=elem.page_number,
                    block_id=elem.original_block_id,
                )
            )
            return

        img_bytes = self.storage.read_bytes(elem.asset_storage_key)
        bbox = elem.bounding_box
        if bbox is not None:
            rect = pymupdf.Rect(
                max(margin, bbox.x0),
                max(margin, bbox.y0),
                min(page_w - margin, max(bbox.x0 + 20.0, bbox.x1)),
                min(page_h - margin, max(bbox.y0 + 20.0, bbox.y1)),
            )
        else:
            w, h = self._fit_image_dimensions(img_bytes, max_w=page_w - 2 * margin, max_h=220.0)
            rect = pymupdf.Rect(margin, margin, margin + w, margin + h)

        page.insert_image(rect, stream=img_bytes, keep_proportion=True)
        placed_rects.append(rect)
        stats["images"] += 1

    def _place_equation_layout(
        self,
        pdf: pymupdf.Document,
        page: pymupdf.Page,
        elem: ReconstructedElement,
        target_language: str | None,
        options: ReconstructionOptions,
        page_w: float,
        page_h: float,
        margin: float,
        reg_fonts: set[str],
        placed_rects: list[pymupdf.Rect],
        warnings: list[ExportWarning],
        stats: dict[str, int],
    ) -> None:
        text = self._compose_element_text(elem) or ""
        resolved = self.font_registry.resolve_for_text(
            text=text,
            target_language=target_language,
            is_bold=False,
            overrides=options.font_overrides,
        )
        missing = self.font_registry.inspect_missing_glyphs(text, resolved)
        bbox = elem.bounding_box
        rect = (
            pymupdf.Rect(
                max(margin, bbox.x0),
                max(margin, bbox.y0),
                min(page_w - margin, max(bbox.x0 + 40.0, bbox.x1)),
                min(page_h - margin, max(bbox.y0 + 20.0, bbox.y1)),
            )
            if bbox is not None
            else pymupdf.Rect(margin, margin, page_w - margin, margin + 36.0)
        )

        # If symbols cannot be rendered cleanly with installed fonts and we have an equation-region snapshot, embed it
        if missing and elem.asset_storage_key and self.storage.exists(elem.asset_storage_key):
            img_bytes = self.storage.read_bytes(elem.asset_storage_key)
            page.insert_image(rect, stream=img_bytes, keep_proportion=True)
            placed_rects.append(rect)
            stats["images"] += 1
            warnings.append(
                ExportWarning(
                    code="equation_snapshot_used_for_symbols",
                    message=f"Equation block {elem.original_block_id} rendered from preserved PNG region due to missing math glyphs.",
                    severity="info",
                    page_number=elem.page_number,
                    block_id=elem.original_block_id,
                )
            )
            return

        if missing:
            stats["missing_glyphs"] += len(missing)
            warnings.append(
                ExportWarning(
                    code="missing_equation_glyphs",
                    message=f"Equation block {elem.original_block_id} has {len(missing)} unsupported symbol glyph(s).",
                    page_number=elem.page_number,
                    block_id=elem.original_block_id,
                    details={"missing_chars": missing[:10]},
                )
            )

        self._ensure_font_registered(page, resolved, reg_fonts)
        rc = self._try_insert_textbox(page, rect, text, resolved, max(9.0, elem.style.font_size))
        if rc < 0:
            expanded = pymupdf.Rect(rect.x0, rect.y0, page_w - margin, min(page_h - margin, rect.y0 + 80.0))
            self._try_insert_textbox(page, expanded, text, resolved, max(9.0, elem.style.font_size))
            placed_rects.append(expanded)
        else:
            placed_rects.append(rect)

    def _place_table_flow(
        self,
        pdf: pymupdf.Document,
        page: pymupdf.Page,
        elem: ReconstructedElement,
        target_language: str | None,
        options: ReconstructionOptions,
        page_w: float,
        page_h: float,
        margin: float,
        *,
        start_y: float,
        start_x: float,
        target_width: float,
        reg_fonts: set[str],
        placed_rects: list[pymupdf.Rect],
        warnings: list[ExportWarning],
        stats: dict[str, int],
    ) -> tuple[pymupdf.Page, set[str], list[pymupdf.Rect]]:
        assert elem.table is not None
        rows = elem.table.rows
        if not rows:
            return page, reg_fonts, placed_rects

        col_count = max(1, elem.table.col_count)
        col_w = max(40.0, target_width / col_count)
        cursor_y = max(margin, start_y)
        x0 = max(margin, min(start_x, page_w - margin - col_w))

        for r_idx, row in enumerate(rows):
            row_text = " ".join(row)
            resolved = self._resolve_and_check_font(
                text=row_text,
                target_language=target_language,
                elem=elem,
                options=options,
                warnings=warnings,
                stats=stats,
                force_bold=(r_idx == 0),
            )
            max_lines = max(
                1,
                max(self._estimate_lines(cell or " ", col_w - 8.0, 9.5) for cell in row),
            )
            row_h = max(20.0, max_lines * 13.0 + 6.0)

            if cursor_y + row_h > page_h - margin:
                warnings.append(
                    ExportWarning(
                        code="table_split_across_pages",
                        message=f"Table {elem.original_block_id} continued across page break.",
                        severity="info",
                        page_number=elem.page_number,
                        block_id=elem.original_block_id,
                    )
                )
                page = pdf.new_page(width=page_w, height=page_h)
                reg_fonts = set()
                placed_rects = []
                cursor_y = margin

            self._ensure_font_registered(page, resolved, reg_fonts)
            for c_idx in range(col_count):
                cell_val = row[c_idx] if c_idx < len(row) else ""
                cx0 = x0 + c_idx * col_w
                cell_rect = pymupdf.Rect(cx0, cursor_y, min(page_w - margin, cx0 + col_w), cursor_y + row_h)
                page.draw_rect(cell_rect, color=(0.55, 0.58, 0.65), width=0.6)
                inner = pymupdf.Rect(cell_rect.x0 + 3.0, cell_rect.y0 + 3.0, cell_rect.x1 - 3.0, cell_rect.y1 - 2.0)
                self._try_insert_textbox(page, inner, cell_val, resolved, 9.5)

            placed_rects.append(pymupdf.Rect(x0, cursor_y, min(page_w - margin, x0 + col_w * col_count), cursor_y + row_h))
            cursor_y += row_h

        stats["tables"] += 1
        return page, reg_fonts, placed_rects

    def _spill_text_across_pages(
        self,
        *,
        pdf: pymupdf.Document,
        page: pymupdf.Page,
        text: str,
        resolved: ResolvedFont,
        fontsize: float,
        x0: float,
        y0: float,
        x1: float,
        page_w: float,
        page_h: float,
        margin: float,
        reg_fonts: set[str],
        placed_rects: list[pymupdf.Rect],
    ) -> tuple[pymupdf.Page, set[str], list[pymupdf.Rect]]:
        words = text.split()
        if not words:
            return page, reg_fonts, placed_rects

        cursor_y = y0
        idx = 0
        while idx < len(words):
            avail_h = (page_h - margin) - cursor_y
            if avail_h < fontsize * 2.0:
                page = pdf.new_page(width=page_w, height=page_h)
                reg_fonts = set()
                placed_rects = []
                self._ensure_font_registered(page, resolved, reg_fonts)
                cursor_y = margin
                avail_h = (page_h - margin) - cursor_y

            box = pymupdf.Rect(x0, cursor_y, x1, page_h - margin)
            # Binary search how many words fit inside box without clipping
            lo, hi = idx + 1, len(words)
            best = idx + 1
            while lo <= hi:
                mid = (lo + hi) // 2
                snippet = " ".join(words[idx:mid])
                est = self._estimate_text_height(snippet, max(40.0, x1 - x0), fontsize)
                if est <= avail_h:
                    best = mid
                    lo = mid + 1
                else:
                    hi = mid - 1

            chunk = " ".join(words[idx:best])
            rc = self._try_insert_textbox(page, box, chunk, resolved, fontsize)
            if rc < 0 and best > idx + 1:
                best = max(idx + 1, best - max(1, (best - idx) // 4))
                chunk = " ".join(words[idx:best])
                rc = self._try_insert_textbox(page, box, chunk, resolved, fontsize)

            used_h = max(fontsize * 1.4, avail_h - max(0.0, rc))
            placed_rects.append(pymupdf.Rect(x0, cursor_y, x1, min(page_h - margin, cursor_y + used_h)))
            idx = best
            if idx < len(words):
                page = pdf.new_page(width=page_w, height=page_h)
                reg_fonts = set()
                placed_rects = []
                self._ensure_font_registered(page, resolved, reg_fonts)
                cursor_y = margin

        return page, reg_fonts, placed_rects

    def _append_glossary_page(
        self,
        pdf: pymupdf.Document,
        model: ReconstructedDocumentModel,
        options: ReconstructionOptions,
        warnings: list[ExportWarning],
        stats: dict[str, int],
    ) -> None:
        page = pdf.new_page(width=595.0, height=842.0)
        reg_fonts: set[str] = set()
        margin = 54.0
        cursor_y = margin
        heading_font = self.font_registry.resolve_for_text(
            text="Glossary Appendix",
            target_language="en",
            is_bold=True,
            overrides=options.font_overrides,
        )
        self._ensure_font_registered(page, heading_font, reg_fonts)
        self._try_insert_textbox(page, pymupdf.Rect(margin, cursor_y, 541.0, cursor_y + 30.0), "Glossary Appendix", heading_font, 15.0)
        cursor_y += 34.0

        for item in model.glossary_notes:
            line = f"{item['term']} => {item['preferred_translation']}"
            if item.get("definition"):
                line += f" — {item['definition']}"
            fnt = self.font_registry.resolve_for_text(
                text=line,
                target_language=model.target_language,
                overrides=options.font_overrides,
            )
            missing = self.font_registry.inspect_missing_glyphs(line, fnt)
            if missing:
                stats["missing_glyphs"] += len(missing)
            self._ensure_font_registered(page, fnt, reg_fonts)
            if cursor_y + 28.0 > 842.0 - margin:
                page = pdf.new_page(width=595.0, height=842.0)
                reg_fonts = set()
                self._ensure_font_registered(page, fnt, reg_fonts)
                cursor_y = margin
            self._try_insert_textbox(page, pymupdf.Rect(margin, cursor_y, 541.0, cursor_y + 32.0), line, fnt, 10.5)
            cursor_y += 28.0

    def _resolve_and_check_font(
        self,
        *,
        text: str,
        target_language: str | None,
        elem: ReconstructedElement,
        options: ReconstructionOptions,
        warnings: list[ExportWarning],
        stats: dict[str, int],
        force_bold: bool = False,
    ) -> ResolvedFont:
        resolved = self.font_registry.resolve_for_text(
            text=text,
            target_language=target_language,
            is_bold=force_bold or elem.style.is_bold,
            is_italic=elem.style.is_italic,
            overrides=options.font_overrides,
        )
        missing = self.font_registry.inspect_missing_glyphs(text, resolved)
        if missing:
            stats["missing_glyphs"] += len(missing)
            warnings.append(
                ExportWarning(
                    code="missing_glyphs_detected",
                    message=(
                        f"{len(missing)} character(s) in block {elem.original_block_id} lack glyphs in "
                        f"font '{resolved.alias}' (script={resolved.script})."
                    ),
                    page_number=elem.page_number,
                    block_id=elem.original_block_id,
                    details={"missing_chars": missing[:10], "script": resolved.script},
                )
            )
        return resolved

    @staticmethod
    def _ensure_font_registered(
        page: pymupdf.Page,
        resolved: ResolvedFont,
        registered: set[str],
    ) -> None:
        if resolved.font_file is None or resolved.alias in registered:
            return
        page.insert_font(fontname=resolved.alias, fontfile=str(resolved.font_file))
        registered.add(resolved.alias)

    @staticmethod
    def _try_insert_textbox(
        page: pymupdf.Page,
        rect: pymupdf.Rect,
        text: str,
        resolved: ResolvedFont,
        fontsize: float,
    ) -> float:
        fontname = resolved.alias if resolved.font_file is not None else resolved.builtin_name
        return float(
            page.insert_textbox(
                rect,
                text,
                fontname=fontname,
                fontsize=fontsize,
                align=pymupdf.TEXT_ALIGN_LEFT,
            )
        )

    @staticmethod
    def _compose_element_text(elem: ReconstructedElement) -> str:
        base = (elem.rendered_text or "").strip()
        if not base:
            return ""
        if elem.footnotes:
            return f"{base}\n{' '.join(elem.footnotes)}"
        return base

    @staticmethod
    def _clean_fontsize(elem: ReconstructedElement) -> float:
        if elem.block_type == BlockType.HEADING:
            return {1: 17.0, 2: 14.5, 3: 13.0}.get(elem.heading_level, 12.0)
        if elem.block_type == BlockType.CAPTION:
            return 9.5
        if elem.block_type == BlockType.SPEAKER_NOTES:
            return 9.5
        return 11.0

    @staticmethod
    def _estimate_lines(text: str, width: float, fontsize: float) -> int:
        chars_per_line = max(12, int(width / max(4.5, fontsize * 0.52)))
        total = 0
        for line in text.splitlines() or [text]:
            total += max(1, (len(line) + chars_per_line - 1) // chars_per_line)
        return total

    @classmethod
    def _estimate_text_height(cls, text: str, width: float, fontsize: float) -> float:
        lines = cls._estimate_lines(text, width, fontsize)
        return lines * (fontsize * 1.42) + 4.0

    @staticmethod
    def _stamp_page_numbers(pdf: pymupdf.Document) -> None:
        total = pdf.page_count
        for idx in range(total):
            p = pdf[idx]
            w_pt, h_pt = float(p.rect.width), float(p.rect.height)
            footer_rect = pymupdf.Rect(24.0, max(0.0, h_pt - 22.0), max(80.0, w_pt - 24.0), max(16.0, h_pt - 4.0))
            p.insert_textbox(
                footer_rect,
                f"Page {idx + 1} of {total}",
                fontname="helv",
                fontsize=8.0,
                color=(0.45, 0.48, 0.54),
                align=pymupdf.TEXT_ALIGN_CENTER,
            )

    @staticmethod
    def _fit_image_dimensions(image_bytes: bytes, *, max_w: float, max_h: float) -> tuple[float, float]:
        try:
            with Image.open(BytesIO(image_bytes)) as img:
                w, h = float(img.width), float(img.height)
            scale = min(max_w / max(w, 1.0), max_h / max(h, 1.0), 1.0)
            return max(24.0, w * scale), max(24.0, h * scale)
        except Exception:
            return min(max_w, 240.0), min(max_h, 140.0)
