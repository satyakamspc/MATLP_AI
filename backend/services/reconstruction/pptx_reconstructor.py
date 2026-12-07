"""PPTX reconstructor using python-pptx preserving slides, shapes, tables, images, and notes."""

from io import BytesIO

import pptx
from PIL import Image
from pptx.util import Pt

from backend.schemas.common import BlockType
from backend.schemas.reconstruction import (
    ExportWarning,
    ReconstructedDocumentModel,
    ReconstructedElement,
    ReconstructionMode,
    ReconstructionOptions,
)
from backend.services.reconstruction.font_registry import FontRegistry
from backend.services.reconstruction.pdf_reconstructor import ReconstructResult
from backend.storage.base import StorageBackend


class PptxReconstructor:
    """Reconstructs ReconstructedDocumentModel into a PPTX deck with overflow handling."""

    def __init__(self, *, storage: StorageBackend, font_registry: FontRegistry) -> None:
        self.storage = storage
        self.font_registry = font_registry

    def reconstruct(
        self,
        model: ReconstructedDocumentModel,
        *,
        options: ReconstructionOptions,
    ) -> ReconstructResult:
        prs = pptx.Presentation()
        first_page = model.pages[0]
        if options.preserve_dimensions and model.source_format == "pptx":
            slide_w, slide_h = first_page.width, first_page.height
        else:
            slide_w, slide_h = 960.0, 540.0

        prs.slide_width = Pt(slide_w)
        prs.slide_height = Pt(slide_h)
        if model.title:
            prs.core_properties.title = model.title
        if model.author:
            prs.core_properties.author = model.author

        warnings: list[ExportWarning] = []
        overflow_count = 0
        tables_rendered = 0
        images_rendered = 0

        blank_layout = prs.slide_layouts[min(6, len(prs.slide_layouts) - 1)]

        for src_page in model.pages:
            slide = prs.slides.add_slide(blank_layout)
            primary_slide = slide
            notes_parts: list[str] = []
            placed_boxes: list[tuple[float, float, float, float]] = []
            margin = 28.0
            cursor_y = margin

            for elem in src_page.elements:
                if elem.block_type == BlockType.SPEAKER_NOTES:
                    if elem.rendered_text:
                        notes_parts.append(elem.rendered_text)
                    continue

                if elem.block_type == BlockType.IMAGE:
                    if not elem.asset_storage_key or not self.storage.exists(elem.asset_storage_key):
                        warnings.append(
                            ExportWarning(
                                code="missing_image_asset_skipped",
                                message=f"Missing image asset for block {elem.original_block_id} on slide {src_page.page_number}.",
                                page_number=src_page.page_number,
                                block_id=elem.original_block_id,
                            )
                        )
                        continue
                    img_bytes = self.storage.read_bytes(elem.asset_storage_key)
                    x, y, w, h = self._resolve_image_rect(
                        img_bytes=img_bytes,
                        elem=elem,
                        slide_w=slide_w,
                        slide_h=slide_h,
                        margin=margin,
                        cursor_y=cursor_y,
                        preserve_layout=(options.mode == ReconstructionMode.LAYOUT_PRESERVING and model.source_format == "pptx"),
                    )
                    if y + h > slide_h - margin:
                        slide = self._new_continuation_slide(prs, blank_layout, src_page.page_number)
                        placed_boxes = []
                        y = margin
                    slide.shapes.add_picture(BytesIO(img_bytes), Pt(x), Pt(y), width=Pt(w), height=Pt(h))
                    placed_boxes.append((x, y, x + w, y + h))
                    cursor_y = max(cursor_y, y + h + 10.0)
                    images_rendered += 1
                    continue

                if elem.block_type == BlockType.TABLE and elem.table is not None and elem.table.rows:
                    rows = elem.table.rows
                    cols = max(1, elem.table.col_count)
                    tx, ty, tw, th = self._resolve_table_rect(
                        elem=elem,
                        row_count=len(rows),
                        slide_w=slide_w,
                        slide_h=slide_h,
                        margin=margin,
                        cursor_y=cursor_y,
                        preserve_layout=(options.mode == ReconstructionMode.LAYOUT_PRESERVING and model.source_format == "pptx"),
                    )
                    if ty + th > slide_h - margin:
                        slide = self._new_continuation_slide(prs, blank_layout, src_page.page_number)
                        placed_boxes = []
                        ty = margin
                        th = min(th, slide_h - 2 * margin)
                    tbl_shape = slide.shapes.add_table(len(rows), cols, Pt(tx), Pt(ty), Pt(tw), Pt(th))
                    tbl = tbl_shape.table
                    for r_i, row in enumerate(rows):
                        for c_i in range(cols):
                            cell_val = row[c_i] if c_i < len(row) else ""
                            cell = tbl.cell(r_i, c_i)
                            cell.text = cell_val
                            for para in cell.text_frame.paragraphs:
                                for run in para.runs:
                                    run.font.size = Pt(11)
                                    if r_i == 0:
                                        run.font.bold = True
                    placed_boxes.append((tx, ty, tx + tw, ty + th))
                    cursor_y = max(cursor_y, ty + th + 12.0)
                    tables_rendered += 1
                    continue

                text = (elem.rendered_text or "").strip()
                if not text:
                    continue
                if elem.footnotes:
                    text = f"{text} ({' '.join(elem.footnotes)})"

                fontsize = self._choose_font_size(elem)
                bx, by, bw, bh = self._resolve_text_rect(
                    elem=elem,
                    text=text,
                    fontsize=fontsize,
                    slide_w=slide_w,
                    slide_h=slide_h,
                    margin=margin,
                    cursor_y=cursor_y,
                    preserve_layout=(options.mode == ReconstructionMode.LAYOUT_PRESERVING and model.source_format == "pptx"),
                )

                # Shift downward if overlapping previous shape on this slide
                for px0, py0, px1, py1 in placed_boxes:
                    if self._rects_overlap((bx, by, bx + bw, by + bh), (px0, py0, px1, py1)):
                        by = py1 + 8.0

                # Estimate required height after wrapping; shrink font down to 9pt before spilling to continuation slide
                needed_h = self._estimate_box_height(text, bw, fontsize)
                if needed_h > bh and fontsize > 10.0:
                    shrunk = max(9.5, fontsize - 2.5)
                    if self._estimate_box_height(text, bw, shrunk) <= slide_h - by - margin:
                        fontsize = shrunk
                        needed_h = self._estimate_box_height(text, bw, fontsize)
                bh = max(bh, needed_h)

                if by + bh > slide_h - margin:
                    overflow_count += 1
                    warnings.append(
                        ExportWarning(
                            code="slide_overflow_continuation",
                            message=f"Slide {src_page.page_number} block {elem.original_block_id} overflowed and moved to a continuation slide.",
                            page_number=src_page.page_number,
                            block_id=elem.original_block_id,
                        )
                    )
                    slide = self._new_continuation_slide(prs, blank_layout, src_page.page_number)
                    placed_boxes = []
                    by = margin
                    bh = min(slide_h - 2 * margin, needed_h)

                tb = slide.shapes.add_textbox(Pt(bx), Pt(by), Pt(bw), Pt(bh))
                tf = tb.text_frame
                tf.word_wrap = True
                para = tf.paragraphs[0]
                run = para.add_run()
                run.text = text
                run.font.size = Pt(fontsize)
                run.font.bold = elem.style.is_bold or elem.block_type == BlockType.HEADING
                run.font.italic = elem.style.is_italic or elem.block_type == BlockType.CAPTION

                placed_boxes.append((bx, by, bx + bw, by + bh))
                cursor_y = max(cursor_y, by + bh + 10.0)

            if notes_parts:
                primary_slide.notes_slide.notes_text_frame.text = "\n\n".join(notes_parts)

        buf = BytesIO()
        prs.save(buf)
        return ReconstructResult(
            file_bytes=buf.getvalue(),
            warnings=warnings,
            overflow_count=overflow_count,
            tables_rendered=tables_rendered,
            images_rendered=images_rendered,
        )

    @staticmethod
    def _new_continuation_slide(prs: pptx.Presentation, layout: object, source_slide_num: int) -> pptx.slide.Slide:
        slide = prs.slides.add_slide(layout)
        tb = slide.shapes.add_textbox(Pt(28), Pt(10), Pt(400), Pt(20))
        run = tb.text_frame.paragraphs[0].add_run()
        run.text = f"Slide {source_slide_num} (continued)"
        run.font.size = Pt(10)
        run.font.italic = True
        return slide

    @staticmethod
    def _choose_font_size(elem: ReconstructedElement) -> float:
        if elem.block_type == BlockType.HEADING:
            return 22.0 if elem.heading_level == 1 else 18.0
        if elem.block_type == BlockType.CAPTION:
            return 11.0
        return max(11.0, min(18.0, elem.style.font_size))

    @staticmethod
    def _estimate_box_height(text: str, width_pt: float, fontsize: float) -> float:
        chars_per_line = max(14, int(width_pt / max(5.0, fontsize * 0.55)))
        lines = 0
        for raw_ln in text.splitlines() or [text]:
            lines += max(1, (len(raw_ln) + chars_per_line - 1) // chars_per_line)
        return lines * (fontsize * 1.38) + 12.0

    @staticmethod
    def _rects_overlap(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> bool:
        return not (a[2] <= b[0] or a[0] >= b[2] or a[3] <= b[1] or a[1] >= b[3])

    @staticmethod
    def _resolve_text_rect(
        *,
        elem: ReconstructedElement,
        text: str,
        fontsize: float,
        slide_w: float,
        slide_h: float,
        margin: float,
        cursor_y: float,
        preserve_layout: bool,
    ) -> tuple[float, float, float, float]:
        if preserve_layout and elem.bounding_box is not None:
            bx = max(margin, min(elem.bounding_box.x0, slide_w - margin - 100.0))
            by = max(margin, min(elem.bounding_box.y0, slide_h - margin - 30.0))
            bw = max(120.0, min(elem.bounding_box.width, slide_w - bx - margin))
            bh = max(24.0, elem.bounding_box.height)
            return bx, by, bw, bh
        bw = slide_w - 2 * margin
        return margin, cursor_y, bw, max(28.0, PptxReconstructor._estimate_box_height(text, bw, fontsize))

    @staticmethod
    def _resolve_table_rect(
        *,
        elem: ReconstructedElement,
        row_count: int,
        slide_w: float,
        slide_h: float,
        margin: float,
        cursor_y: float,
        preserve_layout: bool,
    ) -> tuple[float, float, float, float]:
        est_h = max(60.0, row_count * 32.0)
        if preserve_layout and elem.bounding_box is not None:
            tx = max(margin, min(elem.bounding_box.x0, slide_w - margin - 140.0))
            ty = max(margin, min(elem.bounding_box.y0, slide_h - margin - 60.0))
            tw = max(160.0, min(elem.bounding_box.width, slide_w - tx - margin))
            return tx, ty, tw, max(est_h, elem.bounding_box.height)
        return margin, cursor_y, slide_w - 2 * margin, est_h

    @staticmethod
    def _resolve_image_rect(
        *,
        img_bytes: bytes,
        elem: ReconstructedElement,
        slide_w: float,
        slide_h: float,
        margin: float,
        cursor_y: float,
        preserve_layout: bool,
    ) -> tuple[float, float, float, float]:
        try:
            with Image.open(BytesIO(img_bytes)) as img:
                nat_w, nat_h = float(img.width), float(img.height)
        except Exception:
            nat_w, nat_h = 240.0, 140.0

        if preserve_layout and elem.bounding_box is not None and elem.bounding_box.width >= 20.0:
            x = max(margin, elem.bounding_box.x0)
            y = max(margin, elem.bounding_box.y0)
            max_w = min(elem.bounding_box.width, slide_w - x - margin)
            max_h = min(elem.bounding_box.height, slide_h - y - margin)
        else:
            x = margin
            y = cursor_y
            max_w = slide_w - 2 * margin
            max_h = 220.0

        scale = min(max_w / max(nat_w, 1.0), max_h / max(nat_h, 1.0))
        return x, y, max(24.0, nat_w * scale), max(24.0, nat_h * scale)
