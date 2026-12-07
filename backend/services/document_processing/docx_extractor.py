"""DOCX extractor using python-docx, normalizing into unified Document/Page/Block/Asset schemas."""

import hashlib
import re
from io import BytesIO
from statistics import median
from typing import Any

import docx
from docx.oxml.ns import qn
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph
from PIL import Image

from backend.core.exceptions import ExtractionError
from backend.schemas.common import (
    AssetType,
    BlockType,
    BoundingBox,
    PhysicalPosition,
    ValidationSeverity,
)
from backend.schemas.document import Asset, Block, Page, ValidationIssue
from backend.services.document_processing.pdf_extractor import ExtractionResult
from backend.storage.base import StorageBackend

_EXT_BY_MIME = {
    "image/png": "png",
    "image/jpeg": "jpg",
    "image/jpg": "jpg",
    "image/gif": "gif",
    "image/bmp": "bmp",
    "image/tiff": "tiff",
    "image/webp": "webp",
}
_CAPTION_PREFIX_RE = re.compile(
    r"^(?:fig(?:ure)?|table|diagram|chart|plate|image|photo|exhibit)\s*\d*[\.:–-]?\s+",
    re.IGNORECASE,
)


class DocxExtractor:
    """Extracts structured paragraphs, headings, lists, tables, images, and equations from DOCX."""

    def __init__(self, storage: StorageBackend) -> None:
        self.storage = storage

    def extract(self, *, document_id: str, docx_bytes: bytes) -> ExtractionResult:
        """Parse DOCX bytes into unified Page, Block, and Asset objects."""
        try:
            doc = docx.Document(BytesIO(docx_bytes))
        except Exception as exc:
            raise ExtractionError(f"python-docx failed to parse document: {exc}") from exc

        page_width, page_height = self._resolve_page_dimensions(doc)
        margin_x = 54.0
        top_margin = 54.0
        bottom_limit = page_height - 54.0
        content_width = max(120.0, page_width - 2 * margin_x)

        pages: list[Page] = []
        assets: list[Asset] = []
        warnings: list[ValidationIssue] = []
        font_sizes: list[float] = []

        current_blocks: list[Block] = []
        current_page_num = 1
        cursor_y = top_margin
        raw_index = 0

        def flush_page() -> None:
            nonlocal current_blocks, current_page_num, cursor_y, raw_index
            page_id = f"{document_id}_p{current_page_num:04d}"
            pages.append(
                Page(
                    page_id=page_id,
                    document_id=document_id,
                    page_number=current_page_num,
                    width=round(page_width, 3),
                    height=round(page_height, 3),
                    rotation=0,
                    blocks=current_blocks,
                    source_metadata={"format": "docx", "raw_block_count": len(current_blocks)},
                )
            )
            current_page_num += 1
            current_blocks = []
            cursor_y = top_margin
            raw_index = 0

        for child in doc.element.body.iterchildren():
            page_id = f"{document_id}_p{current_page_num:04d}"
            if isinstance(child, CT_P):
                para = Paragraph(child, doc)
                has_page_break = self._has_explicit_page_break(child)

                # Extract any embedded images in paragraph runs
                for image_bytes, content_type in self._extract_paragraph_images(doc, child, warnings):
                    img_h = min(180.0, max(60.0, page_height * 0.22))
                    if cursor_y + img_h > bottom_limit and current_blocks:
                        flush_page()
                        page_id = f"{document_id}_p{current_page_num:04d}"

                    asset, img_block = self._build_image_asset_and_block(
                        image_bytes=image_bytes,
                        content_type=content_type,
                        document_id=document_id,
                        page_id=page_id,
                        page_number=current_page_num,
                        page_width=page_width,
                        page_height=page_height,
                        x0=margin_x,
                        y0=cursor_y,
                        width=min(content_width, 360.0),
                        height=img_h,
                        raw_index=raw_index,
                        asset_seq=len(assets) + 1,
                    )
                    assets.append(asset)
                    current_blocks.append(img_block)
                    cursor_y += img_h + 10.0
                    raw_index += 1

                # Extract OMML equations if present alongside or inside paragraph
                omath_texts = self._extract_omml_texts(child)
                para_text = para.text.strip()

                if omath_texts and (not para_text or para_text == " ".join(omath_texts)):
                    eq_text = "\n".join(omath_texts)
                    est_h = max(24.0, min(90.0, 22.0 * len(omath_texts)))
                    if cursor_y + est_h > bottom_limit and current_blocks:
                        flush_page()
                        page_id = f"{document_id}_p{current_page_num:04d}"
                    eq_blk = self._build_text_block(
                        document_id=document_id,
                        page_id=page_id,
                        page_number=current_page_num,
                        page_width=page_width,
                        page_height=page_height,
                        x0=margin_x,
                        y0=cursor_y,
                        width=content_width,
                        height=est_h,
                        raw_index=raw_index,
                        block_type=BlockType.EQUATION,
                        content=eq_text,
                        meta={
                            "extractor": "python-docx",
                            "explicit_block_type": True,
                            "omml_present": True,
                            "dominant_font": "Cambria Math",
                            "dominant_font_size": 11.0,
                            "line_count": len(omath_texts),
                            "char_count": len(eq_text),
                            "word_count": len(eq_text.split()),
                        },
                    )
                    current_blocks.append(eq_blk)
                    cursor_y += est_h + 8.0
                    raw_index += 1
                elif para_text:
                    blk_type, heading_level = self._classify_paragraph(para)
                    font_name, font_size, is_bold, is_italic = self._extract_run_styles(para)
                    font_sizes.append(font_size)
                    est_lines = max(1, (len(para_text) // 75) + para_text.count("\n") + 1)
                    est_h = min(bottom_limit - top_margin, max(18.0, est_lines * (font_size * 1.45)))

                    if cursor_y + est_h > bottom_limit and current_blocks:
                        flush_page()
                        page_id = f"{document_id}_p{current_page_num:04d}"

                    meta: dict[str, Any] = {
                        "extractor": "python-docx",
                        "explicit_block_type": blk_type in (BlockType.HEADING, BlockType.LIST_ITEM, BlockType.CAPTION),
                        "style_name": para.style.name if para.style else None,
                        "dominant_font": font_name,
                        "dominant_font_size": font_size,
                        "is_bold": is_bold,
                        "is_italic": is_italic,
                        "line_count": est_lines,
                        "char_count": len(para_text),
                        "word_count": len(para_text.split()),
                    }
                    if heading_level is not None:
                        meta["heading_level"] = heading_level
                    if omath_texts:
                        meta["omml_present"] = True
                        meta["inline_equations"] = omath_texts

                    blk = self._build_text_block(
                        document_id=document_id,
                        page_id=page_id,
                        page_number=current_page_num,
                        page_width=page_width,
                        page_height=page_height,
                        x0=margin_x,
                        y0=cursor_y,
                        width=content_width,
                        height=est_h,
                        raw_index=raw_index,
                        block_type=blk_type,
                        content=para_text,
                        meta=meta,
                    )
                    current_blocks.append(blk)
                    cursor_y += est_h + 8.0
                    raw_index += 1

                if has_page_break and current_blocks:
                    flush_page()

            elif isinstance(child, CT_Tbl):
                table = Table(child, doc)
                rows = self._extract_table_rows(table)
                if not rows:
                    continue
                md_text = self._format_markdown_table(rows)
                est_h = min(bottom_limit - top_margin, max(40.0, len(rows) * 22.0))
                if cursor_y + est_h > bottom_limit and current_blocks:
                    flush_page()
                    page_id = f"{document_id}_p{current_page_num:04d}"

                tbl_blk = self._build_text_block(
                    document_id=document_id,
                    page_id=page_id,
                    page_number=current_page_num,
                    page_width=page_width,
                    page_height=page_height,
                    x0=margin_x,
                    y0=cursor_y,
                    width=content_width,
                    height=est_h,
                    raw_index=raw_index,
                    block_type=BlockType.TABLE,
                    content=md_text,
                    meta={
                        "extractor": "python-docx",
                        "explicit_block_type": True,
                        "char_count": len(md_text),
                        "word_count": len(md_text.split()),
                        "line_count": len(rows) + 1,
                        "table": {
                            "rows": rows,
                            "row_count": len(rows),
                            "col_count": max(len(r) for r in rows),
                            "header_row": rows[0],
                        },
                    },
                )
                current_blocks.append(tbl_blk)
                cursor_y += est_h + 12.0
                raw_index += 1

        if current_blocks or not pages:
            flush_page()

        props = doc.core_properties
        title = (props.title or "").strip() or None
        author = (props.author or "").strip() or None
        body_font_size = float(median(font_sizes)) if font_sizes else 11.0

        return ExtractionResult(
            pages=pages,
            assets=assets,
            title=title,
            author=author,
            body_font_size=round(body_font_size, 2),
            pdf_metadata={"format": "docx", "subject": props.subject or ""},
            extraction_warnings=warnings,
        )

    @staticmethod
    def _resolve_page_dimensions(doc: docx.Document) -> tuple[float, float]:
        try:
            sec = doc.sections[0]
            w = float(sec.page_width.pt) if sec.page_width else 595.0
            h = float(sec.page_height.pt) if sec.page_height else 842.0
            return max(w, 200.0), max(h, 200.0)
        except Exception:
            return 595.0, 842.0

    @staticmethod
    def _has_explicit_page_break(p_element: CT_P) -> bool:
        for br in p_element.findall(f".//{qn('w:br')}"):
            if br.get(qn("w:type")) == "page":
                return True
        return False

    @staticmethod
    def _extract_omml_texts(p_element: CT_P) -> list[str]:
        math_ns = "http://schemas.openxmlformats.org/officeDocument/2006/math"
        equations: list[str] = []
        for om in p_element.findall(f".//{{{math_ns}}}oMath"):
            tokens = [t.text for t in om.findall(f".//{{{math_ns}}}t") if t.text]
            joined = "".join(tokens).strip()
            if joined:
                equations.append(joined)
        return equations

    @staticmethod
    def _extract_paragraph_images(
        doc: docx.Document,
        p_element: CT_P,
        warnings: list[ValidationIssue],
    ) -> list[tuple[bytes, str]]:
        results: list[tuple[bytes, str]] = []
        r_embed = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}embed"
        r_id = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
        a_blip = "{http://schemas.openxmlformats.org/drawingml/2006/main}blip"

        rel_ids: list[str] = []
        for blip in p_element.findall(f".//{a_blip}"):
            rid = blip.get(r_embed)
            if rid:
                rel_ids.append(rid)
        for v_img in p_element.findall(".//{urn:schemas-microsoft-com:vml}imagedata"):
            rid = v_img.get(r_id)
            if rid:
                rel_ids.append(rid)

        for rid in rel_ids:
            part = doc.part.related_parts.get(rid)
            if part is None:
                warnings.append(
                    ValidationIssue(
                        severity=ValidationSeverity.WARNING,
                        code="docx_missing_image_part",
                        message=f"DOCX image relationship '{rid}' could not be resolved.",
                    )
                )
                continue
            blob = getattr(part, "blob", None)
            content_type = getattr(part, "content_type", "image/png")
            if isinstance(blob, (bytes, bytearray)) and blob:
                results.append((bytes(blob), str(content_type)))
        return results

    def _build_image_asset_and_block(
        self,
        *,
        image_bytes: bytes,
        content_type: str,
        document_id: str,
        page_id: str,
        page_number: int,
        page_width: float,
        page_height: float,
        x0: float,
        y0: float,
        width: float,
        height: float,
        raw_index: int,
        asset_seq: int,
    ) -> tuple[Asset, Block]:
        ext = _EXT_BY_MIME.get(content_type.lower(), "png")
        width_px, height_px = self._probe_dimensions(image_bytes)
        asset_id = f"ast_{document_id}_p{page_number:04d}_{asset_seq:03d}"
        storage_key = f"documents/{document_id}/assets/{asset_id}.{ext}"
        saved_key = self.storage.save_bytes(storage_key, image_bytes)

        bbox = BoundingBox.from_page_coords(x0, y0, x0 + width, y0 + height, page_width, page_height)
        asset = Asset(
            asset_id=asset_id,
            document_id=document_id,
            page_id=page_id,
            page_number=page_number,
            asset_type=AssetType.IMAGE,
            mime_type=content_type,
            file_extension=ext,
            storage_key=saved_key,
            sha256=hashlib.sha256(image_bytes).hexdigest(),
            byte_size=len(image_bytes),
            width_px=width_px,
            height_px=height_px,
            bounding_box=bbox,
            source_metadata={"source": "python-docx"},
        )
        block = Block(
            block_id=f"blk_{document_id}_p{page_number:04d}_{raw_index:04d}",
            document_id=document_id,
            page_id=page_id,
            page_number=page_number,
            block_type=BlockType.IMAGE,
            content=None,
            asset_id=asset_id,
            bounding_box=bbox,
            physical_position=PhysicalPosition(
                page_number=page_number,
                x0=bbox.x0,
                y0=bbox.y0,
                x1=bbox.x1,
                y1=bbox.y1,
                raw_index=raw_index,
            ),
            reading_order=raw_index,
            source_metadata={"extractor": "python-docx", "width_px": width_px, "height_px": height_px},
        )
        return asset, block

    @staticmethod
    def _build_text_block(
        *,
        document_id: str,
        page_id: str,
        page_number: int,
        page_width: float,
        page_height: float,
        x0: float,
        y0: float,
        width: float,
        height: float,
        raw_index: int,
        block_type: BlockType,
        content: str,
        meta: dict[str, Any],
    ) -> Block:
        bbox = BoundingBox.from_page_coords(x0, y0, x0 + width, y0 + height, page_width, page_height)
        return Block(
            block_id=f"blk_{document_id}_p{page_number:04d}_{raw_index:04d}",
            document_id=document_id,
            page_id=page_id,
            page_number=page_number,
            block_type=block_type,
            content=content,
            bounding_box=bbox,
            physical_position=PhysicalPosition(
                page_number=page_number,
                x0=bbox.x0,
                y0=bbox.y0,
                x1=bbox.x1,
                y1=bbox.y1,
                raw_index=raw_index,
            ),
            reading_order=raw_index,
            source_metadata=meta,
        )

    @staticmethod
    def _classify_paragraph(para: Paragraph) -> tuple[BlockType, int | None]:
        style_name = (para.style.name if para.style else "") or ""
        lower_style = style_name.lower()
        text = para.text.strip()

        if lower_style == "title":
            return BlockType.HEADING, 1
        if lower_style == "subtitle":
            return BlockType.HEADING, 2
        m = re.match(r"^heading\s+(\d+)$", lower_style)
        if m:
            return BlockType.HEADING, min(6, max(1, int(m.group(1))))

        if "caption" in lower_style or _CAPTION_PREFIX_RE.match(text):
            return BlockType.CAPTION, None

        ppr = para._p.pPr
        has_num_pr = ppr is not None and ppr.find(qn("w:numPr")) is not None
        if has_num_pr or "list" in lower_style or "bullet" in lower_style:
            return BlockType.LIST_ITEM, None

        return BlockType.PARAGRAPH, None

    @staticmethod
    def _extract_run_styles(para: Paragraph) -> tuple[str, float, bool, bool]:
        font_name = "Calibri"
        sizes: list[float] = []
        bold_hits = 0
        italic_hits = 0
        run_count = 0

        for run in para.runs:
            if not run.text.strip():
                continue
            run_count += 1
            if run.font.name:
                font_name = run.font.name
            if run.font.size and run.font.size.pt:
                sizes.append(float(run.font.size.pt))
            if run.bold:
                bold_hits += 1
            if run.italic:
                italic_hits += 1

        size = round(float(median(sizes)), 2) if sizes else 11.0
        is_bold = run_count > 0 and bold_hits >= (run_count / 2)
        is_italic = run_count > 0 and italic_hits >= (run_count / 2)
        return font_name, size, is_bold, is_italic

    @staticmethod
    def _extract_table_rows(table: Table) -> list[list[str]]:
        rows: list[list[str]] = []
        for row in table.rows:
            cells = [cell.text.replace("\n", " ").strip() for cell in row.cells]
            if any(cells):
                rows.append(cells)
        if not rows:
            return []
        max_cols = max(len(r) for r in rows)
        return [r + [""] * (max_cols - len(r)) for r in rows]

    @staticmethod
    def _format_markdown_table(rows: list[list[str]]) -> str:
        header = rows[0]
        sep = ["---"] * len(header)
        lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(sep) + " |"]
        for row in rows[1:]:
            lines.append("| " + " | ".join(row) + " |")
        return "\n".join(lines)

    @staticmethod
    def _probe_dimensions(image_bytes: bytes) -> tuple[int | None, int | None]:
        try:
            with Image.open(BytesIO(image_bytes)) as img:
                return int(img.width), int(img.height)
        except Exception:
            return None, None
