"""PyMuPDF-based extractor producing unified page blocks and stored image assets."""

import hashlib
import re
from dataclasses import dataclass, field
from io import BytesIO
from statistics import median
from typing import Any

import pdfplumber
import pymupdf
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
from backend.storage.base import StorageBackend

_MIME_BY_EXT = {
    "png": "image/png",
    "jpg": "image/jpeg",
    "jpeg": "image/jpeg",
    "webp": "image/webp",
    "bmp": "image/bmp",
    "tiff": "image/tiff",
    "tif": "image/tiff",
    "gif": "image/gif",
}

_MATH_FONT_TOKENS = (
    "cmmi",
    "cmsy",
    "cmex",
    "msam",
    "msbm",
    "cambriamath",
    "stix",
    "latinmodernmath",
    "mt extra",
    "symbol",
)
_MATH_SYMBOL_RE = re.compile(r"[∑∫∬∭∮√≈≠≤≥∞±×÷∈∉⊂⊆∪∩∀∃∂∇∝≡∼≅≜α-ωΑ-Ω]")
_EQ_NUMBER_RE = re.compile(r"\(\s*(\d+(?:\.\d+)*)\s*\)\s*$")
_CAPTION_START_RE = re.compile(r"^(?:fig(?:ure)?|table|diagram|chart)\b", re.IGNORECASE)


@dataclass
class ExtractionResult:
    """Raw extracted pages, assets, and document-level typography statistics."""

    pages: list[Page]
    assets: list[Asset]
    title: str | None
    author: str | None
    body_font_size: float
    pdf_metadata: dict[str, Any]
    extraction_warnings: list[ValidationIssue] = field(default_factory=list)


class PdfExtractor:
    """Extracts text blocks, coordinates, formatting metadata, and images from PDFs."""

    def __init__(self, storage: StorageBackend) -> None:
        self.storage = storage

    def extract(self, *, document_id: str, pdf_bytes: bytes) -> ExtractionResult:
        """Parse PDF bytes into ordered Page/Block/Asset objects."""
        try:
            with pymupdf.open(stream=pdf_bytes, filetype="pdf") as pdf_doc:
                raw_meta = dict(pdf_doc.metadata or {})
                title = (raw_meta.get("title") or "").strip() or None
                author = (raw_meta.get("author") or "").strip() or None

                pages: list[Page] = []
                assets: list[Asset] = []
                all_font_sizes: list[float] = []
                extraction_warnings: list[ValidationIssue] = []

                plumber_doc = None
                try:
                    plumber_doc = pdfplumber.open(BytesIO(pdf_bytes))
                except Exception as exc:
                    extraction_warnings.append(
                        ValidationIssue(
                            severity=ValidationSeverity.WARNING,
                            code="pdfplumber_open_failed",
                            message=f"pdfplumber could not open PDF for table detection: {exc}",
                        )
                    )

                try:
                    for page_idx in range(pdf_doc.page_count):
                        page_number = page_idx + 1
                        page_id = f"{document_id}_p{page_number:04d}"
                        fitz_page = pdf_doc[page_idx]
                        plumber_page = (
                            plumber_doc.pages[page_idx]
                            if plumber_doc is not None and page_idx < len(plumber_doc.pages)
                            else None
                        )

                        page_obj, page_assets, page_font_sizes, page_warnings = self._extract_page(
                            pdf_doc=pdf_doc,
                            fitz_page=fitz_page,
                            plumber_page=plumber_page,
                            document_id=document_id,
                            page_id=page_id,
                            page_number=page_number,
                        )
                        pages.append(page_obj)
                        assets.extend(page_assets)
                        all_font_sizes.extend(page_font_sizes)
                        extraction_warnings.extend(page_warnings)
                finally:
                    if plumber_doc is not None:
                        plumber_doc.close()

                body_font_size = float(median(all_font_sizes)) if all_font_sizes else 11.0
                return ExtractionResult(
                    pages=pages,
                    assets=assets,
                    title=title,
                    author=author,
                    body_font_size=round(body_font_size, 2),
                    pdf_metadata=raw_meta,
                    extraction_warnings=extraction_warnings,
                )
        except Exception as exc:
            if isinstance(exc, ExtractionError):
                raise
            raise ExtractionError(f"PyMuPDF extraction failed: {exc}") from exc

    def _extract_page(
        self,
        *,
        pdf_doc: pymupdf.Document,
        fitz_page: pymupdf.Page,
        plumber_page: Any | None,
        document_id: str,
        page_id: str,
        page_number: int,
    ) -> tuple[Page, list[Asset], list[float], list[ValidationIssue]]:
        rect = fitz_page.rect
        page_width = float(rect.width)
        page_height = float(rect.height)

        text_dict = fitz_page.get_text("dict")
        raw_blocks: list[Block] = []
        page_assets: list[Asset] = []
        font_size_samples: list[float] = []
        page_warnings: list[ValidationIssue] = []
        raw_index = 0

        # 1. Extract structured tables first via pdfplumber so overlapping table text isn't duplicated
        table_blocks, table_rects, table_warnings = self._extract_tables(
            plumber_page=plumber_page,
            document_id=document_id,
            page_id=page_id,
            page_number=page_number,
            page_width=page_width,
            page_height=page_height,
            raw_index_start=raw_index,
        )
        raw_blocks.extend(table_blocks)
        raw_index += len(table_blocks)
        page_warnings.extend(table_warnings)

        # Track placed image rectangles (by rounded coordinates) to avoid duplicating XObject vs dict blocks
        placed_image_rects: list[tuple[float, float, float, float]] = []

        for raw_block in text_dict.get("blocks", []):
            block_kind = raw_block.get("type")
            if block_kind == 0:
                bbox_tuple = raw_block.get("bbox", (0.0, 0.0, 0.0, 0.0))
                if len(bbox_tuple) == 4 and self._is_inside_any_table(bbox_tuple, table_rects):
                    continue
                text_block, block_sizes = self._build_text_block(
                    raw_block=raw_block,
                    document_id=document_id,
                    page_id=page_id,
                    page_number=page_number,
                    page_width=page_width,
                    page_height=page_height,
                    raw_index=raw_index,
                )
                if text_block is not None:
                    if self._looks_like_equation_block(text_block):
                        text_block.block_type = BlockType.EQUATION
                        eq_asset = self._render_equation_region_asset(
                            fitz_page=fitz_page,
                            bbox=text_block.bounding_box,
                            document_id=document_id,
                            page_id=page_id,
                            page_number=page_number,
                            page_width=page_width,
                            page_height=page_height,
                            asset_seq=len(page_assets) + 1,
                        )
                        if eq_asset is not None:
                            page_assets.append(eq_asset)
                            text_block.asset_id = eq_asset.asset_id
                            text_block.source_metadata["has_rendered_region"] = True
                    raw_blocks.append(text_block)
                    font_size_samples.extend(block_sizes)
                    raw_index += 1

        # Extract placed XObject images with exact page rects
        seen_xref_rects: set[tuple[int, int, int, int, int]] = set()
        for img_info in fitz_page.get_images(full=True):
            xref = int(img_info[0])
            try:
                rects = fitz_page.get_image_rects(xref)
            except Exception:
                rects = []

            if not rects:
                continue

            extracted = self._safe_extract_xref_image(pdf_doc, xref)
            if extracted is None:
                continue

            for img_rect in rects:
                if img_rect.width < 2 or img_rect.height < 2:
                    continue
                sig = (
                    xref,
                    round(img_rect.x0),
                    round(img_rect.y0),
                    round(img_rect.x1),
                    round(img_rect.y1),
                )
                if sig in seen_xref_rects:
                    continue
                seen_xref_rects.add(sig)

                asset, img_block = self._persist_image_and_block(
                    image_bytes=extracted["image"],
                    ext=extracted["ext"],
                    bbox_coords=(img_rect.x0, img_rect.y0, img_rect.x1, img_rect.y1),
                    document_id=document_id,
                    page_id=page_id,
                    page_number=page_number,
                    page_width=page_width,
                    page_height=page_height,
                    raw_index=raw_index,
                    asset_seq=len(page_assets) + 1,
                    extra_meta={
                        "xref": xref,
                        "colorspace": extracted.get("cs-name"),
                        "bpc": extracted.get("bpc"),
                        "source": "pymupdf_xref",
                    },
                )
                page_assets.append(asset)
                raw_blocks.append(img_block)
                placed_image_rects.append((img_rect.x0, img_rect.y0, img_rect.x1, img_rect.y1))
                raw_index += 1

        # Fallback for inline images reported in get_text("dict") not already captured via xref
        for raw_block in text_dict.get("blocks", []):
            if raw_block.get("type") != 1:
                continue
            bbox = raw_block.get("bbox", (0, 0, 0, 0))
            if len(bbox) != 4 or (bbox[2] - bbox[0]) < 2 or (bbox[3] - bbox[1]) < 2:
                continue
            if self._matches_existing_rect(bbox, placed_image_rects):
                continue
            img_bytes = raw_block.get("image")
            if not isinstance(img_bytes, (bytes, bytearray)) or not img_bytes:
                continue
            ext = str(raw_block.get("ext") or "png").lower()
            asset, img_block = self._persist_image_and_block(
                image_bytes=bytes(img_bytes),
                ext=ext,
                bbox_coords=(float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])),
                document_id=document_id,
                page_id=page_id,
                page_number=page_number,
                page_width=page_width,
                page_height=page_height,
                raw_index=raw_index,
                asset_seq=len(page_assets) + 1,
                extra_meta={"source": "pymupdf_inline_block"},
            )
            page_assets.append(asset)
            raw_blocks.append(img_block)
            placed_image_rects.append((float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])))
            raw_index += 1

        page_obj = Page(
            page_id=page_id,
            document_id=document_id,
            page_number=page_number,
            width=round(page_width, 3),
            height=round(page_height, 3),
            rotation=int(fitz_page.rotation or 0),
            blocks=raw_blocks,
            source_metadata={
                "raw_block_count": len(raw_blocks),
                "raw_image_count": len(page_assets),
                "raw_table_count": len(table_blocks),
            },
        )
        return page_obj, page_assets, font_size_samples, page_warnings

    def _build_text_block(
        self,
        *,
        raw_block: dict[str, Any],
        document_id: str,
        page_id: str,
        page_number: int,
        page_width: float,
        page_height: float,
        raw_index: int,
    ) -> tuple[Block | None, list[float]]:
        lines_text: list[str] = []
        font_weights: dict[str, int] = {}
        size_weights: dict[float, int] = {}
        bold_chars = 0
        italic_chars = 0
        total_chars = 0
        font_samples: list[float] = []

        for line in raw_block.get("lines", []):
            span_parts: list[str] = []
            for span in line.get("spans", []):
                text = span.get("text", "")
                if not text:
                    continue
                span_parts.append(text)
                char_len = len(text.strip())
                if char_len == 0:
                    continue
                total_chars += char_len
                size = round(float(span.get("size", 11.0)), 2)
                font = str(span.get("font", "unknown"))
                flags = int(span.get("flags", 0))

                size_weights[size] = size_weights.get(size, 0) + char_len
                font_weights[font] = font_weights.get(font, 0) + char_len
                font_samples.extend([size] * min(char_len, 20))

                if (flags & 16) or "bold" in font.lower():
                    bold_chars += char_len
                if (flags & 2) or "italic" in font.lower() or "oblique" in font.lower():
                    italic_chars += char_len

            joined_line = "".join(span_parts).strip()
            if joined_line:
                lines_text.append(joined_line)

        content = "\n".join(lines_text).strip()
        if not content:
            return None, []

        bbox_tuple = raw_block.get("bbox", (0.0, 0.0, 0.0, 0.0))
        bbox = BoundingBox.from_page_coords(
            float(bbox_tuple[0]),
            float(bbox_tuple[1]),
            float(bbox_tuple[2]),
            float(bbox_tuple[3]),
            page_width,
            page_height,
        )

        dominant_font = max(font_weights.items(), key=lambda kv: kv[1])[0] if font_weights else "unknown"
        dominant_size = max(size_weights.items(), key=lambda kv: kv[1])[0] if size_weights else 11.0
        is_bold = total_chars > 0 and (bold_chars / total_chars) >= 0.5
        is_italic = total_chars > 0 and (italic_chars / total_chars) >= 0.5

        block_id = f"blk_{document_id}_p{page_number:04d}_{raw_index:04d}"
        block = Block(
            block_id=block_id,
            document_id=document_id,
            page_id=page_id,
            page_number=page_number,
            block_type=BlockType.PARAGRAPH,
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
            source_metadata={
                "extractor": "pymupdf",
                "raw_block_no": raw_block.get("number", raw_index),
                "line_count": len(lines_text),
                "char_count": len(content),
                "word_count": len(content.split()),
                "dominant_font": dominant_font,
                "dominant_font_size": dominant_size,
                "is_bold": is_bold,
                "is_italic": is_italic,
            },
        )
        return block, font_samples

    def _persist_image_and_block(
        self,
        *,
        image_bytes: bytes,
        ext: str,
        bbox_coords: tuple[float, float, float, float],
        document_id: str,
        page_id: str,
        page_number: int,
        page_width: float,
        page_height: float,
        raw_index: int,
        asset_seq: int,
        extra_meta: dict[str, Any],
    ) -> tuple[Asset, Block]:
        normalized_ext = ext.lower().lstrip(".") or "png"
        if normalized_ext == "jpeg":
            normalized_ext = "jpg"
        mime_type = _MIME_BY_EXT.get(normalized_ext, "application/octet-stream")

        width_px, height_px = self._probe_image_dimensions(image_bytes)
        asset_id = f"ast_{document_id}_p{page_number:04d}_{asset_seq:03d}"
        storage_key = f"documents/{document_id}/assets/{asset_id}.{normalized_ext}"
        saved_key = self.storage.save_bytes(storage_key, image_bytes)

        bbox = BoundingBox.from_page_coords(
            bbox_coords[0],
            bbox_coords[1],
            bbox_coords[2],
            bbox_coords[3],
            page_width,
            page_height,
        )

        asset = Asset(
            asset_id=asset_id,
            document_id=document_id,
            page_id=page_id,
            page_number=page_number,
            asset_type=AssetType.IMAGE,
            mime_type=mime_type,
            file_extension=normalized_ext,
            storage_key=saved_key,
            sha256=hashlib.sha256(image_bytes).hexdigest(),
            byte_size=len(image_bytes),
            width_px=width_px,
            height_px=height_px,
            bounding_box=bbox,
            source_metadata=extra_meta,
        )

        block_id = f"blk_{document_id}_p{page_number:04d}_{raw_index:04d}"
        block = Block(
            block_id=block_id,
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
            source_metadata={
                "extractor": "pymupdf",
                "width_px": width_px,
                "height_px": height_px,
                "mime_type": mime_type,
                **extra_meta,
            },
        )
        return asset, block

    @staticmethod
    def _safe_extract_xref_image(pdf_doc: pymupdf.Document, xref: int) -> dict[str, Any] | None:
        try:
            extracted = pdf_doc.extract_image(xref)
            if extracted and extracted.get("image"):
                return extracted
        except Exception:
            return None
        return None

    @staticmethod
    def _probe_image_dimensions(image_bytes: bytes) -> tuple[int | None, int | None]:
        try:
            with Image.open(BytesIO(image_bytes)) as img:
                return int(img.width), int(img.height)
        except Exception:
            return None, None

    @staticmethod
    def _matches_existing_rect(
        bbox: tuple[float, float, float, float],
        existing: list[tuple[float, float, float, float]],
        tolerance: float = 4.0,
    ) -> bool:
        for ex in existing:
            if (
                abs(bbox[0] - ex[0]) <= tolerance
                and abs(bbox[1] - ex[1]) <= tolerance
                and abs(bbox[2] - ex[2]) <= tolerance
                and abs(bbox[3] - ex[3]) <= tolerance
            ):
                return True
        return False

    def _extract_tables(
        self,
        *,
        plumber_page: Any | None,
        document_id: str,
        page_id: str,
        page_number: int,
        page_width: float,
        page_height: float,
        raw_index_start: int,
    ) -> tuple[list[Block], list[tuple[float, float, float, float]], list[ValidationIssue]]:
        if plumber_page is None:
            return [], [], []

        table_blocks: list[Block] = []
        table_rects: list[tuple[float, float, float, float]] = []
        warnings: list[ValidationIssue] = []

        try:
            detected_tables = plumber_page.find_tables() or []
        except Exception as exc:
            warnings.append(
                ValidationIssue(
                    severity=ValidationSeverity.WARNING,
                    code="table_extraction_warning",
                    message=f"Table detection failed on page {page_number}: {exc}",
                    page_number=page_number,
                )
            )
            return [], [], warnings

        for tbl_idx, table_obj in enumerate(detected_tables):
            try:
                raw_rows = table_obj.extract() or []
            except Exception as exc:
                warnings.append(
                    ValidationIssue(
                        severity=ValidationSeverity.WARNING,
                        code="table_cell_extraction_warning",
                        message=f"Failed to extract cells for table {tbl_idx + 1} on page {page_number}: {exc}",
                        page_number=page_number,
                    )
                )
                continue

            cleaned_rows = [
                [str(cell or "").replace("\n", " ").strip() for cell in row]
                for row in raw_rows
                if row and any(str(cell or "").strip() for cell in row)
            ]
            col_count = max((len(r) for r in cleaned_rows), default=0)
            if len(cleaned_rows) < 2 or col_count < 2:
                continue

            padded_rows = [r + [""] * (col_count - len(r)) for r in cleaned_rows]
            tb = getattr(table_obj, "bbox", None)
            if not tb or len(tb) != 4:
                continue

            bbox = BoundingBox.from_page_coords(
                float(tb[0]),
                float(tb[1]),
                float(tb[2]),
                float(tb[3]),
                page_width,
                page_height,
            )
            raw_index = raw_index_start + len(table_blocks)
            block_id = f"blk_{document_id}_p{page_number:04d}_{raw_index:04d}"
            markdown_text = self._format_markdown_table(padded_rows)

            table_blocks.append(
                Block(
                    block_id=block_id,
                    document_id=document_id,
                    page_id=page_id,
                    page_number=page_number,
                    block_type=BlockType.TABLE,
                    content=markdown_text,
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
                    source_metadata={
                        "extractor": "pdfplumber",
                        "char_count": len(markdown_text),
                        "word_count": len(markdown_text.split()),
                        "line_count": len(padded_rows) + 1,
                        "table": {
                            "rows": padded_rows,
                            "row_count": len(padded_rows),
                            "col_count": col_count,
                            "header_row": padded_rows[0] if padded_rows else None,
                        },
                    },
                )
            )
            table_rects.append((bbox.x0, bbox.y0, bbox.x1, bbox.y1))

        return table_blocks, table_rects, warnings

    @staticmethod
    def _format_markdown_table(rows: list[list[str]]) -> str:
        if not rows:
            return ""
        header = rows[0]
        sep = ["---"] * len(header)
        lines = [
            "| " + " | ".join(header) + " |",
            "| " + " | ".join(sep) + " |",
        ]
        for row in rows[1:]:
            lines.append("| " + " | ".join(row) + " |")
        return "\n".join(lines)

    @staticmethod
    def _is_inside_any_table(
        bbox: tuple[float, float, float, float],
        table_rects: list[tuple[float, float, float, float]],
        overlap_threshold: float = 0.65,
    ) -> bool:
        if not table_rects:
            return False
        bx0, by0, bx1, by1 = bbox
        area = max((bx1 - bx0) * (by1 - by0), 1e-3)
        for tx0, ty0, tx1, ty1 in table_rects:
            ix0 = max(bx0, tx0)
            iy0 = max(by0, ty0)
            ix1 = min(bx1, tx1)
            iy1 = min(by1, ty1)
            if ix1 > ix0 and iy1 > iy0:
                if ((ix1 - ix0) * (iy1 - iy0)) / area >= overlap_threshold:
                    return True
        return False

    @staticmethod
    def _looks_like_equation_block(block: Block) -> bool:
        text = (block.content or "").strip()
        if not text or _CAPTION_START_RE.match(text):
            return False
        word_count = len(text.split())
        line_count = int(block.source_metadata.get("line_count", 1))
        if word_count > 28 or line_count > 5:
            return False

        dom_font = str(block.source_metadata.get("dominant_font", "")).lower()
        math_hits = len(_MATH_SYMBOL_RE.findall(text))
        eq_num_match = _EQ_NUMBER_RE.search(text)
        has_operator = any(op in text for op in ("=", "+", "-", "*", "/", "^"))

        if any(tok in dom_font for tok in _MATH_FONT_TOKENS) and word_count <= 22:
            if eq_num_match:
                block.source_metadata["equation_number"] = eq_num_match.group(1)
            return True

        if math_hits >= 2 and (has_operator or word_count <= 16):
            if eq_num_match:
                block.source_metadata["equation_number"] = eq_num_match.group(1)
            return True

        if eq_num_match and has_operator and word_count <= 20:
            block.source_metadata["equation_number"] = eq_num_match.group(1)
            return True

        if line_count <= 2 and word_count <= 10 and "=" in text and not text.endswith((".", ":")):
            if any(ch in text for ch in ("+", "-", "*", "/", "^", "(", ")")) or math_hits >= 1:
                return True

        return False

    def _render_equation_region_asset(
        self,
        *,
        fitz_page: pymupdf.Page,
        bbox: BoundingBox,
        document_id: str,
        page_id: str,
        page_number: int,
        page_width: float,
        page_height: float,
        asset_seq: int,
    ) -> Asset | None:
        pad = 4.0
        clip_rect = pymupdf.Rect(
            max(0.0, bbox.x0 - pad),
            max(0.0, bbox.y0 - pad),
            min(page_width, bbox.x1 + pad),
            min(page_height, bbox.y1 + pad),
        )
        if clip_rect.width < 2 or clip_rect.height < 2:
            return None
        try:
            pixmap = fitz_page.get_pixmap(clip=clip_rect, dpi=200)
            png_bytes = pixmap.tobytes("png")
        except Exception:
            return None

        asset_id = f"ast_{document_id}_p{page_number:04d}_{asset_seq:03d}"
        storage_key = f"documents/{document_id}/assets/{asset_id}.png"
        saved_key = self.storage.save_bytes(storage_key, png_bytes)

        return Asset(
            asset_id=asset_id,
            document_id=document_id,
            page_id=page_id,
            page_number=page_number,
            asset_type=AssetType.EQUATION_REGION,
            mime_type="image/png",
            file_extension="png",
            storage_key=saved_key,
            sha256=hashlib.sha256(png_bytes).hexdigest(),
            byte_size=len(png_bytes),
            width_px=int(pixmap.width),
            height_px=int(pixmap.height),
            bounding_box=bbox,
            source_metadata={"source": "pymupdf_equation_region", "dpi": 200},
        )
