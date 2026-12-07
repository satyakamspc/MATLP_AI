"""PPTX extractor using python-pptx, treating each slide as a Page with coordinates and notes."""

import hashlib
import re
from io import BytesIO
from statistics import median
from typing import Any

import pptx
from PIL import Image
from pptx.enum.shapes import MSO_SHAPE_TYPE, PP_PLACEHOLDER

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

_EMU_PER_PT = 12700.0
_CAPTION_PREFIX_RE = re.compile(
    r"^(?:fig(?:ure)?|table|diagram|chart|plate|image|photo|exhibit)\s*\d*[\.:–-]?\s+",
    re.IGNORECASE,
)


def _emu_to_pt(value: int | None, default: float = 0.0) -> float:
    if value is None:
        return default
    return float(value) / _EMU_PER_PT


class PptxExtractor:
    """Extracts slide titles, text boxes, tables, images, coordinates, and speaker notes from PPTX."""

    def __init__(self, storage: StorageBackend) -> None:
        self.storage = storage

    def extract(self, *, document_id: str, pptx_bytes: bytes) -> ExtractionResult:
        """Parse PPTX presentation bytes into unified Page, Block, and Asset schemas."""
        try:
            prs = pptx.Presentation(BytesIO(pptx_bytes))
        except Exception as exc:
            raise ExtractionError(f"python-pptx failed to parse presentation: {exc}") from exc

        slide_width = max(200.0, _emu_to_pt(prs.slide_width, 960.0))
        slide_height = max(200.0, _emu_to_pt(prs.slide_height, 540.0))

        pages: list[Page] = []
        assets: list[Asset] = []
        warnings: list[ValidationIssue] = []
        font_sizes: list[float] = []

        for slide_idx, slide in enumerate(prs.slides):
            page_number = slide_idx + 1
            page_id = f"{document_id}_p{page_number:04d}"
            raw_blocks: list[Block] = []
            page_assets: list[Asset] = []

            title_shape = self._safe_slide_title(slide)
            self._extract_shape_collection(
                shapes=slide.shapes,
                title_shape=title_shape,
                document_id=document_id,
                page_id=page_id,
                page_number=page_number,
                slide_width=slide_width,
                slide_height=slide_height,
                raw_blocks=raw_blocks,
                page_assets=page_assets,
                font_sizes=font_sizes,
                warnings=warnings,
            )

            # Extract speaker notes safely if present
            notes_text = self._safe_extract_notes(slide, warnings, page_number)
            if notes_text:
                raw_index = len(raw_blocks)
                notes_bbox = BoundingBox.from_page_coords(
                    24.0,
                    slide_height * 0.90,
                    slide_width - 24.0,
                    slide_height - 4.0,
                    slide_width,
                    slide_height,
                )
                raw_blocks.append(
                    Block(
                        block_id=f"blk_{document_id}_p{page_number:04d}_{raw_index:04d}",
                        document_id=document_id,
                        page_id=page_id,
                        page_number=page_number,
                        block_type=BlockType.SPEAKER_NOTES,
                        content=notes_text,
                        bounding_box=notes_bbox,
                        physical_position=PhysicalPosition(
                            page_number=page_number,
                            x0=notes_bbox.x0,
                            y0=notes_bbox.y0,
                            x1=notes_bbox.x1,
                            y1=notes_bbox.y1,
                            raw_index=raw_index,
                            is_full_width=True,
                        ),
                        reading_order=raw_index,
                        source_metadata={
                            "extractor": "python-pptx",
                            "explicit_block_type": True,
                            "role": "speaker_notes",
                            "char_count": len(notes_text),
                            "word_count": len(notes_text.split()),
                            "line_count": notes_text.count("\n") + 1,
                        },
                    )
                )

            assets.extend(page_assets)
            layout_name = getattr(getattr(slide, "slide_layout", None), "name", None)
            pages.append(
                Page(
                    page_id=page_id,
                    document_id=document_id,
                    page_number=page_number,
                    width=round(slide_width, 3),
                    height=round(slide_height, 3),
                    rotation=0,
                    blocks=raw_blocks,
                    source_metadata={
                        "format": "pptx",
                        "slide_number": page_number,
                        "slide_layout": layout_name,
                        "raw_block_count": len(raw_blocks),
                        "raw_image_count": len(page_assets),
                    },
                )
            )

        props = prs.core_properties
        title = (props.title or "").strip() or None
        author = (props.author or "").strip() or None
        body_font_size = float(median(font_sizes)) if font_sizes else 16.0

        return ExtractionResult(
            pages=pages,
            assets=assets,
            title=title,
            author=author,
            body_font_size=round(body_font_size, 2),
            pdf_metadata={"format": "pptx", "slide_count": len(pages)},
            extraction_warnings=warnings,
        )

    def _extract_shape_collection(
        self,
        *,
        shapes: Any,
        title_shape: Any,
        document_id: str,
        page_id: str,
        page_number: int,
        slide_width: float,
        slide_height: float,
        raw_blocks: list[Block],
        page_assets: list[Asset],
        font_sizes: list[float],
        warnings: list[ValidationIssue],
    ) -> None:
        for shape in shapes:
            if shape.shape_type == MSO_SHAPE_TYPE.GROUP:
                self._extract_shape_collection(
                    shapes=shape.shapes,
                    title_shape=title_shape,
                    document_id=document_id,
                    page_id=page_id,
                    page_number=page_number,
                    slide_width=slide_width,
                    slide_height=slide_height,
                    raw_blocks=raw_blocks,
                    page_assets=page_assets,
                    font_sizes=font_sizes,
                    warnings=warnings,
                )
                continue

            bbox = self._shape_bbox(shape, slide_width, slide_height)

            if shape.shape_type == MSO_SHAPE_TYPE.PICTURE:
                try:
                    image = shape.image
                    asset, img_block = self._persist_slide_image(
                        image_bytes=image.blob,
                        ext=image.ext,
                        mime_type=image.content_type,
                        bbox=bbox,
                        document_id=document_id,
                        page_id=page_id,
                        page_number=page_number,
                        raw_index=len(raw_blocks),
                        asset_seq=len(page_assets) + 1,
                        shape_name=getattr(shape, "name", None),
                    )
                    page_assets.append(asset)
                    raw_blocks.append(img_block)
                except Exception as exc:
                    warnings.append(
                        ValidationIssue(
                            severity=ValidationSeverity.WARNING,
                            code="pptx_image_extraction_failed",
                            message=f"Failed to extract picture on slide {page_number}: {exc}",
                            page_number=page_number,
                        )
                    )
                continue

            if getattr(shape, "has_table", False):
                rows = self._extract_table_rows(shape.table)
                if rows:
                    md_text = self._format_markdown_table(rows)
                    raw_index = len(raw_blocks)
                    raw_blocks.append(
                        Block(
                            block_id=f"blk_{document_id}_p{page_number:04d}_{raw_index:04d}",
                            document_id=document_id,
                            page_id=page_id,
                            page_number=page_number,
                            block_type=BlockType.TABLE,
                            content=md_text,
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
                                "extractor": "python-pptx",
                                "explicit_block_type": True,
                                "shape_name": getattr(shape, "name", None),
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
                    )
                continue

            if getattr(shape, "has_text_frame", False):
                self._extract_text_frame_blocks(
                    shape=shape,
                    is_title_shape=(title_shape is not None and shape.shape_id == title_shape.shape_id),
                    bbox=bbox,
                    document_id=document_id,
                    page_id=page_id,
                    page_number=page_number,
                    slide_width=slide_width,
                    slide_height=slide_height,
                    raw_blocks=raw_blocks,
                    font_sizes=font_sizes,
                )

    def _extract_text_frame_blocks(
        self,
        *,
        shape: Any,
        is_title_shape: bool,
        bbox: BoundingBox,
        document_id: str,
        page_id: str,
        page_number: int,
        slide_width: float,
        slide_height: float,
        raw_blocks: list[Block],
        font_sizes: list[float],
    ) -> None:
        tf = shape.text_frame
        non_empty_paras = [p for p in tf.paragraphs if p.text and p.text.strip()]
        if not non_empty_paras:
            return

        total_paras = len(non_empty_paras)
        slice_h = max(1.0, bbox.height / total_paras)

        for idx, para in enumerate(non_empty_paras):
            text = para.text.strip()
            p_y0 = bbox.y0 + idx * slice_h
            p_y1 = min(bbox.y1, p_y0 + slice_h)
            p_bbox = BoundingBox.from_page_coords(bbox.x0, p_y0, bbox.x1, p_y1, slide_width, slide_height)

            font_name, font_size, is_bold, is_italic = self._extract_para_styles(para, default_size=24.0 if is_title_shape else 16.0)
            font_sizes.append(font_size)

            blk_type = BlockType.PARAGRAPH
            explicit = False
            heading_level: int | None = None

            if is_title_shape:
                blk_type = BlockType.HEADING
                explicit = True
                heading_level = 1
            elif self._is_subtitle_placeholder(shape):
                blk_type = BlockType.HEADING
                explicit = True
                heading_level = 2
            elif _CAPTION_PREFIX_RE.match(text):
                blk_type = BlockType.CAPTION
                explicit = True
            elif para.level > 0 or self._has_bullet_xml(para):
                blk_type = BlockType.LIST_ITEM
                explicit = True

            raw_index = len(raw_blocks)
            meta: dict[str, Any] = {
                "extractor": "python-pptx",
                "explicit_block_type": explicit,
                "shape_name": getattr(shape, "name", None),
                "dominant_font": font_name,
                "dominant_font_size": font_size,
                "is_bold": is_bold,
                "is_italic": is_italic,
                "indent_level": para.level,
                "char_count": len(text),
                "word_count": len(text.split()),
                "line_count": text.count("\n") + 1,
            }
            if heading_level is not None:
                meta["heading_level"] = heading_level

            raw_blocks.append(
                Block(
                    block_id=f"blk_{document_id}_p{page_number:04d}_{raw_index:04d}",
                    document_id=document_id,
                    page_id=page_id,
                    page_number=page_number,
                    block_type=blk_type,
                    content=text,
                    bounding_box=p_bbox,
                    physical_position=PhysicalPosition(
                        page_number=page_number,
                        x0=p_bbox.x0,
                        y0=p_bbox.y0,
                        x1=p_bbox.x1,
                        y1=p_bbox.y1,
                        raw_index=raw_index,
                    ),
                    reading_order=raw_index,
                    source_metadata=meta,
                )
            )

    def _persist_slide_image(
        self,
        *,
        image_bytes: bytes,
        ext: str,
        mime_type: str,
        bbox: BoundingBox,
        document_id: str,
        page_id: str,
        page_number: int,
        raw_index: int,
        asset_seq: int,
        shape_name: str | None,
    ) -> tuple[Asset, Block]:
        normalized_ext = (ext or "png").lower().lstrip(".")
        if normalized_ext == "jpeg":
            normalized_ext = "jpg"
        width_px, height_px = self._probe_dimensions(image_bytes)
        asset_id = f"ast_{document_id}_p{page_number:04d}_{asset_seq:03d}"
        storage_key = f"documents/{document_id}/assets/{asset_id}.{normalized_ext}"
        saved_key = self.storage.save_bytes(storage_key, image_bytes)

        asset = Asset(
            asset_id=asset_id,
            document_id=document_id,
            page_id=page_id,
            page_number=page_number,
            asset_type=AssetType.IMAGE,
            mime_type=mime_type or "image/png",
            file_extension=normalized_ext,
            storage_key=saved_key,
            sha256=hashlib.sha256(image_bytes).hexdigest(),
            byte_size=len(image_bytes),
            width_px=width_px,
            height_px=height_px,
            bounding_box=bbox,
            source_metadata={"source": "python-pptx", "shape_name": shape_name},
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
            source_metadata={
                "extractor": "python-pptx",
                "shape_name": shape_name,
                "width_px": width_px,
                "height_px": height_px,
            },
        )
        return asset, block

    @staticmethod
    def _shape_bbox(shape: Any, slide_width: float, slide_height: float) -> BoundingBox:
        x0 = _emu_to_pt(getattr(shape, "left", 0), 0.0)
        y0 = _emu_to_pt(getattr(shape, "top", 0), 0.0)
        w = max(1.0, _emu_to_pt(getattr(shape, "width", 0), 100.0))
        h = max(1.0, _emu_to_pt(getattr(shape, "height", 0), 40.0))
        return BoundingBox.from_page_coords(x0, y0, x0 + w, y0 + h, slide_width, slide_height)

    @staticmethod
    def _safe_slide_title(slide: Any) -> Any:
        try:
            return slide.shapes.title
        except Exception:
            return None

    @staticmethod
    def _is_subtitle_placeholder(shape: Any) -> bool:
        try:
            if shape.is_placeholder:
                return shape.placeholder_format.type == PP_PLACEHOLDER.SUBTITLE
        except Exception:
            return False
        return False

    @staticmethod
    def _has_bullet_xml(para: Any) -> bool:
        ppr = getattr(para._p, "pPr", None)
        if ppr is None:
            return False
        a_ns = "http://schemas.openxmlformats.org/drawingml/2006/main"
        return (
            ppr.find(f"{{{a_ns}}}buChar") is not None
            or ppr.find(f"{{{a_ns}}}buAutoNum") is not None
        )

    @staticmethod
    def _extract_para_styles(para: Any, *, default_size: float) -> tuple[str, float, bool, bool]:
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
            if run.font.bold:
                bold_hits += 1
            if run.font.italic:
                italic_hits += 1

        size = round(float(median(sizes)), 2) if sizes else default_size
        is_bold = run_count > 0 and bold_hits >= (run_count / 2)
        is_italic = run_count > 0 and italic_hits >= (run_count / 2)
        return font_name, size, is_bold, is_italic

    @staticmethod
    def _extract_table_rows(table: Any) -> list[list[str]]:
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
    def _safe_extract_notes(
        slide: Any,
        warnings: list[ValidationIssue],
        page_number: int,
    ) -> str | None:
        try:
            if not slide.has_notes_slide:
                return None
            tf = slide.notes_slide.notes_text_frame
            if tf is None:
                return None
            text = (tf.text or "").strip()
            return text or None
        except Exception as exc:
            warnings.append(
                ValidationIssue(
                    severity=ValidationSeverity.WARNING,
                    code="pptx_notes_extraction_failed",
                    message=f"Could not extract speaker notes on slide {page_number}: {exc}",
                    page_number=page_number,
                )
            )
            return None

    @staticmethod
    def _probe_dimensions(image_bytes: bytes) -> tuple[int | None, int | None]:
        try:
            with Image.open(BytesIO(image_bytes)) as img:
                return int(img.width), int(img.height)
        except Exception:
            return None, None
