"""DOCX reconstructor using python-docx preserving headings, lists, tables, images, and hyperlinks."""

from io import BytesIO

import docx
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt
from PIL import Image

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

_ALIGN_MAP = {
    "left": WD_ALIGN_PARAGRAPH.LEFT,
    "center": WD_ALIGN_PARAGRAPH.CENTER,
    "right": WD_ALIGN_PARAGRAPH.RIGHT,
    "justify": WD_ALIGN_PARAGRAPH.JUSTIFY,
}


class DocxReconstructor:
    """Reconstructs ReconstructedDocumentModel into a structured DOCX file."""

    def __init__(self, *, storage: StorageBackend, font_registry: FontRegistry) -> None:
        self.storage = storage
        self.font_registry = font_registry

    def reconstruct(
        self,
        model: ReconstructedDocumentModel,
        *,
        options: ReconstructionOptions,
    ) -> ReconstructResult:
        doc = docx.Document()
        if model.title:
            doc.core_properties.title = model.title
        if model.author:
            doc.core_properties.author = model.author

        warnings: list[ExportWarning] = []
        tables_rendered = 0
        images_rendered = 0

        if model.title and options.mode == ReconstructionMode.CLEAN_ACADEMIC:
            doc.add_heading(model.title, level=0)

        for p_idx, page in enumerate(model.pages):
            if p_idx > 0 and options.mode == ReconstructionMode.LAYOUT_PRESERVING:
                doc.add_page_break()

            for elem in page.elements:
                if elem.block_type == BlockType.IMAGE:
                    if not elem.asset_storage_key or not self.storage.exists(elem.asset_storage_key):
                        warnings.append(
                            ExportWarning(
                                code="missing_image_asset_skipped",
                                message=f"Missing image asset for block {elem.original_block_id}.",
                                page_number=page.page_number,
                                block_id=elem.original_block_id,
                            )
                        )
                        continue
                    img_bytes = self.storage.read_bytes(elem.asset_storage_key)
                    width_in = self._resolve_image_width_inches(img_bytes, elem)
                    doc.add_picture(BytesIO(img_bytes), width=Inches(width_in))
                    images_rendered += 1
                    continue

                if elem.block_type == BlockType.EQUATION:
                    text = elem.rendered_text or elem.original_text or ""
                    p = doc.add_paragraph()
                    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    run = p.add_run(text)
                    run.font.size = Pt(max(9.0, elem.style.font_size))
                    if elem.asset_storage_key and self.storage.exists(elem.asset_storage_key):
                        eq_bytes = self.storage.read_bytes(elem.asset_storage_key)
                        doc.add_picture(BytesIO(eq_bytes), width=Inches(self._resolve_image_width_inches(eq_bytes, elem, max_in=4.5)))
                        images_rendered += 1
                    self._append_footnotes(p, elem)
                    continue

                if elem.block_type == BlockType.TABLE and elem.table is not None and elem.table.rows:
                    rows = elem.table.rows
                    tbl = doc.add_table(rows=len(rows), cols=max(1, elem.table.col_count))
                    tbl.style = "Table Grid"
                    for r_i, row in enumerate(rows):
                        for c_i in range(elem.table.col_count):
                            cell_text = row[c_i] if c_i < len(row) else ""
                            cell = tbl.cell(r_i, c_i)
                            cell.text = cell_text
                            if r_i == 0 and cell.paragraphs and cell.paragraphs[0].runs:
                                cell.paragraphs[0].runs[0].bold = True
                    tables_rendered += 1
                    continue

                text = (elem.rendered_text or "").strip()
                if not text:
                    continue

                if elem.block_type == BlockType.HEADING:
                    h = doc.add_heading("", level=max(1, min(6, elem.heading_level)))
                    self._populate_paragraph_with_links(h, text, elem)
                elif elem.block_type == BlockType.LIST_ITEM:
                    clean_item = text.lstrip("-•▪◦* ").strip() or text
                    p = doc.add_paragraph(style="List Bullet")
                    self._populate_paragraph_with_links(p, clean_item, elem)
                elif elem.block_type == BlockType.CAPTION:
                    p = doc.add_paragraph()
                    run = p.add_run(text)
                    run.italic = True
                    run.font.size = Pt(9.5)
                    self._append_footnotes(p, elem)
                elif elem.block_type == BlockType.SPEAKER_NOTES:
                    p = doc.add_paragraph()
                    tag = p.add_run("[Speaker Notes] ")
                    tag.bold = True
                    tag.font.size = Pt(9.5)
                    body_run = p.add_run(text)
                    body_run.italic = True
                    body_run.font.size = Pt(9.5)
                else:
                    p = doc.add_paragraph()
                    p.alignment = _ALIGN_MAP.get(elem.style.alignment, WD_ALIGN_PARAGRAPH.LEFT)
                    self._populate_paragraph_with_links(p, text, elem)

        if options.include_glossary and model.glossary_notes:
            doc.add_page_break()
            doc.add_heading("Glossary", level=1)
            gtbl = doc.add_table(rows=len(model.glossary_notes) + 1, cols=3)
            gtbl.style = "Table Grid"
            gtbl.cell(0, 0).text = "Source Term"
            gtbl.cell(0, 1).text = "Preferred Translation"
            gtbl.cell(0, 2).text = "Definition"
            for idx, item in enumerate(model.glossary_notes, start=1):
                gtbl.cell(idx, 0).text = item["term"]
                gtbl.cell(idx, 1).text = item["preferred_translation"]
                gtbl.cell(idx, 2).text = item.get("definition", "")
            tables_rendered += 1

        buf = BytesIO()
        doc.save(buf)
        return ReconstructResult(
            file_bytes=buf.getvalue(),
            warnings=warnings,
            tables_rendered=tables_rendered,
            images_rendered=images_rendered,
        )

    def _populate_paragraph_with_links(
        self,
        paragraph: docx.text.paragraph.Paragraph,
        text: str,
        elem: ReconstructedElement,
    ) -> None:
        if not elem.hyperlinks:
            run = paragraph.add_run(text)
            self._apply_run_style(run, elem)
            self._append_footnotes(paragraph, elem)
            return

        cursor = 0
        for url in elem.hyperlinks:
            pos = text.find(url, cursor)
            if pos == -1:
                continue
            if pos > cursor:
                r = paragraph.add_run(text[cursor:pos])
                self._apply_run_style(r, elem)
            self._add_hyperlink(paragraph, url, url)
            cursor = pos + len(url)
        if cursor < len(text):
            r = paragraph.add_run(text[cursor:])
            self._apply_run_style(r, elem)
        self._append_footnotes(paragraph, elem)

    @staticmethod
    def _apply_run_style(run: docx.text.run.Run, elem: ReconstructedElement) -> None:
        if elem.block_type != BlockType.HEADING:
            run.bold = elem.style.is_bold
            run.italic = elem.style.is_italic
            run.underline = elem.style.is_underline
            run.font.size = Pt(max(8.5, min(22.0, elem.style.font_size)))

    @staticmethod
    def _append_footnotes(paragraph: docx.text.paragraph.Paragraph, elem: ReconstructedElement) -> None:
        if elem.footnotes:
            ref_run = paragraph.add_run(f"  {' '.join(elem.footnotes)}")
            ref_run.italic = True
            ref_run.font.size = Pt(8.5)

    @staticmethod
    def _add_hyperlink(paragraph: docx.text.paragraph.Paragraph, url: str, label: str) -> None:
        part = paragraph.part
        r_id = part.relate_to(
            url,
            docx.opc.constants.RELATIONSHIP_TYPE.HYPERLINK,
            is_external=True,
        )
        hyperlink = OxmlElement("w:hyperlink")
        hyperlink.set(qn("r:id"), r_id)
        new_run = OxmlElement("w:r")
        rPr = OxmlElement("w:rPr")
        color = OxmlElement("w:color")
        color.set(qn("w:val"), "0563C1")
        u = OxmlElement("w:u")
        u.set(qn("w:val"), "single")
        rPr.append(color)
        rPr.append(u)
        new_run.append(rPr)
        t = OxmlElement("w:t")
        t.text = label
        new_run.append(t)
        hyperlink.append(new_run)
        paragraph._p.append(hyperlink)

    @staticmethod
    def _resolve_image_width_inches(
        image_bytes: bytes,
        elem: ReconstructedElement,
        *,
        max_in: float = 5.8,
    ) -> float:
        if elem.bounding_box is not None and elem.bounding_box.width > 10.0:
            return min(max_in, max(1.0, elem.bounding_box.width / 72.0))
        try:
            with Image.open(BytesIO(image_bytes)) as img:
                return min(max_in, max(1.0, img.width / 96.0))
        except Exception:
            return 3.5
