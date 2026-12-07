"""Unit tests for Module 7 FontRegistry, ModelBuilder, PDF/DOCX/PPTX reconstructors, and Validator."""

from io import BytesIO
from pathlib import Path

import docx
import pptx
import pymupdf
import pytest

from backend.core.config import Settings
from backend.core.exceptions import ResourceNotFoundError, ValidationError
from backend.schemas.common import BlockType, BoundingBox, DocumentFormat, PhysicalPosition
from backend.schemas.document import Asset, Block, Document, Page, Section
from backend.schemas.common import AssetType
from backend.schemas.reconstruction import (
    ExportFormat,
    ReconstructionMode,
    ReconstructionOptions,
    TranslationExportPolicy,
)
from backend.schemas.translation import BlockTranslationRecord, TranslationStatus
from backend.services.reconstruction.docx_reconstructor import DocxReconstructor
from backend.services.reconstruction.font_registry import FontRegistry, ResolvedFont
from backend.services.reconstruction.model_builder import ReconstructionModelBuilder
from backend.services.reconstruction.pdf_reconstructor import PdfReconstructor
from backend.services.reconstruction.pptx_reconstructor import PptxReconstructor
from backend.services.reconstruction.validator import ExportValidator
from backend.storage.local import LocalFilesystemStorage
from tests.conftest import make_png_bytes


def _sample_doc(tmp_storage: LocalFilesystemStorage, *, two_column: bool = False) -> Document:
    doc_id = "doc_rec_unit"
    img_bytes = make_png_bytes(220, 110)
    img_key = tmp_storage.save_bytes(f"documents/{doc_id}/assets/ast_1.png", img_bytes)
    eq_key = tmp_storage.save_bytes(f"documents/{doc_id}/assets/ast_eq.png", make_png_bytes(160, 40))

    sec = Section(
        section_id=f"{doc_id}_sec_1",
        document_id=doc_id,
        title="1. Introduction",
        level=1,
        start_page=1,
        end_page=2 if two_column else 1,
    )

    def _blk(seq: int, page_num: int, btype: BlockType, content: str | None, coords: tuple[float, float, float, float], asset_id: str | None = None, extra: dict | None = None) -> Block:
        bbox = BoundingBox.from_page_coords(*coords, 595.0, 842.0)
        return Block(
            block_id=f"{doc_id}_p{page_num:04d}_b{seq:04d}",
            document_id=doc_id,
            page_id=f"{doc_id}_p{page_num:04d}",
            page_number=page_num,
            block_type=btype,
            content=content,
            asset_id=asset_id,
            bounding_box=bbox,
            physical_position=PhysicalPosition(page_number=page_num, x0=bbox.x0, y0=bbox.y0, x1=bbox.x1, y1=bbox.y1),
            reading_order=seq,
            section_id=sec.section_id,
            source_metadata=extra or {},
        )

    p1_blocks = [
        _blk(0, 1, BlockType.HEADING, "1. Introduction", (54, 54, 540, 82), extra={"heading_level": 1, "dominant_font_size": 16.0, "is_bold": True}),
        _blk(1, 1, BlockType.PARAGRAPH, "See reference notes at https://example.org/course for details.", (54, 96, 540, 130)),
        _blk(2, 1, BlockType.LIST_ITEM, "- First key axiom", (64, 140, 540, 165)),
        _blk(3, 1, BlockType.IMAGE, None, (120, 180, 340, 290), asset_id="ast_1"),
        _blk(4, 1, BlockType.CAPTION, "Figure 1: Architecture diagram.", (120, 300, 340, 324)),
        _blk(5, 1, BlockType.TABLE, "| Term | Symbol |\n| --- | --- |\n| Entropy | S |", (54, 340, 540, 410), extra={"table": {"rows": [["Term", "Symbol"], ["Entropy", "S"]], "row_count": 2, "col_count": 2}}),
        _blk(6, 1, BlockType.EQUATION, "dS = dQ / T", (100, 430, 320, 460), asset_id="ast_eq"),
    ]
    pages = [Page(page_id=f"{doc_id}_p0001", document_id=doc_id, page_number=1, width=595.0, height=842.0, blocks=p1_blocks)]

    if two_column:
        p2_blocks = [
            _blk(0, 2, BlockType.PARAGRAPH, "Left column paragraph " + ("with expanded translated prose " * 18), (40, 60, 270, 100)),
            _blk(1, 2, BlockType.PARAGRAPH, "Right column paragraph on second page.", (315, 60, 550, 100)),
        ]
        pages.append(Page(page_id=f"{doc_id}_p0002", document_id=doc_id, page_number=2, width=595.0, height=842.0, blocks=p2_blocks))

    return Document(
        document_id=doc_id,
        owner_id="alice",
        filename="course_notes.pdf",
        content_type="application/pdf",
        file_format=DocumentFormat.PDF,
        file_size_bytes=2048,
        sha256="deadbeef",
        page_count=len(pages),
        title="Course Notes",
        author="Prof. A",
        pages=pages,
        assets=[
            Asset(asset_id="ast_1", document_id=doc_id, page_id=f"{doc_id}_p0001", page_number=1, asset_type=AssetType.IMAGE, mime_type="image/png", file_extension="png", storage_key=img_key, sha256="1", byte_size=len(img_bytes)),
            Asset(asset_id="ast_eq", document_id=doc_id, page_id=f"{doc_id}_p0001", page_number=1, asset_type=AssetType.EQUATION_REGION, mime_type="image/png", file_extension="png", storage_key=eq_key, sha256="2", byte_size=100),
        ],
        sections=[sec],
    )


def test_font_registry_detects_indic_scripts_and_missing_glyphs() -> None:
    reg = FontRegistry()
    hi_font = reg.resolve_for_text(text="एन्ट्रॉपी", target_language="hi")
    or_font = reg.resolve_for_text(text="ଓଡ଼ିଆ", target_language="or")
    assert hi_font.script == "devanagari"
    assert or_font.script == "odia"

    # Builtin Latin font MUST report missing glyphs for Devanagari text
    builtin_latin = ResolvedFont(alias="helv", font_file=None, builtin_name="helv", script="latin")
    missing = reg.inspect_missing_glyphs("एन्ट्रॉपी", builtin_latin)
    assert len(missing) > 0


def test_model_builder_policies_and_option_validation(tmp_storage: LocalFilesystemStorage) -> None:
    doc = _sample_doc(tmp_storage)
    b0, b1, b2 = doc.pages[0].blocks[0], doc.pages[0].blocks[1], doc.pages[0].blocks[2]
    translations = [
        BlockTranslationRecord(
            translation_id="tx_ok",
            document_id=doc.document_id,
            block_id=b0.block_id,
            page_number=1,
            source_language="en",
            target_language="hi",
            original_content_ref=b0.to_source_reference(),
            sanitized_source_text=b0.content or "",
            translated_content="1. परिचय",
            model_id="stub",
            prompt_version="v1",
            glossary_version="v1",
            translation_status=TranslationStatus.COMPLETED,
        ),
        BlockTranslationRecord(
            translation_id="tx_review",
            document_id=doc.document_id,
            block_id=b1.block_id,
            page_number=1,
            source_language="en",
            target_language="hi",
            original_content_ref=b1.to_source_reference(),
            sanitized_source_text=b1.content or "",
            translated_content="समीक्षा अधीन",
            model_id="stub",
            prompt_version="v1",
            glossary_version="v1",
            translation_status=TranslationStatus.NEEDS_REVIEW,
        ),
        BlockTranslationRecord(
            translation_id="tx_fail",
            document_id=doc.document_id,
            block_id=b2.block_id,
            page_number=1,
            source_language="en",
            target_language="hi",
            original_content_ref=b2.to_source_reference(),
            sanitized_source_text=b2.content or "",
            translated_content=None,
            model_id="stub",
            prompt_version="v1",
            glossary_version="v1",
            translation_status=TranslationStatus.FAILED,
            error_message="timeout",
        ),
    ]

    builder = ReconstructionModelBuilder()

    # Missing target language when not ORIGINAL_ONLY fails cleanly
    with pytest.raises(ValidationError):
        builder.build(
            document=doc,
            options=ReconstructionOptions(translation_policy=TranslationExportPolicy.APPROVED_ONLY),
            translations=translations,
        )

    # Unknown translation_id fails cleanly
    with pytest.raises(ResourceNotFoundError):
        builder.build(
            document=doc,
            options=ReconstructionOptions(target_language="hi", translation_ids=["tx_does_not_exist"]),
            translations=translations,
        )

    # APPROVED_ONLY omits unresolved/failed prose while keeping approved & equations
    model_app, warns_app = builder.build(
        document=doc,
        options=ReconstructionOptions(
            target_language="hi",
            translation_policy=TranslationExportPolicy.APPROVED_ONLY,
        ),
        translations=translations,
    )
    rendered_ids = {e.original_block_id for e in model_app.pages[0].elements}
    assert b0.block_id in rendered_ids
    assert b1.block_id not in rendered_ids  # needs_review not silently substituted
    assert b2.block_id not in rendered_ids  # failed omitted
    assert any(e.block_type == BlockType.EQUATION for e in model_app.pages[0].elements)
    assert any(w.code == "unresolved_translation_omitted" for w in warns_app)

    # BILINGUAL keeps original + approved translation and flags unresolved clearly
    model_bi, _ = builder.build(
        document=doc,
        options=ReconstructionOptions(
            target_language="hi",
            translation_policy=TranslationExportPolicy.BILINGUAL,
        ),
        translations=translations,
    )
    b0_el = next(e for e in model_bi.pages[0].elements if e.original_block_id == b0.block_id)
    assert "1. Introduction" in (b0_el.rendered_text or "")
    assert "1. परिचय" in (b0_el.rendered_text or "")


def test_pdf_reconstructor_handles_overflow_unicode_and_validation(tmp_storage: LocalFilesystemStorage) -> None:
    doc = _sample_doc(tmp_storage, two_column=True)
    b0 = doc.pages[0].blocks[0]
    tx = BlockTranslationRecord(
        translation_id="tx_hi",
        document_id=doc.document_id,
        block_id=b0.block_id,
        page_number=1,
        source_language="en",
        target_language="hi",
        original_content_ref=b0.to_source_reference(),
        sanitized_source_text=b0.content or "",
        translated_content="1. परिचय — एन्ट्रॉपी",
        model_id="stub",
        prompt_version="v1",
        glossary_version="v1",
        translation_status=TranslationStatus.COMPLETED,
    )

    opts = ReconstructionOptions(
        output_format=ExportFormat.PDF,
        mode=ReconstructionMode.LAYOUT_PRESERVING,
        translation_policy=TranslationExportPolicy.APPROVED_WITH_ORIGINAL_FALLBACK,
        target_language="hi",
    )
    model, ir_warns = ReconstructionModelBuilder().build(document=doc, options=opts, translations=[tx])
    pdf_rec = PdfReconstructor(storage=tmp_storage, font_registry=FontRegistry())
    res = pdf_rec.reconstruct(model, options=opts)
    res.warnings = ir_warns + res.warnings

    report = ExportValidator(storage=tmp_storage).validate(model=model, options=opts, result=res)
    assert report.is_valid is True
    assert report.actual_pages >= 2
    assert report.actual_tables == 1
    assert report.actual_images >= 1
    assert report.overflow_count >= 1  # Page 2 long text inside small box triggered overflow reflow

    with pymupdf.open(stream=res.file_bytes, filetype="pdf") as reopened:
        full_txt = "\n".join(p.get_text() for p in reopened)
        assert "परिचय" in full_txt
        assert "expanded translated prose" in full_txt


def test_docx_and_pptx_reconstructors_preserve_structure_and_unicode(tmp_storage: LocalFilesystemStorage) -> None:
    doc = _sample_doc(tmp_storage)
    b0 = doc.pages[0].blocks[0]
    tx = BlockTranslationRecord(
        translation_id="tx_hi",
        document_id=doc.document_id,
        block_id=b0.block_id,
        page_number=1,
        source_language="en",
        target_language="hi",
        original_content_ref=b0.to_source_reference(),
        sanitized_source_text=b0.content or "",
        translated_content="1. परिचय",
        model_id="stub",
        prompt_version="v1",
        glossary_version="v1",
        translation_status=TranslationStatus.COMPLETED,
    )
    reg = FontRegistry()
    validator = ExportValidator(storage=tmp_storage)

    # DOCX bilingual export
    docx_opts = ReconstructionOptions(
        output_format=ExportFormat.DOCX,
        mode=ReconstructionMode.CLEAN_ACADEMIC,
        translation_policy=TranslationExportPolicy.BILINGUAL,
        target_language="hi",
        include_source_references=True,
    )
    docx_model, _ = ReconstructionModelBuilder().build(document=doc, options=docx_opts, translations=[tx])
    docx_res = DocxReconstructor(storage=tmp_storage, font_registry=reg).reconstruct(docx_model, options=docx_opts)
    docx_report = validator.validate(model=docx_model, options=docx_opts, result=docx_res)
    assert docx_report.is_valid is True
    assert docx_report.actual_tables == 1
    assert docx_report.actual_images >= 1

    reopened_docx = docx.Document(BytesIO(docx_res.file_bytes))
    docx_txt = "\n".join(p.text for p in reopened_docx.paragraphs)
    assert "1. परिचय" in docx_txt
    assert "https://example.org/course" in docx_txt or any(
        "example.org" in str(rel._target) for rel in reopened_docx.part.rels.values()
    )

    # PPTX export
    pptx_opts = ReconstructionOptions(
        output_format=ExportFormat.PPTX,
        mode=ReconstructionMode.CLEAN_ACADEMIC,
        translation_policy=TranslationExportPolicy.APPROVED_WITH_ORIGINAL_FALLBACK,
        target_language="hi",
    )
    pptx_model, _ = ReconstructionModelBuilder().build(document=doc, options=pptx_opts, translations=[tx])
    pptx_res = PptxReconstructor(storage=tmp_storage, font_registry=reg).reconstruct(pptx_model, options=pptx_opts)
    pptx_report = validator.validate(model=pptx_model, options=pptx_opts, result=pptx_res)
    assert pptx_report.is_valid is True
    assert pptx_report.actual_tables == 1
    assert pptx_report.actual_images >= 1

    reopened_pptx = pptx.Presentation(BytesIO(pptx_res.file_bytes))
    assert len(reopened_pptx.slides) >= 1
