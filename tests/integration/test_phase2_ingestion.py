"""Integration tests for Phase 2 Document Intelligence (PDF tables/equations, DOCX, PPTX)."""

from fastapi.testclient import TestClient

from backend.core.config import Settings
from backend.schemas.common import AssetType, BlockType, DocumentFormat, RelationshipType
from backend.services.document_processing.service import DocumentProcessingService
from backend.storage.local import LocalFilesystemStorage
from tests.conftest import (
    build_academic_docx_bytes,
    build_academic_pptx_bytes,
    build_pdf_with_table_and_equation_bytes,
)


def test_pdf_table_and_equation_region_extraction(
    test_settings: Settings,
    tmp_storage: LocalFilesystemStorage,
) -> None:
    service = DocumentProcessingService(settings=test_settings, storage=tmp_storage)
    outcome = service.process_upload(
        filename="results_with_table_and_eq.pdf",
        content_type="application/pdf",
        data=build_pdf_with_table_and_equation_bytes(),
    )
    doc = outcome.document
    assert doc.validation_report is not None
    assert doc.validation_report.is_valid is True

    page = doc.pages[0]
    tables = [b for b in page.blocks if b.block_type == BlockType.TABLE]
    assert len(tables) == 1
    tbl = tables[0]
    table_meta = tbl.source_metadata["table"]
    assert table_meta["row_count"] == 3
    assert table_meta["col_count"] == 3
    assert table_meta["rows"][0] == ["Model", "BLEU", "Language"]
    assert table_meta["rows"][2] == ["Granite-Context", "39.8", "Odia"]

    # Table cell text must not be duplicated into ordinary paragraph blocks
    paragraphs = [b for b in page.blocks if b.block_type == BlockType.PARAGRAPH and b.content]
    assert not any("Granite-Base" in (p.content or "") for p in paragraphs)

    # Table caption must link to the table block
    captions = [b for b in page.blocks if b.block_type == BlockType.CAPTION]
    assert len(captions) == 1
    assert any(
        r.relationship_type == RelationshipType.CAPTION_FOR and r.target_block_id == tbl.block_id
        for r in captions[0].relationships
    )

    # Equation block must preserve raw text, render region asset, and link to explanatory paragraph
    equations = [b for b in page.blocks if b.block_type == BlockType.EQUATION]
    assert len(equations) == 1
    eq = equations[0]
    assert "L_total" in (eq.content or "")
    assert eq.source_metadata.get("equation_number") == "1"
    assert eq.asset_id is not None
    eq_asset = next(a for a in doc.assets if a.asset_id == eq.asset_id)
    assert eq_asset.asset_type == AssetType.EQUATION_REGION
    assert tmp_storage.exists(eq_asset.storage_key)
    assert any(r.relationship_type == RelationshipType.DESCRIBED_BY for r in eq.relationships)


def test_docx_ingestion_and_normalization(client: TestClient) -> None:
    resp = client.post(
        "/api/v1/documents/upload",
        files={
            "file": (
                "linear_algebra.docx",
                build_academic_docx_bytes(),
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )
        },
    )
    assert resp.status_code == 201
    payload = resp.json()
    doc = payload["document"]
    assert doc["file_format"] == DocumentFormat.DOCX.value
    assert doc["title"] == "Linear Algebra Lecture Notes"
    assert doc["validation_report"]["is_valid"] is True
    assert len(doc["assets"]) == 1

    blocks = doc["pages"][0]["blocks"]
    block_types = [b["block_type"] for b in blocks]
    assert BlockType.HEADING.value in block_types
    assert BlockType.PARAGRAPH.value in block_types
    assert BlockType.LIST_ITEM.value in block_types
    assert BlockType.IMAGE.value in block_types
    assert BlockType.CAPTION.value in block_types
    assert BlockType.TABLE.value in block_types

    # Image-caption pairing preserved in DOCX
    img_blk = next(b for b in blocks if b["block_type"] == BlockType.IMAGE.value)
    cap_blk = next(b for b in blocks if b["block_type"] == BlockType.CAPTION.value)
    assert any(r["target_block_id"] == cap_blk["block_id"] for r in img_blk["relationships"])


def test_pptx_ingestion_slides_tables_images_and_notes(client: TestClient) -> None:
    resp = client.post(
        "/api/v1/documents/upload",
        files={
            "file": (
                "os_lecture.pptx",
                build_academic_pptx_bytes(),
                "application/vnd.openxmlformats-officedocument.presentationml.presentation",
            )
        },
    )
    assert resp.status_code == 201
    doc = resp.json()["document"]
    assert doc["file_format"] == DocumentFormat.PPTX.value
    assert doc["page_count"] == 2
    assert doc["validation_report"]["is_valid"] is True

    slide1_blocks = doc["pages"][0]["blocks"]
    slide1_types = [b["block_type"] for b in slide1_blocks]
    assert BlockType.HEADING.value in slide1_types
    assert BlockType.LIST_ITEM.value in slide1_types
    assert BlockType.IMAGE.value in slide1_types
    assert BlockType.CAPTION.value in slide1_types
    assert BlockType.SPEAKER_NOTES.value in slide1_types

    notes_blk = next(b for b in slide1_blocks if b["block_type"] == BlockType.SPEAKER_NOTES.value)
    assert "fairness vs throughput" in notes_blk["content"]
    assert any(r["relationship_type"] == RelationshipType.EXPLAINS.value for r in notes_blk["relationships"])

    slide2_blocks = doc["pages"][1]["blocks"]
    tables = [b for b in slide2_blocks if b["block_type"] == BlockType.TABLE.value]
    assert len(tables) == 1
    assert tables[0]["source_metadata"]["table"]["rows"][1] == ["FCFS", "No"]
