"""Unit tests for ExtractionValidator."""

from backend.schemas.common import AssetType, BlockType, BoundingBox, DocumentFormat, PhysicalPosition, ValidationSeverity
from backend.schemas.document import Asset, Block, Document, Page
from backend.services.document_processing.extraction_validator import ExtractionValidator
from backend.storage.local import LocalFilesystemStorage


def test_validator_flags_scanned_page_for_ocr(tmp_storage: LocalFilesystemStorage) -> None:
    asset_key = tmp_storage.save_bytes("documents/doc_scan/assets/ast_1.png", b"png-bytes")
    bbox = BoundingBox.from_page_coords(20, 20, 580, 780, 600, 800)
    asset = Asset(
        asset_id="ast_1",
        document_id="doc_scan",
        page_id="doc_scan_p0001",
        page_number=1,
        asset_type=AssetType.IMAGE,
        mime_type="image/png",
        file_extension="png",
        storage_key=asset_key,
        sha256="abc",
        byte_size=9,
        bounding_box=bbox,
    )
    img_block = Block(
        block_id="blk_1",
        document_id="doc_scan",
        page_id="doc_scan_p0001",
        page_number=1,
        block_type=BlockType.IMAGE,
        asset_id="ast_1",
        bounding_box=bbox,
        physical_position=PhysicalPosition(page_number=1, x0=20, y0=20, x1=580, y1=780, raw_index=0),
        reading_order=0,
    )
    doc = Document(
        document_id="doc_scan",
        filename="scan.pdf",
        content_type="application/pdf",
        file_format=DocumentFormat.PDF,
        file_size_bytes=100,
        sha256="xyz",
        page_count=1,
        pages=[Page(page_id="doc_scan_p0001", document_id="doc_scan", page_number=1, width=600, height=800, blocks=[img_block])],
        assets=[asset],
    )

    report = ExtractionValidator(tmp_storage).validate(doc)
    assert report.is_valid is True
    assert report.has_warnings is True
    assert report.pages_needing_ocr == [1]
    assert doc.pages[0].needs_ocr is True
    assert any(i.severity == ValidationSeverity.WARNING and i.code == "page_needs_ocr" for i in report.issues)


def test_validator_catches_missing_asset_file(tmp_storage: LocalFilesystemStorage) -> None:
    bbox = BoundingBox.from_page_coords(20, 20, 120, 120, 600, 800)
    asset = Asset(
        asset_id="ast_missing",
        document_id="doc_bad",
        page_id="doc_bad_p0001",
        page_number=1,
        asset_type=AssetType.IMAGE,
        mime_type="image/png",
        file_extension="png",
        storage_key="documents/doc_bad/assets/missing.png",
        sha256="abc",
        byte_size=10,
        bounding_box=bbox,
    )
    img_block = Block(
        block_id="blk_img",
        document_id="doc_bad",
        page_id="doc_bad_p0001",
        page_number=1,
        block_type=BlockType.IMAGE,
        asset_id="ast_missing",
        bounding_box=bbox,
        physical_position=PhysicalPosition(page_number=1, x0=20, y0=20, x1=120, y1=120, raw_index=0),
        reading_order=0,
    )
    doc = Document(
        document_id="doc_bad",
        filename="bad.pdf",
        content_type="application/pdf",
        file_format=DocumentFormat.PDF,
        file_size_bytes=100,
        sha256="xyz",
        page_count=1,
        pages=[Page(page_id="doc_bad_p0001", document_id="doc_bad", page_number=1, width=600, height=800, blocks=[img_block])],
        assets=[asset],
    )

    report = ExtractionValidator(tmp_storage).validate(doc)
    assert report.is_valid is False
    assert any(i.code == "missing_asset_file" for i in report.issues)
