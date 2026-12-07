"""Integration tests for Module 1 PDF extraction, normalization, and persistence."""

from backend.core.config import Settings
from backend.schemas.common import BlockType, JobStatus, RelationshipType
from backend.services.document_processing.service import DocumentProcessingService
from backend.storage.local import LocalFilesystemStorage
from tests.conftest import (
    build_academic_pdf_bytes,
    build_mixed_digital_and_scanned_pdf_bytes,
    build_scanned_pdf_bytes,
)


def test_end_to_end_academic_pdf_pipeline(
    test_settings: Settings,
    tmp_storage: LocalFilesystemStorage,
) -> None:
    service = DocumentProcessingService(settings=test_settings, storage=tmp_storage)
    pdf_bytes = build_academic_pdf_bytes()

    outcome = service.process_upload(
        filename="nmt_course_chapter.pdf",
        content_type="application/pdf",
        data=pdf_bytes,
    )
    doc = outcome.document
    assert outcome.job.status == JobStatus.COMPLETED
    assert doc.page_count == 2
    assert doc.title == "Neural Machine Translation Foundations"
    assert doc.author == "Dr. A. Researcher"
    assert doc.validation_report is not None
    assert doc.validation_report.is_valid is True
    assert doc.validation_report.pages_needing_ocr == []

    # Verify original PDF exists in StorageBackend and normalized document + job persist in DB
    assert tmp_storage.exists(doc.storage_paths["original"])
    assert service.get_document(doc.document_id).document_id == doc.document_id
    assert service.get_job(doc.document_id).job_id == outcome.job.job_id

    # Page 1: heterogeneous ordered blocks (heading, paragraph, image, caption, list items)
    page1 = doc.pages[0]
    block_types = [b.block_type for b in page1.blocks]
    assert BlockType.HEADING in block_types
    assert BlockType.PARAGRAPH in block_types
    assert BlockType.IMAGE in block_types
    assert BlockType.CAPTION in block_types
    assert BlockType.LIST_ITEM in block_types

    # Image and caption must be linked bidirectionally
    image_blocks = [b for b in page1.blocks if b.block_type == BlockType.IMAGE]
    caption_blocks = [b for b in page1.blocks if b.block_type == BlockType.CAPTION]
    assert len(image_blocks) == 1
    assert len(caption_blocks) == 1
    img_blk = image_blocks[0]
    cap_blk = caption_blocks[0]
    assert img_blk.asset_id is not None
    assert any(r.relationship_type == RelationshipType.DESCRIBED_BY and r.target_block_id == cap_blk.block_id for r in img_blk.relationships)
    assert any(r.relationship_type == RelationshipType.CAPTION_FOR and r.target_block_id == img_blk.block_id for r in cap_blk.relationships)

    # Page 2: two-column detection and reading order
    page2 = doc.pages[1]
    assert page2.extraction_metrics.column_count == 2
    p2_contents = [b.content for b in page2.blocks if b.content]
    left_top_idx = next(i for i, c in enumerate(p2_contents) if "Left column top" in c)
    left_bot_idx = next(i for i, c in enumerate(p2_contents) if "Left column bottom" in c)
    right_top_idx = next(i for i, c in enumerate(p2_contents) if "Right column top" in c)
    right_bot_idx = next(i for i, c in enumerate(p2_contents) if "Right column bottom" in c)
    assert left_top_idx < left_bot_idx < right_top_idx < right_bot_idx

    # Reload from JSON to verify lossless serialization
    reloaded = service.get_document(doc.document_id)
    assert reloaded.document_id == doc.document_id
    assert len(reloaded.sections) >= 3


def test_scanned_pdf_triggers_ocr_warning_status(
    test_settings: Settings,
    tmp_storage: LocalFilesystemStorage,
) -> None:
    service = DocumentProcessingService(settings=test_settings, storage=tmp_storage)
    outcome = service.process_upload(
        filename="scanned_notes.pdf",
        content_type="application/pdf",
        data=build_scanned_pdf_bytes(),
    )
    assert outcome.job.status == JobStatus.COMPLETED_WITH_WARNINGS
    assert outcome.document.validation_report is not None
    assert outcome.document.validation_report.pages_needing_ocr == [1]
    assert outcome.document.pages[0].needs_ocr is True


def test_mixed_digital_and_scanned_pages_flag_only_scanned_page(
    test_settings: Settings,
    tmp_storage: LocalFilesystemStorage,
) -> None:
    service = DocumentProcessingService(settings=test_settings, storage=tmp_storage)
    outcome = service.process_upload(
        filename="mixed_lecture.pdf",
        content_type="application/pdf",
        data=build_mixed_digital_and_scanned_pdf_bytes(),
    )
    doc = outcome.document
    assert doc.processing_status == JobStatus.COMPLETED_WITH_WARNINGS
    assert doc.pages[0].needs_ocr is False
    assert doc.pages[1].needs_ocr is True
    assert doc.validation_report is not None
    assert doc.validation_report.pages_needing_ocr == [2]

    first_text_block = next(b for b in doc.pages[0].blocks if b.content)
    ref = first_text_block.to_source_reference()
    assert ref.document_id == doc.document_id
    assert ref.block_id == first_text_block.block_id
    assert ref.page_number == 1
    assert ref.excerpt is not None
