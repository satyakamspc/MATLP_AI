"""Unit tests for Module 2 OCR preprocessing, detection, engine availability, and validation."""

import pytest

from backend.core.config import Settings
from backend.integrations.ocr.tesseract_engine import (
    OcrEngineUnavailableError,
    TesseractOcrEngine,
)
from backend.schemas.api import OcrPreprocessingOptions
from backend.schemas.common import BlockType, BoundingBox, OcrReviewStatus, PhysicalPosition
from backend.schemas.document import Block, OcrBlockMetadata, Page, PageExtractionMetrics
from backend.services.document_processing.service import DocumentProcessingService
from backend.services.ocr.detector import OcrTargetDetector
from backend.services.ocr.preprocessor import OcrPreprocessor
from backend.services.ocr.validator import OcrQualityAndDuplicateValidator
from backend.storage.local import LocalFilesystemStorage
from tests.conftest import (
    build_mixed_digital_and_scanned_pdf_bytes,
    build_skewed_text_image_bytes,
    make_png_bytes,
)


def test_opencv_preprocessor_records_operations_and_deskews() -> None:
    preprocessor = OcrPreprocessor()
    skewed_bytes = build_skewed_text_image_bytes(angle_deg=4.0)
    opts = OcrPreprocessingOptions(
        grayscale=True,
        denoise=True,
        contrast_enhance=True,
        threshold=True,
        deskew=True,
        target_dpi=250,
    )
    result = preprocessor.preprocess(skewed_bytes, options=opts, source_dpi=150)

    assert len(result.image_bytes) > 0
    assert result.width_px >= 600
    assert "grayscale" in result.metadata["operations"]
    assert "denoise" in result.metadata["operations"]
    assert "contrast_clahe" in result.metadata["operations"]
    assert "adaptive_threshold" in result.metadata["operations"]
    assert result.scale_factor > 1.0


def test_tesseract_engine_reports_unavailable_without_fake_output(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("shutil.which", lambda _: None)
    engine = TesseractOcrEngine()
    assert engine.is_available() is False
    with pytest.raises(OcrEngineUnavailableError):
        engine.recognize_image(make_png_bytes(), language="eng")


def test_selective_ocr_detector_skips_digital_pages(
    test_settings: Settings,
    tmp_storage: LocalFilesystemStorage,
) -> None:
    doc_service = DocumentProcessingService(settings=test_settings, storage=tmp_storage)
    outcome = doc_service.process_upload(
        filename="mixed.pdf",
        content_type="application/pdf",
        data=build_mixed_digital_and_scanned_pdf_bytes(),
    )

    detector = OcrTargetDetector(storage=tmp_storage)
    plan = detector.build_plan(outcome.document)

    assert 1 in plan.skipped_pages
    assert plan.skipped_pages[1] == "reliable_digital_text_present"
    assert [t.page_number for t in plan.targets] == [2]
    assert plan.targets[0].mode == "full_page"


def test_ocr_validator_flags_low_confidence_and_digital_duplicates() -> None:
    validator = OcrQualityAndDuplicateValidator()
    bbox = BoundingBox.from_page_coords(60.0, 100.0, 400.0, 140.0, 595.0, 842.0)

    digital_blk = Block(
        block_id="doc_1_p0001_b0000",
        document_id="doc_1",
        page_id="doc_1_p0001",
        page_number=1,
        block_type=BlockType.PARAGRAPH,
        content="Gradient descent minimizes the empirical risk function.",
        bounding_box=bbox,
        physical_position=PhysicalPosition(page_number=1, x0=60.0, y0=100.0, x1=400.0, y1=140.0),
        reading_order=0,
    )
    page = Page(
        page_id="doc_1_p0001",
        document_id="doc_1",
        page_number=1,
        width=595.0,
        height=842.0,
        blocks=[digital_blk],
        extraction_metrics=PageExtractionMetrics(block_count=1, text_block_count=1),
    )

    dup_ocr_blk = Block(
        block_id="doc_1_p0001_ocr_0000",
        document_id="doc_1",
        page_id="doc_1_p0001",
        page_number=1,
        block_type=BlockType.PARAGRAPH,
        content="Gradient descent minimizes the empirical risk function.",
        bounding_box=bbox,
        physical_position=PhysicalPosition(page_number=1, x0=60.0, y0=100.0, x1=400.0, y1=140.0),
        reading_order=1,
        ocr_metadata=OcrBlockMetadata(confidence=88.0, language="eng"),
    )
    low_conf_blk = Block(
        block_id="doc_1_p0001_ocr_0001",
        document_id="doc_1",
        page_id="doc_1_p0001",
        page_number=1,
        block_type=BlockType.PARAGRAPH,
        content="Blurry eq ?",
        bounding_box=BoundingBox.from_page_coords(60.0, 220.0, 200.0, 250.0, 595.0, 842.0),
        physical_position=PhysicalPosition(page_number=1, x0=60.0, y0=220.0, x1=200.0, y1=250.0),
        reading_order=2,
        ocr_metadata=OcrBlockMetadata(confidence=42.0, language="eng"),
    )

    issues = validator.validate_page_ocr(
        page=page,
        ocr_blocks=[dup_ocr_blk, low_conf_blk],
        confidence_threshold=65.0,
    )

    assert len(issues) == 2
    assert dup_ocr_blk.ocr_metadata is not None
    assert dup_ocr_blk.ocr_metadata.duplicate_of_block_id == digital_blk.block_id
    assert dup_ocr_blk.ocr_metadata.uncertain is True
    assert dup_ocr_blk.ocr_metadata.review_status == OcrReviewStatus.PENDING_REVIEW

    assert low_conf_blk.ocr_metadata is not None
    assert low_conf_blk.ocr_metadata.uncertain is True
    assert "low_ocr_confidence" in low_conf_blk.ocr_metadata.uncertainty_reasons
