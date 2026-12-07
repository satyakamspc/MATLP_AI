"""Integration tests for Module 2 OCR API endpoints and correction workflow."""

from typing import Any

from fastapi.testclient import TestClient

from backend.api.dependencies import get_ocr_engine
from backend.core.config import Settings
from backend.main import create_app
from backend.schemas.common import OcrPageStatus, OcrReviewStatus
from tests.conftest import build_mixed_digital_and_scanned_pdf_bytes


class StubTesseractEngine:
    """Deterministic test OCR engine simulating word-level Tesseract output."""

    engine_name = "stub_tesseract"

    def __init__(self, *, available: bool = True, confidence: float = 54.0) -> None:
        self._available = available
        self._confidence = confidence

    def is_available(self) -> bool:
        return self._available

    def recognize_image(self, image_bytes: bytes, *, language: str = "eng") -> dict[str, Any]:
        return {
            "engine": self.engine_name,
            "language": language,
            "text": "Scanned lecture theorem",
            "confidence": self._confidence,
            "words": [
                {
                    "text": "Scanned",
                    "confidence": 91.0,
                    "left": 80,
                    "top": 100,
                    "width": 120,
                    "height": 30,
                    "block_num": 1,
                    "par_num": 1,
                    "line_num": 1,
                },
                {
                    "text": "lecture",
                    "confidence": self._confidence,
                    "left": 210,
                    "top": 100,
                    "width": 110,
                    "height": 30,
                    "block_num": 1,
                    "par_num": 1,
                    "line_num": 1,
                },
                {
                    "text": "theorem",
                    "confidence": self._confidence - 10.0,
                    "left": 330,
                    "top": 100,
                    "width": 130,
                    "height": 30,
                    "block_num": 1,
                    "par_num": 1,
                    "line_num": 1,
                },
            ],
        }


def test_ocr_api_reports_unavailable_engine_cleanly(test_settings: Settings) -> None:
    app = create_app(settings=test_settings)
    app.dependency_overrides[get_ocr_engine] = lambda: StubTesseractEngine(available=False)
    client = TestClient(app)

    upload = client.post(
        "/api/v1/documents/upload",
        files={"file": ("mixed.pdf", build_mixed_digital_and_scanned_pdf_bytes(), "application/pdf")},
    )
    doc_id = upload.json()["document_id"]

    ocr_resp = client.post(f"/api/v1/ocr/documents/{doc_id}/run", json={"language": "eng"})
    assert ocr_resp.status_code == 200
    body = ocr_resp.json()
    assert body["engine_available"] is False
    assert body["processed_pages"] == []
    assert body["skipped_pages"] == [1]
    assert any(s["ocr_status"] == OcrPageStatus.ENGINE_UNAVAILABLE.value for s in body["page_summaries"])
    assert any(i["code"] == "ocr_engine_unavailable" for i in body["issues"])


def test_ocr_api_selective_execution_and_user_correction_flow(test_settings: Settings) -> None:
    app = create_app(settings=test_settings)
    app.dependency_overrides[get_ocr_engine] = lambda: StubTesseractEngine(available=True, confidence=52.0)
    client = TestClient(app)

    upload = client.post(
        "/api/v1/documents/upload",
        files={"file": ("mixed.pdf", build_mixed_digital_and_scanned_pdf_bytes(), "application/pdf")},
    )
    doc_id = upload.json()["document_id"]

    # Run selective OCR
    ocr_resp = client.post(
        f"/api/v1/ocr/documents/{doc_id}/run",
        json={"language": "eng", "confidence_threshold": 70.0},
    )
    assert ocr_resp.status_code == 200
    run_data = ocr_resp.json()
    assert run_data["engine_available"] is True
    assert run_data["skipped_pages"] == [1]
    assert run_data["processed_pages"] == [2]

    # Check review queue contains uncertain OCR block on page 2
    queue_resp = client.get(f"/api/v1/ocr/documents/{doc_id}/review")
    assert queue_resp.status_code == 200
    queue = queue_resp.json()
    assert queue["total_ocr_blocks"] == 1
    assert queue["uncertain_count"] == 1
    item = queue["items"][0]
    assert item["page_number"] == 2
    assert item["review_status"] == OcrReviewStatus.PENDING_REVIEW.value
    ocr_block_id = item["block_id"]

    # Submit user correction preserving original_content provenance
    corr_resp = client.patch(
        f"/api/v1/ocr/documents/{doc_id}/blocks/{ocr_block_id}",
        json={
            "corrected_content": "Scanned lecture theorem on Bayes rule",
            "review_status": OcrReviewStatus.CORRECTED.value,
            "corrected_by": "student_1",
            "correction_note": "Clarified cropped ending",
        },
    )
    assert corr_resp.status_code == 200
    corr = corr_resp.json()
    assert corr["content"] == "Scanned lecture theorem on Bayes rule"
    assert corr["original_content"] == "Scanned lecture theorem"
    assert corr["review_status"] == OcrReviewStatus.CORRECTED.value

    # Verify integrated into unified Document/Page Block model
    page2_resp = client.get(f"/api/v1/documents/{doc_id}/pages/2")
    assert page2_resp.status_code == 200
    page2 = page2_resp.json()
    assert page2["ocr_status"] == OcrPageStatus.COMPLETED.value
    ocr_blk = next(b for b in page2["blocks"] if b["block_id"] == ocr_block_id)
    assert ocr_blk["content"] == "Scanned lecture theorem on Bayes rule"
    assert ocr_blk["ocr_metadata"]["original_content"] == "Scanned lecture theorem"
    assert ocr_blk["ocr_metadata"]["preprocessed_asset_id"] is not None
