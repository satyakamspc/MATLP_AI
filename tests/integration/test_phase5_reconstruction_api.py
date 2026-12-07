"""End-to-end integration, security, lifecycle, and acceptance tests for Phase 5 Reconstruction."""

import json
from io import BytesIO
from typing import Any

import docx
import pptx
import pymupdf
from fastapi.testclient import TestClient

from backend.api.dependencies import get_translation_model
from backend.core.config import Settings
from backend.main import create_app
from backend.schemas.reconstruction import (
    ExportFormat,
    ExportJobStatus,
    ReconstructionMode,
    TranslationExportPolicy,
)
from tests.conftest import (
    build_academic_pptx_bytes,
    build_pdf_with_table_and_equation_bytes,
)


class StubReconstructionGraniteModel:
    """Deterministic Granite stub returning Devanagari translations preserving placeholders."""

    model_id = "stub/granite-reconstruction-test"

    def is_configured(self) -> bool:
        return True

    def generate(self, prompt: str, *, parameters: dict[str, Any] | None = None) -> str:
        return json.dumps(
            {"translated_text": "1. मात्रात्मक परिणाम और अनुवाद विश्लेषण।"},
            ensure_ascii=False,
        )


def test_end_to_end_acceptance_pdf_docx_pptx_exports_and_security(test_settings: Settings) -> None:
    app = create_app(settings=test_settings)
    app.dependency_overrides[get_translation_model] = lambda: StubReconstructionGraniteModel()
    client = TestClient(app)

    alice = {"X-User-Id": "alice"}
    bob = {"X-User-Id": "bob"}

    # Check supported formats capability endpoint
    fmt_resp = client.get("/api/v1/reconstruction/formats")
    assert fmt_resp.status_code == 200
    assert set(fmt_resp.json()["formats"]) == {"pdf", "docx", "pptx"}

    # 1. Upload academic PDF with table, caption, and equation
    up_pdf = client.post(
        "/api/v1/documents/upload",
        headers=alice,
        files={"file": ("results.pdf", build_pdf_with_table_and_equation_bytes(), "application/pdf")},
    )
    assert up_pdf.status_code == 201
    pdf_doc_id = up_pdf.json()["document_id"]
    first_blk_id = up_pdf.json()["document"]["pages"][0]["blocks"][0]["block_id"]

    # 2. Translate first block into Hindi (keep a second block untranslated to verify fallback)
    tx_resp = client.post(
        f"/api/v1/translation/documents/{pdf_doc_id}/blocks/{first_blk_id}",
        headers=alice,
        json={"target_language": "hi", "source_language": "en", "subject": "cs"},
    )
    assert tx_resp.status_code == 200
    # Explicitly approve/confirm the translation via user correction endpoint
    approve_resp = client.patch(
        f"/api/v1/translation/documents/{pdf_doc_id}/blocks/{first_blk_id}?target_language=hi",
        headers=alice,
        json={"corrected_content": "1. मात्रात्मक परिणाम और अनुवाद विश्लेषण।", "note": "approved for export"},
    )
    assert approve_resp.status_code == 200
    assert approve_resp.json()["translation_status"] == "completed"

    # 3. Export translated PDF (layout-preserving + visual comparison)
    exp_pdf = client.post(
        f"/api/v1/reconstruction/documents/{pdf_doc_id}/export",
        headers=alice,
        json={
            "output_format": ExportFormat.PDF.value,
            "mode": ReconstructionMode.LAYOUT_PRESERVING.value,
            "translation_policy": TranslationExportPolicy.APPROVED_WITH_ORIGINAL_FALLBACK.value,
            "target_language": "hi",
            "run_visual_comparison": True,
            "render_dpi": 96,
        },
    )
    assert exp_pdf.status_code == 200
    pdf_job = exp_pdf.json()
    pdf_job_id = pdf_job["job_id"]
    assert pdf_job["status"] in {ExportJobStatus.COMPLETED.value, ExportJobStatus.COMPLETED_WITH_WARNINGS.value}
    assert pdf_job["validation_report"]["is_valid"] is True
    assert pdf_job["validation_report"]["actual_tables"] == 1
    assert len(pdf_job["validation_report"]["visual_comparisons"]) == 1
    # Never expose raw filesystem paths in job responses
    assert "storage_key" not in json.dumps(pdf_job)

    # Download PDF and reopen via PyMuPDF
    dl_pdf = client.get(f"/api/v1/reconstruction/jobs/{pdf_job_id}/download", headers=alice)
    assert dl_pdf.status_code == 200
    assert dl_pdf.headers["content-type"] == "application/pdf"
    with pymupdf.open(stream=dl_pdf.content, filetype="pdf") as opened_pdf:
        assert opened_pdf.page_count >= 1
        assert "मात्रात्मक परिणाम" in "\n".join(p.get_text() for p in opened_pdf)

    # 4. Export clean academic DOCX from same source
    exp_docx = client.post(
        f"/api/v1/reconstruction/documents/{pdf_doc_id}/export",
        headers=alice,
        json={
            "output_format": ExportFormat.DOCX.value,
            "mode": ReconstructionMode.CLEAN_ACADEMIC.value,
            "translation_policy": TranslationExportPolicy.APPROVED_WITH_ORIGINAL_FALLBACK.value,
            "target_language": "hi",
            "include_source_references": True,
        },
    )
    assert exp_docx.status_code == 200
    docx_job_id = exp_docx.json()["job_id"]
    dl_docx = client.get(f"/api/v1/reconstruction/jobs/{docx_job_id}/download", headers=alice)
    assert dl_docx.status_code == 200
    opened_docx = docx.Document(BytesIO(dl_docx.content))
    assert len(opened_docx.tables) == 1

    # 5. Upload PPTX presentation -> translate slide title -> export PPTX
    up_pptx = client.post(
        "/api/v1/documents/upload",
        headers=alice,
        files={
            "file": (
                "deck.pptx",
                build_academic_pptx_bytes(),
                "application/vnd.openxmlformats-officedocument.presentationml.presentation",
            )
        },
    )
    assert up_pptx.status_code == 201
    pptx_doc_id = up_pptx.json()["document_id"]
    pptx_blk_id = up_pptx.json()["document"]["pages"][0]["blocks"][0]["block_id"]
    assert (
        client.post(
            f"/api/v1/translation/documents/{pptx_doc_id}/blocks/{pptx_blk_id}",
            headers=alice,
            json={"target_language": "hi", "source_language": "en"},
        ).status_code
        == 200
    )

    exp_pptx = client.post(
        f"/api/v1/reconstruction/documents/{pptx_doc_id}/export",
        headers=alice,
        json={
            "output_format": ExportFormat.PPTX.value,
            "mode": ReconstructionMode.LAYOUT_PRESERVING.value,
            "translation_policy": TranslationExportPolicy.APPROVED_WITH_ORIGINAL_FALLBACK.value,
            "target_language": "hi",
        },
    )
    assert exp_pptx.status_code == 200
    pptx_job_id = exp_pptx.json()["job_id"]
    dl_pptx = client.get(f"/api/v1/reconstruction/jobs/{pptx_job_id}/download", headers=alice)
    assert dl_pptx.status_code == 200
    opened_pptx = pptx.Presentation(BytesIO(dl_pptx.content))
    assert len(opened_pptx.slides) >= 2
    assert "Emphasize fairness" in opened_pptx.slides[0].notes_slide.notes_text_frame.text

    # 6. Security & User Isolation: Bob cannot inspect report, download, or delete Alice's export
    assert client.get(f"/api/v1/reconstruction/jobs/{pdf_job_id}/report", headers=bob).status_code == 403
    assert client.get(f"/api/v1/reconstruction/jobs/{pdf_job_id}/download", headers=bob).status_code == 403
    assert client.delete(f"/api/v1/reconstruction/jobs/{pdf_job_id}", headers=bob).status_code == 403
    assert client.get("/api/v1/reconstruction/exports", headers=bob).json()["total"] == 0

    # Alice sees her 3 exports and can delete one cleanly
    assert client.get("/api/v1/reconstruction/exports", headers=alice).json()["total"] == 3
    del_resp = client.delete(f"/api/v1/reconstruction/jobs/{docx_job_id}", headers=alice)
    assert del_resp.status_code == 200
    assert del_resp.json()["deleted"] is True
    assert client.get(f"/api/v1/reconstruction/jobs/{docx_job_id}", headers=alice).status_code == 404


def test_export_error_handling_cancellation_and_cleanup(test_settings: Settings) -> None:
    app = create_app(settings=test_settings)
    client = TestClient(app)

    # Non-existent document
    bad_doc = client.post(
        "/api/v1/reconstruction/documents/doc_missing/export",
        json={"output_format": "pdf", "translation_policy": "original_only"},
    )
    assert bad_doc.status_code == 404

    # Upload PDF and test invalid page selection + background job lifecycle
    up = client.post(
        "/api/v1/documents/upload",
        files={"file": ("results.pdf", build_pdf_with_table_and_equation_bytes(), "application/pdf")},
    )
    doc_id = up.json()["document_id"]

    bad_pages = client.post(
        f"/api/v1/reconstruction/documents/{doc_id}/export",
        json={
            "output_format": "pdf",
            "translation_policy": "original_only",
            "page_numbers": [99],
        },
    )
    assert bad_pages.status_code == 422

    # Cancel cannot run after completed synchronous job
    ok_sync = client.post(
        f"/api/v1/reconstruction/documents/{doc_id}/export",
        json={"output_format": "pdf", "translation_policy": "original_only"},
    )
    assert ok_sync.status_code == 200
    jid = ok_sync.json()["job_id"]
    cancel_done = client.post(f"/api/v1/reconstruction/jobs/{jid}/cancel")
    assert cancel_done.status_code == 422

    # Background export runs cleanly and completes
    bg_resp = client.post(
        f"/api/v1/reconstruction/documents/{doc_id}/export",
        json={
            "output_format": "pdf",
            "translation_policy": "original_only",
            "run_in_background": True,
        },
    )
    assert bg_resp.status_code == 200
    bg_jid = bg_resp.json()["job_id"]
    job_status = client.get(f"/api/v1/reconstruction/jobs/{bg_jid}").json()
    assert job_status["status"] in {
        ExportJobStatus.COMPLETED.value,
        ExportJobStatus.COMPLETED_WITH_WARNINGS.value,
    }
