"""Tests for IBM-Granite-primary translation, confirmed quota detection, Sarvam fallback, and full PDF workflow."""

from __future__ import annotations

from io import BytesIO
import json
import os
from pathlib import Path
from typing import Any

import httpx
from PIL import Image, ImageDraw
import pymupdf
import pytest
from fastapi.testclient import TestClient

from backend.api.dependencies import get_ocr_engine, get_sarvam_translator, get_translation_model
from backend.core.config import Settings
from backend.integrations.sarvam import SARVAM_MAX_INPUT_CHARS, SarvamTranslateClient
from backend.integrations.watsonx.client import GraniteGenerationResult, WatsonxGraniteClient
from backend.integrations.watsonx.config import WatsonxConfig
from backend.integrations.watsonx.exceptions import (
    WatsonxAuthenticationError,
    WatsonxPermissionError,
    WatsonxQuotaExhaustedError,
    WatsonxRateLimitError,
    WatsonxResponseError,
)
from backend.main import create_app
from backend.schemas.translation import TranslationStatus
from tests.conftest import build_mixed_digital_and_scanned_pdf_bytes
from tests.integration.test_ocr_api import StubTesseractEngine
from tests.integration.test_phase3_workflow_api import StubGraniteTranslationModel


def _sarvam_client_with_handler(settings: Settings, handler: Any, *, api_key: str | None = "sk_sarvam_test") -> SarvamTranslateClient:
    sarvam_settings = settings.model_copy(
        update={
            "sarvam_api_key": api_key,
            "translation_provider": "granite",
            "sarvam_translate_model": "sarvam-translate:v1",
            "speech_http_max_retries": 0,
        }
    )
    return SarvamTranslateClient(sarvam_settings, http_client=httpx.Client(transport=httpx.MockTransport(handler)))


def _build_rich_academic_pdf_with_table_equation_image() -> bytes:
    """Create a 2-page digital PDF containing headings, prose, equation, embedded image, and table."""
    img = Image.new("RGB", (180, 90), color=(240, 245, 255))
    draw = ImageDraw.Draw(img)
    draw.rectangle([10, 10, 170, 80], outline=(30, 80, 160), width=3)
    draw.text((25, 35), "Carnot Cycle", fill=(20, 40, 90))
    img_buf = BytesIO()
    img.save(img_buf, format="PNG")

    pdf = pymupdf.open()
    p1 = pdf.new_page(width=595, height=842)
    p1.insert_text((50, 60), "Chapter 1: Thermodynamics Foundations", fontsize=15)
    p1.insert_text(
        (50, 105),
        "Energy conservation governs thermal efficiency in reversible physical engines.",
        fontsize=11,
    )
    p1.insert_text((50, 145), "E = m * c^2 + \\Delta Q", fontsize=11)
    p1.insert_image(pymupdf.Rect(50, 175, 230, 265), stream=img_buf.getvalue())

    p2 = pdf.new_page(width=595, height=842)
    p2.insert_text((50, 60), "Chapter 2: Experimental Measurements", fontsize=15)
    # Draw crisp bordered table grid on page 2 so PyMuPDF find_tables detects table structure
    rows = [["Quantity", "Value"], ["Mass", "10 kg"], ["Heat", "42 J"]]
    x0, y0, cw, rh = 50, 100, 160, 26
    for r_idx, row in enumerate(rows):
        for c_idx, val in enumerate(row):
            rect = pymupdf.Rect(x0 + c_idx * cw, y0 + r_idx * rh, x0 + (c_idx + 1) * cw, y0 + (r_idx + 1) * rh)
            p2.draw_rect(rect, color=(0, 0, 0), width=1.0)
            p2.insert_text((rect.x0 + 8, rect.y0 + 17), val, fontsize=10)

    out = pdf.tobytes()
    pdf.close()
    return out


class _ScriptedGraniteClient:
    """Deterministic Granite client test double simulating success, quota exhaustion, auth/perm/malformed errors."""

    def __init__(self, *, mode: str = "success") -> None:
        self.mode = mode
        self.model_id = "ibm/granite-4-h-small"
        self.calls = 0

    def is_configured(self) -> bool:
        return True

    def generate(self, prompt: str) -> str:
        return self.generate_with_metadata(prompt).text

    def generate_with_metadata(self, prompt: str) -> GraniteGenerationResult:
        self.calls += 1
        if self.mode == "token_quota_403":
            raise WatsonxGraniteClient._classify_exception(
                RuntimeError("Status code: 403, body: {'code': 'token_quota_reached', 'message': 'You have exhausted inference token allowance'}"),
                stage="chat_inference",
            )
        if self.mode == "auth_401":
            raise WatsonxGraniteClient._classify_exception(
                RuntimeError("401 invalid_apikey BXNIM0415E IAM authentication failed"),
                stage="iam_auth",
            )
        if self.mode == "permission_403":
            raise WatsonxGraniteClient._classify_exception(
                RuntimeError("403 forbidden: no_associated_service_instance_error for project"),
                stage="chat_inference",
            )
        if self.mode == "malformed_400":
            raise WatsonxGraniteClient._classify_exception(
                RuntimeError("400 invalid_request_entity: malformed request payload"),
                stage="chat_inference",
            )
        if self.mode == "rate_limit_429":
            raise WatsonxGraniteClient._classify_exception(
                RuntimeError("429 too many requests: rate limit exceeded"),
                stage="chat_inference",
            )

        # Success path: reuse StubGraniteTranslationModel extraction helper
        stub = StubGraniteTranslationModel()
        text = stub.generate(prompt)
        return GraniteGenerationResult(
            text=text,
            model_id=self.model_id,
            token_usage={"prompt_tokens": 40, "completion_tokens": 25, "total_tokens": 65},
            finish_reason="stop",
            is_truncated=False,
        )


def test_ibm_error_classifier_distinguishes_quota_from_auth_permission_rate_limit_and_malformed() -> None:
    quota_err = WatsonxGraniteClient._classify_exception(
        RuntimeError("403 Forbidden: token_quota_reached - exhausted inference token allowance")
    )
    assert isinstance(quota_err, WatsonxQuotaExhaustedError)
    assert isinstance(quota_err, WatsonxRateLimitError)
    assert quota_err.code == "watsonx_quota_exhausted"

    perm_err = WatsonxGraniteClient._classify_exception(
        RuntimeError("403 Forbidden: no_associated_service_instance_error")
    )
    assert isinstance(perm_err, WatsonxPermissionError)
    assert not isinstance(perm_err, WatsonxQuotaExhaustedError)

    auth_err = WatsonxGraniteClient._classify_exception(RuntimeError("401 invalid_apikey authentication failed"))
    assert isinstance(auth_err, WatsonxAuthenticationError)

    rl_err = WatsonxGraniteClient._classify_exception(RuntimeError("429 Too Many Requests: rate limit exceeded"))
    assert isinstance(rl_err, WatsonxRateLimitError)
    assert not isinstance(rl_err, WatsonxQuotaExhaustedError)

    bad_err = WatsonxGraniteClient._classify_exception(RuntimeError("400 invalid_request_entity malformed"))
    assert isinstance(bad_err, WatsonxResponseError)
    assert bad_err.status_code == 400


def test_granite_primary_succeeds_without_calling_sarvam(test_settings: Settings) -> None:
    app = create_app(settings=test_settings)
    granite = _ScriptedGraniteClient(mode="success")
    sarvam_calls = 0

    def sarvam_handler(_request: httpx.Request) -> httpx.Response:
        nonlocal sarvam_calls
        sarvam_calls += 1
        return httpx.Response(200, json={"translated_text": "unexpected"})

    app.dependency_overrides[get_translation_model] = lambda: granite
    app.dependency_overrides[get_sarvam_translator] = lambda: _sarvam_client_with_handler(test_settings, sarvam_handler)
    client = TestClient(app)

    upload = client.post(
        "/api/v1/documents/upload",
        files={"file": ("thermo.pdf", _build_rich_academic_pdf_with_table_equation_image(), "application/pdf")},
    )
    assert upload.status_code in {200, 201}
    doc_id = upload.json()["document_id"]

    tx_resp = client.post(
        f"/api/v1/translation/documents/{doc_id}",
        json={"target_language": "or", "source_language": "en"},
    )
    assert tx_resp.status_code == 200
    body = tx_resp.json()
    assert body["provider"] == "granite"
    assert body["model_id"] == "ibm/granite-4-h-small"
    assert body["fallback_triggered"] is False
    assert granite.calls >= 1
    assert sarvam_calls == 0


def test_ibm_quota_exhausted_triggers_sarvam_fallback_cooldown_and_recovery(test_settings: Settings) -> None:
    app = create_app(settings=test_settings)
    granite = _ScriptedGraniteClient(mode="token_quota_403")
    sarvam_calls = 0

    def sarvam_handler(request: httpx.Request) -> httpx.Response:
        nonlocal sarvam_calls
        sarvam_calls += 1
        payload = json.loads(request.content.decode("utf-8"))
        assert payload["model"] == "sarvam-translate:v1"
        assert payload["target_language_code"] == "od-IN"
        return httpx.Response(
            200,
            json={
                "request_id": f"req_odia_{sarvam_calls}",
                "translated_text": "ତାପଗତିବିଜ୍ଞାନ ବୁଝାଇଥାଏ ଯେ କିପରି ଉତ୍ତାପ କାର୍ଯ୍ୟରେ ପରିଣତ ହୁଏ।",
                "source_language_code": payload["source_language_code"],
            },
        )

    app.dependency_overrides[get_translation_model] = lambda: granite
    app.dependency_overrides[get_sarvam_translator] = lambda: _sarvam_client_with_handler(test_settings, sarvam_handler)
    client = TestClient(app)

    upload = client.post(
        "/api/v1/documents/upload",
        files={"file": ("thermo.pdf", _build_rich_academic_pdf_with_table_equation_image(), "application/pdf")},
    )
    doc_id = upload.json()["document_id"]
    blocks = upload.json()["document"]["pages"][0]["blocks"]
    first_blk_id = blocks[0]["block_id"]
    second_blk_id = blocks[1]["block_id"]

    # 1. First block hits Granite -> token_quota_reached -> automatic Sarvam fallback!
    r1 = client.post(
        f"/api/v1/translation/documents/{doc_id}/blocks/{first_blk_id}",
        json={"target_language": "or", "source_language": "en", "subject": "physics"},
    )
    assert r1.status_code == 200
    b1 = r1.json()
    assert b1["provider"] == "sarvam"
    assert b1["model_id"] == "sarvam-translate:v1"
    assert b1["fallback_triggered"] is True
    assert b1["primary_provider_attempted"] == "granite"
    assert "IBM quota exhausted" in (b1["fallback_reason"] or "")
    assert "ତାପଗତିବିଜ୍ଞାନ" in b1["translated_content"]
    calls_after_first = granite.calls
    assert calls_after_first == 1
    assert sarvam_calls == 1

    # 2. Provider status reports active fallback cooldown
    status_resp = client.get("/api/v1/translation/providers/status")
    assert status_resp.status_code == 200
    status_data = status_resp.json()
    assert status_data["granite_quota_exhausted"] is True
    assert status_data["active_provider"] == "sarvam"

    # 3. Second block during cooldown goes directly to Sarvam WITHOUT wasting another IBM failure!
    r2 = client.post(
        f"/api/v1/translation/documents/{doc_id}/blocks/{second_blk_id}",
        json={"target_language": "or", "source_language": "en", "subject": "physics"},
    )
    assert r2.status_code == 200
    b2 = r2.json()
    assert b2["provider"] == "sarvam"
    assert b2["fallback_triggered"] is True
    assert granite.calls == calls_after_first  # Granite was NOT repeatedly hammered during cooldown
    assert sarvam_calls == 2

    # 4. Once quota recovers and cooldown resets, Granite resumes primary role cleanly!
    granite.mode = "success"
    reset_resp = client.post("/api/v1/translation/providers/reset-quota")
    assert reset_resp.status_code == 200
    assert reset_resp.json()["active_provider"] == "granite"

    r3 = client.post(
        f"/api/v1/translation/documents/{doc_id}/blocks/{second_blk_id}",
        json={"target_language": "hi", "source_language": "en", "subject": "physics"},
    )
    assert r3.status_code == 200
    assert r3.json()["provider"] == "granite"
    assert r3.json()["fallback_triggered"] is False
    assert granite.calls == calls_after_first + 1


@pytest.mark.parametrize(
    ("error_mode", "expected_http", "expected_code"),
    [
        ("auth_401", 401, "watsonx_auth_failed"),
        ("permission_403", 403, "watsonx_permission_denied"),
        ("malformed_400", 400, "watsonx_invalid_response"),
        ("rate_limit_429", 429, "watsonx_rate_limited"),
    ],
)
def test_non_quota_ibm_errors_never_trigger_sarvam_fallback(
    test_settings: Settings,
    error_mode: str,
    expected_http: int,
    expected_code: str,
) -> None:
    app = create_app(settings=test_settings)
    granite = _ScriptedGraniteClient(mode=error_mode)
    sarvam_called = False

    def sarvam_handler(_request: httpx.Request) -> httpx.Response:
        nonlocal sarvam_called
        sarvam_called = True
        return httpx.Response(200, json={"translated_text": "should not be called"})

    app.dependency_overrides[get_translation_model] = lambda: granite
    app.dependency_overrides[get_sarvam_translator] = lambda: _sarvam_client_with_handler(test_settings, sarvam_handler)
    client = TestClient(app)

    upload = client.post(
        "/api/v1/documents/upload",
        files={"file": ("thermo.pdf", _build_rich_academic_pdf_with_table_equation_image(), "application/pdf")},
    )
    doc_id = upload.json()["document_id"]
    first_blk_id = upload.json()["document"]["pages"][0]["blocks"][0]["block_id"]

    resp = client.post(
        f"/api/v1/translation/documents/{doc_id}/blocks/{first_blk_id}",
        json={"target_language": "or", "source_language": "en"},
    )
    assert resp.status_code == expected_http
    assert resp.json()["error_code"] == expected_code
    assert sarvam_called is False


def test_both_providers_fail_reports_failure_without_fake_output(test_settings: Settings) -> None:
    app = create_app(settings=test_settings)
    granite = _ScriptedGraniteClient(mode="token_quota_403")

    def sarvam_fail_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={"error": {"message": "Sarvam backend temporarily unavailable"}})

    app.dependency_overrides[get_translation_model] = lambda: granite
    app.dependency_overrides[get_sarvam_translator] = lambda: _sarvam_client_with_handler(test_settings, sarvam_fail_handler)
    client = TestClient(app)

    upload = client.post(
        "/api/v1/documents/upload",
        files={"file": ("thermo.pdf", _build_rich_academic_pdf_with_table_equation_image(), "application/pdf")},
    )
    doc_id = upload.json()["document_id"]

    tx_resp = client.post(
        f"/api/v1/translation/documents/{doc_id}",
        json={"target_language": "or", "source_language": "en"},
    )
    assert tx_resp.status_code == 200
    body = tx_resp.json()
    non_eq = [t for t in body["translations"] if t["model_id"] != "preserved_equation"]
    assert len(non_eq) >= 1
    assert body["failed_blocks"] == len(non_eq)
    assert body["completed_blocks"] == len(body["translations"]) - len(non_eq)
    assert body["status"] in {"failed", "completed_with_warnings"}
    assert all(t["translation_status"] == TranslationStatus.FAILED.value for t in non_eq)
    assert all(t["translated_content"] is None for t in non_eq)
    assert "Sarvam AI fallback failed" in (non_eq[0]["error_message"] or "")


def test_end_to_end_pdf_multipage_scanned_ocr_odia_tables_images_and_reconstruction(test_settings: Settings) -> None:
    """Verify full workflow: digital + scanned PDF OCR -> IBM quota fallback to Sarvam Odia -> PDF preview & download."""
    app = create_app(settings=test_settings)
    granite = _ScriptedGraniteClient(mode="token_quota_403")

    def sarvam_odia_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        assert len(body["input"]) <= SARVAM_MAX_INPUT_CHARS
        src = body["input"]
        return httpx.Response(
            200,
            json={
                "request_id": "req_e2e_odia",
                "translated_text": f"ଓଡ଼ିଆ: {src}",
                "source_language_code": body["source_language_code"],
            },
        )

    app.dependency_overrides[get_ocr_engine] = lambda: StubTesseractEngine(available=True, confidence=92.0)
    app.dependency_overrides[get_translation_model] = lambda: granite
    app.dependency_overrides[get_sarvam_translator] = lambda: _sarvam_client_with_handler(test_settings, sarvam_odia_handler)
    client = TestClient(app)

    # A. Rich multi-page digital PDF (images, equation, table) -> Odia translation -> Reconstructed PDF
    rich_bytes = _build_rich_academic_pdf_with_table_equation_image()
    up1 = client.post(
        "/api/v1/documents/upload",
        files={"file": ("physics_rich.pdf", rich_bytes, "application/pdf")},
    )
    assert up1.status_code in {200, 201}
    doc1_id = up1.json()["document_id"]

    tx1 = client.post(
        f"/api/v1/translation/documents/{doc1_id}",
        json={"target_language": "or", "source_language": "en", "subject": "physics"},
    )
    assert tx1.status_code == 200
    tx1_data = tx1.json()
    assert tx1_data["provider"] == "sarvam"
    assert tx1_data["fallback_triggered"] is True
    assert tx1_data["total_pages"] == 2
    # Equations remain preserved verbatim
    eq_recs = [t for t in tx1_data["translations"] if t["model_id"] == "preserved_equation"]
    assert len(eq_recs) >= 1

    exp1 = client.post(
        f"/api/v1/reconstruction/documents/{doc1_id}/export",
        json={
            "output_format": "pdf",
            "mode": "layout_preserving",
            "translation_policy": "approved_with_original_fallback",
            "target_language": "or",
            "include_images": True,
            "include_export_report": True,
        },
    )
    assert exp1.status_code == 200
    job1 = exp1.json()
    assert job1["status"] in {"completed", "completed_with_warnings"}
    report1 = job1["validation_report"]
    assert report1["actual_pages"] >= 2
    assert report1["missing_glyph_count"] == 0  # Odia NotoSansOriya font embedded cleanly
    assert report1["actual_tables"] >= 1
    assert report1["actual_images"] >= 1

    # Inline preview + attachment download preserve separate translated PDF and original PDF stays unchanged
    preview_resp = client.get(f"/api/v1/reconstruction/jobs/{job1['job_id']}/download?inline=true")
    assert preview_resp.status_code == 200
    assert preview_resp.headers["content-disposition"].startswith("inline;")
    out_pdf = pymupdf.open(stream=preview_resp.content, filetype="pdf")
    full_odia_pdf_text = "\n".join(p.get_text() for p in out_pdf)
    assert "ଓଡ଼ିଆ" in full_odia_pdf_text
    assert "Page 1 of" in full_odia_pdf_text
    out_pdf.close()

    # Original file and document content remain completely unchanged
    doc_check = client.get(f"/api/v1/documents/{doc1_id}")
    assert doc_check.status_code == 200
    orig_key = doc_check.json()["storage_paths"]["original"]
    from backend.storage.local import LocalFilesystemStorage

    assert LocalFilesystemStorage(test_settings.storage_root).read_bytes(orig_key) == rich_bytes
    assert "Energy conservation governs thermal efficiency" in doc_check.json()["pages"][0]["blocks"][1]["content"]

    # B. Mixed/scanned PDF -> OCR -> Sarvam Odia fallback -> Reconstructed PDF
    up2 = client.post(
        "/api/v1/documents/upload",
        files={"file": ("scanned_notes.pdf", build_mixed_digital_and_scanned_pdf_bytes(), "application/pdf")},
    )
    assert up2.status_code in {200, 201}
    doc2_id = up2.json()["document_id"]

    ocr_resp = client.post(f"/api/v1/ocr/documents/{doc2_id}/run", json={"language": "eng"})
    assert ocr_resp.status_code == 200
    assert 2 in ocr_resp.json()["processed_pages"]

    tx2 = client.post(
        f"/api/v1/translation/documents/{doc2_id}",
        json={"target_language": "or", "source_language": "en"},
    )
    assert tx2.status_code == 200
    assert any("Scanned lecture theorem" in t["sanitized_source_text"] for t in tx2.json()["translations"])
    assert any("ଓଡ଼ିଆ" in (t["translated_content"] or "") for t in tx2.json()["translations"])

    exp2 = client.post(
        f"/api/v1/reconstruction/documents/{doc2_id}/export",
        json={
            "output_format": "pdf",
            "mode": "clean_academic",
            "translation_policy": "approved_with_original_fallback",
            "target_language": "or",
        },
    )
    assert exp2.status_code == 200
    dl2 = client.get(f"/api/v1/reconstruction/jobs/{exp2.json()['job_id']}/download")
    assert dl2.status_code == 200
    dl2_pdf = pymupdf.open(stream=dl2.content, filetype="pdf")
    assert "ଓଡ଼ିଆ" in "\n".join(p.get_text() for p in dl2_pdf)
    dl2_pdf.close()


@pytest.mark.skipif(
    os.getenv("MATLP_RUN_LIVE_MULTI_PROVIDER", "0") != "1",
    reason="Set MATLP_RUN_LIVE_MULTI_PROVIDER=1 to verify live IBM Granite primary -> Sarvam fallback behavior.",
)
def test_live_ibm_primary_and_sarvam_fallback(test_settings: Settings) -> None:
    live_settings = Settings()
    granite_cfg = WatsonxConfig.from_settings(live_settings)
    assert granite_cfg.is_configured(), "IBM watsonx.ai credentials must be set in .env"
    assert live_settings.sarvam_api_key is not None, "SARVAM_API_KEY must be set in .env"

    merged_settings = test_settings.model_copy(
        update={
            "ibm_cloud_api_key": live_settings.ibm_cloud_api_key,
            "watsonx_project_id": live_settings.watsonx_project_id,
            "watsonx_url": live_settings.watsonx_url,
            "watsonx_model_id": live_settings.watsonx_model_id,
            "sarvam_api_key": live_settings.sarvam_api_key,
            "translation_provider": "granite",
            "watsonx_max_retries": 0,
        }
    )
    app = create_app(settings=merged_settings)
    client = TestClient(app)

    upload = client.post(
        "/api/v1/documents/upload",
        files={"file": ("live_test.pdf", _build_rich_academic_pdf_with_table_equation_image(), "application/pdf")},
    )
    doc_id = upload.json()["document_id"]
    blk_id = upload.json()["document"]["pages"][0]["blocks"][0]["block_id"]

    resp = client.post(
        f"/api/v1/translation/documents/{doc_id}/blocks/{blk_id}",
        json={"target_language": "or", "source_language": "en", "subject": "physics"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["provider"] in {"granite", "sarvam"}
    assert body["translated_content"]
    print(
        "LIVE_MULTI_PROVIDER_RESULT:",
        {
            "provider": body["provider"],
            "model_id": body["model_id"],
            "fallback_triggered": body["fallback_triggered"],
            "fallback_reason": body["fallback_reason"],
            "translated_content": body["translated_content"],
        },
    )
