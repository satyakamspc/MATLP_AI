"""End-to-end integration tests for Phase 3: Privacy + Glossary + Translation APIs."""

import json
import re
from typing import Any

import pymupdf
from fastapi.testclient import TestClient

from backend.api.dependencies import get_translation_model
from backend.core.config import Settings
from backend.main import create_app
from backend.schemas.translation import TranslationStatus


class StubGraniteTranslationModel:
    """Deterministic test double recording received prompts without mocking production config."""

    model_id = "stub/ibm-granite-test"

    def __init__(self, *, configured: bool = True) -> None:
        self._configured = configured
        self.prompts_seen: list[str] = []

    def is_configured(self) -> bool:
        return self._configured

    def generate(self, prompt: str, *, parameters: dict[str, Any] | None = None) -> str:
        self.prompts_seen.append(prompt)
        marker = "TARGET SEGMENT TO TRANSLATE:\n"
        idx = prompt.find(marker)
        raw_segment = ""
        if idx != -1:
            json_part = prompt[idx + len(marker) :].strip()
            try:
                raw_segment = json.loads(json_part).get("text", "")
            except Exception:
                raw_segment = json_part

        # Preserve any [[KIND_n]] placeholders and incorporate Hindi glossary term when prompted
        tokens = re.findall(r"\[\[[A-Z]+_\d+\]\]", raw_segment)
        token_str = " ".join(tokens)
        if "एन्ट्रॉपी" in prompt and "entropy" in raw_segment.lower():
            translated = f"थर्मोडायनामिक्स में एन्ट्रॉपी {token_str} महत्वपूर्ण है।".strip()
        else:
            translated = f"शैक्षणिक अनुवाद {token_str}".strip()
        return json.dumps({"translated_text": translated}, ensure_ascii=False)


def _build_privacy_translation_pdf() -> bytes:
    doc = pymupdf.open()
    doc.set_metadata({"title": "Thermodynamics Chapter 1", "author": "Prof. R. Das"})
    page = doc.new_page()
    page.insert_text((72, 70), "1. Entropy and Systems", fontsize=16, fontname="helv")
    page.insert_text(
        (72, 110),
        "Contact student@iit.ac.in regarding entropy in isolated systems at 300 K.",
        fontsize=11,
        fontname="helv",
    )
    page.insert_text((90, 160), "dS = dQ / T  (1)", fontsize=12, fontname="helv")
    data = doc.tobytes()
    doc.close()
    return data


def test_end_to_end_privacy_glossary_translation_and_staleness(test_settings: Settings) -> None:
    stub_model = StubGraniteTranslationModel(configured=True)
    app = create_app(settings=test_settings)
    app.dependency_overrides[get_translation_model] = lambda: stub_model
    client = TestClient(app)

    alice_headers = {"X-User-Id": "alice"}
    bob_headers = {"X-User-Id": "bob"}

    # 1. Upload document as Alice
    upload = client.post(
        "/api/v1/documents/upload",
        headers=alice_headers,
        files={"file": ("thermo.pdf", _build_privacy_translation_pdf(), "application/pdf")},
    )
    assert upload.status_code == 201
    doc_id = upload.json()["document_id"]
    blocks = upload.json()["document"]["pages"][0]["blocks"]
    para_blk = next(b for b in blocks if "student@iit.ac.in" in (b.get("content") or ""))
    eq_blk = next(b for b in blocks if b["block_type"] == "equation")

    # 2. Cross-user isolation check (Bob cannot access Alice's document or privacy)
    assert client.get(f"/api/v1/documents/{doc_id}", headers=bob_headers).status_code == 403
    assert client.post(f"/api/v1/privacy/documents/{doc_id}/scan", headers=bob_headers).status_code == 403

    # 3. Scan privacy and verify email detected
    scan_resp = client.post(f"/api/v1/privacy/documents/{doc_id}/scan", headers=alice_headers)
    assert scan_resp.status_code == 200
    assert scan_resp.json()["total_detections"] >= 1

    # 4. Create Glossary entry
    glo_resp = client.post(
        "/api/v1/glossary",
        headers=alice_headers,
        json={
            "term": "entropy",
            "source_language": "en",
            "target_language": "hi",
            "translated_term": "एन्ट्रॉपी",
            "subject": "physics",
        },
    )
    assert glo_resp.status_code == 201
    glossary_id = glo_resp.json()["glossary_entry_id"]

    # 5. Translate document into Hindi with explicit anonymization enabled
    tx_resp = client.post(
        f"/api/v1/translation/documents/{doc_id}",
        headers=alice_headers,
        json={
            "target_language": "hi",
            "source_language": "en",
            "subject": "physics",
            "preferences": {
                "privacy_mode": "anonymize",
                "include_pending_privacy_masks": True,
                "restore_anonymized_values": False,
            },
        },
    )
    assert tx_resp.status_code == 200
    tx_body = tx_resp.json()
    assert tx_body["total_blocks"] >= 3

    # Verify PII was masked BEFORE reaching Granite prompt
    assert any("student@iit.ac.in" not in p for p in stub_model.prompts_seen)
    assert not any("student@iit.ac.in" in p for p in stub_model.prompts_seen)

    # Verify paragraph translation restored [EMAIL_ADDRESS] and used glossary term
    para_tx = next(t for t in tx_body["translations"] if t["block_id"] == para_blk["block_id"])
    assert "[EMAIL_ADDRESS]" in para_tx["translated_content"]
    assert "एन्ट्रॉपी" in para_tx["translated_content"]
    assert para_tx["original_content_ref"]["block_id"] == para_blk["block_id"]

    # Verify equation block preserved verbatim without invoking Granite
    eq_tx = next(t for t in tx_body["translations"] if t["block_id"] == eq_blk["block_id"])
    assert eq_tx["model_id"] == "preserved_equation"
    assert "dS = dQ / T" in eq_tx["translated_content"]

    # 6. Second identical translation hits cache (prompts_seen count does not grow)
    calls_before = len(stub_model.prompts_seen)
    tx_resp2 = client.post(
        f"/api/v1/translation/documents/{doc_id}",
        headers=alice_headers,
        json={
            "target_language": "hi",
            "source_language": "en",
            "subject": "physics",
            "preferences": {
                "privacy_mode": "anonymize",
                "include_pending_privacy_masks": True,
                "restore_anonymized_values": False,
            },
        },
    )
    assert tx_resp2.status_code == 200
    assert tx_resp2.json()["cache_hits"] >= 2
    assert len(stub_model.prompts_seen) == calls_before

    # 7. Updating glossary marks dependent translation stale
    upd_glo = client.patch(
        f"/api/v1/glossary/{glossary_id}",
        headers=alice_headers,
        json={"preferred_translation": "ऊष्मागतिक एन्ट्रॉपी"},
    )
    assert upd_glo.status_code == 200
    fetched_tx = client.get(
        f"/api/v1/translation/documents/{doc_id}?target_language=hi",
        headers=alice_headers,
    )
    assert fetched_tx.status_code == 200
    assert fetched_tx.json()["stale_count"] >= 1

    # 8. User correction updates translation & preserves history
    corr_resp = client.patch(
        f"/api/v1/translation/documents/{doc_id}/blocks/{para_blk['block_id']}?target_language=hi",
        headers=alice_headers,
        json={"corrected_content": "संशोधित अनुवाद", "note": "manual polish"},
    )
    assert corr_resp.status_code == 200
    assert corr_resp.json()["translation_status"] == TranslationStatus.COMPLETED.value

    hist_resp = client.get(
        f"/api/v1/translation/documents/{doc_id}/history?block_id={para_blk['block_id']}",
        headers=alice_headers,
    )
    assert hist_resp.status_code == 200
    assert hist_resp.json()["total"] >= 2


def test_translation_api_reports_missing_granite_credentials_cleanly(test_settings: Settings) -> None:
    app = create_app(settings=test_settings)
    client = TestClient(app)

    upload = client.post(
        "/api/v1/documents/upload",
        files={"file": ("thermo.pdf", _build_privacy_translation_pdf(), "application/pdf")},
    )
    doc_id = upload.json()["document_id"]
    first_blk_id = upload.json()["document"]["pages"][0]["blocks"][0]["block_id"]

    # Real unconfigured WatsonxGraniteClient must fail explicitly with 503 watsonx_not_configured
    resp = client.post(
        f"/api/v1/translation/documents/{doc_id}/blocks/{first_blk_id}",
        json={"target_language": "hi", "source_language": "en", "subject": "physics", "provider": "granite"},
    )
    assert resp.status_code == 503
    assert resp.json()["error_code"] == "watsonx_not_configured"
    assert "IBM_CLOUD_API_KEY" in resp.json()["details"]["missing_fields"]
