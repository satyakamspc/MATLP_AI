"""Integration tests for Requirement 6: preserving names/sensitive info and secure restoration."""

import json
from typing import Any

from docx import Document as PythonDocxDocument
import pymupdf
from fastapi.testclient import TestClient

from backend.api.dependencies import get_translation_model
from backend.core.config import Settings
from backend.main import create_app


class _EchoPreserveStubModel:
    """Stub translating sentence frame while echoing names, placeholders, and technical identifiers verbatim."""

    model_id = "stub/granite-privacy-preserve"

    def __init__(self) -> None:
        self.prompts_seen: list[str] = []

    def is_configured(self) -> bool:
        return True

    def generate(self, prompt: str, *, parameters: dict[str, Any] | None = None) -> str:
        import re

        self.prompts_seen.append(prompt)
        marker = "TARGET SEGMENT TO TRANSLATE:\n"
        idx = prompt.find(marker)
        raw_text = ""
        if idx != -1:
            raw_text = json.loads(prompt[idx + len(marker) :].strip()).get("text", "")
        hindi_frame = (
            "इस शैक्षणिक दस्तावेज़ के अनुवादित भाग में संबंधित व्यक्ति, संस्थान, पता, तिथि और तकनीकी पहचान विवरण सुरक्षित रखे गए हैं: "
            "यह जानकारी पाठ्यक्रम संदर्भ और सत्यापन के लिए पूर्ण रूप से संरक्षित की गई है।"
        )
        batch_matches = list(
            re.finditer(r"<<<BLOCK_(\d+)>>>\s*(.*?)\s*<<<END_BLOCK_\1>>>", raw_text, re.DOTALL)
        )
        if batch_matches:
            out = "\n\n".join(
                f"<<<BLOCK_{m.group(1)}>>>\n{hindi_frame} {m.group(2).strip()}\n<<<END_BLOCK_{m.group(1)}>>>"
                for m in batch_matches
            )
        else:
            out = f"{hindi_frame} {raw_text.strip()}"
        return json.dumps({"translated_text": out}, ensure_ascii=False)


def _build_identity_rich_pdf() -> bytes:
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.insert_textbox(
        pymupdf.Rect(50, 60, 540, 150),
        (
            "Instructor: Dr. Ananya Sharma at Indian Institute of Technology Bhubaneswar, "
            "42 Patel Road, Bhubaneswar, 751001. Registration REG-2026-88412 covers Shannon entropy."
        ),
        fontsize=10,
        fontname="helv",
    )
    page.insert_textbox(
        pymupdf.Rect(50, 170, 540, 260),
        (
            "Contact ananya.sharma@iitbbs.ac.in or +91 9811122233. "
            "DOB: 14-05-1992, Aadhaar: 1234-5678-9012, Date: 2026-03-10."
        ),
        fontsize=10,
        fontname="helv",
    )
    data = doc.tobytes()
    doc.close()
    return data


def test_privacy_preservation_default_selective_anonymization_and_secure_restoration(
    test_settings: Settings,
) -> None:
    stub = _EchoPreserveStubModel()
    app = create_app(settings=test_settings)
    app.dependency_overrides[get_translation_model] = lambda: stub
    client = TestClient(app)

    alice = {"X-User-Id": "alice"}
    bob = {"X-User-Id": "bob"}

    upload = client.post(
        "/api/v1/documents/upload",
        headers=alice,
        files={"file": ("faculty_profile.pdf", _build_identity_rich_pdf(), "application/pdf")},
    )
    assert upload.status_code == 201
    doc_id = upload.json()["document_id"]

    # 1. Run privacy scan separately — must NEVER alter document text or strip names
    scan_res = client.post(f"/api/v1/privacy/documents/{doc_id}/scan", headers=alice, json={})
    assert scan_res.status_code == 200
    detections = scan_res.json()["detections"]
    assert len(detections) >= 3

    # 2. Translate with DEFAULT settings (preservation mode): full original details go to Granite & remain intact
    tx_preserve = client.post(
        f"/api/v1/translation/documents/{doc_id}",
        headers=alice,
        json={"target_language": "hi", "source_language": "en", "subject": "cs"},
    )
    assert tx_preserve.status_code == 200
    p_text = tx_preserve.json()["page_groups"][0]["combined_translated_text"]
    normalized_p_text = " ".join(p_text.split())

    for expected in (
        "Dr. Ananya Sharma",
        "Indian Institute of Technology Bhubaneswar",
        "42 Patel Road, Bhubaneswar, 751001",
        "REG-2026-88412",
        "Shannon entropy",
        "ananya.sharma@iitbbs.ac.in",
        "+91 9811122233",
        "14-05-1992",
        "1234-5678-9012",
        "2026-03-10",
    ):
        assert expected in normalized_p_text
    assert "[PERSON]" not in p_text
    assert "[REDACTED]" not in p_text
    assert "[EMAIL_ADDRESS]" not in p_text

    # 3. Approve ONLY EMAIL_ADDRESS and GOVERNMENT_ID; leave phone/DOB/address unapproved
    decisions = [
        {
            "detection_id": d["detection_id"],
            "decision": "approved" if d["entity_type"] in {"EMAIL_ADDRESS", "GOVERNMENT_ID"} else "rejected",
        }
        for d in detections
    ]
    rev_res = client.post(
        f"/api/v1/privacy/documents/{doc_id}/review",
        headers=alice,
        json={"decisions": decisions},
    )
    assert rev_res.status_code == 200

    # 4. Translate with explicit anonymization (`privacy_mode="anonymize"`, `restore_anonymized_values=False`)
    prompts_before = len(stub.prompts_seen)
    tx_anon = client.post(
        f"/api/v1/translation/documents/{doc_id}",
        headers=alice,
        json={
            "target_language": "hi",
            "source_language": "en",
            "subject": "cs",
            "preferences": {
                "privacy_mode": "anonymize",
                "include_pending_privacy_masks": False,
                "restore_anonymized_values": False,
            },
        },
    )
    assert tx_anon.status_code == 200
    anon_prompts = stub.prompts_seen[prompts_before:]
    # Only selected approved fields masked before Granite; unselected names, orgs, technical terms stay intact
    assert any("ananya.sharma@iitbbs.ac.in" not in p for p in anon_prompts)
    assert not any("ananya.sharma@iitbbs.ac.in" in p for p in anon_prompts)
    assert not any("1234-5678-9012" in p for p in anon_prompts)

    anon_text = tx_anon.json()["page_groups"][0]["combined_translated_text"]
    assert "[EMAIL_ADDRESS]" in anon_text
    assert "[GOVERNMENT_ID_1]" in anon_text
    assert "Dr. Ananya Sharma" in anon_text
    assert "Indian Institute of Technology Bhubaneswar" in anon_text
    assert "Shannon entropy" in anon_text
    assert "REG-2026-88412" in anon_text
    assert "+91 9811122233" in anon_text

    # Sanitization history endpoint never exposes encrypted mappings or raw secrets
    san_hist = client.get(f"/api/v1/privacy/documents/{doc_id}/sanitizations", headers=alice)
    assert san_hist.status_code == 200
    san_hist_raw = json.dumps(san_hist.json())
    assert "_encrypted_mappings" not in san_hist_raw

    # Export in anonymized state respects anonymized translation in DOCX artifact
    exp_anon = client.post(
        f"/api/v1/reconstruction/documents/{doc_id}/export",
        headers=alice,
        json={
            "output_format": "docx",
            "mode": "clean_academic",
            "target_language": "hi",
            "translation_policy": "approved_with_original_fallback",
        },
    )
    assert exp_anon.status_code == 200
    dl_anon = client.get(
        f"/api/v1/reconstruction/jobs/{exp_anon.json()['job_id']}/download",
        headers=alice,
    )
    assert dl_anon.status_code == 200
    from io import BytesIO

    docx_anon = PythonDocxDocument(BytesIO(dl_anon.content))
    docx_anon_txt = "\n".join(p.text for p in docx_anon.paragraphs)
    assert "[EMAIL_ADDRESS]" in docx_anon_txt
    assert "Dr. Ananya Sharma" in docx_anon_txt

    # 5. Unauthorized user Bob CANNOT access mappings or restore Alice's values
    assert (
        client.post(
            f"/api/v1/privacy/documents/{doc_id}/restore",
            headers=bob,
            json={"text": anon_text},
        ).status_code
        == 403
    )
    assert (
        client.post(
            f"/api/v1/translation/documents/{doc_id}/restore",
            headers=bob,
            json={"target_language": "hi"},
        ).status_code
        == 403
    )

    # 6. Authorized owner Alice restores original values cleanly across output, history, and export
    restored = client.post(
        f"/api/v1/translation/documents/{doc_id}/restore",
        headers=alice,
        json={"target_language": "hi"},
    )
    assert restored.status_code == 200
    assert restored.json()["restored_placeholders_count"] >= 2
    restored_text = restored.json()["page_groups"][0]["combined_translated_text"]
    assert "ananya.sharma@iitbbs.ac.in" in restored_text
    assert "1234-5678-9012" in restored_text
    assert "[EMAIL_ADDRESS]" not in restored_text
    assert "[GOVERNMENT_ID_1]" not in restored_text

    # Re-export DOCX after restoration -> contains exact original email & Gov ID
    exp_restored = client.post(
        f"/api/v1/reconstruction/documents/{doc_id}/export",
        headers=alice,
        json={
            "output_format": "docx",
            "mode": "clean_academic",
            "target_language": "hi",
            "translation_policy": "approved_with_original_fallback",
        },
    )
    assert exp_restored.status_code == 200
    dl_restored = client.get(
        f"/api/v1/reconstruction/jobs/{exp_restored.json()['job_id']}/download",
        headers=alice,
    )
    docx_restored = PythonDocxDocument(BytesIO(dl_restored.content))
    docx_restored_txt = "\n".join(p.text for p in docx_restored.paragraphs)
    assert "ananya.sharma@iitbbs.ac.in" in docx_restored_txt
    assert "1234-5678-9012" in docx_restored_txt
    assert "Dr. Ananya Sharma" in docx_restored_txt

    # 7. Auto mask-and-restore mode (`restore_anonymized_values=True`): AI prompt has zero PII, output has originals
    prompts_before_auto = len(stub.prompts_seen)
    tx_auto_restore = client.post(
        f"/api/v1/translation/documents/{doc_id}",
        headers=alice,
        json={
            "target_language": "or",
            "source_language": "en",
            "subject": "cs",
            "preferences": {
                "privacy_mode": "anonymize",
                "include_pending_privacy_masks": False,
                "restore_anonymized_values": True,
            },
        },
    )
    assert tx_auto_restore.status_code == 200
    auto_prompts = stub.prompts_seen[prompts_before_auto:]
    assert not any("ananya.sharma@iitbbs.ac.in" in p for p in auto_prompts)
    assert not any("1234-5678-9012" in p for p in auto_prompts)
    auto_out = tx_auto_restore.json()["page_groups"][0]["combined_translated_text"]
    assert "ananya.sharma@iitbbs.ac.in" in auto_out
    assert "1234-5678-9012" in auto_out
    assert "Dr. Ananya Sharma" in auto_out
