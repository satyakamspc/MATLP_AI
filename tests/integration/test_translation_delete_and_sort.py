"""Integration tests for individual translation deletion and date/time sorting."""

import json
import time
from typing import Any

import pymupdf
from fastapi.testclient import TestClient

from backend.api.dependencies import get_translation_model
from backend.core.config import Settings
from backend.main import create_app


class _DeterministicStubModel:
    """Minimal stub returning valid JSON translation output."""

    model_id = "stub/granite-sort-delete-test"

    def is_configured(self) -> bool:
        return True

    def generate(self, prompt: str, *, parameters: dict[str, Any] | None = None) -> str:
        return json.dumps(
            {"translated_text": f"अनुवादित पाठ {int(time.time() * 1000) % 1000}"},
            ensure_ascii=False,
        )


def _build_multi_block_pdf() -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 70), "1. Introduction to Vectors", fontsize=16, fontname="helv")
    page.insert_text((72, 120), "Vectors have both magnitude and direction.", fontsize=11, fontname="helv")
    page.insert_text((72, 170), "Dot products measure projection along axes.", fontsize=11, fontname="helv")
    data = doc.tobytes()
    doc.close()
    return data


def test_translation_sorting_and_single_record_deletion(test_settings: Settings) -> None:
    app = create_app(settings=test_settings)
    app.dependency_overrides[get_translation_model] = lambda: _DeterministicStubModel()
    client = TestClient(app)

    alice = {"X-User-Id": "alice"}
    bob = {"X-User-Id": "bob"}

    upload = client.post(
        "/api/v1/documents/upload",
        headers=alice,
        files={"file": ("vectors.pdf", _build_multi_block_pdf(), "application/pdf")},
    )
    assert upload.status_code == 201
    doc_id = upload.json()["document_id"]
    blocks = upload.json()["document"]["pages"][0]["blocks"]
    assert len(blocks) >= 3

    # Translate each block individually with short sleeps so created_at timestamps are strictly ordered
    created_ids: list[str] = []
    for blk in blocks[:3]:
        time.sleep(0.02)
        resp = client.post(
            f"/api/v1/translation/documents/{doc_id}/blocks/{blk['block_id']}",
            headers=alice,
            json={"target_language": "hi", "source_language": "en", "subject": "math"},
        )
        assert resp.status_code == 200
        created_ids.append(resp.json()["translation_id"])

    # Default sort == newest
    default_list = client.get(
        f"/api/v1/translation/documents/{doc_id}?target_language=hi",
        headers=alice,
    )
    assert default_list.status_code == 200
    newest_ids = [item["translation_id"] for item in default_list.json()["translations"]]
    assert newest_ids == list(reversed(created_ids))

    # Explicit sort=oldest returns chronological ascending order
    oldest_list = client.get(
        f"/api/v1/translation/documents/{doc_id}?target_language=hi&sort=oldest",
        headers=alice,
    )
    assert oldest_list.status_code == 200
    oldest_ids = [item["translation_id"] for item in oldest_list.json()["translations"]]
    assert oldest_ids == created_ids

    # History endpoint respects sort parameter
    hist_oldest = client.get(
        f"/api/v1/translation/documents/{doc_id}/history?sort=oldest",
        headers=alice,
    )
    assert hist_oldest.status_code == 200
    assert [i["translation_id"] for i in hist_oldest.json()["history"]] == created_ids

    # Recent endpoint respects sort parameter
    recent_oldest = client.get("/api/v1/translation/recent?sort=oldest", headers=alice)
    assert recent_oldest.status_code == 200
    assert [i["translation_id"] for i in recent_oldest.json()["translations"]] == created_ids

    # Cross-user delete must be rejected
    middle_id = created_ids[1]
    assert client.delete(f"/api/v1/translation/records/{middle_id}", headers=bob).status_code == 403

    # Delete non-existent translation returns 404
    assert client.delete("/api/v1/translation/records/tx_nonexistent", headers=alice).status_code == 404

    # Alice deletes only the middle translation record
    del_resp = client.delete(f"/api/v1/translation/records/{middle_id}", headers=alice)
    assert del_resp.status_code == 200
    assert del_resp.json()["deleted"] is True
    assert del_resp.json()["translation_id"] == middle_id

    # Deleting same ID again returns 404
    assert client.delete(f"/api/v1/translation/records/{middle_id}", headers=alice).status_code == 404

    # Remaining records persist correctly and stay sorted
    after_newest = client.get(
        f"/api/v1/translation/documents/{doc_id}?target_language=hi&sort=newest",
        headers=alice,
    )
    assert after_newest.status_code == 200
    remaining_newest = [item["translation_id"] for item in after_newest.json()["translations"]]
    assert remaining_newest == [created_ids[2], created_ids[0]]

    # Parent document and source blocks remain completely intact
    parent_doc = client.get(f"/api/v1/documents/{doc_id}", headers=alice)
    assert parent_doc.status_code == 200
    assert len(parent_doc.json()["pages"][0]["blocks"]) == len(blocks)
