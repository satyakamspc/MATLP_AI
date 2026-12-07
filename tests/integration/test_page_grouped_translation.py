"""Integration tests for Requirement 5: Page-wise grouped translation output & chunking."""

import json
import re
from typing import Any

import pymupdf
from fastapi.testclient import TestClient

from backend.api.dependencies import get_translation_model
from backend.core.config import Settings
from backend.integrations.watsonx.client import GraniteGenerationResult
from backend.main import create_app


class _DelimiterAwareGraniteStub:
    """Test stub honoring <<<BLOCK_i>>> batch delimiters and recording call counts."""

    model_id = "stub/granite-page-chunk"

    def __init__(self, *, truncate_batch_over_blocks: int | None = None) -> None:
        self.calls: list[str] = []
        self.truncate_batch_over_blocks = truncate_batch_over_blocks

    def is_configured(self) -> bool:
        return True

    def generate(self, prompt: str, *, parameters: dict[str, Any] | None = None) -> str:
        return self.generate_with_metadata(prompt, parameters=parameters).text

    def generate_with_metadata(
        self,
        prompt: str,
        *,
        parameters: dict[str, Any] | None = None,
    ) -> GraniteGenerationResult:
        self.calls.append(prompt)
        marker = "TARGET SEGMENT TO TRANSLATE:\n"
        idx = prompt.find(marker)
        raw_text = ""
        if idx != -1:
            raw_text = json.loads(prompt[idx + len(marker) :].strip()).get("text", "")

        batch_matches = list(
            re.finditer(r"<<<BLOCK_(\d+)>>>\s*(.*?)\s*<<<END_BLOCK_\1>>>", raw_text, re.DOTALL)
        )
        if batch_matches:
            if (
                self.truncate_batch_over_blocks is not None
                and len(batch_matches) > self.truncate_batch_over_blocks
            ):
                return GraniteGenerationResult(
                    text='{"translated_text": "truncated batch"}',
                    model_id=self.model_id,
                    token_usage={"finish_reason": "length"},
                    finish_reason="length",
                    is_truncated=True,
                )
            translated_chunks = []
            for m in batch_matches:
                bidx = m.group(1)
                body = m.group(2).strip()
                translated_chunks.append(f"<<<BLOCK_{bidx}>>>\n[HI] {body}\n<<<END_BLOCK_{bidx}>>>")
            out = "\n\n".join(translated_chunks)
        else:
            out = f"[HI] {raw_text.strip()}"

        return GraniteGenerationResult(
            text=json.dumps({"translated_text": out}, ensure_ascii=False),
            model_id=self.model_id,
            token_usage={"finish_reason": "stop", "generated_token_count": 40},
            finish_reason="stop",
            is_truncated=False,
        )


def _build_two_page_structured_pdf() -> bytes:
    doc = pymupdf.open()
    p1 = doc.new_page()
    p1.insert_text((72, 70), "1. Page One Heading", fontsize=16, fontname="helv")
    p1.insert_text((72, 115), "First paragraph explaining energy conservation.", fontsize=11, fontname="helv")
    p1.insert_text((84, 155), "- First bullet item on page one.", fontsize=11, fontname="helv")
    p1.insert_text((84, 180), "- Second bullet item on page one.", fontsize=11, fontname="helv")

    p2 = doc.new_page()
    p2.insert_text((72, 70), "2. Page Two Heading", fontsize=16, fontname="helv")
    p2.insert_text((72, 115), "Distinct paragraph belonging strictly to page two.", fontsize=11, fontname="helv")
    p2.insert_text((72, 160), "Conclusion summary on page two.", fontsize=11, fontname="helv")

    data = doc.tobytes()
    doc.close()
    return data


def test_page_wise_grouping_batching_order_and_page_delete(test_settings: Settings) -> None:
    stub = _DelimiterAwareGraniteStub()
    app = create_app(settings=test_settings)
    app.dependency_overrides[get_translation_model] = lambda: stub
    client = TestClient(app)

    headers = {"X-User-Id": "alice"}
    up = client.post(
        "/api/v1/documents/upload",
        headers=headers,
        files={"file": ("two_page_notes.pdf", _build_two_page_structured_pdf(), "application/pdf")},
    )
    assert up.status_code == 201
    doc_id = up.json()["document_id"]

    # Translate full 2-page, 7-block document -> batched into 1 Granite call per page (2 calls total, not 7!)
    tx_resp = client.post(
        f"/api/v1/translation/documents/{doc_id}",
        headers=headers,
        json={"target_language": "hi", "source_language": "en", "subject": "physics"},
    )
    assert tx_resp.status_code == 200
    body = tx_resp.json()
    assert body["total_blocks"] >= 6
    assert body["total_pages"] == 2
    assert len(stub.calls) == 2

    page_groups = body["page_groups"]
    assert [g["page_number"] for g in page_groups] == [1, 2]

    # Page 1 stays completely separate from Page 2 and preserves original reading order
    p1_text = page_groups[0]["combined_translated_text"]
    p2_text = page_groups[1]["combined_translated_text"]
    assert "1. Page One Heading" in p1_text
    assert "First paragraph explaining energy conservation." in p1_text
    assert "Second bullet item on page one." in p1_text
    assert "Page Two Heading" not in p1_text
    assert p1_text.index("1. Page One Heading") < p1_text.index("First paragraph explaining energy conservation.")
    assert p1_text.index("First paragraph explaining energy conservation.") < p1_text.index("Second bullet item on page one.")

    assert "2. Page Two Heading" in p2_text
    assert "Conclusion summary on page two." in p2_text
    assert "Page One Heading" not in p2_text
    assert p2_text.index("2. Page Two Heading") < p2_text.index("Conclusion summary on page two.")

    # GET endpoint also returns aggregated page_groups
    fetched = client.get(
        f"/api/v1/translation/documents/{doc_id}?target_language=hi",
        headers=headers,
    )
    assert fetched.status_code == 200
    fetched_groups = fetched.json()["page_groups"]
    assert [g["page_number"] for g in fetched_groups] == [1, 2]

    # Delete Page 2 translations -> removes Page 2 only; keeps Page 1 and parent document intact
    del_p2 = client.delete(
        f"/api/v1/translation/documents/{doc_id}/pages/2?target_language=hi",
        headers=headers,
    )
    assert del_p2.status_code == 200
    assert del_p2.json()["deleted_count"] >= 2

    after_del = client.get(
        f"/api/v1/translation/documents/{doc_id}?target_language=hi",
        headers=headers,
    )
    assert after_del.status_code == 200
    assert [g["page_number"] for g in after_del.json()["page_groups"]] == [1]

    # Original document still has both pages intact
    doc_check = client.get(f"/api/v1/documents/{doc_id}", headers=headers)
    assert doc_check.status_code == 200
    assert doc_check.json()["page_count"] == 2


def test_oversized_page_truncation_splits_recursively_without_losing_blocks(
    test_settings: Settings,
) -> None:
    # Truncate whenever a batch has > 2 blocks so 4 blocks on Page 1 force recursive halving into 2+2
    stub = _DelimiterAwareGraniteStub(truncate_batch_over_blocks=2)
    app = create_app(settings=test_settings)
    app.dependency_overrides[get_translation_model] = lambda: stub
    client = TestClient(app)

    headers = {"X-User-Id": "alice"}
    up = client.post(
        "/api/v1/documents/upload",
        headers=headers,
        files={"file": ("split_page.pdf", _build_two_page_structured_pdf(), "application/pdf")},
    )
    assert up.status_code == 201
    doc_id = up.json()["document_id"]

    tx_resp = client.post(
        f"/api/v1/translation/documents/{doc_id}",
        headers=headers,
        json={"target_language": "hi", "source_language": "en"},
    )
    assert tx_resp.status_code == 200
    body = tx_resp.json()
    assert body["failed_blocks"] == 0
    assert len(body["page_groups"]) == 2
    assert "Second bullet item on page one." in body["page_groups"][0]["combined_translated_text"]
    assert "Conclusion summary on page two." in body["page_groups"][1]["combined_translated_text"]
