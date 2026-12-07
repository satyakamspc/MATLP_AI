"""Comprehensive unit and API integration tests for Sarvam Translate (`sarvam-translate:v1`)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from backend.api.dependencies import get_sarvam_translator, get_translation_model
from backend.main import create_app
from backend.core.config import Settings
from backend.core.exceptions import (
    ExternalModelConfigurationError,
    ExternalModelInferenceError,
    ValidationError,
)
from backend.integrations.sarvam import (
    SARVAM_MAX_INPUT_CHARS,
    SarvamTranslateClient,
    chunk_text_for_translation,
)
from backend.schemas.document import Block, BoundingBox, Document, Page, PhysicalPosition
from backend.schemas.common import BlockType
from backend.schemas.translation import TranslationStatus
from backend.repositories.document_repo import DocumentRepository
from backend.db.session import get_database_manager
from tests.integration.test_phase3_workflow_api import StubGraniteTranslationModel


def _make_block(
    doc_id: str,
    block_id: str,
    *,
    page_number: int,
    reading_order: int,
    global_reading_order: int,
    block_type: BlockType,
    content: str,
) -> Block:
    y0 = 50.0 + reading_order * 40.0
    return Block(
        block_id=block_id,
        document_id=doc_id,
        page_id=f"{doc_id}_p{page_number:04d}",
        page_number=page_number,
        reading_order=reading_order,
        global_reading_order=global_reading_order,
        block_type=block_type,
        content=content,
        bounding_box=BoundingBox(x0=40.0, y0=y0, x1=520.0, y1=y0 + 30.0),
        physical_position=PhysicalPosition(
            page_number=page_number,
            x0=40.0,
            y0=y0,
            x1=520.0,
            y1=y0 + 30.0,
            raw_index=reading_order,
        ),
    )


def _build_sarvam_settings(
    tmp_path: Path,
    *,
    api_key: str | None = "test-sarvam-secret-key-999",
) -> Settings:
    return Settings(
        _env_file=None,
        app_env="test",
        storage_root=tmp_path,
        chroma_persist_dir=tmp_path / "chroma",
        database_url=None,
        require_authentication=False,
        allow_legacy_header_auth=True,
        sarvam_api_key=api_key,
        translation_provider="sarvam",
        sarvam_translate_model="sarvam-translate:v1",
        speech_http_max_retries=0,
    )


def _mock_sarvam_client(
    settings: Settings,
    handler: Any,
) -> SarvamTranslateClient:
    transport = httpx.MockTransport(handler)
    http_client = httpx.Client(transport=transport)
    return SarvamTranslateClient(settings, http_client=http_client)


def test_chunk_text_respects_limit_without_splitting_words_or_sentences() -> None:
    sentence = "Thermodynamics studies heat, work, and entropy in macroscopic physical systems."
    # ~77 chars per sentence * 32 = ~2,464 chars in one long paragraph
    para1 = " ".join([sentence] * 32)
    para2 = "Second law states that entropy of an isolated system never decreases."
    full_text = f"{para1}\n\n{para2}"

    chunks = chunk_text_for_translation(full_text, max_chars=1800)
    assert len(chunks) >= 2
    for ch in chunks:
        assert 0 < len(ch.text) <= 1800
        assert len(ch.text) <= SARVAM_MAX_INPUT_CHARS
        # Never split mid-sentence when sentences fit cleanly
        assert ch.text.rstrip().endswith((".", "!", "?", "।", "॥"))

    reassembled = "".join(ch.text + ch.trailing_separator for ch in chunks)
    assert reassembled == full_text


def test_sarvam_client_payload_headers_and_language_codes(tmp_path: Path) -> None:
    settings = _build_sarvam_settings(tmp_path, api_key="sk_secret_sarvam_abc")
    captured: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert str(request.url) == "https://api.sarvam.ai/translate"
        assert request.headers.get("api-subscription-key") == "sk_secret_sarvam_abc"
        body = json.loads(request.content.decode("utf-8"))
        captured.append(body)
        return httpx.Response(
            200,
            json={
                "request_id": "req_odia_123",
                "translated_text": "ଓଡ଼ିଆ ଅନୁବାଦ: " + body["input"][:25],
                "source_language_code": body["source_language_code"],
            },
        )

    client = _mock_sarvam_client(settings, handler)
    res = client.translate_text(
        text="Energy is conserved in isolated systems.",
        source_language="en-IN",
        target_language="od-IN",
    )
    assert len(captured) == 1
    assert captured[0]["model"] == "sarvam-translate:v1"
    assert captured[0]["source_language_code"] == "en-IN"
    assert captured[0]["target_language_code"] == "od-IN"
    assert captured[0]["mode"] == "formal"
    assert "ଓଡ଼ିଆ ଅନୁବାଦ" in res.translated_text
    assert res.request_ids == ["req_odia_123"]


def test_sarvam_client_rejects_unsupported_language_without_http_call(tmp_path: Path) -> None:
    settings = _build_sarvam_settings(tmp_path)
    called = False

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal called
        called = True
        return httpx.Response(200, json={"translated_text": "nope"})

    client = _mock_sarvam_client(settings, handler)
    with pytest.raises(ValidationError) as exc_info:
        client.translate_text(
            text="Academic physics introduction.",
            source_language="en",
            target_language="es",
        )
    assert exc_info.value.code == "unsupported_language_pair"
    assert called is False


@pytest.mark.parametrize(
    ("status_code", "payload", "expected_code", "expected_http"),
    [
        (401, {"error": {"message": "Invalid API key sk_secret_sarvam_abc"}}, "sarvam_auth_error", 401),
        (403, {"detail": "Forbidden"}, "sarvam_auth_error", 403),
        (429, {"error": {"message": "Rate limit exceeded"}}, "sarvam_rate_limited", 429),
        (402, {"error": {"message": "Quota exhausted"}}, "sarvam_quota_exhausted", 402),
        (429, {"error": {"message": "Insufficient quota balance"}}, "sarvam_quota_exhausted", 429),
        (503, {"error": {"message": "Service temporarily unavailable"}}, "sarvam_outage", 502),
        (200, {"request_id": "empty_1", "translated_text": "   "}, "sarvam_malformed_response", 502),
    ],
)
def test_sarvam_client_error_handling_never_echoes_source_or_secret(
    tmp_path: Path,
    status_code: int,
    payload: dict[str, Any],
    expected_code: str,
    expected_http: int,
) -> None:
    settings = _build_sarvam_settings(tmp_path, api_key="sk_secret_sarvam_abc")

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(status_code, json=payload)

    client = _mock_sarvam_client(settings, handler)
    with pytest.raises(ExternalModelInferenceError) as exc_info:
        client.translate_text(
            text="Do not return this English source string on failure.",
            source_language="en",
            target_language="hi-IN",
        )
    assert exc_info.value.code == expected_code
    assert exc_info.value.status_code == expected_http
    assert "sk_secret_sarvam_abc" not in exc_info.value.message


def test_sarvam_client_timeout_and_missing_key(tmp_path: Path) -> None:
    missing_settings = _build_sarvam_settings(tmp_path, api_key=None)
    missing_client = SarvamTranslateClient(missing_settings)
    with pytest.raises(ExternalModelConfigurationError) as cfg_exc:
        missing_client.translate_text(text="Hello", source_language="en", target_language="or")
    assert cfg_exc.value.code == "sarvam_not_configured"
    assert cfg_exc.value.status_code == 503

    settings = _build_sarvam_settings(tmp_path)

    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    timeout_client = _mock_sarvam_client(settings, timeout_handler)
    with pytest.raises(ExternalModelInferenceError) as to_exc:
        timeout_client.translate_text(text="Hello", source_language="en", target_language="bn-IN")
    assert to_exc.value.code == "sarvam_timeout"
    assert to_exc.value.status_code == 504


def test_document_translation_preserves_pages_blocks_reading_order_equations_and_chunks(
    test_settings: Settings,
) -> None:
    app = create_app(settings=test_settings)
    sarvam_settings = test_settings.model_copy(
        update={
            "sarvam_api_key": "test-sarvam-live-stub",
            "translation_provider": "sarvam",
            "sarvam_translate_model": "sarvam-translate:v1",
            "speech_http_max_retries": 0,
        }
    )

    seen_requests: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_requests.append(body)
        assert len(body["input"]) <= SARVAM_MAX_INPUT_CHARS
        assert body["source_language_code"] != "auto"
        assert body["target_language_code"] == "od-IN"
        return httpx.Response(
            200,
            json={
                "request_id": f"req_{len(seen_requests)}",
                "translated_text": f"[OD:{len(seen_requests)}] {body['input']}",
                "source_language_code": body["source_language_code"],
            },
        )

    sarvam_client = _mock_sarvam_client(sarvam_settings, handler)

    class _CountingGraniteStub(StubGraniteTranslationModel):
        def __init__(self) -> None:
            super().__init__()
            self.calls = 0

        def generate(self, prompt: str) -> str:
            self.calls += 1
            return super().generate(prompt)

    granite_stub = _CountingGraniteStub()
    app.dependency_overrides[get_sarvam_translator] = lambda: sarvam_client
    app.dependency_overrides[get_translation_model] = lambda: granite_stub

    # Build a multi-page academic document with > 2,200 char long block, equations, and explicit reading order
    long_sentence = "Kinetic energy depends on mass and velocity squared in classical mechanics."
    long_block_text = " ".join([long_sentence] * 32)  # ~2,336 chars -> forces multi-chunk Sarvam split
    doc = Document(
        document_id="doc_sarvam_mp_1",
        filename="mechanics.pdf",
        stored_file_reference="local://mechanics.pdf",
        content_type="application/pdf",
        file_format="pdf",
        file_size_bytes=512,
        sha256="sarvam_mp_sha",
        page_count=2,
        pages=[
            Page(
                page_id="doc_sarvam_mp_1_p0001",
                document_id="doc_sarvam_mp_1",
                page_number=1,
                width=595,
                height=842,
                blocks=[
                    _make_block(
                        "doc_sarvam_mp_1",
                        "blk_p1_0",
                        page_number=1,
                        reading_order=0,
                        global_reading_order=0,
                        block_type=BlockType.HEADING,
                        content="Chapter 1: Classical Mechanics Overview",
                    ),
                    _make_block(
                        "doc_sarvam_mp_1",
                        "blk_p1_1",
                        page_number=1,
                        reading_order=1,
                        global_reading_order=1,
                        block_type=BlockType.PARAGRAPH,
                        content=long_block_text,
                    ),
                ],
            ),
            Page(
                page_id="doc_sarvam_mp_1_p0002",
                document_id="doc_sarvam_mp_1",
                page_number=2,
                width=595,
                height=842,
                blocks=[
                    _make_block(
                        "doc_sarvam_mp_1",
                        "blk_p2_0",
                        page_number=2,
                        reading_order=0,
                        global_reading_order=2,
                        block_type=BlockType.EQUATION,
                        content="E = 1/2 m v^2",
                    ),
                    _make_block(
                        "doc_sarvam_mp_1",
                        "blk_p2_1",
                        page_number=2,
                        reading_order=1,
                        global_reading_order=3,
                        block_type=BlockType.PARAGRAPH,
                        content="Conservation laws simplify dynamic trajectory analysis.",
                    ),
                ],
            ),
        ],
    )
    db = get_database_manager(test_settings)
    with db.session_scope() as session:
        DocumentRepository(session).save_document_graph(doc)

    client = TestClient(app)
    resp = client.post(
        "/api/v1/translation/documents/doc_sarvam_mp_1",
        json={
            "target_language": "od-IN",
            "source_language": "auto",
            "subject": "physics",
            "provider": "sarvam",
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["target_language"] == "or"
    assert body["failed_blocks"] == 0
    assert body["total_pages"] == 2
    assert granite_stub.calls == 0  # Normal workflow never touches IBM Granite

    translations = body["translations"]
    assert [t["block_id"] for t in translations] == ["blk_p1_0", "blk_p1_1", "blk_p2_0", "blk_p2_1"]
    assert [t["page_number"] for t in translations] == [1, 1, 2, 2]
    assert translations[0]["model_id"] == "sarvam-translate:v1"
    # Long block was chunked into >= 2 chunks and reassembled cleanly in order
    assert "[OD:" in translations[1]["translated_content"]
    assert translations[1]["token_usage"]["chunk_count"] >= 2
    assert translations[2]["model_id"] == "preserved_equation"
    assert translations[2]["translated_content"] == "E = 1/2 m v^2"
    assert body["page_groups"][0]["page_number"] == 1
    assert body["page_groups"][1]["page_number"] == 2


def test_failed_sarvam_never_falls_back_to_granite_or_returns_source(test_settings: Settings) -> None:
    app = create_app(settings=test_settings)
    sarvam_settings = test_settings.model_copy(
        update={
            "sarvam_api_key": "test-sarvam-key",
            "translation_provider": "sarvam",
            "speech_http_max_retries": 0,
        }
    )

    def failing_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json={"error": {"message": "Quota exhausted for monthly tier"}})

    sarvam_client = _mock_sarvam_client(sarvam_settings, failing_handler)

    class _FailIfCalledGraniteStub(StubGraniteTranslationModel):
        def __init__(self) -> None:
            super().__init__()
            self.called = False

        def generate(self, prompt: str) -> str:
            self.called = True
            return super().generate(prompt)

    granite_stub = _FailIfCalledGraniteStub()
    app.dependency_overrides[get_sarvam_translator] = lambda: sarvam_client
    app.dependency_overrides[get_translation_model] = lambda: granite_stub

    doc = Document(
        document_id="doc_sarvam_fail_1",
        filename="fail_check.pdf",
        stored_file_reference="local://fail_check.pdf",
        content_type="application/pdf",
        file_format="pdf",
        file_size_bytes=120,
        sha256="sarvam_fail_sha",
        page_count=1,
        pages=[
            Page(
                page_id="doc_sarvam_fail_1_p0001",
                document_id="doc_sarvam_fail_1",
                page_number=1,
                width=595,
                height=842,
                blocks=[
                    _make_block(
                        "doc_sarvam_fail_1",
                        "blk_fail_0",
                        page_number=1,
                        reading_order=0,
                        global_reading_order=0,
                        block_type=BlockType.PARAGRAPH,
                        content="This English source sentence must never be echoed back as translated output.",
                    ),
                ],
            )
        ],
    )
    db = get_database_manager(test_settings)
    with db.session_scope() as session:
        DocumentRepository(session).save_document_graph(doc)

    client = TestClient(app)
    # 1. Single-block API propagates explicit HTTP 429 quota error & never falls back to Granite
    single_resp = client.post(
        "/api/v1/translation/documents/doc_sarvam_fail_1/blocks/blk_fail_0",
        json={"target_language": "hi-IN", "source_language": "en-IN", "provider": "sarvam"},
    )
    assert single_resp.status_code == 429
    assert single_resp.json()["error_code"] == "sarvam_quota_exhausted"
    assert granite_stub.called is False

    # 2. Document API marks block FAILED with translated_content=None (never source echo)
    doc_resp = client.post(
        "/api/v1/translation/documents/doc_sarvam_fail_1",
        json={"target_language": "hi-IN", "source_language": "en-IN", "provider": "sarvam"},
    )
    assert doc_resp.status_code == 200
    doc_body = doc_resp.json()
    assert doc_body["status"] == "failed"
    assert doc_body["failed_blocks"] == 1
    assert doc_body["translations"][0]["translation_status"] == TranslationStatus.FAILED.value
    assert doc_body["translations"][0]["translated_content"] is None
    assert "quota" in doc_body["translations"][0]["error_message"].lower()
    assert granite_stub.called is False

    # 3. Optional explicit provider="granite" still works when user explicitly selects it
    granite_resp = client.post(
        "/api/v1/translation/documents/doc_sarvam_fail_1/blocks/blk_fail_0",
        json={"target_language": "hi", "source_language": "en", "provider": "granite"},
    )
    assert granite_resp.status_code == 200
    assert granite_stub.called is True


@pytest.mark.skipif(
    os.getenv("MATLP_RUN_LIVE_SARVAM_TRANSLATE", "0") != "1",
    reason="Set MATLP_RUN_LIVE_SARVAM_TRANSLATE=1 to execute live Sarvam Translate verification.",
)
def test_live_sarvam_english_to_odia_translation() -> None:
    live_settings = Settings()
    client = SarvamTranslateClient(live_settings)
    assert client.is_configured(), "SARVAM_API_KEY must be present in backend .env"

    source_text = "Academic freedom encourages rigorous inquiry and open scientific collaboration."
    res = client.translate_text(
        text=source_text,
        source_language="en-IN",
        target_language="od-IN",
    )
    assert res.model == "sarvam-translate:v1"
    assert res.translated_text.strip() != ""
    assert res.translated_text.strip() != source_text
    # Expect Odia Unicode script block (U+0B00..U+0B7F)
    assert any(0x0B00 <= ord(ch) <= 0x0B7F for ch in res.translated_text)
