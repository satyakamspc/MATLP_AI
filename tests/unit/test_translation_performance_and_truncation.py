"""Tests for >45s cumulative stage duration, concurrency, dedup, correlation IDs, and finish_reason=length."""

import json
import logging
from pathlib import Path
import threading
import time
from typing import Any
from unittest.mock import MagicMock

from fastapi.testclient import TestClient
import pymupdf
import pytest

from backend.core.config import Settings
from backend.integrations.watsonx.client import GraniteGenerationResult, WatsonxGraniteClient
from backend.integrations.watsonx.config import WatsonxConfig
from backend.main import create_app
from backend.repositories.document_repo import DocumentRepository
from backend.schemas.common import BlockType
from backend.schemas.document import Block, BoundingBox, Document, Page, PhysicalPosition, SourceReference
from backend.schemas.learning import ExplainSelectionRequest, LearningMode
from backend.schemas.rag import ContentProvenance, IndexStatus, RagSearchResponse, RetrievalResultItem
from backend.schemas.translation import TranslateDocumentRequest, TranslationStatus
from backend.services.document_processing.service import DocumentProcessingService
from backend.services.learning_assistant.service import LearningAssistantService
from backend.services.privacy.service import PrivacyService
from backend.services.translation.glossary_service import GlossaryService
from backend.services.translation.service import TranslationService
from backend.storage.local import LocalFilesystemStorage
from tests.conftest import run_alembic_upgrade


def _make_block(doc_id: str, idx: int, content: str, *, page_number: int = 1) -> Block:
    y0 = 10.0 + idx * 30.0
    return Block(
        block_id=f"{doc_id}_blk_{idx + 1}",
        document_id=doc_id,
        page_id=f"{doc_id}_p{page_number:04d}",
        page_number=page_number,
        block_type=BlockType.PARAGRAPH,
        content=content,
        bounding_box=BoundingBox(x0=10.0, y0=y0, x1=300.0, y1=y0 + 20.0),
        physical_position=PhysicalPosition(
            page_number=page_number, x0=10.0, y0=y0, x1=300.0, y1=y0 + 20.0, raw_index=idx
        ),
        reading_order=idx,
    )


class _ConcurrentTruncatableModel:
    """Thread-safe stub tracking concurrent execution and simulating finish_reason='length'."""

    model_id = "ibm/granite-4-h-small"

    def __init__(self, *, truncate_substring: str | None = None, hold_seconds: float = 0.0) -> None:
        self.truncate_substring = truncate_substring
        self.hold_seconds = hold_seconds
        self.calls = 0
        self.active = 0
        self.max_active = 0
        self._lock = threading.Lock()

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
        with self._lock:
            self.calls += 1
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        try:
            if self.hold_seconds > 0:
                time.sleep(self.hold_seconds)
            if self.truncate_substring and self.truncate_substring in prompt:
                return GraniteGenerationResult(
                    text='{"translated_text": "आंशिक अनुवाद", "notes": ""}',
                    model_id=self.model_id,
                    token_usage={
                        "input_token_count": 40,
                        "generated_token_count": 1024,
                        "finish_reason": "length",
                    },
                    finish_reason="length",
                    is_truncated=True,
                )
            return GraniteGenerationResult(
                text=json.dumps(
                    {
                        "translated_text": "यह एक पूर्ण और सटीक शैक्षणिक अनुवाद परिणाम है जो मूल संदर्भ को सुरक्षित रखता है।",
                        "notes": "",
                    },
                    ensure_ascii=False,
                ),
                model_id=self.model_id,
                token_usage={"input_token_count": 20, "generated_token_count": 18, "finish_reason": "stop"},
                finish_reason="stop",
                is_truncated=False,
            )
        finally:
            with self._lock:
                self.active -= 1


def _build_pdf_with_repeated_and_distinct_blocks() -> bytes:
    doc = pymupdf.open()
    p1 = doc.new_page(width=595, height=842)
    p1.insert_textbox(pymupdf.Rect(72, 60, 520, 95), "Repeated Section Header", fontsize=14, fontname="helv")
    p1.insert_textbox(pymupdf.Rect(72, 120, 520, 160), "Distinct paragraph one explaining thermodynamics.", fontsize=11, fontname="helv")
    p1.insert_textbox(pymupdf.Rect(72, 200, 520, 235), "Repeated Section Header", fontsize=14, fontname="helv")
    p1.insert_textbox(pymupdf.Rect(72, 260, 520, 300), "Distinct paragraph two explaining statistical entropy.", fontsize=11, fontname="helv")
    data = doc.tobytes()
    doc.close()
    return data


def test_watsonx_client_flags_finish_reason_length_explicitly() -> None:
    from pydantic import SecretStr

    cfg = WatsonxConfig(
        api_key=SecretStr("dummy"),
        project_id="proj-1",
        url="https://us-south.ml.cloud.ibm.com",
        model_id="ibm/granite-4-h-small",
    )
    client = WatsonxGraniteClient(cfg)
    fake_model = MagicMock()
    fake_model.chat.return_value = {
        "model_id": "ibm/granite-4-h-small",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": '{"translated_text": "Truncated output...'},
                "finish_reason": "length",
            }
        ],
        "usage": {"prompt_tokens": 50, "completion_tokens": 1024, "total_tokens": 1074},
    }
    client._model_instance = fake_model

    res = client.generate_with_metadata("prompt")
    assert res.finish_reason == "length"
    assert res.is_truncated is True
    assert res.token_usage["generated_token_count"] == 1024


def test_translation_dedup_concurrency_truncation_and_completed_reuse(tmp_path: Path) -> None:
    db_url = f"sqlite+pysqlite:///{tmp_path / 'perf_tx.db'}"
    run_alembic_upgrade(db_url)
    settings = Settings(
        _env_file=None,
        app_env="test",
        storage_root=tmp_path,
        chroma_persist_dir=tmp_path / "chroma",
        database_url=db_url,
        translation_max_concurrency=4,
        require_authentication=False,
        allow_legacy_header_auth=True,
    )
    storage = LocalFilesystemStorage(tmp_path)
    doc_svc = DocumentProcessingService(settings=settings, storage=storage)
    privacy_svc = PrivacyService(settings=settings, storage=storage, document_service=doc_svc)
    glossary_svc = GlossaryService(storage=storage, settings=settings, db=doc_svc.db)
    stub_model = _ConcurrentTruncatableModel(truncate_substring="TRUNCATED_TOKEN_LIMIT_CASE", hold_seconds=0.05)

    tx_svc = TranslationService(
        settings=settings,
        storage=storage,
        document_service=doc_svc,
        privacy_service=privacy_svc,
        glossary_service=glossary_svc,
        model_client=stub_model,
        db=doc_svc.db,
    )

    doc = Document(
        document_id="doc_conc_1",
        filename="notes.pdf",
        stored_file_reference="x",
        content_type="application/pdf",
        file_format="pdf",
        file_size_bytes=100,
        sha256="sha1",
        page_count=5,
        pages=[
            Page(
                page_id=f"doc_conc_1_p000{p}",
                document_id="doc_conc_1",
                page_number=p,
                width=595,
                height=842,
                blocks=[
                    _make_block(
                        "doc_conc_1",
                        p - 1,
                        (
                            "Passage containing TRUNCATED_TOKEN_LIMIT_CASE marker for testing."
                            if p == 5
                            else f"Page {p} academic paragraph explaining thermodynamics."
                        ),
                        page_number=p,
                    )
                ],
            )
            for p in range(1, 6)
        ],
    )
    with doc_svc.db.session_scope() as session:
        DocumentRepository(session).save_document_graph(doc)

    res = tx_svc.translate_document(
        "doc_conc_1",
        TranslateDocumentRequest(target_language="hi", source_language="en", subject="physics"),
    )

    assert res.total_blocks == 5
    assert res.total_pages == 5
    assert len(res.page_groups) == 5
    # Bounded concurrency executed page chunks in parallel across pages
    assert stub_model.max_active >= 2
    assert stub_model.calls == 5
    # Truncated block (blk_5) is flagged explicitly and never silently treated as COMPLETED or cached
    blk5 = next(r for r in res.translations if r.block_id == "doc_conc_1_blk_5")
    assert blk5.translation_status == TranslationStatus.NEEDS_REVIEW
    assert "response_truncated_max_tokens" in blk5.validation_report.issues

    # Second run reuses all 4 valid COMPLETED pages without calling Granite;
    # only the un-cached truncated Page 5 invokes Granite again.
    calls_before = stub_model.calls
    res2 = tx_svc.translate_document(
        "doc_conc_1",
        TranslateDocumentRequest(target_language="hi", source_language="en", subject="physics"),
    )
    assert res2.cache_hits == 3
    assert stub_model.calls == calls_before + 2

    # Verify intra-batch dedup when middle blocks across separate pages share identical content
    dup_doc = Document(
        document_id="doc_dup_1",
        filename="dup.pdf",
        stored_file_reference="x",
        content_type="application/pdf",
        file_format="pdf",
        file_size_bytes=100,
        sha256="sha_dup",
        page_count=4,
        pages=[
            Page(
                page_id=f"doc_dup_1_p000{p}",
                document_id="doc_dup_1",
                page_number=p,
                width=595,
                height=842,
                blocks=[_make_block("doc_dup_1", p - 1, "Exact duplicate clause", page_number=p)],
            )
            for p in range(1, 5)
        ],
    )
    with doc_svc.db.session_scope() as session:
        DocumentRepository(session).save_document_graph(dup_doc)
    calls_before_dup = stub_model.calls
    dup_res = tx_svc.translate_document(
        "doc_dup_1",
        TranslateDocumentRequest(target_language="hi", source_language="en", subject="physics"),
    )
    assert dup_res.total_blocks == 4
    # Pages 2 and 3 (middle) share identical text, prev, and next -> 3 unique calls instead of 4
    assert stub_model.calls - calls_before_dup == 3


def test_operation_exceeding_45s_logs_correlation_id_stage_timings_and_background_succeeds(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    db_url = f"sqlite+pysqlite:///{tmp_path / 'over45s.db'}"
    run_alembic_upgrade(db_url)
    settings = Settings(
        _env_file=None,
        app_env="test",
        storage_root=tmp_path,
        chroma_persist_dir=tmp_path / "chroma",
        database_url=db_url,
        require_authentication=False,
        allow_legacy_header_auth=True,
    )
    app = create_app(settings=settings)

    from backend.api.dependencies import get_translation_model

    slow_stub = _ConcurrentTruncatableModel(truncate_substring=None, hold_seconds=0.0)
    app.dependency_overrides[get_translation_model] = lambda: slow_stub

    # Simulate an operation whose cumulative stage durations exceed 45,000 ms (47.4s)
    clock = {"now": 1000.0}

    def _fake_perf_counter() -> float:
        clock["now"] += 7.9
        return clock["now"]

    monkeypatch.setattr("backend.services.translation.service.time.perf_counter", _fake_perf_counter)

    client = TestClient(app)
    up = client.post(
        "/api/v1/documents/upload",
        files={"file": ("slow.pdf", _build_pdf_with_repeated_and_distinct_blocks(), "application/pdf")},
    )
    assert up.status_code == 201
    doc_id = up.json()["document_id"]

    with caplog.at_level(logging.INFO):
        bg_resp = client.post(
            f"/api/v1/translation/documents/{doc_id}",
            headers={"X-Correlation-ID": "cid-over-45s-test"},
            json={"target_language": "hi", "source_language": "en", "run_in_background": True},
        )
    assert bg_resp.status_code == 200
    assert bg_resp.headers.get("X-Correlation-ID") == "cid-over-45s-test"
    job_id = bg_resp.json()["job_id"]

    job_status = client.get(f"/api/v1/translation/documents/{doc_id}/jobs/{job_id}").json()
    assert job_status["status"] == "completed"
    meta = job_status["metadata"]
    assert meta["total_ms"] > 45_000.0
    for key in ("privacy_ms", "context_prepare_ms", "inference_ms", "postprocess_ms", "db_persist_ms"):
        assert key in meta and meta[key] > 0


def test_learning_assistant_flags_finish_reason_length_truncation(tmp_path: Path) -> None:
    db_url = f"sqlite+pysqlite:///{tmp_path / 'learn_trunc.db'}"
    run_alembic_upgrade(db_url)
    settings = Settings(
        _env_file=None,
        app_env="test",
        storage_root=tmp_path,
        chroma_persist_dir=tmp_path / "chroma",
        database_url=db_url,
    )
    storage = LocalFilesystemStorage(tmp_path)
    doc_svc = DocumentProcessingService(settings=settings, storage=storage)

    doc = Document(
        document_id="doc_learn_1",
        filename="notes.pdf",
        stored_file_reference="x",
        content_type="application/pdf",
        file_format="pdf",
        file_size_bytes=50,
        sha256="sha_l",
        page_count=1,
        pages=[
            Page(
                page_id="doc_learn_1_p0001",
                document_id="doc_learn_1",
                page_number=1,
                width=595,
                height=842,
                blocks=[_make_block("doc_learn_1", 0, "Entropy measures microscopic disorder.")],
            )
        ],
    )
    with doc_svc.db.session_scope() as session:
        DocumentRepository(session).save_document_graph(doc)

    rag_mock = MagicMock()
    rag_mock.get_status.return_value = MagicMock(status=IndexStatus.COMPLETED)
    rag_mock.search.return_value = RagSearchResponse(
        query="entropy",
        detected_question_language="en",
        total_hits=1,
        results=[
            RetrievalResultItem(
                chunk_id="chk_1",
                text="Entropy measures microscopic disorder.",
                relevance_score=0.9,
                semantic_score=0.9,
                keyword_score=0.9,
                source_document_id="doc_learn_1",
                source_block_id="doc_learn_1_blk_1",
                page_number=1,
                content_language="en",
                original_language="en",
                provenance=ContentProvenance.ORIGINAL,
                bounding_box=BoundingBox(x0=10, y0=10, x1=100, y1=30),
                source_reference=SourceReference(
                    document_id="doc_learn_1",
                    page_id="doc_learn_1_p0001",
                    page_number=1,
                    block_id="doc_learn_1_blk_1",
                    bounding_box=BoundingBox(x0=10, y0=10, x1=100, y1=30),
                    excerpt="Entropy measures microscopic disorder.",
                ),
            )
        ],
    )

    truncated_client = MagicMock()
    truncated_client.is_configured.return_value = True
    truncated_client.generate_with_metadata.return_value = GraniteGenerationResult(
        text=json.dumps(
            {
                "answer": "Entropy is a measure [C1] (cut off...",
                "insufficient_evidence": False,
                "document_grounded_claims": [{"claim": "Entropy measures disorder", "chunk_refs": ["C1"]}],
            }
        ),
        model_id="ibm/granite-4-h-small",
        token_usage={"input_token_count": 30, "generated_token_count": 1024, "finish_reason": "length"},
        finish_reason="length",
        is_truncated=True,
    )

    glossary_svc = GlossaryService(storage=storage, settings=settings, db=doc_svc.db)
    svc = LearningAssistantService(
        settings=settings,
        storage=storage,
        document_service=doc_svc,
        rag_service=rag_mock,
        glossary_service=glossary_svc,
        model_client=truncated_client,
        db=doc_svc.db,
    )
    resp = svc.explain_selection(
        "doc_learn_1",
        ExplainSelectionRequest(selected_text="Explain entropy", mode=LearningMode.EXPLAIN),
    )
    assert "response_truncated_finish_reason_length" in resp.limitations
