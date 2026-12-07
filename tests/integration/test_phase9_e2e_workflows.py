"""Phase 9 end-to-end workflow, cross-store cleanup, security, and failure-recovery tests."""

from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from backend.api.dependencies import (
    get_embedding_provider,
    get_rate_limiter,
    get_stt_provider,
    get_translation_model,
    get_tts_provider,
)
from backend.core.config import Settings
from backend.db.session import clear_database_managers
from backend.integrations.embeddings.sentence_transformer import DeterministicTestEmbeddingProvider
from backend.integrations.watsonx.client import WatsonxGraniteClient
from backend.integrations.watsonx.config import WatsonxConfig
from backend.main import create_app
from backend.storage.local import LocalFilesystemStorage
from tests.conftest import (
    build_academic_docx_bytes,
    build_academic_pdf_bytes,
    build_academic_pptx_bytes,
    run_alembic_upgrade,
)
from tests.integration.test_phase7_persistence_and_security import (
    StubPhase7GraniteModel,
    StubPhase7Stt,
    StubPhase7Tts,
)
from tests.unit.test_voice_unit import make_wav_bytes


def _build_e2e_app(settings: Settings, *, unconfigured_granite: bool = False):
    app = create_app(settings)
    app.dependency_overrides[get_embedding_provider] = lambda: DeterministicTestEmbeddingProvider()
    app.dependency_overrides[get_stt_provider] = lambda: StubPhase7Stt()
    app.dependency_overrides[get_tts_provider] = lambda: StubPhase7Tts()
    if unconfigured_granite:
        app.dependency_overrides[get_translation_model] = lambda: WatsonxGraniteClient(
            WatsonxConfig(api_key=None, project_id=None, url=None, model_id=None)
        )
    else:
        app.dependency_overrides[get_translation_model] = lambda: StubPhase7GraniteModel()
    return app


def test_phase9_all_five_workflows_isolation_and_cleanup(tmp_path: Path) -> None:
    db_url = f"sqlite+pysqlite:///{tmp_path / 'phase9_e2e.db'}"
    run_alembic_upgrade(db_url)
    get_rate_limiter().clear()

    storage_root = tmp_path / "storage"
    settings = Settings(
        app_name="MATLP_AI_PHASE9_E2E",
        app_env="development",
        storage_root=storage_root,
        chroma_persist_dir=tmp_path / "chroma",
        database_url=db_url,
        jwt_secret_key="phase9-strong-e2e-jwt-secret-key-at-least-32-chars",
        require_authentication=True,
        allow_legacy_header_auth=False,
        hide_inaccessible_as_404=True,
        rate_limit_enabled=False,
    )

    try:
        client = TestClient(_build_e2e_app(settings))

        # Workflow A: Register & login Alice and Bob
        assert (
            client.post(
                "/api/v1/auth/register",
                json={"email": "alice9@example.com", "password": "StrongPassword!123", "full_name": "Alice Nine"},
            ).status_code
            == 201
        )
        assert (
            client.post(
                "/api/v1/auth/register",
                json={"email": "bob9@example.com", "password": "StrongPassword!456", "full_name": "Bob Nine"},
            ).status_code
            == 201
        )

        alice_login = client.post(
            "/api/v1/auth/login",
            json={"email": "alice9@example.com", "password": "StrongPassword!123"},
        )
        assert alice_login.status_code == 200
        alice_hdr = {"Authorization": f"Bearer {alice_login.json()['access_token']}"}

        bob_login = client.post(
            "/api/v1/auth/login",
            json={"email": "bob9@example.com", "password": "StrongPassword!456"},
        )
        assert bob_login.status_code == 200
        bob_hdr = {"Authorization": f"Bearer {bob_login.json()['access_token']}"}

        # Invalid/corrupted upload errors handled cleanly
        bad_pdf = client.post(
            "/api/v1/documents/upload",
            headers=alice_hdr,
            files={"file": ("broken.pdf", b"%PDF-1.4\ncorrupt", "application/pdf")},
        )
        assert bad_pdf.status_code == 422

        bad_txt = client.post(
            "/api/v1/documents/upload",
            headers=alice_hdr,
            files={"file": ("notes.txt", b"plain text", "text/plain")},
        )
        assert bad_txt.status_code == 415

        # Upload PDF, DOCX, and PPTX cleanly
        pdf_res = client.post(
            "/api/v1/documents/upload",
            headers=alice_hdr,
            files={"file": ("lecture.pdf", build_academic_pdf_bytes(), "application/pdf")},
        )
        assert pdf_res.status_code == 201
        doc_id = pdf_res.json()["document_id"]
        doc = pdf_res.json()["document"]
        block_id = doc["pages"][0]["blocks"][0]["block_id"]

        docx_res = client.post(
            "/api/v1/documents/upload",
            headers=alice_hdr,
            files={
                "file": (
                    "syllabus.docx",
                    build_academic_docx_bytes(),
                    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                )
            },
        )
        assert docx_res.status_code == 201

        pptx_res = client.post(
            "/api/v1/documents/upload",
            headers=alice_hdr,
            files={
                "file": (
                    "slides.pptx",
                    build_academic_pptx_bytes(),
                    "application/vnd.openxmlformats-officedocument.presentationml.presentation",
                )
            },
        )
        assert pptx_res.status_code == 201

        # Path traversal / malformed identifier blocked cleanly across routes
        assert client.get("/api/v1/privacy/documents/bad..id/report", headers=alice_hdr).status_code == 422
        assert client.get("/api/v1/rag/documents/bad..id/status", headers=alice_hdr).status_code == 422
        assert client.get("/api/v1/reconstruction/jobs/bad..id", headers=alice_hdr).status_code == 422

        # Workflow B: Privacy scan, sanitize, glossary, background translation & review
        scan_res = client.post(f"/api/v1/privacy/documents/{doc_id}/scan", headers=alice_hdr, json={})
        assert scan_res.status_code == 200
        san_res = client.post(f"/api/v1/privacy/documents/{doc_id}/sanitize", headers=alice_hdr, json={})
        assert san_res.status_code == 200

        glossary_res = client.post(
            "/api/v1/glossary",
            headers=alice_hdr,
            json={
                "term": "sequence-to-sequence",
                "source_language": "en",
                "target_language": "hi",
                "translated_term": "अनुक्रम-से-अनुक्रम",
                "subject": "cs",
            },
        )
        assert glossary_res.status_code == 201

        tx_bg = client.post(
            f"/api/v1/translation/documents/{doc_id}",
            headers=alice_hdr,
            json={"target_language": "hi", "source_language": "en", "subject": "cs", "run_in_background": True},
        )
        assert tx_bg.status_code == 200
        tx_job = client.get(
            f"/api/v1/translation/documents/{doc_id}/jobs/{tx_bg.json()['job_id']}",
            headers=alice_hdr,
        )
        assert tx_job.status_code == 200
        assert tx_job.json()["status"] in {"completed", "completed_with_warnings"}

        approve = client.post(
            f"/api/v1/translation/documents/{doc_id}/blocks/{block_id}/review",
            headers=alice_hdr,
            json={"target_language": "hi", "action": "approve"},
        )
        assert approve.status_code == 200
        assert approve.json()["translation_status"] == "completed"

        # Workflow C: Index + all 8 learning modes + persistence across fresh login
        idx_res = client.post(f"/api/v1/rag/documents/{doc_id}/index", headers=alice_hdr, json={})
        assert idx_res.status_code == 200
        assert idx_res.json()["record"]["status"] == "completed"

        conv_res = client.post(
            "/api/v1/learning/conversations",
            headers=alice_hdr,
            json={"document_id": doc_id, "title": "All Modes Check", "preferred_answer_language": "en"},
        )
        assert conv_res.status_code == 201
        conv_id = conv_res.json()["conversation_id"]

        for mode in [
            "explain",
            "simplify",
            "worked_example",
            "analogy",
            "prerequisites",
            "compare",
            "chapter_summary",
            "quiz",
        ]:
            msg_res = client.post(
                f"/api/v1/learning/conversations/{conv_id}/messages",
                headers=alice_hdr,
                json={"question": f"Test {mode} on sequence-to-sequence models", "learning_mode": mode},
            )
            assert msg_res.status_code == 200, f"Failed for learning_mode={mode}: {msg_res.text}"
            assert msg_res.json()["citations"]

        # Re-login Alice and verify persisted conversation history
        alice_relogin = client.post(
            "/api/v1/auth/login",
            json={"email": "alice9@example.com", "password": "StrongPassword!123"},
        )
        alice_hdr_2 = {"Authorization": f"Bearer {alice_relogin.json()['access_token']}"}
        persisted_conv = client.get(f"/api/v1/learning/conversations/{conv_id}", headers=alice_hdr_2)
        assert persisted_conv.status_code == 200
        assert len(persisted_conv.json()["messages"]) == 16

        # Bob cannot access Alice's conversation or document
        assert client.get(f"/api/v1/learning/conversations/{conv_id}", headers=bob_hdr).status_code == 404
        assert client.get(f"/api/v1/documents/{doc_id}", headers=bob_hdr).status_code == 404

        # Workflow D: Voice confirm -> submit -> audio download + unsupported language error
        wav_bytes = make_wav_bytes(duration_seconds=0.4, sample_rate=16000)
        voice_res = client.post(
            "/api/v1/voice/interact",
            headers=alice_hdr_2,
            files={"file": ("ask.wav", wav_bytes, "audio/wav")},
            data={"document_id": doc_id, "interaction_mode": "confirm_before_submit"},
        )
        assert voice_res.status_code == 200
        tr_id = voice_res.json()["transcription"]["transcription_id"]
        assert client.post(f"/api/v1/voice/transcriptions/{tr_id}/confirm", headers=alice_hdr_2, json={}).status_code == 200
        submitted_voice = client.post(
            f"/api/v1/voice/transcriptions/{tr_id}/submit",
            headers=alice_hdr_2,
            json={"document_id": doc_id, "synthesize_audio": True, "preferred_response_language": "en"},
        )
        assert submitted_voice.status_code == 200
        tts_audio_id = submitted_voice.json()["tts"]["audio"]["audio_id"]
        assert client.get(f"/api/v1/voice/audio/{tts_audio_id}/download", headers=alice_hdr_2).status_code == 200
        assert client.get(f"/api/v1/voice/audio/{tts_audio_id}/download", headers=bob_hdr).status_code == 404

        bad_tts = client.post(
            "/api/v1/voice/tts/synthesize",
            headers=alice_hdr_2,
            json={"text": "Hello", "language": "xx-invalid"},
        )
        assert bad_tts.status_code in {400, 422}

        # Workflow E: Export PDF/DOCX + inspect validation report + download + full cross-store document delete
        exp_res = client.post(
            f"/api/v1/reconstruction/documents/{doc_id}/export",
            headers=alice_hdr_2,
            json={
                "output_format": "pdf",
                "mode": "clean_academic",
                "translation_policy": "approved_with_original_fallback",
                "target_language": "hi",
            },
        )
        assert exp_res.status_code == 200
        exp_id = exp_res.json()["job_id"]
        assert client.get(f"/api/v1/reconstruction/jobs/{exp_id}/report", headers=alice_hdr_2).status_code == 200
        dl_res = client.get(f"/api/v1/reconstruction/jobs/{exp_id}/download", headers=alice_hdr_2)
        assert dl_res.status_code == 200
        assert dl_res.content.startswith(b"%PDF-")

        storage = LocalFilesystemStorage(base_dir=storage_root)
        assert len(storage.list_keys(f"exports/{exp_id}")) >= 1

        # Deleting the document must clean up DB rows, ChromaDB chunks, AND export files on disk
        del_res = client.delete(f"/api/v1/documents/{doc_id}", headers=alice_hdr_2)
        assert del_res.status_code == 200
        assert del_res.json()["deleted"] is True
        assert storage.list_keys(f"exports/{exp_id}") == []
        assert storage.list_keys(f"documents/{doc_id}") == []
    finally:
        clear_database_managers()


def test_phase9_unconfigured_granite_never_fakes_output(tmp_path: Path) -> None:
    db_url = f"sqlite+pysqlite:///{tmp_path / 'phase9_nocreds.db'}"
    run_alembic_upgrade(db_url)
    get_rate_limiter().clear()

    settings = Settings(
        app_name="MATLP_AI_PHASE9_NOCREDS",
        app_env="development",
        storage_root=tmp_path / "storage",
        chroma_persist_dir=tmp_path / "chroma",
        database_url=db_url,
        jwt_secret_key="phase9-nocreds-jwt-secret-key-at-least-32-chars",
        require_authentication=True,
        allow_legacy_header_auth=False,
        rate_limit_enabled=False,
    )
    try:
        client = TestClient(_build_e2e_app(settings, unconfigured_granite=True))
        client.post(
            "/api/v1/auth/register",
            json={"email": "nocreds@example.com", "password": "StrongPassword!123"},
        )
        token = client.post(
            "/api/v1/auth/login",
            json={"email": "nocreds@example.com", "password": "StrongPassword!123"},
        ).json()["access_token"]
        hdr = {"Authorization": f"Bearer {token}"}

        up = client.post(
            "/api/v1/documents/upload",
            headers=hdr,
            files={"file": ("doc.pdf", build_academic_pdf_bytes(), "application/pdf")},
        )
        doc_id = up.json()["document_id"]
        tx_res = client.post(
            f"/api/v1/translation/documents/{doc_id}",
            headers=hdr,
            json={"target_language": "hi", "source_language": "en"},
        )
        assert tx_res.status_code == 200
        body = tx_res.json()
        assert body["status"] == "failed"
        assert body["failed_blocks"] == body["total_blocks"]
        assert body["translations"][0]["translated_content"] is None
    finally:
        clear_database_managers()
