"""Integration tests for Phase 8 backend convenience endpoints and isolation."""

from pathlib import Path

from fastapi.testclient import TestClient

from backend.api.dependencies import get_rate_limiter
from backend.core.config import Settings
from backend.db.session import clear_database_managers
from tests.conftest import build_academic_pdf_bytes, run_alembic_upgrade
from tests.integration.test_phase7_persistence_and_security import _build_strict_app
from tests.unit.test_voice_unit import make_wav_bytes


def test_phase8_convenience_endpoints_and_user_isolation(tmp_path: Path) -> None:
    db_url = f"sqlite+pysqlite:///{tmp_path / 'phase8_conv.db'}"
    run_alembic_upgrade(db_url)
    get_rate_limiter().clear()

    settings = Settings(
        app_name="MATLP_AI_PHASE8_API",
        app_env="development",
        storage_root=tmp_path / "storage",
        chroma_persist_dir=tmp_path / "chroma",
        database_url=db_url,
        jwt_secret_key="phase8-convenience-jwt-secret-key-at-least-32-chars",
        require_authentication=True,
        allow_legacy_header_auth=False,
        hide_inaccessible_as_404=True,
        rate_limit_enabled=False,
    )

    try:
        client = TestClient(_build_strict_app(settings))

        # Register and login Alice & Bob
        assert client.post(
            "/api/v1/auth/register",
            json={"email": "alice8@example.com", "password": "StrongPassword!123", "full_name": "Alice Eight"},
        ).status_code == 201
        assert client.post(
            "/api/v1/auth/register",
            json={"email": "bob8@example.com", "password": "StrongPassword!456", "full_name": "Bob Eight"},
        ).status_code == 201

        alice_token = client.post(
            "/api/v1/auth/login",
            json={"email": "alice8@example.com", "password": "StrongPassword!123"},
        ).json()["access_token"]
        bob_token = client.post(
            "/api/v1/auth/login",
            json={"email": "bob8@example.com", "password": "StrongPassword!456"},
        ).json()["access_token"]

        alice_hdr = {"Authorization": f"Bearer {alice_token}"}
        bob_hdr = {"Authorization": f"Bearer {bob_token}"}

        # 1. PATCH /api/v1/auth/me persists full_name & preferences
        patch_me = client.patch(
            "/api/v1/auth/me",
            headers=alice_hdr,
            json={"full_name": "Alice Updated", "preferences": {"target_language": "hi", "tts_speed": 1.15}},
        )
        assert patch_me.status_code == 200
        assert patch_me.json()["full_name"] == "Alice Updated"
        assert patch_me.json()["preferences"]["target_language"] == "hi"
        assert client.get("/api/v1/auth/me", headers=alice_hdr).json()["preferences"]["tts_speed"] == 1.15

        # 2. Upload document, translate block, review approve/reject, check /translation/recent isolation
        pdf_bytes = build_academic_pdf_bytes()
        upload_res = client.post(
            "/api/v1/documents/upload",
            headers=alice_hdr,
            files={"file": ("course.pdf", pdf_bytes, "application/pdf")},
        )
        assert upload_res.status_code == 201
        doc = upload_res.json()["document"]
        doc_id = doc["document_id"]
        first_block_id = doc["pages"][0]["blocks"][0]["block_id"]

        tx_res = client.post(
            f"/api/v1/translation/documents/{doc_id}/blocks/{first_block_id}",
            headers=alice_hdr,
            json={"target_language": "hi", "source_language": "en", "subject": "cs"},
        )
        assert tx_res.status_code == 200

        reject_res = client.post(
            f"/api/v1/translation/documents/{doc_id}/blocks/{first_block_id}/review",
            headers=alice_hdr,
            json={"target_language": "hi", "action": "reject", "note": "Check equation wording"},
        )
        assert reject_res.status_code == 200
        assert reject_res.json()["translation_status"] == "needs_review"

        approve_res = client.post(
            f"/api/v1/translation/documents/{doc_id}/blocks/{first_block_id}/review",
            headers=alice_hdr,
            json={"target_language": "hi", "action": "approve", "note": "Verified accurate"},
        )
        assert approve_res.status_code == 200
        assert approve_res.json()["translation_status"] == "completed"

        alice_recent = client.get("/api/v1/translation/recent", headers=alice_hdr)
        assert alice_recent.status_code == 200
        assert alice_recent.json()["total"] == 1
        assert client.get("/api/v1/translation/recent", headers=bob_hdr).json()["total"] == 0

        # 3. Learning quizzes list & get + isolation
        idx_res = client.post(f"/api/v1/rag/documents/{doc_id}/index", headers=alice_hdr, json={})
        assert idx_res.status_code == 200
        quiz_res = client.post(
            f"/api/v1/learning/documents/{doc_id}/quiz",
            headers=alice_hdr,
            json={"num_questions": 1, "answer_language": "en"},
        )
        assert quiz_res.status_code == 200
        quiz_id = quiz_res.json()["quiz_id"]

        list_quizzes = client.get(f"/api/v1/learning/documents/{doc_id}/quizzes", headers=alice_hdr)
        assert list_quizzes.status_code == 200
        assert list_quizzes.json()["total"] == 1
        get_quiz = client.get(f"/api/v1/learning/documents/{doc_id}/quiz/{quiz_id}", headers=alice_hdr)
        assert get_quiz.status_code == 200
        assert get_quiz.json()["quiz_id"] == quiz_id
        assert client.get(f"/api/v1/learning/documents/{doc_id}/quizzes", headers=bob_hdr).status_code == 404

        # 4. Voice list endpoints + isolation
        wav_bytes = make_wav_bytes(duration_seconds=0.4, sample_rate=16000)
        voice_res = client.post(
            "/api/v1/voice/interact",
            headers=alice_hdr,
            files={"file": ("query.wav", wav_bytes, "audio/wav")},
            data={"document_id": doc_id, "interaction_mode": "confirm_before_submit"},
        )
        assert voice_res.status_code == 200
        assert client.get("/api/v1/voice/transcriptions", headers=alice_hdr).json()["total"] == 1
        assert client.get("/api/v1/voice/audio", headers=alice_hdr).json()["total"] >= 1
        assert client.get("/api/v1/voice/jobs", headers=alice_hdr).json()["total"] == 1
        assert client.get("/api/v1/voice/transcriptions", headers=bob_hdr).json()["total"] == 0
        assert client.get("/api/v1/voice/audio", headers=bob_hdr).json()["total"] == 0
        assert client.get("/api/v1/voice/jobs", headers=bob_hdr).json()["total"] == 0
    finally:
        clear_database_managers()
