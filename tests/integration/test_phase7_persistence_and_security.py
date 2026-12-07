"""Full Phase 7 integration suite: Auth, JWT rotation/reuse, RBAC, isolation, restart persistence, security."""

import json
import os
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
from backend.db.bootstrap import create_admin
from backend.db.session import clear_database_managers
from backend.integrations.embeddings.sentence_transformer import DeterministicTestEmbeddingProvider
from backend.main import create_app
from backend.schemas.voice import VoiceInfo
from tests.conftest import build_academic_pdf_bytes, run_alembic_upgrade
from tests.unit.test_voice_unit import make_wav_bytes


class StubPhase7GraniteModel:
    model_id = "stub/ibm-granite-phase7"

    def is_configured(self) -> bool:
        return True

    def generate(self, prompt: str, *, parameters: dict[str, Any] | None = None) -> str:
        if "TARGET SEGMENT TO TRANSLATE:" in prompt:
            return json.dumps(
                {"translated_text": "यह एक अनूदित शैक्षणिक अनुच्छेद है।"},
                ensure_ascii=False,
            )
        if "Learning Mode: quiz" in prompt:
            return json.dumps(
                {
                    "answer": "Quiz generated.",
                    "insufficient_evidence": False,
                    "questions": [
                        {
                            "question_type": "short_answer",
                            "prompt": "What do sequence-to-sequence models map?",
                            "options": [],
                            "correct_answer": "Variable-length source sentences into target languages",
                            "explanation": "Described in Section 1.",
                            "chunk_refs": ["C1"],
                        }
                    ],
                    "document_grounded_claims": [{"claim": "Maps variable-length sentences", "chunk_refs": ["C1"]}],
                    "general_context_notes": [],
                }
            )
        return json.dumps(
            {
                "answer": "Sequence-to-sequence models map variable-length source sentences while preserving glossary terms.",
                "insufficient_evidence": False,
                "document_grounded_claims": [{"claim": "Preserves terminology.", "chunk_refs": ["C1"]}],
                "general_context_notes": [],
            }
        )


class StubPhase7Stt:
    provider_name = "stub_stt"
    model_id = "stub-base"

    def is_available(self) -> bool:
        return True

    def transcribe(self, audio_bytes: bytes, *, language: str | None = None) -> dict[str, Any]:
        return {
            "text": "Explain sequence to sequence translation principles.",
            "language": language or "en",
            "language_probability": 0.98,
            "segments": [{"start_seconds": 0.0, "end_seconds": 1.0, "text": "Explain sequence to sequence translation principles."}],
            "provider": self.provider_name,
            "model_id": self.model_id,
        }


class StubPhase7Tts:
    provider_name = "stub_tts"

    def is_available(self) -> bool:
        return True

    def list_voices(self) -> list[VoiceInfo]:
        return [VoiceInfo(voice_id="TestVoiceEn", display_name="TestVoiceEn", language_code="en", provider="stub_tts")]

    def synthesize(self, text: str, *, language: str, **kwargs: Any) -> tuple[bytes, str]:
        return make_wav_bytes(duration_seconds=0.4, sample_rate=22050), "audio/wav"


def _build_strict_app(settings: Settings):
    app = create_app(settings)
    app.dependency_overrides[get_embedding_provider] = lambda: DeterministicTestEmbeddingProvider()
    app.dependency_overrides[get_translation_model] = lambda: StubPhase7GraniteModel()
    app.dependency_overrides[get_stt_provider] = lambda: StubPhase7Stt()
    app.dependency_overrides[get_tts_provider] = lambda: StubPhase7Tts()
    return app


def test_full_auth_lifecycle_rbac_isolation_restart_and_security(tmp_path: Path, monkeypatch) -> None:
    pg_url = os.environ.get("MATLP_TEST_POSTGRES_URL")
    db_url = pg_url or f"sqlite+pysqlite:///{tmp_path / 'phase7_full.db'}"
    run_alembic_upgrade(db_url)
    get_rate_limiter().clear()

    settings = Settings(
        app_name="MATLP_AI_PHASE7",
        app_env="development",
        storage_root=tmp_path / "storage",
        chroma_persist_dir=tmp_path / "chroma",
        database_url=db_url,
        jwt_secret_key="phase7-very-strong-local-jwt-secret-key-at-least-32-chars",
        require_authentication=True,
        allow_legacy_header_auth=False,
        hide_inaccessible_as_404=True,
        rate_limit_enabled=True,
        rate_limit_auth="12/minute",
        rate_limit_upload="20/minute",
        rate_limit_ai="50/minute",
        rate_limit_voice="30/minute",
    )

    try:
        app = _build_strict_app(settings)
        client = TestClient(app)

        # 0. Security headers & strict unauthenticated rejection + X-User-Id spoof rejection
        health = client.get("/health")
        assert health.status_code == 200
        assert health.headers["x-content-type-options"] == "nosniff"
        assert health.headers["x-frame-options"] == "DENY"
        assert client.get("/api/v1/documents").status_code == 401
        assert client.get("/api/v1/documents", headers={"X-User-Id": "alice"}).status_code == 401

        # 1. Registration validates & forbids self-assigned admin role
        bad_role = client.post(
            "/api/v1/auth/register",
            json={"email": "hacker@uni.edu", "password": "StrongPassword1!", "role": "admin"},
        )
        assert bad_role.status_code == 422

        reg_a = client.post(
            "/api/v1/auth/register",
            json={"email": "Alice@University.edu", "password": "AlicePassword1!", "full_name": "Alice Scholar"},
        )
        assert reg_a.status_code == 201
        assert reg_a.json()["email"] == "alice@university.edu"
        assert reg_a.json()["role"] == "user"
        assert "password_hash" not in reg_a.json()

        # Duplicate email rejected
        assert client.post(
            "/api/v1/auth/register",
            json={"email": "alice@university.edu", "password": "AlicePassword1!"},
        ).status_code == 409

        reg_b = client.post(
            "/api/v1/auth/register",
            json={"email": "bob@university.edu", "password": "BobPassword1!"},
        )
        assert reg_b.status_code == 201

        # Generic login error never leaks email existence
        bad_pw = client.post("/api/v1/auth/login", json={"email": "alice@university.edu", "password": "WrongPassword1!"})
        bad_em = client.post("/api/v1/auth/login", json={"email": "missing@university.edu", "password": "WrongPassword1!"})
        assert bad_pw.status_code == 401
        assert bad_em.status_code == 401
        assert bad_pw.json()["message"] == bad_em.json()["message"]

        # Login User A & User B
        login_a = client.post("/api/v1/auth/login", json={"email": "alice@university.edu", "password": "AlicePassword1!"})
        assert login_a.status_code == 200
        tok_a = login_a.json()["access_token"]
        ref_a1 = login_a.json()["refresh_token"]
        hdr_a = {"Authorization": f"Bearer {tok_a}"}

        # RBAC: User A cannot call admin endpoints
        assert client.get("/api/v1/admin/users", headers=hdr_a).status_code == 403
        # Explicit CLI admin bootstrap can call admin endpoint
        monkeypatch.setattr("backend.db.bootstrap.get_settings", lambda: settings)
        create_admin(email="rootadmin@university.edu", password="AdminPassword99!")
        adm_login = client.post("/api/v1/auth/login", json={"email": "rootadmin@university.edu", "password": "AdminPassword99!"})
        hdr_admin = {"Authorization": f"Bearer {adm_login.json()['access_token']}"}
        adm_users = client.get("/api/v1/admin/users", headers=hdr_admin)
        assert adm_users.status_code == 200
        assert adm_users.json()["total"] >= 3

        # Refresh token rotation + reuse detection
        rot = client.post("/api/v1/auth/refresh", json={"refresh_token": ref_a1})
        assert rot.status_code == 200
        ref_a2 = rot.json()["refresh_token"]
        assert ref_a2 != ref_a1
        # Reusing ref_a1 triggers reuse detection and invalidates family (including ref_a2!)
        reuse_resp = client.post("/api/v1/auth/refresh", json={"refresh_token": ref_a1})
        assert reuse_resp.status_code == 401
        assert reuse_resp.json()["error_code"] == "refresh_token_reused"
        assert client.post("/api/v1/auth/refresh", json={"refresh_token": ref_a2}).status_code == 401

        # Clear limiter after intense auth tests so full workflow proceeds cleanly
        get_rate_limiter().clear()

        # Re-login User A and User B
        login_a2 = client.post("/api/v1/auth/login", json={"email": "alice@university.edu", "password": "AlicePassword1!"})
        tok_a = login_a2.json()["access_token"]
        hdr_a = {"Authorization": f"Bearer {tok_a}"}
        login_b = client.post("/api/v1/auth/login", json={"email": "bob@university.edu", "password": "BobPassword1!"})
        hdr_b = {"Authorization": f"Bearer {login_b.json()['access_token']}"}

        # 2. User A populates all 8 modules
        up_resp = client.post(
            "/api/v1/documents/upload",
            headers=hdr_a,
            files={"file": ("nmt_notes.pdf", build_academic_pdf_bytes(), "application/pdf")},
        )
        assert up_resp.status_code == 201
        doc_id = up_resp.json()["document_id"]
        asset_id = up_resp.json()["document"]["assets"][0]["asset_id"]
        blk_id = next(
            b["block_id"]
            for b in up_resp.json()["document"]["pages"][0]["blocks"]
            if b["content"] and len(b["content"]) > 20
        )

        # Glossary + Privacy + Translation
        glo_resp = client.post(
            "/api/v1/glossary",
            headers=hdr_a,
            json={
                "term": "sequence",
                "source_language": "en",
                "target_language": "hi",
                "translated_term": "अनुक्रम",
                "subject": "cs",
            },
        )
        assert glo_resp.status_code == 201
        glo_id = glo_resp.json()["glossary_entry_id"]

        tx_resp = client.post(
            f"/api/v1/translation/documents/{doc_id}/blocks/{blk_id}",
            headers=hdr_a,
            json={"target_language": "hi", "subject": "cs"},
        )
        assert tx_resp.status_code == 200

        # RAG indexing
        rag_resp = client.post(f"/api/v1/rag/documents/{doc_id}/index", headers=hdr_a, json={})
        assert rag_resp.status_code == 200

        # Learning conversation + turn + quiz
        conv_resp = client.post(
            "/api/v1/learning/conversations",
            headers=hdr_a,
            json={"document_id": doc_id, "preferred_answer_language": "en"},
        )
        assert conv_resp.status_code == 201
        conv_id = conv_resp.json()["conversation_id"]
        msg_resp = client.post(
            f"/api/v1/learning/conversations/{conv_id}/messages",
            headers=hdr_a,
            json={"question": "How do sequence-to-sequence models work?"},
        )
        assert msg_resp.status_code == 200
        quiz_resp = client.post(
            f"/api/v1/learning/documents/{doc_id}/quiz",
            headers=hdr_a,
            json={"num_questions": 1},
        )
        assert quiz_resp.status_code == 200
        quiz_id = quiz_resp.json()["quiz_id"]

        # Reconstruction export
        exp_resp = client.post(
            f"/api/v1/reconstruction/documents/{doc_id}/export",
            headers=hdr_a,
            json={"output_format": "pdf", "translation_policy": "original_only"},
        )
        assert exp_resp.status_code == 200
        exp_job_id = exp_resp.json()["job_id"]

        # Voice upload + transcription + TTS
        v_resp = client.post(
            "/api/v1/voice/interact",
            headers=hdr_a,
            data={"document_id": doc_id, "conversation_id": conv_id, "interaction_mode": "confirm_before_submit"},
            files={"file": ("voice.wav", make_wav_bytes(duration_seconds=0.8), "audio/wav")},
        )
        assert v_resp.status_code == 200
        v_job_id = v_resp.json()["job_id"]
        tr_id = v_resp.json()["transcription"]["transcription_id"]
        aud_id = v_resp.json()["transcription"]["audio_id"]

        # 3. SIMULATE FULL APPLICATION RESTART (clear DB pool & rebuild FastAPI app + client!)
        clear_database_managers()
        get_rate_limiter().clear()
        restarted_app = _build_strict_app(settings)
        client2 = TestClient(restarted_app)

        re_login_a = client2.post("/api/v1/auth/login", json={"email": "alice@university.edu", "password": "AlicePassword1!"})
        assert re_login_a.status_code == 200
        hdr_a2 = {"Authorization": f"Bearer {re_login_a.json()['access_token']}"}
        re_login_b = client2.post("/api/v1/auth/login", json={"email": "bob@university.edu", "password": "BobPassword1!"})
        hdr_b2 = {"Authorization": f"Bearer {re_login_b.json()['access_token']}"}

        # User A still sees every single entity across restarts!
        assert client2.get(f"/api/v1/documents/{doc_id}", headers=hdr_a2).status_code == 200
        assert client2.get(f"/api/v1/documents/{doc_id}/job", headers=hdr_a2).status_code == 200
        assert client2.get(f"/api/v1/translation/documents/{doc_id}", headers=hdr_a2).status_code == 200
        assert client2.get(f"/api/v1/glossary/{glo_id}", headers=hdr_a2).status_code == 200
        assert client2.get(f"/api/v1/rag/documents/{doc_id}/status", headers=hdr_a2).json()["status"] == "completed"
        assert len(client2.get(f"/api/v1/learning/conversations/{conv_id}/messages", headers=hdr_a2).json()) == 2
        assert client2.get(f"/api/v1/reconstruction/jobs/{exp_job_id}/download", headers=hdr_a2).status_code == 200
        assert client2.get(f"/api/v1/voice/transcriptions/{tr_id}", headers=hdr_a2).status_code == 200
        assert client2.get(f"/api/v1/voice/jobs/{v_job_id}", headers=hdr_a2).status_code == 200
        assert client2.get(f"/api/v1/voice/audio/{aud_id}/download", headers=hdr_a2).status_code == 200

        # 4. User B is blocked (404 safe hiding) from ALL of User A's resource IDs
        for blocked_method, blocked_url, payload in [
            ("GET", f"/api/v1/documents/{doc_id}", None),
            ("GET", f"/api/v1/documents/{doc_id}/pages/1", None),
            ("GET", f"/api/v1/documents/{doc_id}/assets/{asset_id}", None),
            ("GET", f"/api/v1/documents/{doc_id}/job", None),
            ("DELETE", f"/api/v1/documents/{doc_id}", None),
            ("POST", f"/api/v1/ocr/documents/{doc_id}/run", {}),
            ("GET", f"/api/v1/ocr/documents/{doc_id}/review", None),
            ("POST", f"/api/v1/privacy/documents/{doc_id}/scan", {}),
            ("GET", f"/api/v1/translation/documents/{doc_id}", None),
            ("GET", f"/api/v1/glossary/{glo_id}", None),
            ("PATCH", f"/api/v1/glossary/{glo_id}", {"translated_term": "hacked"}),
            ("GET", f"/api/v1/rag/documents/{doc_id}/chunks", None),
            ("DELETE", f"/api/v1/rag/documents/{doc_id}", None),
            ("POST", "/api/v1/rag/search", {"query": "sequence", "document_ids": [doc_id]}),
            ("GET", f"/api/v1/learning/conversations/{conv_id}", None),
            ("GET", f"/api/v1/learning/conversations/{conv_id}/messages", None),
            ("GET", f"/api/v1/learning/documents/{doc_id}/quiz/{quiz_id}/attempts", None),
            ("GET", f"/api/v1/reconstruction/jobs/{exp_job_id}", None),
            ("GET", f"/api/v1/reconstruction/jobs/{exp_job_id}/download", None),
            ("GET", f"/api/v1/voice/transcriptions/{tr_id}", None),
            ("GET", f"/api/v1/voice/jobs/{v_job_id}", None),
            ("GET", f"/api/v1/voice/audio/{aud_id}/download", None),
        ]:
            resp = client2.request(blocked_method, blocked_url, headers=hdr_b2, json=payload)
            assert resp.status_code == 404, f"Expected 404 for {blocked_method} {blocked_url}, got {resp.status_code}"

        # Unscoped RAG search by User B must return 0 chunks from User A
        b_search = client2.post("/api/v1/rag/search", headers=hdr_b2, json={"query": "sequence"})
        assert b_search.status_code == 200
        assert b_search.json()["total_hits"] == 0

        # SQLi & Path traversal resistance
        sqli = client2.get("/api/v1/glossary", headers=hdr_a2, params={"query": "'; DROP TABLE users; --"})
        assert sqli.status_code == 200
        trav = client2.get("/api/v1/documents/..%2F..%2Fetc%2Fpasswd", headers=hdr_a2)
        assert trav.status_code in {404, 422}

        # Password change revokes sessions & requires new password
        chg = client2.post(
            "/api/v1/auth/change-password",
            headers=hdr_a2,
            json={"current_password": "AlicePassword1!", "new_password": "AliceNewPass2!"},
        )
        assert chg.status_code == 200
        assert client2.post("/api/v1/auth/login", json={"email": "alice@university.edu", "password": "AlicePassword1!"}).status_code == 401
        ok_new = client2.post("/api/v1/auth/login", json={"email": "alice@university.edu", "password": "AliceNewPass2!"})
        assert ok_new.status_code == 200

        # Rate limit enforcement returns 429 + Retry-After
        hit_429 = False
        for _ in range(16):
            r = client2.post("/api/v1/auth/login", json={"email": "alice@university.edu", "password": "BadPassword1!"})
            if r.status_code == 429:
                hit_429 = True
                assert "retry-after" in r.headers
                break
        assert hit_429 is True
    finally:
        clear_database_managers()
        get_rate_limiter().clear()
