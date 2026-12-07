"""End-to-end integration tests for Phase 6 Multilingual Voice Processing + Learning Assistant."""

import json
import logging
from typing import Any

import pymupdf
from fastapi.testclient import TestClient

from backend.api.dependencies import (
    get_embedding_provider,
    get_stt_provider,
    get_translation_model,
    get_tts_provider,
)
from backend.core.config import Settings
from backend.integrations.embeddings.sentence_transformer import DeterministicTestEmbeddingProvider
from backend.integrations.speech.tts.base import TtsLanguageUnavailableError
from backend.main import create_app
from backend.schemas.learning import LearningMode
from backend.schemas.voice import VoiceInfo
from tests.conftest import run_alembic_upgrade
from tests.unit.test_voice_unit import make_wav_bytes


class StubVoiceGraniteModel:
    """Deterministic Granite double supporting voice Q&A, summary, comparison, and quizzes."""

    model_id = "stub/ibm-granite-voice-test"

    def __init__(self, *, configured: bool = True) -> None:
        self._configured = configured
        self.prompts_seen: list[str] = []

    def is_configured(self) -> bool:
        return self._configured

    def generate(self, prompt: str, *, parameters: dict[str, Any] | None = None) -> str:
        self.prompts_seen.append(prompt)
        if "Learning Mode: quiz" in prompt:
            return json.dumps(
                {
                    "answer": "Here are grounded practice questions.",
                    "insufficient_evidence": False,
                    "questions": [
                        {
                            "question_type": "short_answer",
                            "prompt": "State the formula for reversible entropy change.",
                            "options": [],
                            "correct_answer": "dS = dQ / T",
                            "explanation": "Reversible heat divided by temperature.",
                            "chunk_refs": ["C1"],
                        }
                    ],
                    "document_grounded_claims": [{"claim": "dS = dQ / T", "chunk_refs": ["C1"]}],
                    "general_context_notes": [],
                }
            )
        return json.dumps(
            {
                "answer": "According to the document, entropy S increases when dQ > 0 and satisfies dS = dQ / T with H₂O at 9.8 m/s².",
                "insufficient_evidence": False,
                "document_grounded_claims": [
                    {"claim": "Entropy measures microscopic disorder and satisfies dS = dQ / T.", "chunk_refs": ["C1"]}
                ],
                "general_context_notes": ["Second law context."],
            },
            ensure_ascii=False,
        )


class StubVoiceSttProvider:
    provider_name = "stub_whisper"
    model_id = "stub-whisper/base"

    def __init__(self, text_to_return: str = "What is entrophy and how does heat affect it?") -> None:
        self.text_to_return = text_to_return

    def is_available(self) -> bool:
        return True

    def transcribe(self, audio_bytes: bytes, *, language: str | None = None) -> dict[str, Any]:
        return {
            "text": self.text_to_return,
            "language": language or "en",
            "language_probability": 0.96,
            "segments": [
                {
                    "start_seconds": 0.0,
                    "end_seconds": 1.4,
                    "text": self.text_to_return,
                    "confidence": 0.91,
                }
            ],
            "provider": self.provider_name,
            "model_id": self.model_id,
        }


class StubVoiceTtsProvider:
    provider_name = "stub_tts"

    def __init__(self) -> None:
        self.synthesized_inputs: list[tuple[str, str]] = []

    def is_available(self) -> bool:
        return True

    def list_voices(self) -> list[VoiceInfo]:
        return [
            VoiceInfo(voice_id="Lekha-Stub", display_name="Lekha Stub", language_code="hi", provider="stub_tts"),
            VoiceInfo(voice_id="Samantha-Stub", display_name="Samantha Stub", language_code="en", provider="stub_tts"),
        ]

    def synthesize(
        self,
        text: str,
        *,
        language: str,
        voice_id: str | None = None,
        speech_rate: float = 1.0,
        output_format: str = "wav",
    ) -> tuple[bytes, str]:
        self.synthesized_inputs.append((text, language))
        if language not in {"en", "hi"}:
            raise TtsLanguageUnavailableError(f"No TTS voice available for '{language}'")
        return make_wav_bytes(duration_seconds=0.6, sample_rate=22050), "audio/wav"


def _build_physics_pdf() -> bytes:
    doc = pymupdf.open()
    doc.set_metadata({"title": "Thermodynamics Chapter 3"})
    page = doc.new_page()
    page.insert_text((72, 70), "3. Entropy and Thermodynamic Equilibrium", fontsize=16, fontname="helv")
    page.insert_text(
        (72, 110),
        "Entropy measures microscopic disorder. Reversible heat transfer obeys dS = dQ / T in closed systems.",
        fontsize=11,
        fontname="helv",
    )
    data = doc.tobytes()
    doc.close()
    return data


def test_end_to_end_voice_acceptance_workflow_and_security(
    test_settings: Settings,
    caplog,
) -> None:
    caplog.set_level(logging.INFO)
    stub_llm = StubVoiceGraniteModel(configured=True)
    stub_stt = StubVoiceSttProvider()
    stub_tts = StubVoiceTtsProvider()

    app = create_app(test_settings)
    app.dependency_overrides[get_embedding_provider] = lambda: DeterministicTestEmbeddingProvider()
    app.dependency_overrides[get_translation_model] = lambda: stub_llm
    app.dependency_overrides[get_stt_provider] = lambda: stub_stt
    app.dependency_overrides[get_tts_provider] = lambda: stub_tts

    client = TestClient(app)
    hdr_a = {"X-User-Id": "student_a"}
    hdr_b = {"X-User-Id": "student_b"}

    # 1. Inspect voice languages & voices capability registry
    langs_resp = client.get("/api/v1/voice/languages")
    assert langs_resp.status_code == 200
    langs_data = langs_resp.json()
    or_entry = next(item for item in langs_data["languages"] if item["language_code"] == "or")
    assert or_entry["tts_support_status"] == "unavailable"
    en_entry = next(item for item in langs_data["languages"] if item["language_code"] == "en")
    assert en_entry["tts_support_status"] == "available"

    voices_resp = client.get("/api/v1/voice/voices", params={"language": "hi"})
    assert voices_resp.status_code == 200
    assert voices_resp.json()["voices"][0]["voice_id"] == "Lekha-Stub"

    # 2. Upload & index PDF in Phase 4 RAG, open document-scoped conversation
    up_resp = client.post(
        "/api/v1/documents/upload",
        headers=hdr_a,
        files={"file": ("thermo.pdf", _build_physics_pdf(), "application/pdf")},
    )
    assert up_resp.status_code == 201
    doc_id = up_resp.json()["document_id"]

    idx_resp = client.post(f"/api/v1/rag/documents/{doc_id}/index", headers=hdr_a, json={})
    assert idx_resp.status_code == 200

    conv_resp = client.post(
        "/api/v1/learning/conversations",
        headers=hdr_a,
        json={"document_id": doc_id, "learning_mode": LearningMode.WORKED_EXAMPLE.value, "preferred_answer_language": "en"},
    )
    assert conv_resp.status_code == 201
    conv_id = conv_resp.json()["conversation_id"]

    # 3. Record/upload voice question in confirm_before_submit mode
    wav_bytes = make_wav_bytes(duration_seconds=1.2)
    interact_resp = client.post(
        "/api/v1/voice/interact",
        headers=hdr_a,
        data={
            "document_id": doc_id,
            "conversation_id": conv_id,
            "interaction_mode": "confirm_before_submit",
            "requested_language": "en",
        },
        files={"file": ("question.wav", wav_bytes, "audio/wav")},
    )
    assert interact_resp.status_code == 200
    interact_body = interact_resp.json()
    assert interact_body["requires_confirmation"] is True
    assert interact_body["job_status"] == "awaiting_confirmation"
    tr_id = interact_body["transcription"]["transcription_id"]
    input_audio_id = interact_body["transcription"]["audio_id"]
    job_id = interact_body["job_id"]

    # Job status check
    assert client.get(f"/api/v1/voice/jobs/{job_id}", headers=hdr_a).json()["status"] == "awaiting_confirmation"

    # 4. Review & correct ASR terminology error ("entrophy" -> "entropy") preserving original_text
    patch_resp = client.patch(
        f"/api/v1/voice/transcriptions/{tr_id}",
        headers=hdr_a,
        json={"terminology_replacements": {"entrophy": "entropy"}, "edit_note": "Fix physics term"},
    )
    assert patch_resp.status_code == 200
    assert "entrophy" in patch_resp.json()["original_text"]
    assert "entropy" in patch_resp.json()["effective_text"]
    assert patch_resp.json()["is_corrected"] is True

    confirm_resp = client.post(
        f"/api/v1/voice/transcriptions/{tr_id}/confirm",
        headers=hdr_a,
        json={},
    )
    assert confirm_resp.status_code == 200
    assert confirm_resp.json()["status"] == "confirmed"

    # 5. Submit confirmed question -> Phase 4 Learning Assistant -> citations + normalized TTS audio
    submit_resp = client.post(
        f"/api/v1/voice/transcriptions/{tr_id}/submit",
        headers=hdr_a,
        json={
            "document_id": doc_id,
            "conversation_id": conv_id,
            "action": "ask_question",
            "synthesize_audio": True,
        },
    )
    assert submit_resp.status_code == 200
    sub_body = submit_resp.json()
    assert sub_body["learning_mode"] == LearningMode.WORKED_EXAMPLE.value
    assert len(sub_body["citations"]) >= 1
    assert sub_body["citations"][0]["document_id"] == doc_id
    assert sub_body["tts"]["tts_status"] == "generated"
    assert "meters per second squared" in sub_body["tts"]["normalized"]["spoken_text"]
    tts_audio_id = sub_body["tts"]["audio"]["audio_id"]

    # Download & play synthesized WAV
    play_resp = client.get(f"/api/v1/voice/audio/{tts_audio_id}/download", headers=hdr_a)
    assert play_resp.status_code == 200
    assert play_resp.content[:4] == b"RIFF"

    # 6. Follow-up voice question directly continues conversation & preserves citations
    stub_stt.text_to_return = "How is dQ divided by T related?"
    followup_resp = client.post(
        "/api/v1/voice/interact",
        headers=hdr_a,
        data={
            "conversation_id": conv_id,
            "interaction_mode": "direct_question",
            "synthesize_audio": "false",
        },
        files={"file": ("followup.wav", wav_bytes, "audio/wav")},
    )
    assert followup_resp.status_code == 200
    assert followup_resp.json()["tts"]["tts_status"] == "skipped"
    msgs = client.get(f"/api/v1/learning/conversations/{conv_id}/messages", headers=hdr_a).json()
    assert len(msgs) == 4  # 2 user + 2 assistant turns persisted cleanly in Phase 4 conversation

    # 7. Quiz & unsupported-TTS-language graceful text fallback (`or` has no TTS voice)
    quiz_interact = client.post(
        "/api/v1/voice/interact",
        headers=hdr_a,
        data={
            "document_id": doc_id,
            "interaction_mode": "direct_question",
            "action": "generate_quiz",
            "preferred_response_language": "or",
            "synthesize_audio": "true",
        },
        files={"file": ("quiz.wav", wav_bytes, "audio/wav")},
    )
    assert quiz_interact.status_code == 200
    assert len(quiz_interact.json()["quiz"]["questions"]) == 1
    assert quiz_interact.json()["tts"]["tts_status"] == "unavailable"

    # Voice-invoked chapter summary, explain_concept, and compare_concepts preserve citations & modes
    stub_stt.text_to_return = "Summarize chapter 3"
    sum_resp = client.post(
        "/api/v1/voice/interact",
        headers=hdr_a,
        data={"document_id": doc_id, "interaction_mode": "direct_question", "action": "chapter_summary"},
        files={"file": ("sum.wav", wav_bytes, "audio/wav")},
    )
    assert sum_resp.status_code == 200
    assert sum_resp.json()["learning_mode"] == LearningMode.CHAPTER_SUMMARY.value
    assert len(sum_resp.json()["citations"]) >= 1

    stub_stt.text_to_return = "Compare entropy and enthalpy"
    cmp_resp = client.post(
        "/api/v1/voice/interact",
        headers=hdr_a,
        data={"document_id": doc_id, "interaction_mode": "direct_question", "action": "compare_concepts"},
        files={"file": ("cmp.wav", wav_bytes, "audio/wav")},
    )
    assert cmp_resp.status_code == 200
    assert cmp_resp.json()["learning_mode"] == LearningMode.COMPARE.value

    stub_stt.text_to_return = "Microscopic disorder"
    exp_resp = client.post(
        "/api/v1/voice/interact",
        headers=hdr_a,
        data={
            "document_id": doc_id,
            "interaction_mode": "direct_question",
            "action": "explain_concept",
            "learning_mode": LearningMode.SIMPLIFY.value,
        },
        files={"file": ("exp.wav", wav_bytes, "audio/wav")},
    )
    assert exp_resp.status_code == 200
    assert exp_resp.json()["learning_mode"] == LearningMode.SIMPLIFY.value

    # Explicit listen-to-answer endpoint on conversation message
    msg_id = sub_body["assistant_message"]["message_id"]
    listen_resp = client.post(
        "/api/v1/voice/tts/synthesize",
        headers=hdr_a,
        json={"conversation_id": conv_id, "message_id": msg_id, "language": "en"},
    )
    assert listen_resp.status_code == 200
    assert listen_resp.json()["tts_status"] == "generated"

    # Missing document & conversation yields clean 422 prompt
    missing_ctx = client.post(
        "/api/v1/voice/interact",
        headers=hdr_a,
        data={"interaction_mode": "direct_question"},
        files={"file": ("nocontext.wav", wav_bytes, "audio/wav")},
    )
    assert missing_ctx.status_code == 422
    assert missing_ctx.json()["error_code"] == "missing_document_or_conversation"

    # 8. User B isolation across audio, transcriptions, and voice jobs
    assert client.get(f"/api/v1/voice/audio/{input_audio_id}", headers=hdr_b).status_code == 403
    assert client.get(f"/api/v1/voice/audio/{tts_audio_id}/download", headers=hdr_b).status_code == 403
    assert client.get(f"/api/v1/voice/transcriptions/{tr_id}", headers=hdr_b).status_code == 403
    assert client.get(f"/api/v1/voice/jobs/{job_id}", headers=hdr_b).status_code == 403

    # Verify raw transcription text never appeared in application logs
    assert all("entrophy" not in rec_log.message and "entropy" not in rec_log.message for rec_log in caplog.records)

    # Deletion cleans up stored audio and transcription
    del_resp = client.delete(f"/api/v1/voice/transcriptions/{tr_id}", headers=hdr_a)
    assert del_resp.status_code == 200
    assert del_resp.json()["deleted"] is True
    assert client.get(f"/api/v1/voice/audio/{input_audio_id}/download", headers=hdr_a).status_code == 404


def test_voice_privacy_gate_retention_off_cancellation_and_unconfigured_granite(
    tmp_path,
) -> None:
    db_url = f"sqlite+pysqlite:///{tmp_path / 'voice_test.db'}"
    run_alembic_upgrade(db_url)
    settings = Settings(
        app_env="test",
        storage_root=tmp_path / "data_voice",
        chroma_persist_dir=tmp_path / "chroma_voice",
        audio_retention_enabled=False,
        database_url=db_url,
        require_authentication=False,
        allow_legacy_header_auth=True,
        hide_inaccessible_as_404=False,
    )
    stub_llm = StubVoiceGraniteModel(configured=False)
    stub_stt = StubVoiceSttProvider(text_to_return="Contact john@university.edu about entropy.")
    stub_tts = StubVoiceTtsProvider()

    app = create_app(settings)
    app.dependency_overrides[get_embedding_provider] = lambda: DeterministicTestEmbeddingProvider()
    app.dependency_overrides[get_translation_model] = lambda: stub_llm
    app.dependency_overrides[get_stt_provider] = lambda: stub_stt
    app.dependency_overrides[get_tts_provider] = lambda: stub_tts

    client = TestClient(app)
    up_resp = client.post(
        "/api/v1/documents/upload",
        files={"file": ("thermo.pdf", _build_physics_pdf(), "application/pdf")},
    )
    doc_id = up_resp.json()["document_id"]
    client.post(f"/api/v1/rag/documents/{doc_id}/index", json={})

    # Retention=False deletes binary payload after STT, and email detection triggers privacy gate
    wav = make_wav_bytes(duration_seconds=0.8)
    inter = client.post(
        "/api/v1/voice/interact",
        data={"document_id": doc_id, "interaction_mode": "direct_question"},
        files={"file": ("pii.wav", wav, "audio/wav")},
    )
    assert inter.status_code == 200
    body = inter.json()
    assert body["requires_confirmation"] is True
    assert body["transcription"]["privacy"]["has_sensitive_entities"] is True
    assert "EMAIL_ADDRESS" in body["transcription"]["privacy"]["entity_types"]

    tr_id = body["transcription"]["transcription_id"]
    aud_id = body["transcription"]["audio_id"]
    job_id = body["job_id"]
    # Input audio binary purged due to audio_retention_enabled=False
    assert client.get(f"/api/v1/voice/audio/{aud_id}/download").status_code == 404

    # Submitting unmasked sensitive transcription blocked unless masked/approved
    blocked = client.post(
        f"/api/v1/voice/transcriptions/{tr_id}/submit",
        json={"document_id": doc_id},
    )
    assert blocked.status_code == 422
    assert blocked.json()["error_code"] == "transcription_privacy_review_required"

    # Confirm with masking, then submit -> hits unconfigured Granite cleanly (503)
    client.post(
        f"/api/v1/voice/transcriptions/{tr_id}/confirm",
        json={"apply_privacy_masking": True},
    )
    granite_err = client.post(
        f"/api/v1/voice/transcriptions/{tr_id}/submit",
        json={"document_id": doc_id},
    )
    assert granite_err.status_code == 503
    assert granite_err.json()["error_code"] == "watsonx_not_configured"

    # Cancellation works on awaiting_confirmation job from /transcribe
    up_audio = client.post(
        "/api/v1/voice/audio/upload",
        files={"file": ("raw.wav", wav, "audio/wav")},
        data={"document_id": doc_id},
    ).json()
    stub_stt.text_to_return = "What is entropy?"
    tr_resp = client.post(
        "/api/v1/voice/transcribe",
        json={"audio_id": up_audio["audio_id"], "document_id": doc_id, "confirm_before_submit": True},
    )
    assert tr_resp.status_code == 200
    tr_job_id = tr_resp.json()["job_id"]
    cancel_resp = client.post(f"/api/v1/voice/jobs/{tr_job_id}/cancel")
    assert cancel_resp.status_code == 200
    assert cancel_resp.json()["status"] == "cancelled"

    # Explicit audio delete works for owner
    del_aud = client.delete(f"/api/v1/voice/audio/{up_audio['audio_id']}")
    assert del_aud.status_code == 200
    assert del_aud.json()["deleted"] is True


def test_settings_accepts_matlp_voice_env_aliases(monkeypatch) -> None:
    monkeypatch.setenv("MATLP_STT_PROVIDER", "faster_whisper")
    monkeypatch.setenv("MATLP_STT_MODEL", "small")
    monkeypatch.setenv("MATLP_TTS_PROVIDER", "piper")
    monkeypatch.setenv("MATLP_AUDIO_MAX_SIZE_MB", "40")
    monkeypatch.setenv("MATLP_AUDIO_MAX_DURATION_SECONDS", "300")
    monkeypatch.setenv("MATLP_AUDIO_RETENTION_ENABLED", "false")
    cfg = Settings()
    assert cfg.stt_provider == "faster_whisper"
    assert cfg.stt_model == "small"
    assert cfg.tts_provider == "piper"
    assert cfg.audio_max_size_mb == 40
    assert cfg.audio_max_duration_seconds == 300
    assert cfg.audio_retention_enabled is False
