"""Website-wide AI fallback matrix tests: Granite primary, compatible fallbacks, health/recovery, & live probe."""

from __future__ import annotations

import base64
import json
import os
from typing import Any

import httpx
import pymupdf
import pytest
from fastapi.testclient import TestClient

from backend.api.dependencies import (
    get_embedding_provider,
    get_groq_chat_client,
    get_ocr_engine,
    get_sarvam_translator,
    get_stt_provider,
    get_stt_providers,
    get_translation_model,
    get_tts_provider,
    get_tts_providers,
)
from backend.core.config import Settings
from backend.integrations.embeddings.sentence_transformer import DeterministicTestEmbeddingProvider
from backend.integrations.groq import GroqChatClient
from backend.integrations.sarvam import SarvamTranslateClient
from backend.integrations.speech.stt.groq_provider import GroqSttProvider
from backend.integrations.speech.stt.sarvam_provider import SarvamSttProvider
from backend.integrations.speech.tts.elevenlabs_provider import ElevenLabsTtsProvider
from backend.integrations.speech.tts.sarvam_provider import SarvamTtsProvider
from backend.integrations.watsonx.client import GraniteGenerationResult, WatsonxGraniteClient
from backend.integrations.watsonx.config import WatsonxConfig
from backend.main import create_app
from tests.integration.test_ocr_api import StubTesseractEngine
from tests.unit.test_voice_unit import make_mp3_bytes, make_wav_bytes


def _build_academic_pdf() -> bytes:
    pdf = pymupdf.open()
    p1 = pdf.new_page(width=595, height=842)
    p1.insert_text((50, 60), "1. Thermodynamics & Entropy", fontsize=15)
    p1.insert_text(
        (50, 100),
        "Entropy (S) quantifies microscopic disorder and irreversibility in thermodynamic systems. "
        "The Clausius inequality states dS >= dQ / T.",
        fontsize=11,
    )
    p2 = pdf.new_page(width=595, height=842)
    p2.insert_text((50, 60), "2. Helmholtz Free Energy", fontsize=15)
    p2.insert_text(
        (50, 100),
        "Helmholtz free energy F = U - T * S measures useful work obtainable from a closed system at constant temperature.",
        fontsize=11,
    )
    data = pdf.tobytes()
    pdf.close()
    return data


class _ScriptedSiteWideGranite:
    """Deterministic IBM Granite client covering translation, RAG/QA, summaries, explanations, glossary, & quizzes."""

    def __init__(self, *, mode: str = "success") -> None:
        self.mode = mode
        self.model_id = "ibm/granite-4-h-small"
        self.calls = 0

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
        self.calls += 1
        if self.mode == "token_quota_403":
            raise WatsonxGraniteClient._classify_exception(
                RuntimeError("Status code: 403, body: {'code': 'token_quota_reached', 'message': 'Quota reached'}"),
                stage="chat_inference",
            )
        if self.mode == "auth_401":
            raise WatsonxGraniteClient._classify_exception(
                RuntimeError("401 invalid_apikey IAM failed"),
                stage="iam_auth",
            )
        if self.mode == "permission_403":
            raise WatsonxGraniteClient._classify_exception(
                RuntimeError("403 forbidden: no_associated_service_instance_error"),
                stage="chat_inference",
            )
        if self.mode == "malformed_400":
            raise WatsonxGraniteClient._classify_exception(
                RuntimeError("400 invalid_request_entity: malformed request"),
                stage="chat_inference",
            )
        if self.mode == "server_503":
            raise WatsonxGraniteClient._classify_exception(
                RuntimeError("503 Service Unavailable upstream"),
                stage="chat_inference",
            )

        if "translation quality reviewer" in prompt.lower():
            text = json.dumps(
                {
                    "overall_score": 9,
                    "terminology_accuracy": "High",
                    "recommendations": ["Consistent terminology."],
                    "flagged_blocks": [],
                }
            )
        elif "extract up to" in prompt.lower() and "technical terms" in prompt.lower():
            text = json.dumps(
                {
                    "subject": "thermodynamics",
                    "terms": [
                        {"term": "Entropy", "translated_term": "एन्ट्रॉपी", "definition": "Measure of disorder."},
                        {"term": "Helmholtz Free Energy", "translated_term": "हेल्महोल्ट्ज़ मुक्त ऊर्जा", "definition": "F = U - TS."},
                    ],
                },
                ensure_ascii=False,
            )
        elif '"questions"' in prompt:
            text = json.dumps(
                {
                    "answer": "Quiz ready.",
                    "insufficient_evidence": False,
                    "questions": [
                        {
                            "question_type": "mcq",
                            "difficulty": "easy",
                            "question_text": "What does entropy quantify?",
                            "options": ["A) Microscopic disorder", "B) Mass", "C) Volume", "D) Pressure"],
                            "correct_answer": "A) Microscopic disorder",
                            "explanation": "Page 1 states entropy quantifies microscopic disorder.",
                            "chunk_refs": ["C1"],
                            "source_page": 1,
                        }
                    ],
                    "document_grounded_claims": [{"claim": "Entropy quantifies disorder.", "chunk_refs": ["C1"]}],
                    "general_context_notes": [],
                }
            )
        elif '"translated_text"' in prompt:
            text = json.dumps(
                {"translated_text": "एन्ट्रॉपी ऊष्मागतिक प्रणालियों में अव्यवस्था को मापती है।", "notes": ""},
                ensure_ascii=False,
            )
        else:
            text = json.dumps(
                {
                    "answer": "Entropy (S) measures microscopic disorder and satisfies dS >= dQ / T.",
                    "insufficient_evidence": False,
                    "document_grounded_claims": [{"claim": "Entropy quantifies disorder.", "chunk_refs": ["C1"]}],
                    "general_context_notes": [],
                    "analogy_limitations": "Analogies do not replace statistical microstate counting.",
                    "explicit_prerequisites": ["Thermodynamic temperature T"],
                    "inferred_prerequisites": ["Differential calculus"],
                }
            )

        return GraniteGenerationResult(
            text=text,
            model_id=self.model_id,
            token_usage={"prompt_tokens": 50, "completion_tokens": 40, "total_tokens": 90},
            finish_reason="stop",
            is_truncated=False,
        )


def _groq_llm_client(settings: Settings, *, fail_mode: str | None = None, api_key: str | None = "gsk_test_site") -> GroqChatClient:
    def handler(req: httpx.Request) -> httpx.Response:
        if fail_mode == "outage_503":
            return httpx.Response(503, json={"error": {"message": "Groq upstream overloaded"}})
        payload = json.loads(req.content.decode("utf-8"))
        user_msg = payload["messages"][-1]["content"]
        if "translation quality reviewer" in user_msg.lower():
            out = {"overall_score": 8, "terminology_accuracy": "Good", "recommendations": [], "flagged_blocks": []}
        elif "extract up to" in user_msg.lower() and "technical terms" in user_msg.lower():
            out = {
                "subject": "thermodynamics",
                "terms": [
                    {"term": "Entropy", "translated_term": "एन्ट्रॉपी", "definition": "Disorder measure."},
                ],
            }
        elif '"questions"' in user_msg:
            out = {
                "answer": "Groq fallback quiz.",
                "insufficient_evidence": False,
                "questions": [
                    {
                        "question_type": "true_false",
                        "difficulty": "medium",
                        "question_text": "Helmholtz free energy F equals U - T * S.",
                        "options": ["True", "False"],
                        "correct_answer": "True",
                        "explanation": "Page 2 states F = U - T * S.",
                        "chunk_refs": ["C1"],
                        "source_page": 2,
                    }
                ],
                "document_grounded_claims": [{"claim": "F = U - T * S", "chunk_refs": ["C1"]}],
                "general_context_notes": [],
            }
        else:
            out = {
                "answer": "Generated via Groq fallback: Entropy satisfies dS >= dQ / T and F = U - T * S.",
                "insufficient_evidence": False,
                "document_grounded_claims": [{"claim": "Entropy satisfies dS >= dQ / T.", "chunk_refs": ["C1"]}],
                "general_context_notes": [],
                "analogy_limitations": "Simplified explanation.",
                "explicit_prerequisites": ["Heat transfer dQ"],
                "inferred_prerequisites": ["Basic thermodynamics"],
            }
        return httpx.Response(
            200,
            json={
                "model": "openai/gpt-oss-120b",
                "choices": [{"message": {"content": json.dumps(out, ensure_ascii=False)}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 90, "completion_tokens": 55, "total_tokens": 145},
            },
        )

    cfg = settings.model_copy(update={"groq_api_key": api_key, "groq_chat_model": "openai/gpt-oss-120b", "quiz_http_max_retries": 0})
    return GroqChatClient(cfg, http_client=httpx.Client(transport=httpx.MockTransport(handler)))


def _sarvam_translate_client(settings: Settings, *, fail_outage: bool = False) -> SarvamTranslateClient:
    def handler(_req: httpx.Request) -> httpx.Response:
        if fail_outage:
            return httpx.Response(503, json={"message": "Sarvam translate unavailable"})
        return httpx.Response(
            200,
            json={"translated_text": "सर्वम अनुवाद: एन्ट्रॉपी प्रणाली की अव्यवस्था मापती है।", "request_id": "req_tx_fb"},
        )

    cfg = settings.model_copy(update={"sarvam_api_key": "sk_sarvam_site", "speech_http_max_retries": 0})
    return SarvamTranslateClient(cfg, http_client=httpx.Client(transport=httpx.MockTransport(handler)))


def test_website_wide_fallback_and_recovery_across_all_text_ai_features(test_settings: Settings) -> None:
    app = create_app(settings=test_settings)
    granite = _ScriptedSiteWideGranite(mode="success")
    app.dependency_overrides[get_translation_model] = lambda: granite
    app.dependency_overrides[get_groq_chat_client] = lambda: _groq_llm_client(test_settings)
    app.dependency_overrides[get_sarvam_translator] = lambda: _sarvam_translate_client(test_settings)
    app.dependency_overrides[get_embedding_provider] = lambda: DeterministicTestEmbeddingProvider()
    app.dependency_overrides[get_ocr_engine] = lambda: StubTesseractEngine()
    client = TestClient(app)

    # 1. Upload & index 2-page PDF
    up = client.post(
        "/api/v1/documents/upload",
        files={"file": ("thermo.pdf", _build_academic_pdf(), "application/pdf")},
    )
    assert up.status_code == 201
    doc_id = up.json()["document_id"]
    idx_resp = client.post(f"/api/v1/rag/documents/{doc_id}/index", json={"source_language": "en"})
    assert idx_resp.status_code == 200

    # 2. Primary IBM Granite succeeds across all features
    conv_id = client.post("/api/v1/learning/conversations", json={"document_id": doc_id}).json()["conversation_id"]
    qa_primary = client.post(
        f"/api/v1/learning/conversations/{conv_id}/messages",
        json={"question": "Explain entropy"},
    )
    assert qa_primary.status_code == 200
    assert qa_primary.json()["provider"] == "granite"
    assert qa_primary.json()["fallback_triggered"] is False
    assert len(qa_primary.json()["citations"]) >= 1

    # 3. Exhaust IBM Granite quota on Translation -> verify shared AI Health marks IBM exhausted
    granite.mode = "token_quota_403"
    tx_resp = client.post(
        f"/api/v1/translation/documents/{doc_id}",
        json={"target_language": "hi", "source_language": "en", "run_in_background": False},
    )
    assert tx_resp.status_code == 200
    assert tx_resp.json()["provider"] == "sarvam"
    assert tx_resp.json()["fallback_triggered"] is True

    status_resp = client.get("/api/v1/ai/providers/status")
    assert status_resp.status_code == 200
    assert status_resp.json()["granite_quota_exhausted"] is True
    assert status_resp.json()["providers"]["granite"]["quota_exhausted"] is True
    calls_before_cooldown_bypass = granite.calls

    # 4. Subsequent Learning Q&A, Summarization, Explain, Compare, Quiz, Quality Review, Glossary ALL bypass wasted IBM call
    #    and succeed cleanly via Groq LLM fallback with exact attribution and preserved citations!
    qa_fb = client.post(
        f"/api/v1/learning/conversations/{conv_id}/messages",
        json={"question": "What is Helmholtz free energy?"},
    )
    assert qa_fb.status_code == 200
    assert qa_fb.json()["provider"] == "groq"
    assert qa_fb.json()["model_id"] == "openai/gpt-oss-120b"
    assert qa_fb.json()["fallback_triggered"] is True
    assert len(qa_fb.json()["citations"]) >= 1

    sum_fb = client.post(f"/api/v1/learning/documents/{doc_id}/summarize", json={"answer_language": "en"})
    assert sum_fb.status_code == 200
    assert sum_fb.json()["provider"] == "groq"
    assert sum_fb.json()["fallback_triggered"] is True

    exp_fb = client.post(
        f"/api/v1/learning/documents/{doc_id}/explain",
        json={"selected_text": "dS >= dQ / T", "mode": "analogy", "answer_language": "en"},
    )
    assert exp_fb.status_code == 200
    assert exp_fb.json()["provider"] == "groq"
    assert exp_fb.json()["fallback_triggered"] is True

    cmp_fb = client.post(
        f"/api/v1/learning/documents/{doc_id}/compare",
        json={"concept_a": "Entropy", "concept_b": "Helmholtz Free Energy", "answer_language": "en"},
    )
    assert cmp_fb.status_code == 200
    assert cmp_fb.json()["provider"] == "groq"

    quiz_fb = client.post(
        f"/api/v1/learning/documents/{doc_id}/quiz",
        json={"num_questions": 1, "question_types": ["true_false"], "difficulty": "medium"},
    )
    assert quiz_fb.status_code == 200
    assert quiz_fb.json()["provider"] == "groq"
    assert quiz_fb.json()["fallback_triggered"] is True
    q0 = quiz_fb.json()["questions"][0]

    # Deterministic answer evaluation works with zero IBM quota
    grade_resp = client.post(
        f"/api/v1/learning/documents/{doc_id}/quiz/{quiz_fb.json()['quiz_id']}/submit",
        json={"answers": {q0["question_id"]: "True"}},
    )
    assert grade_resp.status_code == 200
    assert grade_resp.json()["percentage"] == 100.0

    # AI Glossary extraction & subject identification falls back to Groq cleanly
    glo_fb = client.post(
        f"/api/v1/glossary/documents/{doc_id}/generate",
        json={"source_language": "en", "target_language": "hi", "max_terms": 4, "save_to_glossary": True},
    )
    assert glo_fb.status_code == 200
    assert glo_fb.json()["provider"] == "groq"
    assert glo_fb.json()["subject_identified"] == "thermodynamics"
    assert glo_fb.json()["saved_count"] == 1

    # AI Translation quality review falls back to Groq (NOT Sarvam Translate)
    qr_fb = client.post(
        f"/api/v1/translation/documents/{doc_id}/quality-review",
        params={"target_language": "hi"},
    )
    assert qr_fb.status_code == 200
    assert qr_fb.json()["provider"] == "groq"
    assert qr_fb.json()["fallback_triggered"] is True

    # Confirm zero extra failed IBM calls occurred during cooldown across all 8 operations
    assert granite.calls == calls_before_cooldown_bypass

    # 5. Cooldown reset resumes IBM Granite as primary provider
    granite.mode = "success"
    reset_resp = client.post("/api/v1/ai/providers/reset-cooldown")
    assert reset_resp.status_code == 200
    assert reset_resp.json()["granite_quota_exhausted"] is False

    qa_recovered = client.post(
        f"/api/v1/learning/conversations/{conv_id}/messages",
        json={"question": "Confirm primary resumed"},
    )
    assert qa_recovered.status_code == 200
    assert qa_recovered.json()["provider"] == "granite"
    assert qa_recovered.json()["fallback_triggered"] is False


@pytest.mark.parametrize(
    ("error_mode", "expected_http", "expected_code"),
    [
        ("auth_401", 401, "watsonx_auth_failed"),
        ("permission_403", 403, "watsonx_permission_denied"),
        ("malformed_400", 400, "watsonx_invalid_response"),
    ],
)
def test_non_quota_auth_permission_and_malformed_errors_never_trigger_sitewide_fallback(
    test_settings: Settings,
    error_mode: str,
    expected_http: int,
    expected_code: str,
) -> None:
    app = create_app(settings=test_settings)
    granite = _ScriptedSiteWideGranite(mode=error_mode)
    app.dependency_overrides[get_translation_model] = lambda: granite
    app.dependency_overrides[get_groq_chat_client] = lambda: _groq_llm_client(test_settings)
    app.dependency_overrides[get_embedding_provider] = lambda: DeterministicTestEmbeddingProvider()
    client = TestClient(app)

    up = client.post(
        "/api/v1/documents/upload",
        files={"file": ("thermo.pdf", _build_academic_pdf(), "application/pdf")},
    )
    doc_id = up.json()["document_id"]
    client.post(f"/api/v1/rag/documents/{doc_id}/index", json={"source_language": "en"})
    conv_id = client.post("/api/v1/learning/conversations", json={"document_id": doc_id}).json()["conversation_id"]

    qa_err = client.post(
        f"/api/v1/learning/conversations/{conv_id}/messages",
        json={"question": "Explain entropy"},
    )
    assert qa_err.status_code == expected_http
    assert qa_err.json()["error_code"] == expected_code

    glo_err = client.post(
        f"/api/v1/glossary/documents/{doc_id}/generate",
        json={"source_language": "en", "target_language": "hi"},
    )
    assert glo_err.status_code == expected_http
    assert glo_err.json()["error_code"] == expected_code


def test_temporary_503_outage_and_dual_provider_failure_across_features(test_settings: Settings) -> None:
    app = create_app(settings=test_settings)
    granite = _ScriptedSiteWideGranite(mode="server_503")
    app.dependency_overrides[get_translation_model] = lambda: granite
    app.dependency_overrides[get_groq_chat_client] = lambda: _groq_llm_client(test_settings, fail_mode="outage_503")
    app.dependency_overrides[get_sarvam_translator] = lambda: _sarvam_translate_client(test_settings, fail_outage=True)
    app.dependency_overrides[get_embedding_provider] = lambda: DeterministicTestEmbeddingProvider()
    client = TestClient(app)

    up = client.post(
        "/api/v1/documents/upload",
        files={"file": ("thermo.pdf", _build_academic_pdf(), "application/pdf")},
    )
    doc_id = up.json()["document_id"]
    client.post(f"/api/v1/rag/documents/{doc_id}/index", json={"source_language": "en"})

    # Both Granite (503) and Groq (503) fail -> explicit 502 error without fake output
    sum_fail = client.post(f"/api/v1/learning/documents/{doc_id}/summarize", json={"answer_language": "en"})
    assert sum_fail.status_code == 502
    assert "groq" in sum_fail.json()["message"].lower()


def test_auto_stt_and_tts_fallback_on_quota_exhaustion(test_settings: Settings) -> None:
    cfg = test_settings.model_copy(
        update={
            "allow_external_speech_providers": True,
            "sarvam_api_key": "sk_sarvam_voice",
            "groq_api_key": "gsk_groq_voice",
            "elevenlabs_api_key": "el_voice",
        }
    )
    app = create_app(settings=cfg)
    wav_bytes = make_wav_bytes(duration_seconds=0.8)
    mp3_bytes = make_mp3_bytes()

    sarvam_stt_quota = SarvamSttProvider(
        api_key="sk_sarvam_voice",
        http_client=httpx.Client(
            transport=httpx.MockTransport(lambda _r: httpx.Response(429, json={"error": {"message": "Insufficient quota balance"}}))
        ),
        fallback_provider_configured=True,
    )
    groq_stt_ok = GroqSttProvider(
        api_key="gsk_groq_voice",
        http_client=httpx.Client(
            transport=httpx.MockTransport(lambda _r: httpx.Response(200, json={"text": "Entropy increases in isolated systems", "language": "english", "segments": []}))
        ),
    )
    sarvam_tts_quota = SarvamTtsProvider(
        api_key="sk_sarvam_voice",
        http_client=httpx.Client(
            transport=httpx.MockTransport(lambda _r: httpx.Response(402, json={"message": "Quota exceeded"}))
        ),
        fallback_provider_configured=True,
    )
    el_tts_ok = ElevenLabsTtsProvider(
        api_key="el_voice",
        http_client=httpx.Client(
            transport=httpx.MockTransport(
                lambda r: httpx.Response(200, json={"voices": [{"voice_id": "v_el_en", "name": "Rachel", "verified_languages": [{"language": "en"}]}]})
                if r.url.path.endswith("/voices")
                else httpx.Response(200, content=mp3_bytes, headers={"content-type": "audio/mpeg"})
            )
        ),
    )

    app.dependency_overrides[get_stt_provider] = lambda: sarvam_stt_quota
    app.dependency_overrides[get_tts_provider] = lambda: sarvam_tts_quota
    app.dependency_overrides[get_stt_providers] = lambda: {"sarvam": sarvam_stt_quota, "groq": groq_stt_ok}
    app.dependency_overrides[get_tts_providers] = lambda: {"sarvam": sarvam_tts_quota, "elevenlabs": el_tts_ok}
    client = TestClient(app)

    # 1. STT with stt_provider='auto' switches cleanly from quota-exhausted Sarvam to Groq Whisper
    stt_resp = client.post(
        "/api/v1/voice/interact",
        data={"stt_provider": "auto", "interaction_mode": "confirm_before_submit", "allow_external_provider": "true"},
        files={"file": ("q.wav", wav_bytes, "audio/wav")},
    )
    assert stt_resp.status_code == 200
    tr = stt_resp.json()["transcription"]
    assert tr["stt_provider"] == "groq"
    assert tr["fallback_triggered"] is True
    assert tr["primary_provider_attempted"] == "sarvam"

    # 2. TTS with tts_provider='auto' switches cleanly from quota-exhausted Sarvam Bulbul to ElevenLabs
    tts_resp = client.post(
        "/api/v1/voice/tts/synthesize",
        json={"text": "Entropy measures microscopic disorder.", "language": "en", "tts_provider": "auto", "allow_external_provider": True},
    )
    assert tts_resp.status_code == 200
    assert tts_resp.json()["provider"] == "elevenlabs"
    assert tts_resp.json()["fallback_triggered"] is True
    assert tts_resp.json()["primary_provider_attempted"] == "sarvam"


@pytest.mark.skipif(
    os.getenv("MATLP_RUN_LIVE_WEBSITE") != "1",
    reason="Set MATLP_RUN_LIVE_WEBSITE=1 to execute live multi-provider verification against real IBM, Groq, and Sarvam APIs.",
)
def test_live_website_wide_fallback_across_translation_qa_summary_glossary_and_quiz(tmp_path) -> None:
    live_settings = Settings(
        app_env="development",
        require_authentication=False,
        allow_legacy_header_auth=True,
        storage_root=tmp_path / "live_site_storage",
        chroma_persist_dir=tmp_path / "live_site_chroma",
        database_url=f"sqlite+pysqlite:///{tmp_path / 'live_site.db'}",
    )
    from tests.conftest import run_alembic_upgrade

    run_alembic_upgrade(live_settings.database_url)
    app = create_app(settings=live_settings)
    app.dependency_overrides[get_embedding_provider] = lambda: DeterministicTestEmbeddingProvider()
    client = TestClient(app)

    up = client.post(
        "/api/v1/documents/upload",
        files={"file": ("thermo.pdf", _build_academic_pdf(), "application/pdf")},
    )
    assert up.status_code == 201
    doc_id = up.json()["document_id"]
    assert client.post(f"/api/v1/rag/documents/{doc_id}/index", json={"source_language": "en"}).status_code == 200

    # Live translation (IBM Granite primary -> Sarvam fallback if IBM quota reached)
    tx = client.post(
        f"/api/v1/translation/documents/{doc_id}",
        json={"target_language": "hi", "source_language": "en", "run_in_background": False},
    )
    assert tx.status_code == 200
    assert tx.json()["completed_blocks"] >= 2

    # Live Q&A, Summarization, Glossary extraction, Quiz generation
    conv_id = client.post("/api/v1/learning/conversations", json={"document_id": doc_id}).json()["conversation_id"]
    qa = client.post(
        f"/api/v1/learning/conversations/{conv_id}/messages",
        json={"question": "What does entropy quantify and what is Helmholtz free energy?"},
    )
    assert qa.status_code == 200
    assert qa.json()["content"]

    summ = client.post(f"/api/v1/learning/documents/{doc_id}/summarize", json={"answer_language": "en"})
    assert summ.status_code == 200, f"summ failed ({summ.status_code}): {summ.text}"
    assert summ.json()["answer"]

    glo = client.post(
        f"/api/v1/glossary/documents/{doc_id}/generate",
        json={"source_language": "en", "target_language": "hi", "max_terms": 4, "save_to_glossary": True},
    )
    assert glo.status_code == 200, f"glo failed ({glo.status_code}): {glo.text}"
    assert len(glo.json()["entries"]) >= 1

    quiz = client.post(
        f"/api/v1/learning/documents/{doc_id}/quiz",
        json={"num_questions": 2, "question_types": ["mcq"], "difficulty": "medium"},
    )
    assert quiz.status_code == 200, f"quiz failed ({quiz.status_code}): {quiz.text}"
    assert len(quiz.json()["questions"]) == 2

    ai_status = client.get("/api/v1/ai/providers/status").json()
    print(
        "LIVE_SITE_MATRIX:",
        {
            "tx_provider": tx.json()["provider"],
            "qa_provider": qa.json()["provider"],
            "qa_model": qa.json()["model_id"],
            "summary_provider": summ.json()["provider"],
            "glossary_provider": glo.json()["provider"],
            "glossary_subject": glo.json()["subject_identified"],
            "quiz_provider": quiz.json()["provider"],
            "granite_quota_exhausted": ai_status["granite_quota_exhausted"],
        },
    )
