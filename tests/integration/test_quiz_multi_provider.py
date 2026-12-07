"""Comprehensive tests for IBM Granite-primary quiz generation and automatic Groq fallback."""

from __future__ import annotations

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
    get_sarvam_translator,
    get_translation_model,
)
from backend.core.config import Settings
from backend.integrations.embeddings.sentence_transformer import DeterministicTestEmbeddingProvider
from backend.integrations.groq import GroqChatClient
from backend.integrations.sarvam import SarvamTranslateClient
from backend.integrations.watsonx.client import GraniteGenerationResult, WatsonxGraniteClient
from backend.integrations.watsonx.config import WatsonxConfig
from backend.main import create_app


def _build_multi_page_science_pdf() -> bytes:
    pdf = pymupdf.open()
    p1 = pdf.new_page(width=595, height=842)
    p1.insert_text((50, 60), "1. Neural Attention Mechanisms", fontsize=15)
    p1.insert_text(
        (50, 100),
        "Scaled dot-product attention computes compatibility between queries and keys divided by sqrt(d_k). "
        "Multi-head attention allows the model to jointly attend to information from different representation subspaces.",
        fontsize=11,
    )
    p2 = pdf.new_page(width=595, height=842)
    p2.insert_text((50, 60), "2. Positional Encoding and Residuals", fontsize=15)
    p2.insert_text(
        (50, 100),
        "Sinusoidal positional encodings inject token order without recurrence. "
        "Residual connections followed by layer normalization stabilize deep transformer optimization.",
        fontsize=11,
    )
    out = pdf.tobytes()
    pdf.close()
    return out


def _groq_client_with_handler(settings: Settings, handler: Any, *, api_key: str | None = "gsk_test_secret_123") -> GroqChatClient:
    cfg = settings.model_copy(
        update={
            "groq_api_key": api_key,
            "groq_chat_model": "openai/gpt-oss-120b",
            "quiz_http_max_retries": 0,
        }
    )
    return GroqChatClient(cfg, http_client=httpx.Client(transport=httpx.MockTransport(handler)))


class _ScriptedQuizGraniteClient:
    """Deterministic Granite client simulating quiz success, quota errors, auth errors, malformed payloads."""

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
                RuntimeError("Status code: 403, body: {'code': 'token_quota_reached', 'message': 'Exhausted inference token allowance'}"),
                stage="chat_inference",
            )
        if self.mode == "auth_401":
            raise WatsonxGraniteClient._classify_exception(
                RuntimeError("401 invalid_apikey BXNIM0415E IAM authentication failed"),
                stage="iam_auth",
            )
        if self.mode == "permission_403":
            raise WatsonxGraniteClient._classify_exception(
                RuntimeError("403 forbidden: no_associated_service_instance_error"),
                stage="chat_inference",
            )
        if self.mode == "malformed_400":
            raise WatsonxGraniteClient._classify_exception(
                RuntimeError("400 invalid_request_entity: malformed payload"),
                stage="chat_inference",
            )

        payload = {
            "answer": "Grounded quiz from uploaded transformer notes.",
            "insufficient_evidence": False,
            "questions": [
                {
                    "question_type": "mcq",
                    "difficulty": "easy",
                    "question_text": "What divides the dot product of queries and keys in scaled dot-product attention?",
                    "options": ["A) sqrt(d_k)", "B) Batch size", "C) Number of layers", "D) Dropout rate"],
                    "correct_answer": "A) sqrt(d_k)",
                    "explanation": "Page 1 states scaled dot-product attention divides by sqrt(d_k).",
                    "chunk_refs": ["C1"],
                    "source_page": 1,
                },
                {
                    "question_type": "true_false",
                    "difficulty": "medium",
                    "question_text": "Sinusoidal positional encodings inject token order without using recurrence.",
                    "options": ["True", "False"],
                    "correct_answer": "True",
                    "explanation": "Page 2 explains sinusoidal positional encodings inject order without recurrence.",
                    "chunk_refs": ["C2"] if "[C2]" in prompt else ["C1"],
                    "source_page": 2,
                },
                {
                    "question_type": "short_answer",
                    "difficulty": "hard",
                    "question_text": "Which components stabilize deep transformer optimization according to the notes?",
                    "options": [],
                    "correct_answer": "Residual connections and layer normalization",
                    "explanation": "Page 2 states residual connections followed by layer normalization stabilize optimization.",
                    "chunk_refs": ["C2"] if "[C2]" in prompt else ["C1"],
                    "source_page": 2,
                },
            ],
            "document_grounded_claims": [{"claim": "Scaled dot-product attention divides by sqrt(d_k).", "chunk_refs": ["C1"]}],
            "general_context_notes": [],
        }
        return GraniteGenerationResult(
            text=json.dumps(payload),
            model_id=self.model_id,
            token_usage={"prompt_tokens": 120, "completion_tokens": 180, "total_tokens": 300},
            finish_reason="stop",
            is_truncated=False,
        )


def _valid_groq_quiz_json(prompt_text: str) -> dict[str, Any]:
    second_ref = "C2" if "[C2]" in prompt_text else "C1"
    return {
        "answer": "Grounded quiz generated via Groq.",
        "insufficient_evidence": False,
        "sufficiency_note": None,
        "questions": [
            {
                "question_type": "mcq",
                "difficulty": "medium",
                "question_text": "What does multi-head attention enable according to the uploaded PDF?",
                "options": [
                    "A) Attending to different representation subspaces jointly",
                    "B) Eliminating matrix multiplication completely",
                    "C) Storing weights only in plaintext cookies",
                    "D) Replacing normalization with pooling",
                ],
                "correct_answer": "A) Attending to different representation subspaces jointly",
                "explanation": "The passage explains multi-head attention jointly attends across different representation subspaces.",
                "chunk_refs": ["C1"],
            },
            {
                "question_type": "multiple_correct",
                "difficulty": "hard",
                "question_text": "Which two techniques from Section 2 stabilize or encode transformer sequences?",
                "options": [
                    "A) Sinusoidal positional encodings",
                    "B) Residual connections with layer normalization",
                    "C) Unbounded exponential recursion",
                    "D) Static lookup hashing only",
                ],
                "correct_answers": [
                    "A) Sinusoidal positional encodings",
                    "B) Residual connections with layer normalization",
                ],
                "explanation": "Section 2 describes sinusoidal positional encodings for order and residual connections with layer normalization for optimization.",
                "chunk_refs": [second_ref],
            },
            {
                "question_type": "true_false",
                "difficulty": "easy",
                "question_text": "Sinusoidal positional encodings require recurrence to inject token order.",
                "options": ["True", "False"],
                "correct_answer": "False",
                "explanation": "Section 2 explicitly states they inject order without recurrence.",
                "chunk_refs": [second_ref],
            },
        ],
    }


def test_granite_generates_grounded_quiz_first_without_groq_or_sarvam(test_settings: Settings) -> None:
    app = create_app(settings=test_settings)
    granite = _ScriptedQuizGraniteClient(mode="success")
    groq_called = False
    sarvam_called = False

    def groq_handler(_req: httpx.Request) -> httpx.Response:
        nonlocal groq_called
        groq_called = True
        return httpx.Response(200, json={})

    def sarvam_handler(_req: httpx.Request) -> httpx.Response:
        nonlocal sarvam_called
        sarvam_called = True
        return httpx.Response(200, json={"translated_text": "nope"})

    app.dependency_overrides[get_embedding_provider] = DeterministicTestEmbeddingProvider
    app.dependency_overrides[get_translation_model] = lambda: granite
    app.dependency_overrides[get_groq_chat_client] = lambda: _groq_client_with_handler(test_settings, groq_handler)
    app.dependency_overrides[get_sarvam_translator] = lambda: SarvamTranslateClient(
        test_settings, http_client=httpx.Client(transport=httpx.MockTransport(sarvam_handler))
    )
    client = TestClient(app)

    up = client.post(
        "/api/v1/documents/upload",
        files={"file": ("attention.pdf", _build_multi_page_science_pdf(), "application/pdf")},
    )
    assert up.status_code == 201
    doc_id = up.json()["document_id"]

    quiz_resp = client.post(
        f"/api/v1/learning/documents/{doc_id}/quiz",
        json={
            "num_questions": 3,
            "question_types": ["mcq", "true_false", "short_answer"],
            "difficulty": "mixed",
            "topic": "attention and positional encoding",
            "answer_language": "en",
        },
    )
    assert quiz_resp.status_code == 200
    qset = quiz_resp.json()
    assert qset["provider"] == "granite"
    assert qset["model_id"] == "ibm/granite-4-h-small"
    assert qset["fallback_triggered"] is False
    assert len(qset["questions"]) == 3
    assert qset["questions"][0]["source_document_id"] == doc_id
    assert qset["questions"][0]["source_page"] in {1, 2}
    assert qset["questions"][0]["citations"]
    assert groq_called is False
    assert sarvam_called is False


def test_ibm_quota_exhausted_switches_automatically_to_groq_with_cooldown_and_grading(test_settings: Settings) -> None:
    app = create_app(settings=test_settings)
    granite = _ScriptedQuizGraniteClient(mode="token_quota_403")
    groq_calls = 0
    sarvam_called = False

    def groq_handler(request: httpx.Request) -> httpx.Response:
        nonlocal groq_calls
        groq_calls += 1
        assert request.method == "POST"
        assert str(request.url) == "https://api.groq.com/openai/v1/chat/completions"
        assert request.headers.get("authorization") == "Bearer gsk_test_secret_123"
        payload = json.loads(request.content.decode("utf-8"))
        assert payload["model"] == "openai/gpt-oss-120b"
        assert payload["max_completion_tokens"] <= 2000
        user_prompt = payload["messages"][-1]["content"]
        return httpx.Response(
            200,
            json={
                "model": "openai/gpt-oss-120b",
                "choices": [{"message": {"content": json.dumps(_valid_groq_quiz_json(user_prompt))}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 220, "completion_tokens": 310, "total_tokens": 530},
            },
        )

    def sarvam_handler(_req: httpx.Request) -> httpx.Response:
        nonlocal sarvam_called
        sarvam_called = True
        return httpx.Response(200, json={"translated_text": "nope"})

    app.dependency_overrides[get_embedding_provider] = DeterministicTestEmbeddingProvider
    app.dependency_overrides[get_translation_model] = lambda: granite
    app.dependency_overrides[get_groq_chat_client] = lambda: _groq_client_with_handler(test_settings, groq_handler)
    app.dependency_overrides[get_sarvam_translator] = lambda: SarvamTranslateClient(
        test_settings, http_client=httpx.Client(transport=httpx.MockTransport(sarvam_handler))
    )
    client = TestClient(app)

    up = client.post(
        "/api/v1/documents/upload",
        files={"file": ("attention.pdf", _build_multi_page_science_pdf(), "application/pdf")},
    )
    doc_id = up.json()["document_id"]

    # 1. Granite quota exhausted -> Groq generates validated structured quiz automatically
    q_resp = client.post(
        f"/api/v1/learning/documents/{doc_id}/quiz",
        json={
            "num_questions": 3,
            "question_types": ["mcq", "multiple_correct", "true_false"],
            "difficulty": "mixed",
        },
    )
    assert q_resp.status_code == 200
    quiz = q_resp.json()
    assert quiz["provider"] == "groq"
    assert quiz["model_id"] == "openai/gpt-oss-120b"
    assert quiz["fallback_triggered"] is True
    assert "IBM quota exhausted" in (quiz["fallback_reason"] or "")
    assert len(quiz["questions"]) == 3
    assert quiz["questions"][0]["source_page"] in {1, 2}
    assert quiz["questions"][1]["question_type"] == "multiple_correct"
    assert len(quiz["questions"][1]["correct_answers"]) == 2
    assert granite.calls == 1
    assert groq_calls == 1
    assert sarvam_called is False

    # 2. Quiz persistence & history retain provider attribution and page citations
    hist_resp = client.get(f"/api/v1/learning/documents/{doc_id}/quizzes")
    assert hist_resp.status_code == 200
    saved = hist_resp.json()["quizzes"][0]
    assert saved["provider"] == "groq"
    assert saved["fallback_triggered"] is True

    # 3. Grading & score calculation continue working across MCQ, multiple_correct, and true_false
    sub_resp = client.post(
        f"/api/v1/learning/documents/{doc_id}/quiz/{quiz['quiz_id']}/submit",
        json={
            "answers": {
                "q_1": "A) Attending to different representation subspaces jointly",
                "q_2": "A) Sinusoidal positional encodings, B) Residual connections with layer normalization",
                "q_3": "False",
            }
        },
    )
    assert sub_resp.status_code == 200
    att = sub_resp.json()
    assert att["score"] == 3
    assert att["total"] == 3
    assert att["percentage"] == 100.0

    # 4. Second quiz request during active cooldown goes directly to Groq without failing IBM again
    status_resp = client.get("/api/v1/learning/quiz/providers/status")
    assert status_resp.status_code == 200
    assert status_resp.json()["active_provider"] == "groq"

    q2_resp = client.post(
        f"/api/v1/learning/documents/{doc_id}/quiz",
        json={"num_questions": 2, "question_types": ["mcq", "true_false"]},
    )
    assert q2_resp.status_code == 200
    assert q2_resp.json()["provider"] == "groq"
    assert granite.calls == 1  # Zero repeated failed Granite requests during cooldown
    assert groq_calls == 2


@pytest.mark.parametrize(
    ("error_mode", "expected_http", "expected_code"),
    [
        ("auth_401", 401, "watsonx_auth_failed"),
        ("permission_403", 403, "watsonx_permission_denied"),
        ("malformed_400", 400, "watsonx_invalid_response"),
    ],
)
def test_non_quota_ibm_errors_never_trigger_groq_quiz_fallback(
    test_settings: Settings,
    error_mode: str,
    expected_http: int,
    expected_code: str,
) -> None:
    app = create_app(settings=test_settings)
    granite = _ScriptedQuizGraniteClient(mode=error_mode)
    groq_called = False

    def groq_handler(_req: httpx.Request) -> httpx.Response:
        nonlocal groq_called
        groq_called = True
        return httpx.Response(200, json={})

    app.dependency_overrides[get_embedding_provider] = DeterministicTestEmbeddingProvider
    app.dependency_overrides[get_translation_model] = lambda: granite
    app.dependency_overrides[get_groq_chat_client] = lambda: _groq_client_with_handler(test_settings, groq_handler)
    client = TestClient(app)

    up = client.post(
        "/api/v1/documents/upload",
        files={"file": ("attention.pdf", _build_multi_page_science_pdf(), "application/pdf")},
    )
    doc_id = up.json()["document_id"]

    resp = client.post(
        f"/api/v1/learning/documents/{doc_id}/quiz",
        json={"num_questions": 2},
    )
    assert resp.status_code == expected_http
    assert resp.json()["error_code"] == expected_code
    assert groq_called is False


def test_groq_malformed_json_triggers_single_repair_retry_and_rejects_ungrounded_or_both_failed(
    test_settings: Settings,
) -> None:
    app = create_app(settings=test_settings)
    granite = _ScriptedQuizGraniteClient(mode="token_quota_403")

    # Scenario A: 1st Groq reply is malformed JSON; 2nd (repair) call returns valid JSON -> succeeds!
    call_idx = 0

    def repair_handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_idx
        call_idx += 1
        payload = json.loads(request.content.decode("utf-8"))
        user_prompt = payload["messages"][-1]["content"]
        if call_idx == 1:
            return httpx.Response(
                200,
                json={"model": "openai/gpt-oss-120b", "choices": [{"message": {"content": "{not valid json"}, "finish_reason": "stop"}]},
            )
        # Note: repair prompt mentions validation errors; return valid grounded quiz JSON
        return httpx.Response(
            200,
            json={
                "model": "openai/gpt-oss-120b",
                "choices": [{"message": {"content": json.dumps(_valid_groq_quiz_json(user_prompt + " [C1]"))}, "finish_reason": "stop"}],
            },
        )

    app.dependency_overrides[get_embedding_provider] = DeterministicTestEmbeddingProvider
    app.dependency_overrides[get_translation_model] = lambda: granite
    app.dependency_overrides[get_groq_chat_client] = lambda: _groq_client_with_handler(test_settings, repair_handler)
    client = TestClient(app)

    up = client.post(
        "/api/v1/documents/upload",
        files={"file": ("attention.pdf", _build_multi_page_science_pdf(), "application/pdf")},
    )
    doc_id = up.json()["document_id"]

    repaired_resp = client.post(
        f"/api/v1/learning/documents/{doc_id}/quiz",
        json={"num_questions": 2, "question_types": ["mcq", "true_false"]},
    )
    assert repaired_resp.status_code == 200
    assert call_idx == 2  # Original + exactly 1 controlled repair call
    assert repaired_resp.json()["provider"] == "groq"

    # Scenario B: Both initial and repair calls return invalid ungrounded questions -> fails cleanly with 502 (no fake questions)
    def always_bad_handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": "openai/gpt-oss-120b",
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "questions": [
                                        {
                                            "question_type": "mcq",
                                            "question_text": "Hallucinated ungrounded question?",
                                            "options": ["A) X", "B) Y"],
                                            "correct_answer": "A) X",
                                            "explanation": "Invented.",
                                            "chunk_refs": ["C99"],
                                        }
                                    ]
                                }
                            )
                        },
                        "finish_reason": "stop",
                    }
                ],
            },
        )

    app.dependency_overrides[get_groq_chat_client] = lambda: _groq_client_with_handler(test_settings, always_bad_handler)
    bad_resp = client.post(
        f"/api/v1/learning/documents/{doc_id}/quiz",
        json={"num_questions": 2},
    )
    assert bad_resp.status_code == 502
    assert bad_resp.json()["error_code"] == "quiz_malformed_output"

    # Scenario C: Groq also returns 503 outage -> clear error reported, secret scrubbed
    def groq_outage_handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={"error": {"message": "Groq overloaded gsk_test_secret_123"}})

    app.dependency_overrides[get_groq_chat_client] = lambda: _groq_client_with_handler(test_settings, groq_outage_handler)
    fail_resp = client.post(
        f"/api/v1/learning/documents/{doc_id}/quiz",
        json={"num_questions": 2},
    )
    assert fail_resp.status_code == 502
    assert fail_resp.json()["error_code"] == "groq_outage"
    assert "gsk_test_secret_123" not in fail_resp.json()["message"]


@pytest.mark.skipif(
    os.getenv("MATLP_RUN_LIVE_QUIZ", "0") != "1",
    reason="Set MATLP_RUN_LIVE_QUIZ=1 to run live IBM Granite -> Groq quiz verification.",
)
def test_live_quiz_ibm_primary_and_groq_fallback(test_settings: Settings) -> None:
    live_settings = Settings()
    assert WatsonxConfig.from_settings(live_settings).is_configured(), "IBM watsonx.ai credentials missing"
    assert live_settings.groq_api_key is not None, "GROQ_API_KEY missing in backend .env"

    merged = test_settings.model_copy(
        update={
            "ibm_cloud_api_key": live_settings.ibm_cloud_api_key,
            "watsonx_project_id": live_settings.watsonx_project_id,
            "watsonx_url": live_settings.watsonx_url,
            "watsonx_model_id": live_settings.watsonx_model_id,
            "groq_api_key": live_settings.groq_api_key,
            "groq_chat_model": live_settings.groq_chat_model,
            "watsonx_max_retries": 0,
            "quiz_http_max_retries": 1,
        }
    )
    app = create_app(settings=merged)
    app.dependency_overrides[get_embedding_provider] = DeterministicTestEmbeddingProvider
    client = TestClient(app)

    up = client.post(
        "/api/v1/documents/upload",
        files={"file": ("live_attention.pdf", _build_multi_page_science_pdf(), "application/pdf")},
    )
    assert up.status_code == 201
    doc_id = up.json()["document_id"]

    resp = client.post(
        f"/api/v1/learning/documents/{doc_id}/quiz",
        json={
            "num_questions": 3,
            "question_types": ["mcq", "true_false", "short_answer"],
            "difficulty": "medium",
            "topic": "attention and positional encoding",
            "answer_language": "en",
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["provider"] in {"granite", "groq"}
    assert len(body["questions"]) >= 1
    assert all(q["source_page"] in {1, 2} for q in body["questions"])
    assert all(q["citations"] for q in body["questions"])

    # Also submit quiz attempt and verify grading + persistence end-to-end
    answers = {q["question_id"]: q["correct_answer"] for q in body["questions"]}
    sub = client.post(
        f"/api/v1/learning/documents/{doc_id}/quiz/{body['quiz_id']}/submit",
        json={"answers": answers},
    )
    assert sub.status_code == 200
    assert sub.json()["percentage"] == 100.0
    print(
        "LIVE_QUIZ_RESULT:",
        {
            "provider": body["provider"],
            "model_id": body["model_id"],
            "fallback_triggered": body["fallback_triggered"],
            "fallback_reason": body["fallback_reason"],
            "question_count": len(body["questions"]),
            "sample_question": {
                "type": body["questions"][0]["question_type"],
                "difficulty": body["questions"][0]["difficulty"],
                "question_text": body["questions"][0]["question_text"],
                "source_page": body["questions"][0]["source_page"],
                "source_section": body["questions"][0]["source_section"],
            },
            "score_percentage": sub.json()["percentage"],
        },
    )
