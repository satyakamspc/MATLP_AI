"""End-to-end integration tests for Phase 4 RAG + Learning Assistant APIs."""

import json
from typing import Any

import pymupdf
from fastapi.testclient import TestClient

from backend.api.dependencies import get_embedding_provider, get_translation_model
from backend.core.config import Settings
from backend.integrations.embeddings.sentence_transformer import DeterministicTestEmbeddingProvider
from backend.main import create_app
from backend.schemas.learning import LearningMode


class StubLearningGraniteModel:
    """Deterministic Granite test double supporting both translation and learning modes."""

    model_id = "stub/ibm-granite-learning-test"

    def __init__(self, *, configured: bool = True) -> None:
        self._configured = configured
        self.prompts_seen: list[str] = []

    def is_configured(self) -> bool:
        return self._configured

    def generate(self, prompt: str, *, parameters: dict[str, Any] | None = None) -> str:
        self.prompts_seen.append(prompt)
        if "ANSWERS_JSON:" in prompt:
            answers = json.loads(prompt.split("ANSWERS_JSON:", 1)[1].strip())
            return json.dumps(
                {
                    "evaluations": [
                        {
                            "question_id": item["question_id"],
                            "is_correct": True,
                            "feedback": "The response expresses the same entropy relation.",
                        }
                        for item in answers
                    ]
                }
            )
        if "TARGET SEGMENT TO TRANSLATE:" in prompt:
            return json.dumps({"translated_text": "ऊष्मागतिकी में एन्ट्रॉपी अव्यवस्था को मापती है।"}, ensure_ascii=False)

        if "NO RETRIEVED EVIDENCE." in prompt:
            return json.dumps(
                {
                    "answer": "The uploaded document does not contain information about this topic.",
                    "insufficient_evidence": True,
                    "document_grounded_claims": [],
                    "general_context_notes": [],
                }
            )

        if "Learning Mode: quiz" in prompt:
            return json.dumps(
                {
                    "answer": "Here is a 2-question quiz grounded in your document.",
                    "insufficient_evidence": False,
                    "questions": [
                        {
                            "question_type": "mcq",
                            "prompt": "What does entropy measure according to the notes?",
                            "options": ["A) Microscopic disorder", "B) Mass", "C) Velocity", "D) Voltage"],
                            "correct_answer": "A) Microscopic disorder",
                            "explanation": "The document states entropy measures microscopic disorder.",
                            "chunk_refs": ["C1"],
                        },
                        {
                            "question_type": "short_answer",
                            "prompt": "Write the differential entropy relation.",
                            "options": [],
                            "correct_answer": "dS = dQ / T",
                            "explanation": "Reversible heat transfer divided by temperature.",
                            "chunk_refs": ["C1"],
                        },
                    ],
                    "document_grounded_claims": [
                        {"claim": "Entropy measures microscopic disorder.", "chunk_refs": ["C1"]}
                    ],
                    "general_context_notes": [],
                }
            )

        if "Learning Mode: analogy" in prompt:
            return json.dumps(
                {
                    "answer": "Think of entropy like a neat desk becoming messy over time.",
                    "insufficient_evidence": False,
                    "document_grounded_claims": [
                        {"claim": "Entropy measures microscopic disorder.", "chunk_refs": ["C1"]}
                    ],
                    "general_context_notes": ["Everyday macro-disorder illustrates microstate multiplicity."],
                    "analogy_limitations": "A messy desk does not capture quantized microstates or thermal equilibrium.",
                }
            )

        return json.dumps(
            {
                "answer": "Based on the document, entropy measures microscopic disorder and satisfies dS = dQ / T.",
                "insufficient_evidence": False,
                "document_grounded_claims": [
                    {"claim": "Entropy measures microscopic disorder.", "chunk_refs": ["C1"]}
                ],
                "general_context_notes": ["This connects directly to the Second Law of Thermodynamics."],
                "explicit_prerequisites": ["Reversible heat transfer"],
                "inferred_prerequisites": ["Basic calculus"],
            },
            ensure_ascii=False,
        )


def _build_thermo_pdf() -> bytes:
    doc = pymupdf.open()
    doc.set_metadata({"title": "Thermodynamics Lecture 2"})
    page = doc.new_page()
    page.insert_text((72, 70), "1. Entropy and Reversible Heat", fontsize=16, fontname="helv")
    page.insert_text(
        (72, 110),
        "Entropy measures microscopic disorder in thermodynamic systems. "
        "Reversible heat transfer changes entropy according to the fundamental equation.",
        fontsize=11,
        fontname="helv",
    )
    page.insert_text((90, 165), "dS = dQ / T  (1)", fontsize=12, fontname="helv")
    data = doc.tobytes()
    doc.close()
    return data


def test_end_to_end_multilingual_rag_and_learning_assistant(test_settings: Settings) -> None:
    stub_llm = StubLearningGraniteModel(configured=True)
    app = create_app(settings=test_settings)
    app.dependency_overrides[get_translation_model] = lambda: stub_llm
    app.dependency_overrides[get_embedding_provider] = lambda: DeterministicTestEmbeddingProvider()
    client = TestClient(app)

    alice = {"X-User-Id": "alice"}
    bob = {"X-User-Id": "bob"}

    # 1. Upload PDF as Alice & translate one block into Hindi
    up = client.post(
        "/api/v1/documents/upload",
        headers=alice,
        files={"file": ("thermo2.pdf", _build_thermo_pdf(), "application/pdf")},
    )
    assert up.status_code == 201
    doc_id = up.json()["document_id"]
    para_id = next(
        b["block_id"]
        for b in up.json()["document"]["pages"][0]["blocks"]
        if "microscopic disorder" in (b.get("content") or "")
    )
    tx_resp = client.post(
        f"/api/v1/translation/documents/{doc_id}/blocks/{para_id}",
        headers=alice,
        json={"target_language": "hi", "source_language": "en", "subject": "physics"},
    )
    assert tx_resp.status_code == 200

    # 2. Index document for RAG (includes original + translated Hindi chunks)
    idx_resp = client.post(f"/api/v1/rag/documents/{doc_id}/index", headers=alice, json={})
    assert idx_resp.status_code == 200
    idx_body = idx_resp.json()
    assert idx_body["record"]["status"] == "completed"
    assert "en" in idx_body["record"]["languages_indexed"]
    assert "hi" in idx_body["record"]["languages_indexed"]

    # 3. Cross-lingual RAG search: Hindi question retrieves English & Hindi chunks
    search_resp = client.post(
        "/api/v1/rag/search",
        headers=alice,
        json={"query": "एन्ट्रॉपी क्या है?", "document_id": doc_id, "top_k": 4, "min_score": 0.05},
    )
    assert search_resp.status_code == 200
    search_data = search_resp.json()
    assert search_data["detected_question_language"] == "hi"
    assert search_data["total_hits"] >= 1
    assert search_data["results"][0]["source_reference"]["page_number"] == 1

    # Bob is blocked from Alice's RAG index & search
    assert client.get(f"/api/v1/rag/documents/{doc_id}/status", headers=bob).status_code == 403
    assert client.post(
        "/api/v1/rag/search",
        headers=bob,
        json={"query": "entropy", "document_id": doc_id},
    ).status_code == 403

    # 4. Create Learning Conversation & ask a question with citations
    conv_resp = client.post(
        "/api/v1/learning/conversations",
        headers=alice,
        json={"document_id": doc_id, "preferred_answer_language": "en"},
    )
    assert conv_resp.status_code == 201
    conv_id = conv_resp.json()["conversation_id"]

    msg_resp = client.post(
        f"/api/v1/learning/conversations/{conv_id}/messages",
        headers=alice,
        json={"question": "What does entropy measure and what is its equation?", "learning_mode": LearningMode.EXPLAIN.value},
    )
    assert msg_resp.status_code == 200
    msg_data = msg_resp.json()
    assert msg_data["insufficient_evidence"] is False
    assert len(msg_data["citations"]) >= 1
    assert msg_data["citations"][0]["page_number"] == 1
    assert msg_data["citations"][0]["block_id"]

    # Bob cannot access Alice's conversation
    assert client.get(f"/api/v1/learning/conversations/{conv_id}", headers=bob).status_code == 403

    # 5. Analogy mode returns analogy_limitations
    analogy_resp = client.post(
        f"/api/v1/learning/documents/{doc_id}/explain",
        headers=alice,
        json={"selected_text": "Entropy measures microscopic disorder", "mode": LearningMode.ANALOGY.value},
    )
    assert analogy_resp.status_code == 200
    assert analogy_resp.json()["analogy_limitations"] is not None

    # 6. Summarize & Compare endpoints
    sum_resp = client.post(
        f"/api/v1/learning/documents/{doc_id}/summarize",
        headers=alice,
        json={"answer_language": "en"},
    )
    assert sum_resp.status_code == 200
    cmp_resp = client.post(
        f"/api/v1/learning/documents/{doc_id}/compare",
        headers=alice,
        json={"concept_a": "entropy", "concept_b": "heat transfer"},
    )
    assert cmp_resp.status_code == 200

    # 7. Quiz generation and answer submission
    quiz_resp = client.post(
        f"/api/v1/learning/documents/{doc_id}/quiz",
        headers=alice,
        json={"num_questions": 2, "topic": "entropy"},
    )
    assert quiz_resp.status_code == 200
    quiz = quiz_resp.json()
    assert len(quiz["questions"]) == 2
    quiz_id = quiz["quiz_id"]

    sub_resp = client.post(
        f"/api/v1/learning/documents/{doc_id}/quiz/{quiz_id}/submit",
        headers=alice,
        json={"answers": {"q_1": "A", "q_2": "dS = dQ / T"}},
    )
    assert sub_resp.status_code == 200
    attempt = sub_resp.json()
    assert attempt["score"] == 2
    assert attempt["percentage"] == 100.0
    short_answer_feedback = next(item for item in attempt["feedback"] if item["question_id"] == "q_2")
    assert short_answer_feedback["evaluation_provider"] == "granite"
    assert short_answer_feedback["evaluation_model_id"] == stub_llm.model_id
    assert "same entropy relation" in short_answer_feedback["explanation"]

    # 8. Diagnostics & deletion
    diag_resp = client.get(f"/api/v1/rag/documents/{doc_id}/diagnostics", headers=alice)
    assert diag_resp.status_code == 200
    assert diag_resp.json()["stored_chunk_count"] >= 2

    del_idx = client.delete(f"/api/v1/rag/documents/{doc_id}", headers=alice)
    assert del_idx.status_code == 200
    assert del_idx.json()["deleted"] is True


def test_learning_assistant_reports_missing_granite_credentials(test_settings: Settings) -> None:
    app = create_app(settings=test_settings)
    app.dependency_overrides[get_embedding_provider] = lambda: DeterministicTestEmbeddingProvider()
    client = TestClient(app)

    up = client.post(
        "/api/v1/documents/upload",
        files={"file": ("thermo2.pdf", _build_thermo_pdf(), "application/pdf")},
    )
    doc_id = up.json()["document_id"]
    conv = client.post("/api/v1/learning/conversations", json={"document_id": doc_id}).json()

    resp = client.post(
        f"/api/v1/learning/conversations/{conv['conversation_id']}/messages",
        json={"question": "Explain entropy"},
    )
    assert resp.status_code == 503
    assert resp.json()["error_code"] == "watsonx_not_configured"
