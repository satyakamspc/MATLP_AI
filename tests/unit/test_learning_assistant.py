"""Unit tests for Module 6 CitationVerifier, ConversationMemoryManager, and ContextBuilder."""

import json

from backend.schemas.document import SourceReference
from backend.schemas.learning import ChatMessage, LearningConversation, LearningMode
from backend.schemas.rag import ContentProvenance, RetrievalResultItem
from backend.integrations.watsonx.exceptions import WatsonxQuotaExhaustedError
from backend.services.learning_assistant.citation_verifier import CitationVerifier
from backend.services.learning_assistant.context_builder import LearningContextBuilder
from backend.services.learning_assistant.memory import ConversationMemoryManager
from backend.services.learning_assistant.service import LearningAssistantService
from backend.services.ai import AIRequestOrchestrator, FeatureProviderRegistry, ProviderTextOutput
from backend.services.translation.glossary_service import GlossaryService
from backend.storage.local import LocalFilesystemStorage


def test_short_answer_evaluation_uses_granite_then_groq_fallback() -> None:
    class GraniteStub:
        model_id = "ibm/granite-4-h-small"

        def is_configured(self) -> bool:
            return True

        def generate_text(self, *_args, **_kwargs):
            raise WatsonxQuotaExhaustedError("token_quota_reached")

    class GroqStub:
        model_id = "openai/gpt-oss-120b"

        def is_configured(self) -> bool:
            return True

        def generate_text(self, prompt: str, **_kwargs):
            payload = json.loads(prompt.split("ANSWERS_JSON:", 1)[1].strip())
            return ProviderTextOutput(
                provider="groq",
                model_id=self.model_id,
                text=json.dumps({
                    "evaluations": [
                        {
                            "question_id": item["question_id"],
                            "is_correct": True,
                            "feedback": "Correct: the central idea matches.",
                        }
                        for item in payload
                    ]
                }),
            )

    spec = FeatureProviderRegistry.get("answer_evaluation")
    assert spec is not None
    assert (spec.primary_provider, spec.fallback_provider, spec.supports_fallback) == ("granite", "groq_llm", True)

    service = object.__new__(LearningAssistantService)
    service.ai_orchestrator = AIRequestOrchestrator(
        granite_provider=GraniteStub(),
        groq_provider=GroqStub(),
    )
    evaluated = service._evaluate_short_answers(
        [{
            "question_id": "q_1",
            "question": "What does entropy measure?",
            "student_answer": "Microscopic disorder",
            "reference_answer": "Microscopic disorder in a system",
            "reference_explanation": "Entropy quantifies the number of accessible microstates.",
        }]
    )
    assert evaluated["q_1"]["is_correct"] is True
    assert evaluated["q_1"]["provider"] == "groq"
    assert evaluated["q_1"]["model_id"] == "openai/gpt-oss-120b"


def _make_hit(idx: int, text: str) -> RetrievalResultItem:
    return RetrievalResultItem(
        chunk_id=f"doc_1_chk_{idx}",
        text=text,
        relevance_score=0.9,
        semantic_score=0.9,
        keyword_score=0.8,
        source_document_id="doc_1",
        source_block_id=f"doc_1_p0001_b000{idx}",
        page_number=1,
        section_title="1. Introduction",
        section_path=["1. Introduction"],
        content_language="en",
        original_language="en",
        provenance=ContentProvenance.ORIGINAL,
        source_reference=SourceReference(
            document_id="doc_1",
            page_id="doc_1_p0001",
            page_number=1,
            block_id=f"doc_1_p0001_b000{idx}",
            excerpt=text[:100],
        ),
    )


def test_citation_verifier_drops_hallucinated_refs_and_attaches_real_citations() -> None:
    verifier = CitationVerifier()
    tag_map = {"C1": _make_hit(1, "Entropy increases in isolated systems.")}

    raw = """{
      "answer": "Entropy increases in isolated systems.",
      "insufficient_evidence": false,
      "document_grounded_claims": [
        {"claim": "Isolated systems gain entropy.", "chunk_refs": ["C1", "C99"]}
      ],
      "general_context_notes": ["This is the Second Law of Thermodynamics."]
    }"""

    verified = verifier.parse_and_verify(raw_output=raw, chunk_tag_map=tag_map)
    assert len(verified.citations) == 1
    assert verified.citations[0].block_id == "doc_1_p0001_b0001"
    assert verified.citations[0].page_number == 1
    assert any("discarded_unverifiable_chunk_refs:C99" in lim for lim in verified.limitations)


def test_conversation_memory_window_and_context_budget(
    test_settings,
    tmp_storage: LocalFilesystemStorage,
) -> None:
    mem = ConversationMemoryManager(window_size=4)
    conv = LearningConversation(
        conversation_id="conv_1",
        user_id="alice",
        document_id="doc_1",
        document_ids=["doc_1"],
        title="Study",
    )
    for i in range(6):
        conv.messages.append(
            ChatMessage(
                message_id=f"m_{i}",
                conversation_id="conv_1",
                role="user" if i % 2 == 0 else "assistant",
                content=f"Turn {i} message about entropy.",
                learning_mode=LearningMode.EXPLAIN,
            )
        )

    mem.refresh_summary_if_needed(conv)
    window = mem.get_recent_window(conv)
    assert len(window) == 4
    assert conv.summary_memory is not None
    assert "Turn 0" in conv.summary_memory

    # Context builder prioritizes retrieved document chunks over history
    ctx_builder = LearningContextBuilder(max_context_chars=1000)
    ctx = ctx_builder.build(
        question="What is entropy?",
        learning_mode=LearningMode.EXPLAIN,
        question_language="en",
        answer_language="en",
        documents=[],
        retrieved_chunks=[_make_hit(1, "Entropy measures disorder in a system.")],
        glossary_service=GlossaryService(storage=tmp_storage, settings=test_settings),
        recent_messages=window,
        conversation_summary=conv.summary_memory,
    )
    assert len(ctx.retrieved_chunks) == 1
    assert "C1" in ctx.chunk_tag_map
