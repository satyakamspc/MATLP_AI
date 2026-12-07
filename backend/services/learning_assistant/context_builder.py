"""Bounded pedagogical context assembly combining RAG hits, hierarchy, glossary, and memory."""

from dataclasses import dataclass, field

from backend.schemas.common import BlockType
from backend.schemas.document import Document
from backend.schemas.glossary import GlossaryEntry
from backend.schemas.learning import (
    ChatMessage,
    ExternalResourceSnippet,
    LearningMode,
)
from backend.schemas.rag import RetrievalResultItem
from backend.services.translation.glossary_service import GlossaryService


@dataclass(frozen=True)
class LearningContext:
    """Structured bounded context passed to LearningPromptBuilder."""

    question: str
    learning_mode: LearningMode
    question_language: str
    answer_language: str
    document_title: str | None
    subject: str
    retrieved_chunks: list[RetrievalResultItem] = field(default_factory=list)
    chunk_tag_map: dict[str, RetrievalResultItem] = field(default_factory=dict)
    section_hierarchy: list[str] = field(default_factory=list)
    glossary_entries: list[GlossaryEntry] = field(default_factory=list)
    related_equations: list[str] = field(default_factory=list)
    recent_messages: list[ChatMessage] = field(default_factory=list)
    conversation_summary: str | None = None
    external_resources: list[ExternalResourceSnippet] = field(default_factory=list)


class LearningContextBuilder:
    """Assembles bounded context prioritizing retrieved document evidence over history."""

    def __init__(self, *, max_context_chars: int = 6000) -> None:
        self.max_context_chars = max(1000, max_context_chars)

    def build(
        self,
        *,
        question: str,
        learning_mode: LearningMode,
        question_language: str,
        answer_language: str,
        documents: list[Document],
        retrieved_chunks: list[RetrievalResultItem],
        glossary_service: GlossaryService,
        subject: str = "general",
        recent_messages: list[ChatMessage] | None = None,
        conversation_summary: str | None = None,
        external_resources: list[ExternalResourceSnippet] | None = None,
        owner_id: str | None = None,
    ) -> LearningContext:
        """Assemble bounded context prioritizing document chunks, equations, and glossary."""
        budget_left = self.max_context_chars

        # 1. Retrieved chunks get primary budget (at least 65% of budget)
        chunk_budget = int(self.max_context_chars * 0.65)
        kept_chunks: list[RetrievalResultItem] = []
        tag_map: dict[str, RetrievalResultItem] = {}
        used_chunk_chars = 0

        for idx, hit in enumerate(retrieved_chunks, start=1):
            tag = f"C{idx}"
            if used_chunk_chars + len(hit.text) > chunk_budget and kept_chunks:
                break
            kept_chunks.append(hit)
            tag_map[tag] = hit
            used_chunk_chars += len(hit.text)
        budget_left -= used_chunk_chars

        # 2. Section hierarchy & related equations from pages referenced by retrieved chunks
        doc_by_id = {d.document_id: d for d in documents}
        section_hierarchy: list[str] = []
        related_equations: list[str] = []
        seen_eqs: set[str] = set()

        for hit in kept_chunks:
            if hit.section_path:
                path_str = " > ".join(hit.section_path)
                if path_str not in section_hierarchy:
                    section_hierarchy.append(path_str)
            doc = doc_by_id.get(hit.source_document_id)
            if doc is not None:
                for page in doc.pages:
                    if page.page_number != hit.page_number:
                        continue
                    for blk in page.blocks:
                        if blk.block_type == BlockType.EQUATION and blk.content:
                            eq_txt = " ".join(blk.content.split())
                            if eq_txt not in seen_eqs and len(related_equations) < 4:
                                seen_eqs.add(eq_txt)
                                related_equations.append(eq_txt)

        # 3. Relevant glossary entries
        combined_probe = question + " " + " ".join(c.text[:250] for c in kept_chunks[:3])
        glossary_entries, _ = glossary_service.lookup_relevant_entries(
            text=combined_probe,
            source_language="auto",
            target_language=answer_language,
            subject=subject,
            owner_id=owner_id,
        )
        glossary_entries = glossary_entries[:8]

        # 4. Bounded recent conversation history (never displacing document chunks)
        bounded_msgs: list[ChatMessage] = []
        history_budget = min(max(300, budget_left // 2), 1400)
        used_hist = 0
        for msg in reversed(recent_messages or []):
            clipped_len = min(len(msg.content), 320)
            if used_hist + clipped_len > history_budget and bounded_msgs:
                break
            bounded_msgs.insert(0, msg)
            used_hist += clipped_len

        primary_doc = documents[0] if documents else None
        return LearningContext(
            question=question,
            learning_mode=learning_mode,
            question_language=question_language,
            answer_language=answer_language,
            document_title=(primary_doc.title or primary_doc.filename) if primary_doc else None,
            subject=subject,
            retrieved_chunks=kept_chunks,
            chunk_tag_map=tag_map,
            section_hierarchy=section_hierarchy[:6],
            glossary_entries=glossary_entries,
            related_equations=related_equations,
            recent_messages=bounded_msgs,
            conversation_summary=conversation_summary[:400] if conversation_summary else None,
            external_resources=list(external_resources or []),
        )
