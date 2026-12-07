"""Repositories for RAG Index Metadata, Conversations, Messages, Quizzes, and Attempts."""

from typing import Any
from uuid import uuid4

from sqlalchemy import delete, select
from sqlalchemy.orm import Session, selectinload

from backend.models.rag_learning import (
    ConversationMessageModel,
    ConversationModel,
    QuizAttemptModel,
    QuizModel,
    RagChunkRefModel,
    RagIndexModel,
)
from backend.schemas.learning import ChatMessage, ConversationSummary, LearningConversation, LearningMode, QuizAttempt, QuizSet
from backend.schemas.rag import DocumentIndexRecord, RagChunk


class RagMetadataRepository:
    """Persists RAG index status, versions, and chunk provenance pointers in PostgreSQL."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def get_index_record(self, document_id: str, owner_scope: str) -> DocumentIndexRecord | None:
        stmt = select(RagIndexModel).where(
            RagIndexModel.document_id == document_id,
            RagIndexModel.owner_scope == owner_scope,
        )
        row = self.session.execute(stmt).scalar_one_or_none()
        return DocumentIndexRecord.model_validate(row.record_payload_json) if row is not None else None

    def save_index_and_chunks(
        self,
        record: DocumentIndexRecord,
        *,
        chunks: list[RagChunk] | None = None,
    ) -> DocumentIndexRecord:
        owner_scope = record.owner_id or "anonymous"
        stmt = select(RagIndexModel).where(
            RagIndexModel.document_id == record.document_id,
            RagIndexModel.owner_scope == owner_scope,
        )
        row = self.session.execute(stmt).scalar_one_or_none()
        if row is None:
            row = RagIndexModel(
                id=f"ridx_{uuid4().hex[:12]}",
                document_id=record.document_id,
                owner_id=record.owner_id,
                owner_scope=owner_scope,
                embedding_model=record.embedding_model,
            )
            self.session.add(row)

        row.owner_id = record.owner_id
        row.status = record.status.value
        row.index_version = str(record.index_version)
        row.embedding_model = record.embedding_model
        row.chunk_max_chars = record.chunk_max_chars
        row.chunk_overlap_chars = record.chunk_overlap_chars
        row.total_chunks = record.chunk_count
        row.content_fingerprint = record.source_fingerprint
        row.needs_reindex = record.status.value == "needs_reindex"
        row.error_message = record.error_message
        row.record_payload_json = record.model_dump(mode="json")
        row.indexed_at = record.last_indexed_at
        row.updated_at = record.updated_at
        self.session.flush()

        if chunks is not None:
            self.session.execute(
                delete(RagChunkRefModel).where(RagChunkRefModel.rag_index_id == row.id)
            )
            for ch in chunks:
                ch_owner = ch.owner_id or owner_scope
                self.session.add(
                    RagChunkRefModel(
                        id=ch.chunk_id,
                        rag_index_id=row.id,
                        document_id=ch.document_id,
                        owner_scope=ch_owner,
                        source_block_id=ch.source_block_id,
                        page_number=ch.page_number,
                        content_language=ch.content_language,
                        provenance=ch.provenance.value,
                        chunk_payload_json=ch.model_dump(mode="json"),
                    )
                )
            self.session.flush()
        return record

    def list_chunks(self, document_id: str, owner_scope: str) -> list[RagChunk]:
        stmt = (
            select(RagChunkRefModel)
            .where(
                RagChunkRefModel.document_id == document_id,
                RagChunkRefModel.owner_scope == owner_scope,
            )
            .order_by(RagChunkRefModel.page_number.asc(), RagChunkRefModel.id.asc())
        )
        return [
            RagChunk.model_validate(r.chunk_payload_json)
            for r in self.session.execute(stmt).scalars().all()
        ]

    def delete_for_document(self, document_id: str, owner_scope: str) -> int:
        stmt = delete(RagIndexModel).where(
            RagIndexModel.document_id == document_id,
            RagIndexModel.owner_scope == owner_scope,
        )
        res = self.session.execute(stmt)
        self.session.flush()
        return int(res.rowcount or 0)


class LearningRepository:
    """Persists Conversations, Messages, Quizzes, and QuizAttempts."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def get_conversation(self, conversation_id: str) -> LearningConversation | None:
        stmt = (
            select(ConversationModel)
            .where(ConversationModel.id == conversation_id)
            .options(selectinload(ConversationModel.messages))
        )
        row = self.session.execute(stmt).scalar_one_or_none()
        return self._conv_to_schema(row) if row is not None else None

    def list_conversations(self, *, user_id: str | None) -> list[ConversationSummary]:
        stmt = select(ConversationModel).order_by(ConversationModel.updated_at.desc())
        if user_id is None:
            stmt = stmt.where(ConversationModel.user_id.is_(None))
        else:
            stmt = stmt.where(ConversationModel.user_id == user_id)
        stmt = stmt.options(selectinload(ConversationModel.messages))
        rows = self.session.execute(stmt).scalars().all()
        return [
            ConversationSummary(
                conversation_id=r.id,
                document_id=r.document_id,
                title=r.title,
                learning_mode=LearningMode(r.learning_mode),
                preferred_answer_language=r.preferred_answer_language,
                message_count=len(r.messages),
                created_at=r.created_at,
                updated_at=r.updated_at,
            )
            for r in rows
        ]

    def save_conversation(self, conv: LearningConversation) -> LearningConversation:
        row = self.session.get(ConversationModel, conv.conversation_id)
        if row is None:
            row = ConversationModel(id=conv.conversation_id, created_at=conv.created_at)
            self.session.add(row)
        row.user_id = conv.user_id
        row.document_id = conv.document_id
        row.document_ids_json = list(conv.document_ids)
        row.title = conv.title
        row.learning_mode = conv.learning_mode.value
        row.preferred_answer_language = conv.preferred_answer_language
        row.summary_memory = conv.summary_memory
        row.pinned_definitions_json = list(conv.pinned_definitions)
        row.updated_at = conv.updated_at
        self.session.flush()

        existing_msg_ids = {
            m_id
            for (m_id,) in self.session.execute(
                select(ConversationMessageModel.id).where(
                    ConversationMessageModel.conversation_id == conv.conversation_id
                )
            ).all()
        }
        for msg in conv.messages:
            if msg.message_id in existing_msg_ids:
                continue
            tok_payload = dict(msg.token_usage or {})
            if msg.provider is not None:
                tok_payload["provider"] = msg.provider
            if msg.fallback_triggered:
                tok_payload["fallback_triggered"] = True
            if msg.fallback_reason:
                tok_payload["fallback_reason"] = msg.fallback_reason
            self.session.add(
                ConversationMessageModel(
                    id=msg.message_id,
                    conversation_id=conv.conversation_id,
                    role=msg.role,
                    content=msg.content,
                    learning_mode=msg.learning_mode.value,
                    question_language=msg.question_language,
                    answer_language=msg.answer_language,
                    retrieved_chunk_ids_json=list(msg.retrieved_chunk_ids),
                    citations_json=[c.model_dump(mode="json") for c in msg.citations],
                    claims_json=list(msg.document_grounded_claims),
                    general_notes_json=list(msg.general_context_notes),
                    external_resources_json=[e.model_dump(mode="json") for e in msg.external_resources],
                    insufficient_evidence=msg.insufficient_evidence,
                    limitations_json=list(msg.limitations),
                    model_id=msg.model_id,
                    token_usage_json=tok_payload,
                    created_at=msg.created_at,
                )
            )
        self.session.flush()
        return conv

    def delete_conversation(self, conversation_id: str) -> bool:
        row = self.session.get(ConversationModel, conversation_id)
        if row is None:
            return False
        self.session.delete(row)
        self.session.flush()
        return True

    @staticmethod
    def _serialize_quiz_payload(quiz: QuizSet) -> list[dict[str, Any]]:
        meta = {
            "_quiz_meta": True,
            "topic": quiz.topic,
            "difficulty": quiz.difficulty,
            "requested_num_questions": quiz.requested_num_questions,
            "provider": quiz.provider,
            "model_id": quiz.model_id,
            "fallback_triggered": quiz.fallback_triggered,
            "fallback_reason": quiz.fallback_reason,
            "insufficient_evidence": quiz.insufficient_evidence,
            "sufficiency_note": quiz.sufficiency_note,
        }
        return [meta, *[q.model_dump(mode="json") for q in quiz.questions]]

    @staticmethod
    def _hydrate_quiz(row: QuizModel) -> QuizSet:
        raw_items = list(row.questions_json or [])
        meta: dict[str, Any] = {}
        questions: list[dict[str, Any]] = []
        for item in raw_items:
            if isinstance(item, dict) and item.get("_quiz_meta"):
                meta = item
            elif isinstance(item, dict):
                questions.append(item)
        return QuizSet(
            quiz_id=row.id,
            document_id=row.document_id,
            owner_id=row.owner_id,
            section_id=row.section_id,
            topic=meta.get("topic"),
            difficulty=str(meta.get("difficulty") or "mixed"),
            answer_language=row.answer_language,
            requested_num_questions=meta.get("requested_num_questions"),
            provider=meta.get("provider"),
            model_id=meta.get("model_id"),
            fallback_triggered=bool(meta.get("fallback_triggered", False)),
            fallback_reason=meta.get("fallback_reason"),
            insufficient_evidence=bool(meta.get("insufficient_evidence", False)),
            sufficiency_note=meta.get("sufficiency_note"),
            questions=questions,
            created_at=row.created_at,
        )

    def save_quiz(self, quiz: QuizSet) -> QuizSet:
        row = self.session.get(QuizModel, quiz.quiz_id)
        if row is None:
            row = QuizModel(
                id=quiz.quiz_id,
                document_id=quiz.document_id,
                owner_id=quiz.owner_id,
                section_id=quiz.section_id,
                answer_language=quiz.answer_language,
                questions_json=self._serialize_quiz_payload(quiz),
                created_at=quiz.created_at,
            )
            self.session.add(row)
            self.session.flush()
        return quiz

    def get_quiz(self, quiz_id: str) -> QuizSet | None:
        row = self.session.get(QuizModel, quiz_id)
        if row is None:
            return None
        return self._hydrate_quiz(row)

    def list_quizzes(self, document_id: str, *, owner_id: str | None = None) -> list[QuizSet]:
        stmt = (
            select(QuizModel)
            .where(QuizModel.document_id == document_id)
            .order_by(QuizModel.created_at.desc())
        )
        if owner_id is None:
            stmt = stmt.where(QuizModel.owner_id.is_(None))
        else:
            stmt = stmt.where(QuizModel.owner_id == owner_id)
        return [self._hydrate_quiz(r) for r in self.session.execute(stmt).scalars().all()]

    def add_quiz_attempt(self, attempt: QuizAttempt) -> QuizAttempt:
        self.session.add(
            QuizAttemptModel(
                id=attempt.attempt_id,
                quiz_id=attempt.quiz_id,
                document_id=attempt.document_id,
                user_id=attempt.user_id,
                score=attempt.score,
                total=attempt.total,
                percentage=attempt.percentage,
                feedback_json=[f.model_dump(mode="json") for f in attempt.feedback],
                created_at=attempt.submitted_at,
            )
        )
        self.session.flush()
        return attempt

    def list_quiz_attempts(self, quiz_id: str, *, user_id: str | None) -> list[QuizAttempt]:
        stmt = (
            select(QuizAttemptModel)
            .where(QuizAttemptModel.quiz_id == quiz_id)
            .order_by(QuizAttemptModel.created_at.asc())
        )
        if user_id is None:
            stmt = stmt.where(QuizAttemptModel.user_id.is_(None))
        else:
            stmt = stmt.where(QuizAttemptModel.user_id == user_id)
        return [
            QuizAttempt(
                attempt_id=r.id,
                quiz_id=r.quiz_id,
                document_id=r.document_id,
                user_id=r.user_id,
                score=r.score,
                total=r.total,
                percentage=r.percentage,
                feedback=list(r.feedback_json or []),
                submitted_at=r.created_at,
            )
            for r in self.session.execute(stmt).scalars().all()
        ]

    @staticmethod
    def _conv_to_schema(row: ConversationModel) -> LearningConversation:
        messages = []
        for m in row.messages:
            tok = dict(m.token_usage_json or {})
            provider = tok.get("provider")
            if not provider and m.model_id:
                low_mid = m.model_id.lower()
                if "gpt-oss" in low_mid or "qwen" in low_mid or "groq" in low_mid:
                    provider = "groq"
                elif "granite" in low_mid or "ibm" in low_mid:
                    provider = "granite"
            messages.append(
                ChatMessage(
                    message_id=m.id,
                    conversation_id=m.conversation_id,
                    role=m.role,
                    content=m.content,
                    learning_mode=LearningMode(m.learning_mode),
                    question_language=m.question_language,
                    answer_language=m.answer_language,
                    retrieved_chunk_ids=list(m.retrieved_chunk_ids_json or []),
                    citations=list(m.citations_json or []),
                    document_grounded_claims=list(m.claims_json or []),
                    general_context_notes=list(m.general_notes_json or []),
                    external_resources=list(m.external_resources_json or []),
                    insufficient_evidence=m.insufficient_evidence,
                    limitations=list(m.limitations_json or []),
                    provider=provider,
                    model_id=m.model_id,
                    fallback_triggered=bool(tok.get("fallback_triggered", False)),
                    fallback_reason=tok.get("fallback_reason"),
                    token_usage=tok,
                    created_at=m.created_at,
                )
            )
        return LearningConversation(
            conversation_id=row.id,
            user_id=row.user_id,
            document_id=row.document_id,
            document_ids=list(row.document_ids_json or []),
            title=row.title,
            learning_mode=LearningMode(row.learning_mode),
            preferred_answer_language=row.preferred_answer_language,
            messages=messages,
            summary_memory=row.summary_memory,
            pinned_definitions=list(row.pinned_definitions_json or []),
            created_at=row.created_at,
            updated_at=row.updated_at,
        )
