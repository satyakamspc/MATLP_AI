"""SQLAlchemy 2.x ORM models for RAG Index Metadata, Conversations, Messages, Quizzes, and Attempts."""

from datetime import datetime
from typing import Any

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.db.base import Base, utc_now


class RagIndexModel(Base):
    """Persistent ChromaDB indexing metadata and version state (vectors remain in ChromaDB)."""

    __tablename__ = "rag_indexes"
    __table_args__ = (UniqueConstraint("document_id", "owner_scope", name="uq_rag_doc_owner"),)

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    document_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("documents.id", ondelete="CASCADE"), nullable=False, index=True
    )
    owner_id: Mapped[str | None] = mapped_column(
        String(64), ForeignKey("users.id", ondelete="CASCADE"), nullable=True, index=True
    )
    owner_scope: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    status: Mapped[str] = mapped_column(String(32), default="pending", nullable=False)
    index_version: Mapped[str] = mapped_column(String(64), default="idx_v1", nullable=False)
    embedding_model: Mapped[str] = mapped_column(String(255), nullable=False)
    embedding_version: Mapped[str] = mapped_column(String(64), default="1", nullable=False)
    chunk_max_chars: Mapped[int] = mapped_column(Integer, default=900, nullable=False)
    chunk_overlap_chars: Mapped[int] = mapped_column(Integer, default=150, nullable=False)
    total_chunks: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    content_fingerprint: Mapped[str] = mapped_column(String(128), default="", nullable=False)
    needs_reindex: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    record_payload_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    indexed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, onupdate=utc_now, nullable=False
    )

    chunk_refs: Mapped[list["RagChunkRefModel"]] = relationship(
        back_populates="rag_index", cascade="all, delete-orphan"
    )


class RagChunkRefModel(Base):
    """Chunk provenance pointers aligned with ChromaDB IDs for authorized retrieval."""

    __tablename__ = "rag_chunk_refs"
    __table_args__ = (Index("ix_rag_chunks_doc_owner", "document_id", "owner_scope"),)

    id: Mapped[str] = mapped_column(String(128), primary_key=True)
    rag_index_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("rag_indexes.id", ondelete="CASCADE"), nullable=False, index=True
    )
    document_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("documents.id", ondelete="CASCADE"), nullable=False, index=True
    )
    owner_scope: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    source_block_id: Mapped[str] = mapped_column(String(96), nullable=False)
    page_number: Mapped[int] = mapped_column(Integer, nullable=False)
    content_language: Mapped[str] = mapped_column(String(16), nullable=False)
    provenance: Mapped[str] = mapped_column(String(32), nullable=False)
    chunk_payload_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)

    rag_index: Mapped[RagIndexModel] = relationship(back_populates="chunk_refs")


class ConversationModel(Base):
    """Persistent document-scoped Learning Assistant conversation."""

    __tablename__ = "conversations"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    user_id: Mapped[str | None] = mapped_column(
        String(64), ForeignKey("users.id", ondelete="CASCADE"), nullable=True, index=True
    )
    document_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("documents.id", ondelete="CASCADE"), nullable=False, index=True
    )
    document_ids_json: Mapped[list[str]] = mapped_column(JSON, default=list, nullable=False)
    title: Mapped[str] = mapped_column(String(512), nullable=False)
    learning_mode: Mapped[str] = mapped_column(String(32), default="explain", nullable=False)
    preferred_answer_language: Mapped[str] = mapped_column(String(16), default="en", nullable=False)
    summary_memory: Mapped[str | None] = mapped_column(Text, nullable=True)
    pinned_definitions_json: Mapped[list[str]] = mapped_column(JSON, default=list, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, onupdate=utc_now, nullable=False
    )

    messages: Mapped[list["ConversationMessageModel"]] = relationship(
        back_populates="conversation", cascade="all, delete-orphan", order_by="ConversationMessageModel.created_at"
    )


class ConversationMessageModel(Base):
    """Individual Learning Assistant user or assistant turn with verified citations."""

    __tablename__ = "conversation_messages"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    conversation_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("conversations.id", ondelete="CASCADE"), nullable=False, index=True
    )
    role: Mapped[str] = mapped_column(String(16), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    learning_mode: Mapped[str] = mapped_column(String(32), nullable=False)
    question_language: Mapped[str] = mapped_column(String(16), default="en", nullable=False)
    answer_language: Mapped[str] = mapped_column(String(16), default="en", nullable=False)
    retrieved_chunk_ids_json: Mapped[list[str]] = mapped_column(JSON, default=list, nullable=False)
    citations_json: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list, nullable=False)
    claims_json: Mapped[list[str]] = mapped_column(JSON, default=list, nullable=False)
    general_notes_json: Mapped[list[str]] = mapped_column(JSON, default=list, nullable=False)
    external_resources_json: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list, nullable=False)
    insufficient_evidence: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    limitations_json: Mapped[list[str]] = mapped_column(JSON, default=list, nullable=False)
    model_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    token_usage_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)

    conversation: Mapped[ConversationModel] = relationship(back_populates="messages")


class QuizModel(Base):
    """Document-grounded generated practice quiz."""

    __tablename__ = "quizzes"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    document_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("documents.id", ondelete="CASCADE"), nullable=False, index=True
    )
    owner_id: Mapped[str | None] = mapped_column(
        String(64), ForeignKey("users.id", ondelete="CASCADE"), nullable=True, index=True
    )
    section_id: Mapped[str | None] = mapped_column(String(96), nullable=True)
    answer_language: Mapped[str] = mapped_column(String(16), default="en", nullable=False)
    questions_json: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)

    attempts: Mapped[list["QuizAttemptModel"]] = relationship(
        back_populates="quiz", cascade="all, delete-orphan"
    )


class QuizAttemptModel(Base):
    """Graded student quiz submission and per-question feedback."""

    __tablename__ = "quiz_attempts"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    quiz_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("quizzes.id", ondelete="CASCADE"), nullable=False, index=True
    )
    document_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("documents.id", ondelete="CASCADE"), nullable=False, index=True
    )
    user_id: Mapped[str | None] = mapped_column(
        String(64), ForeignKey("users.id", ondelete="CASCADE"), nullable=True, index=True
    )
    score: Mapped[int] = mapped_column(Integer, nullable=False)
    total: Mapped[int] = mapped_column(Integer, nullable=False)
    percentage: Mapped[float] = mapped_column(Float, nullable=False)
    feedback_json: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)

    quiz: Mapped[QuizModel] = relationship(back_populates="attempts")
