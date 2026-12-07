"""SQLAlchemy 2.x ORM models for Privacy Reports/Detections, Glossary, and Translations."""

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
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.db.base import Base, utc_now


class PrivacyReportModel(Base):
    """Document-level privacy scan report and masking rule configuration."""

    __tablename__ = "privacy_reports"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    document_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("documents.id", ondelete="CASCADE"), unique=True, nullable=False, index=True
    )
    owner_id: Mapped[str | None] = mapped_column(
        String(64), ForeignKey("users.id", ondelete="CASCADE"), nullable=True, index=True
    )
    nlp_engine: Mapped[str] = mapped_column(String(48), default="presidio", nullable=False)
    spacy_model: Mapped[str] = mapped_column(String(64), default="en_core_web_sm", nullable=False)
    spacy_model_available: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    presidio_available: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    total_blocks_scanned: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    total_detections: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    report_payload_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, onupdate=utc_now, nullable=False
    )

    detections: Mapped[list["PrivacyDetectionModel"]] = relationship(
        back_populates="report", cascade="all, delete-orphan"
    )


class PrivacyDetectionModel(Base):
    """Individual PII/sensitive entity detection (masked preview + hash only, never plaintext duplicate)."""

    __tablename__ = "privacy_detections"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    report_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("privacy_reports.id", ondelete="CASCADE"), nullable=False, index=True
    )
    document_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("documents.id", ondelete="CASCADE"), nullable=False, index=True
    )
    block_id: Mapped[str] = mapped_column(String(96), nullable=False)
    page_number: Mapped[int] = mapped_column(Integer, nullable=False)
    entity_type: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    start_offset: Mapped[int] = mapped_column(Integer, nullable=False)
    end_offset: Mapped[int] = mapped_column(Integer, nullable=False)
    value_preview: Mapped[str] = mapped_column(String(128), nullable=False)
    value_hash: Mapped[str] = mapped_column(String(128), nullable=False)
    recognizer: Mapped[str] = mapped_column(String(128), nullable=False)
    confidence_score: Mapped[float] = mapped_column(Float, nullable=False)
    context_flag: Mapped[str | None] = mapped_column(String(128), nullable=True)
    review_status: Mapped[str] = mapped_column(String(32), default="pending", nullable=False)

    report: Mapped[PrivacyReportModel] = relationship(back_populates="detections")


class PrivacySanitizationModel(Base):
    """Audit log of document sanitization versions applied before external AI transmission."""

    __tablename__ = "privacy_sanitizations"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    document_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("documents.id", ondelete="CASCADE"), nullable=False, index=True
    )
    owner_id: Mapped[str | None] = mapped_column(
        String(64), ForeignKey("users.id", ondelete="CASCADE"), nullable=True, index=True
    )
    content_version: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    record_payload_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)


class GlossaryEntryModel(Base):
    """Academic terminology glossary entries (user-owned or global system entries)."""

    __tablename__ = "glossary_entries"
    __table_args__ = (
        Index("ix_glossary_lookup", "owner_id", "subject", "source_language", "target_language"),
    )

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    owner_id: Mapped[str | None] = mapped_column(
        String(64), ForeignKey("users.id", ondelete="CASCADE"), nullable=True, index=True
    )
    subject: Mapped[str] = mapped_column(String(64), default="general", nullable=False, index=True)
    source_language: Mapped[str] = mapped_column(String(16), nullable=False, index=True)
    target_language: Mapped[str] = mapped_column(String(16), nullable=False, index=True)
    source_term: Mapped[str] = mapped_column(String(512), nullable=False)
    preferred_translation: Mapped[str] = mapped_column(String(512), nullable=False)
    alternative_translations_json: Mapped[list[str]] = mapped_column(JSON, default=list, nullable=False)
    definition: Mapped[str | None] = mapped_column(Text, nullable=True)
    example_sentence: Mapped[str | None] = mapped_column(Text, nullable=True)
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    version: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, onupdate=utc_now, nullable=False
    )


class TranslationRecordModel(Base):
    """Versioned block translation records preserving full revision history."""

    __tablename__ = "translation_records"
    __table_args__ = (
        Index("ix_translations_active_lookup", "document_id", "target_language", "is_active"),
        Index("ix_translations_block_lang_ver", "document_id", "block_id", "target_language", "version"),
    )

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    document_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("documents.id", ondelete="CASCADE"), nullable=False, index=True
    )
    block_id: Mapped[str] = mapped_column(String(96), nullable=False, index=True)
    owner_id: Mapped[str | None] = mapped_column(
        String(64), ForeignKey("users.id", ondelete="CASCADE"), nullable=True, index=True
    )
    job_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    source_language: Mapped[str] = mapped_column(String(16), nullable=False)
    target_language: Mapped[str] = mapped_column(String(16), nullable=False, index=True)
    subject: Mapped[str] = mapped_column(String(64), default="general", nullable=False)
    source_content_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    source_text: Mapped[str] = mapped_column(Text, nullable=False)
    translated_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    model_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    prompt_version: Mapped[str] = mapped_column(String(64), default="academic-tx-v1.0.0", nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False, index=True)
    version: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    is_stale: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    stale_reason: Mapped[str | None] = mapped_column(String(255), nullable=True)
    glossary_digest: Mapped[str] = mapped_column(String(64), default="", nullable=False)
    validation_report_json: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    record_payload_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, onupdate=utc_now, nullable=False
    )
