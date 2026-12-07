"""SQLAlchemy 2.x ORM models for Documents, Pages, Sections, Blocks, Assets, Jobs, and OCR."""

from datetime import datetime
from typing import Any

from sqlalchemy import (
    JSON,
    Boolean,
    CheckConstraint,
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


class DocumentModel(Base):
    """Persistent metadata for uploaded academic documents (binary stays in StorageBackend)."""

    __tablename__ = "documents"
    __table_args__ = (
        CheckConstraint("file_size_bytes >= 0", name="non_negative_file_size"),
        CheckConstraint("page_count >= 1", name="positive_page_count"),
        Index("ix_documents_owner_sha256", "owner_id", "sha256"),
        Index("ix_documents_owner_created", "owner_id", "created_at"),
    )

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    owner_id: Mapped[str | None] = mapped_column(
        String(64), ForeignKey("users.id", ondelete="CASCADE"), nullable=True, index=True
    )
    filename: Mapped[str] = mapped_column(String(512), nullable=False)
    stored_file_reference: Mapped[str] = mapped_column(String(512), nullable=False)
    content_type: Mapped[str] = mapped_column(String(255), nullable=False)
    file_format: Mapped[str] = mapped_column(String(16), nullable=False)
    file_size_bytes: Mapped[int] = mapped_column(Integer, nullable=False)
    sha256: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    original_language: Mapped[str | None] = mapped_column(String(32), nullable=True)
    page_count: Mapped[int] = mapped_column(Integer, nullable=False)
    title: Mapped[str | None] = mapped_column(String(512), nullable=True)
    author: Mapped[str | None] = mapped_column(String(512), nullable=True)
    processing_status: Mapped[str] = mapped_column(String(32), default="completed", nullable=False, index=True)
    validation_report_json: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    storage_paths_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    source_metadata_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, onupdate=utc_now, nullable=False
    )

    pages: Mapped[list["PageModel"]] = relationship(back_populates="document", cascade="all, delete-orphan")
    sections: Mapped[list["SectionModel"]] = relationship(back_populates="document", cascade="all, delete-orphan")
    blocks: Mapped[list["BlockModel"]] = relationship(back_populates="document", cascade="all, delete-orphan")
    assets: Mapped[list["AssetModel"]] = relationship(back_populates="document", cascade="all, delete-orphan")


class PageModel(Base):
    """Normalized page or slide container within a Document."""

    __tablename__ = "document_pages"
    __table_args__ = (UniqueConstraint("document_id", "page_number", name="uq_page_doc_num"),)

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    document_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("documents.id", ondelete="CASCADE"), nullable=False, index=True
    )
    page_number: Mapped[int] = mapped_column(Integer, nullable=False)
    width: Mapped[float] = mapped_column(Float, nullable=False)
    height: Mapped[float] = mapped_column(Float, nullable=False)
    rotation: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    needs_ocr: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    ocr_status: Mapped[str] = mapped_column(String(48), default="not_needed", nullable=False)
    extraction_metrics_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    source_metadata_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)

    document: Mapped[DocumentModel] = relationship(back_populates="pages")
    blocks: Mapped[list["BlockModel"]] = relationship(back_populates="page", cascade="all, delete-orphan")


class SectionModel(Base):
    """Hierarchical section/chapter structure extracted from a document."""

    __tablename__ = "document_sections"

    id: Mapped[str] = mapped_column(String(96), primary_key=True)
    document_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("documents.id", ondelete="CASCADE"), nullable=False, index=True
    )
    title: Mapped[str] = mapped_column(String(512), nullable=False)
    level: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    parent_section_id: Mapped[str | None] = mapped_column(String(96), nullable=True)
    start_page: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    end_page: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    block_ids_json: Mapped[list[str]] = mapped_column(JSON, default=list, nullable=False)
    section_order: Mapped[int] = mapped_column(Integer, default=0, nullable=False)

    document: Mapped[DocumentModel] = relationship(back_populates="sections")


class BlockModel(Base):
    """Normalized structural block with reading order, coordinates, OCR, and content."""

    __tablename__ = "document_blocks"
    __table_args__ = (
        Index("ix_blocks_doc_page_order", "document_id", "page_number", "reading_order"),
    )

    id: Mapped[str] = mapped_column(String(96), primary_key=True)
    document_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("documents.id", ondelete="CASCADE"), nullable=False, index=True
    )
    page_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("document_pages.id", ondelete="CASCADE"), nullable=False, index=True
    )
    page_number: Mapped[int] = mapped_column(Integer, nullable=False)
    block_type: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    reading_order: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    global_reading_order: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    section_id: Mapped[str | None] = mapped_column(String(96), nullable=True)
    asset_id: Mapped[str | None] = mapped_column(String(96), nullable=True)
    content: Mapped[str | None] = mapped_column(Text, nullable=True)
    raw_ocr_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    corrected_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    bounding_box_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)
    physical_position_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)
    style_metadata_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    relationships_json: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list, nullable=False)
    table_data_json: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    ocr_metadata_json: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    source_metadata_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    extraction_version: Mapped[int] = mapped_column(Integer, default=1, nullable=False)

    document: Mapped[DocumentModel] = relationship(back_populates="blocks")
    page: Mapped[PageModel] = relationship(back_populates="blocks")


class AssetModel(Base):
    """Extracted visual or preprocessed image asset linked to a Document and StorageBackend key."""

    __tablename__ = "document_assets"

    id: Mapped[str] = mapped_column(String(96), primary_key=True)
    document_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("documents.id", ondelete="CASCADE"), nullable=False, index=True
    )
    page_number: Mapped[int | None] = mapped_column(Integer, nullable=True)
    asset_type: Mapped[str] = mapped_column(String(32), nullable=False)
    mime_type: Mapped[str] = mapped_column(String(128), nullable=False)
    storage_key: Mapped[str] = mapped_column(String(512), nullable=False)
    width_px: Mapped[int | None] = mapped_column(Integer, nullable=True)
    height_px: Mapped[int | None] = mapped_column(Integer, nullable=True)
    sha256: Mapped[str | None] = mapped_column(String(64), nullable=True)
    metadata_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)

    document: Mapped[DocumentModel] = relationship(back_populates="assets")


class ProcessingJobModel(Base):
    """Unified persistent job tracker for document ingestion, OCR, translation, and voice workflows."""

    __tablename__ = "processing_jobs"
    __table_args__ = (
        Index("ix_processing_jobs_owner_type", "owner_id", "job_type"),
        Index("ix_processing_jobs_doc_type", "document_id", "job_type"),
    )

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    owner_id: Mapped[str | None] = mapped_column(
        String(64), ForeignKey("users.id", ondelete="CASCADE"), nullable=True, index=True
    )
    document_id: Mapped[str | None] = mapped_column(
        String(64), ForeignKey("documents.id", ondelete="CASCADE"), nullable=True, index=True
    )
    conversation_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    job_type: Mapped[str] = mapped_column(String(48), default="document_processing", nullable=False, index=True)
    status: Mapped[str] = mapped_column(String(48), default="pending", nullable=False, index=True)
    current_stage: Mapped[str] = mapped_column(String(64), default="pending", nullable=False)
    progress_percent: Mapped[int | None] = mapped_column(Integer, nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    metadata_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, onupdate=utc_now, nullable=False
    )
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class OcrCorrectionModel(Base):
    """Audit log of manual OCR corrections while preserving raw OCR text."""

    __tablename__ = "ocr_corrections"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    document_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("documents.id", ondelete="CASCADE"), nullable=False, index=True
    )
    block_id: Mapped[str] = mapped_column(
        String(96), ForeignKey("document_blocks.id", ondelete="CASCADE"), nullable=False, index=True
    )
    owner_id: Mapped[str | None] = mapped_column(
        String(64), ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )
    original_ocr_text: Mapped[str] = mapped_column(Text, nullable=False)
    corrected_text: Mapped[str] = mapped_column(Text, nullable=False)
    review_status: Mapped[str] = mapped_column(String(32), default="corrected", nullable=False)
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)
