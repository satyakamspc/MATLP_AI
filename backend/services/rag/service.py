"""Module 5 service: document indexing lifecycle, fingerprinting, and multilingual hybrid RAG."""

import hashlib
import json
from typing import Any

from backend.core.config import Settings
from backend.core.exceptions import AuthorizationError, ResourceNotFoundError, ValidationError
from backend.core.interfaces import EmbeddingProviderProtocol
from backend.core.logging import get_logger
from backend.db.session import DatabaseManager, get_database_manager
from backend.repositories.helpers import ensure_legacy_owner_if_allowed
from backend.repositories.rag_learning_repo import RagMetadataRepository
from backend.schemas.common import BlockType
from backend.schemas.document import Document, utc_now
from backend.schemas.glossary import GlossaryEntry
from backend.schemas.rag import (
    DocumentIndexRecord,
    IndexStatus,
    RagChunksResponse,
    RagDiagnosticsResponse,
    RagIndexRequest,
    RagIndexResponse,
    RagChunk,
    RagSearchRequest,
    RagSearchResponse,
)
from backend.schemas.translation import BlockTranslationRecord, TranslationStatus
from backend.services.auth.authorization import assert_resource_access
from backend.services.document_processing.service import DocumentProcessingService
from backend.services.privacy.service import PrivacyService
from backend.services.rag.chunker import StructureAwareChunker
from backend.services.rag.retriever import HybridRetriever
from backend.services.rag.vector_store import ChromaVectorStore
from backend.services.translation.glossary_service import GlossaryService
from backend.services.translation.language_registry import LanguageCapabilityRegistry
from backend.services.translation.service import TranslationService
from backend.storage.base import StorageBackend

logger = get_logger(__name__)


class RagService:
    """Manages structure-aware indexing, ChromaDB persistence, lifecycle tracking, and retrieval."""

    def __init__(
        self,
        *,
        settings: Settings,
        storage: StorageBackend,
        document_service: DocumentProcessingService,
        privacy_service: PrivacyService,
        glossary_service: GlossaryService,
        translation_service: TranslationService,
        embedding_provider: EmbeddingProviderProtocol,
        vector_store: ChromaVectorStore,
        db: DatabaseManager | None = None,
    ) -> None:
        self.settings = settings
        self.storage = storage
        self.document_service = document_service
        self.privacy_service = privacy_service
        self.glossary_service = glossary_service
        self.translation_service = translation_service
        self.embedding_provider = embedding_provider
        self.vector_store = vector_store
        self.db = db or document_service.db or get_database_manager(settings)
        self.retriever = HybridRetriever(
            embedding_provider=embedding_provider,
            vector_store=vector_store,
        )

    def index_document(
        self,
        document_id: str,
        request: RagIndexRequest | None = None,
        *,
        current_user_id: str | None = None,
        force_reindex: bool = False,
    ) -> RagIndexResponse:
        """Index or re-index normalized blocks, OCR updates, translations, and glossary entries."""
        req = request or RagIndexRequest()
        document = self._load_authorized_document(document_id, current_user_id=current_user_id)

        max_chars = req.chunk_max_chars or self.settings.rag_chunk_max_chars
        overlap_chars = req.chunk_overlap_chars if req.chunk_overlap_chars is not None else self.settings.rag_chunk_overlap_chars

        translations = (
            self._load_indexable_translations(document_id, current_user_id=current_user_id)
            if req.include_translations
            else []
        )
        glossary_entries = (
            self.glossary_service.list_entries(owner_id=document.owner_id).entries
            if req.include_glossary
            else []
        )
        sanitized_map: dict[str, str] = {}
        if req.apply_privacy_masking:
            sanitized_map = self.privacy_service.get_latest_sanitized_map(
                document_id,
                include_pending=True,
                current_user_id=current_user_id,
            )

        fingerprint = self._compute_source_fingerprint(
            document=document,
            translations=translations,
            glossary_entries=glossary_entries,
            sanitized_map=sanitized_map,
            embedding_model=self.embedding_provider.model_name,
            max_chars=max_chars,
            overlap_chars=overlap_chars,
        )

        existing_record = self._load_record(document_id, owner_id=document.owner_id)
        if (
            not force_reindex
            and existing_record is not None
            and existing_record.status == IndexStatus.COMPLETED
            and existing_record.source_fingerprint == fingerprint
            and self.vector_store.count_document_chunks(document_id=document_id, owner_id=document.owner_id) > 0
        ):
            return RagIndexResponse(record=existing_record, chunks_created=0)

        index_version = f"idx_{fingerprint[:10]}"
        record = DocumentIndexRecord(
            document_id=document_id,
            owner_id=document.owner_id,
            status=IndexStatus.PROCESSING,
            embedding_model=self.embedding_provider.model_name,
            chunk_max_chars=max_chars,
            chunk_overlap_chars=overlap_chars,
            source_fingerprint=fingerprint,
            index_version=index_version,
        )
        self._save_record(record)

        try:
            chunker = StructureAwareChunker(max_chars=max_chars, overlap_chars=overlap_chars)
            chunks = chunker.build_chunks(
                document=document,
                source_language=req.source_language.strip().lower(),
                embedding_model=self.embedding_provider.model_name,
                index_version=index_version,
                sanitized_map=sanitized_map,
                translations=translations,
                glossary_entries=glossary_entries,
            )
            if not chunks:
                raise ValidationError(
                    f"Document '{document_id}' contains no indexable text chunks.",
                    code="no_indexable_content",
                )

            embeddings = self.embedding_provider.embed_texts([c.text for c in chunks])
            self.vector_store.upsert_document_chunks(
                document_id=document_id,
                owner_id=document.owner_id,
                chunks=chunks,
                embeddings=embeddings,
            )

            now = utc_now()
            record.status = IndexStatus.COMPLETED
            record.chunk_count = len(chunks)
            record.glossary_chunk_count = sum(1 for c in chunks if c.block_type == "glossary_entry")
            record.embedding_dimension = len(embeddings[0]) if embeddings else None
            record.languages_indexed = sorted({c.content_language for c in chunks})
            record.last_indexed_at = now
            record.updated_at = now
            record.error_message = None
            self._save_record(record, chunks=chunks)

            logger.info(
                "Indexed document %s (%s chunks, languages=%s)",
                document_id,
                len(chunks),
                record.languages_indexed,
            )
            return RagIndexResponse(record=record, chunks_created=len(chunks))
        except Exception as exc:
            record.status = IndexStatus.FAILED
            record.error_message = str(exc)
            record.updated_at = utc_now()
            self._save_record(record)
            raise

    def get_status(
        self,
        document_id: str,
        *,
        current_user_id: str | None = None,
    ) -> DocumentIndexRecord:
        """Return current indexing status, automatically flagging NEEDS_REINDEX when source content changed."""
        document = self._load_authorized_document(document_id, current_user_id=current_user_id)
        record = self._load_record(document_id, owner_id=document.owner_id)
        if record is None:
            return DocumentIndexRecord(
                document_id=document_id,
                owner_id=document.owner_id,
                status=IndexStatus.PENDING,
                embedding_model=self.embedding_provider.model_name,
                chunk_max_chars=self.settings.rag_chunk_max_chars,
                chunk_overlap_chars=self.settings.rag_chunk_overlap_chars,
            )

        if record.status == IndexStatus.COMPLETED:
            stale, reason = self._check_staleness(document=document, record=record, current_user_id=current_user_id)
            if stale:
                record.status = IndexStatus.NEEDS_REINDEX
                record.error_message = reason
        return record

    def get_diagnostics(
        self,
        document_id: str,
        *,
        current_user_id: str | None = None,
    ) -> RagDiagnosticsResponse:
        """Inspect index record, embedding capabilities, Chroma count, and staleness."""
        document = self._load_authorized_document(document_id, current_user_id=current_user_id)
        record = self.get_status(document_id, current_user_id=current_user_id)
        cap = (
            self.embedding_provider.capability_info()
            if hasattr(self.embedding_provider, "capability_info")
            else {"model_name": self.embedding_provider.model_name}
        )
        available = (
            self.embedding_provider.is_available()
            if hasattr(self.embedding_provider, "is_available")
            else True
        )
        stored_cnt = self.vector_store.count_document_chunks(
            document_id=document_id,
            owner_id=document.owner_id,
        )
        return RagDiagnosticsResponse(
            record=record,
            embedding_model=self.embedding_provider.model_name,
            embedding_available=available,
            embedding_capability=cap,
            chroma_collection=self.vector_store.collection_name,
            stored_chunk_count=stored_cnt,
            needs_reindex=record.status == IndexStatus.NEEDS_REINDEX,
            stale_reason=record.error_message if record.status == IndexStatus.NEEDS_REINDEX else None,
        )

    def get_chunks(
        self,
        document_id: str,
        *,
        current_user_id: str | None = None,
    ) -> RagChunksResponse:
        doc = self._load_authorized_document(document_id, current_user_id=current_user_id)
        chunks = self._load_chunks(document_id, owner_id=doc.owner_id)
        return RagChunksResponse(document_id=document_id, total=len(chunks), chunks=chunks)

    def delete_index(self, document_id: str, *, current_user_id: str | None = None) -> dict[str, Any]:
        """Delete indexed chunks from ChromaDB and PostgreSQL RAG metadata."""
        document = self._load_authorized_document(document_id, current_user_id=current_user_id)
        owner_scope = document.owner_id or "anonymous"
        with self.db.session_scope() as session:
            deleted_rows = RagMetadataRepository(session).delete_for_document(document_id, owner_scope)
        self.vector_store.delete_document_chunks(document_id=document_id, owner_id=document.owner_id)
        deleted_files = self.storage.delete_prefix(f"documents/{document_id}/rag")
        return {"document_id": document_id, "deleted": True, "deleted_files": deleted_files + deleted_rows}

    def search(
        self,
        request: RagSearchRequest,
        *,
        current_user_id: str | None = None,
    ) -> RagSearchResponse:
        """Retrieve ranked, provenance-preserving passages filtered strictly by user/document access."""
        target_doc_ids = self._resolve_authorized_doc_ids(
            document_id=request.document_id,
            document_ids=request.document_ids,
            current_user_id=current_user_id,
        )
        detected_q_lang = LanguageCapabilityRegistry.resolve_source_language(
            request.query,
            request.question_language,
        )

        authorized_chunks: list[RagChunk] = []
        for doc_id in target_doc_ids:
            doc = self._load_authorized_document(doc_id, current_user_id=current_user_id)
            authorized_chunks.extend(self._load_chunks(doc_id, owner_id=doc.owner_id))

        results = self.retriever.retrieve(
            request=request,
            authorized_chunks=authorized_chunks,
            owner_id=current_user_id,
            document_ids=target_doc_ids,
        )
        return RagSearchResponse(
            query=request.query,
            detected_question_language=detected_q_lang,
            total_hits=len(results),
            results=results,
        )

    def _resolve_authorized_doc_ids(
        self,
        *,
        document_id: str | None,
        document_ids: list[str] | None,
        current_user_id: str | None,
    ) -> list[str]:
        requested: list[str] = []
        if document_id:
            requested.append(document_id)
        if document_ids:
            for did in document_ids:
                if did not in requested:
                    requested.append(did)

        if requested:
            for did in requested:
                self._load_authorized_document(did, current_user_id=current_user_id)
            return requested

        # No specific document requested: restrict strictly to documents owned by current_user_id
        return [
            summary.document_id
            for summary in self.document_service.list_documents(owner_id=current_user_id)
        ]

    def _check_staleness(
        self,
        *,
        document: Document,
        record: DocumentIndexRecord,
        current_user_id: str | None,
    ) -> tuple[bool, str | None]:
        if record.embedding_model != self.embedding_provider.model_name:
            return True, "embedding_model_changed"
        if record.chunk_max_chars != self.settings.rag_chunk_max_chars or record.chunk_overlap_chars != self.settings.rag_chunk_overlap_chars:
            return True, "chunk_configuration_changed"

        translations = self._load_indexable_translations(document.document_id, current_user_id=current_user_id)
        glossary_entries = self.glossary_service.list_entries(owner_id=document.owner_id).entries
        fp_plain = self._compute_source_fingerprint(
            document=document,
            translations=translations,
            glossary_entries=glossary_entries,
            sanitized_map={},
            embedding_model=record.embedding_model,
            max_chars=record.chunk_max_chars,
            overlap_chars=record.chunk_overlap_chars,
        )
        # Note: if indexed with privacy masking, compute masked fingerprint too before declaring stale
        if fp_plain == record.source_fingerprint:
            return False, None

        san_history = self.privacy_service.get_sanitization_history(
            document.document_id,
            current_user_id=current_user_id,
        ).records
        if san_history:
            fp_san = self._compute_source_fingerprint(
                document=document,
                translations=translations,
                glossary_entries=glossary_entries,
                sanitized_map=san_history[-1].sanitized_blocks,
                embedding_model=record.embedding_model,
                max_chars=record.chunk_max_chars,
                overlap_chars=record.chunk_overlap_chars,
            )
            if fp_san == record.source_fingerprint:
                return False, None

        return True, "source_content_ocr_or_translations_updated"

    def _compute_source_fingerprint(
        self,
        *,
        document: Document,
        translations: list[BlockTranslationRecord],
        glossary_entries: list[GlossaryEntry],
        sanitized_map: dict[str, str],
        embedding_model: str,
        max_chars: int,
        overlap_chars: int,
    ) -> str:
        """Hash only index-relevant content (blocks, OCR edits, translations, glossary, config)."""
        block_sigs = [
            (
                b.block_id,
                b.block_type.value,
                sanitized_map.get(b.block_id, b.content or ""),
                b.ocr_metadata.corrected_at.isoformat() if b.ocr_metadata and b.ocr_metadata.corrected_at else "",
            )
            for p in document.pages
            for b in p.blocks
            if b.block_type not in {BlockType.IMAGE, BlockType.HEADER, BlockType.FOOTER}
        ]
        tx_sigs = sorted(
            (t.translation_id, t.block_id, t.target_language, t.translated_content or "", t.updated_at.isoformat())
            for t in translations
        )
        glo_sigs = sorted((g.glossary_entry_id, g.version) for g in glossary_entries)
        payload = {
            "blocks": block_sigs,
            "translations": tx_sigs,
            "glossary": glo_sigs,
            "embedding_model": embedding_model,
            "max_chars": max_chars,
            "overlap_chars": overlap_chars,
        }
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()

    def _load_indexable_translations(
        self,
        document_id: str,
        *,
        current_user_id: str | None,
    ) -> list[BlockTranslationRecord]:
        resp = self.translation_service.get_translations(
            document_id,
            current_user_id=current_user_id,
        )
        return [
            t
            for t in resp.translations
            if t.translation_status in {TranslationStatus.COMPLETED, TranslationStatus.NEEDS_REVIEW}
            and (t.translated_content or "").strip()
        ]

    def _load_authorized_document(self, document_id: str, *, current_user_id: str | None) -> Document:
        document = self.document_service.get_document(document_id)
        assert_resource_access(
            resource_owner_id=document.owner_id,
            current_user_id=current_user_id,
            resource_name="Document",
            hide_inaccessible_as_404=self.settings.hide_inaccessible_as_404,
        )
        return document

    def _load_record(self, document_id: str, *, owner_id: str | None = None) -> DocumentIndexRecord | None:
        owner_scope = owner_id or "anonymous"
        with self.db.session_scope() as session:
            return RagMetadataRepository(session).get_index_record(document_id, owner_scope)

    def _save_record(self, record: DocumentIndexRecord, *, chunks: list[RagChunk] | None = None) -> None:
        with self.db.session_scope() as session:
            ensure_legacy_owner_if_allowed(session, self.settings, record.owner_id)
            RagMetadataRepository(session).save_index_and_chunks(record, chunks=chunks)

    def _load_chunks(self, document_id: str, *, owner_id: str | None = None) -> list[RagChunk]:
        owner_scope = owner_id or "anonymous"
        with self.db.session_scope() as session:
            return RagMetadataRepository(session).list_chunks(document_id, owner_scope)
