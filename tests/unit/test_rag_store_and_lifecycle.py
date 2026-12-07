"""Unit tests for ChromaVectorStore isolation, stale-chunk prevention, and RagService lifecycle."""

from pathlib import Path

from backend.core.config import Settings
from backend.integrations.embeddings.sentence_transformer import DeterministicTestEmbeddingProvider
from backend.schemas.common import OcrReviewStatus
from backend.schemas.api import OcrCorrectionRequest
from backend.schemas.rag import IndexStatus, RagIndexRequest, RagSearchRequest
from backend.services.document_processing.service import DocumentProcessingService
from backend.services.ocr.service import OcrService
from backend.services.privacy.service import PrivacyService
from backend.services.rag.service import RagService
from backend.services.rag.vector_store import ChromaVectorStore
from backend.services.translation.glossary_service import GlossaryService
from backend.services.translation.service import TranslationService
from backend.storage.local import LocalFilesystemStorage
from tests.conftest import build_academic_pdf_bytes, build_mixed_digital_and_scanned_pdf_bytes
from tests.integration.test_ocr_api import StubTesseractEngine
from tests.integration.test_phase3_workflow_api import StubGraniteTranslationModel


def _build_rag_service(settings: Settings, storage: LocalFilesystemStorage) -> tuple[RagService, DocumentProcessingService, OcrService]:
    doc_svc = DocumentProcessingService(settings=settings, storage=storage)
    ocr_svc = OcrService(
        settings=settings,
        storage=storage,
        document_service=doc_svc,
        ocr_engine=StubTesseractEngine(available=True, confidence=88.0),
    )
    priv_svc = PrivacyService(settings=settings, storage=storage, document_service=doc_svc)
    glo_svc = GlossaryService(storage=storage, settings=settings)
    tx_svc = TranslationService(
        settings=settings,
        storage=storage,
        document_service=doc_svc,
        privacy_service=priv_svc,
        glossary_service=glo_svc,
        model_client=StubGraniteTranslationModel(),
    )
    rag_svc = RagService(
        settings=settings,
        storage=storage,
        document_service=doc_svc,
        privacy_service=priv_svc,
        glossary_service=glo_svc,
        translation_service=tx_svc,
        embedding_provider=DeterministicTestEmbeddingProvider(),
        vector_store=ChromaVectorStore(persist_dir=settings.chroma_persist_dir),
    )
    return rag_svc, doc_svc, ocr_svc


def test_rag_reindex_removes_stale_chunks_and_enforces_user_isolation(
    test_settings: Settings,
    tmp_storage: LocalFilesystemStorage,
) -> None:
    rag_svc, doc_svc, ocr_svc = _build_rag_service(test_settings, tmp_storage)

    alice_doc = doc_svc.process_upload(
        filename="mixed_alice.pdf",
        content_type="application/pdf",
        data=build_mixed_digital_and_scanned_pdf_bytes(),
        owner_id="alice",
    ).document
    bob_doc = doc_svc.process_upload(
        filename="bob_notes.pdf",
        content_type="application/pdf",
        data=build_academic_pdf_bytes(),
        owner_id="bob",
    ).document

    # Alice runs OCR on page 2 and indexes
    ocr_svc.run_ocr(alice_doc.document_id)
    idx1 = rag_svc.index_document(alice_doc.document_id, RagIndexRequest(), current_user_id="alice")
    assert idx1.record.status == IndexStatus.COMPLETED
    assert idx1.chunks_created >= 2

    # Bob indexes his document
    rag_svc.index_document(bob_doc.document_id, RagIndexRequest(), current_user_id="bob")

    # Bob searching across all his documents must NEVER see Alice's chunks
    bob_hits = rag_svc.search(
        RagSearchRequest(query="Native digital text", min_score=0.0, top_k=10),
        current_user_id="bob",
    )
    assert all(h.source_document_id == bob_doc.document_id for h in bob_hits.results)

    # Alice corrects OCR block -> RagService.get_status detects NEEDS_REINDEX
    ocr_queue = ocr_svc.get_review_queue(alice_doc.document_id)
    ocr_blk_id = ocr_queue.items[0].block_id
    ocr_svc.apply_correction(
        alice_doc.document_id,
        ocr_blk_id,
        OcrCorrectionRequest(
            corrected_content="Unique corrected quantum thermodynamics principle",
            review_status=OcrReviewStatus.CORRECTED,
        ),
    )

    status_after = rag_svc.get_status(alice_doc.document_id, current_user_id="alice")
    assert status_after.status == IndexStatus.NEEDS_REINDEX

    # Re-index replaces stale OCR chunk cleanly
    idx2 = rag_svc.index_document(
        alice_doc.document_id,
        RagIndexRequest(),
        current_user_id="alice",
        force_reindex=True,
    )
    assert idx2.record.status == IndexStatus.COMPLETED

    hits = rag_svc.search(
        RagSearchRequest(query="quantum thermodynamics principle", document_id=alice_doc.document_id, min_score=0.05),
        current_user_id="alice",
    )
    assert any("Unique corrected quantum thermodynamics" in h.text for h in hits.results)
    assert not any("Scanned lecture theorem" in h.text for h in hits.results)
