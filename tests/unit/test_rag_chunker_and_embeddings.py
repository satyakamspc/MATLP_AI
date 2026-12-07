"""Unit tests for Module 5 structure-aware chunking and multilingual embeddings."""

import math
import pytest

from backend.integrations.embeddings.sentence_transformer import (
    DeterministicTestEmbeddingProvider,
    EmbeddingModelUnavailableError,
    SentenceTransformerEmbeddingProvider,
)
from backend.schemas.common import BlockType, BoundingBox, DocumentFormat, PhysicalPosition
from backend.schemas.document import Block, Document, Page, Section
from backend.schemas.glossary import GlossaryEntry
from backend.schemas.rag import ContentProvenance
from backend.schemas.translation import BlockTranslationRecord, TranslationStatus
from backend.services.rag.chunker import StructureAwareChunker


def _make_block(
    *,
    doc_id: str,
    page_num: int,
    seq: int,
    block_type: BlockType,
    content: str,
    section_id: str | None = None,
) -> Block:
    bbox = BoundingBox.from_page_coords(50.0, 50.0 + seq * 30.0, 500.0, 75.0 + seq * 30.0, 595.0, 842.0)
    return Block(
        block_id=f"{doc_id}_p{page_num:04d}_b{seq:04d}",
        document_id=doc_id,
        page_id=f"{doc_id}_p{page_num:04d}",
        page_number=page_num,
        block_type=block_type,
        content=content,
        bounding_box=bbox,
        physical_position=PhysicalPosition(page_number=page_num, x0=bbox.x0, y0=bbox.y0, x1=bbox.x1, y1=bbox.y1),
        reading_order=seq,
        section_id=section_id,
    )


def test_chunker_handles_headings_equations_tables_long_text_and_multilingual() -> None:
    doc_id = "doc_chunk_1"
    sec1 = Section(
        section_id=f"{doc_id}_sec_0001",
        document_id=doc_id,
        title="1. Thermodynamics",
        level=1,
        start_page=1,
        end_page=1,
    )
    sec2 = Section(
        section_id=f"{doc_id}_sec_0002",
        document_id=doc_id,
        title="1.1 Second Law",
        level=2,
        parent_section_id=sec1.section_id,
        start_page=1,
        end_page=1,
    )

    long_para = " ".join(
        f"Sentence number {i} explains statistical entropy in thermodynamic ensembles clearly."
        for i in range(1, 18)
    )
    table_md = "\n".join(
        [
            "| State | Energy | Entropy |",
            "| --- | --- | --- |",
            *[f"| S{i} | {i * 10} J | {i * 0.5} J/K |" for i in range(1, 15)],
        ]
    )

    blocks = [
        _make_block(doc_id=doc_id, page_num=1, seq=0, block_type=BlockType.HEADING, content="1.1 Second Law", section_id=sec2.section_id),
        _make_block(doc_id=doc_id, page_num=1, seq=1, block_type=BlockType.PARAGRAPH, content="Entropy measures microscopic disorder.", section_id=sec2.section_id),
        _make_block(doc_id=doc_id, page_num=1, seq=2, block_type=BlockType.EQUATION, content="dS = dQ / T", section_id=sec2.section_id),
        _make_block(doc_id=doc_id, page_num=1, seq=3, block_type=BlockType.PARAGRAPH, content="Where dQ is reversible heat transfer and T is temperature.", section_id=sec2.section_id),
        _make_block(doc_id=doc_id, page_num=1, seq=4, block_type=BlockType.TABLE, content=table_md, section_id=sec2.section_id),
        _make_block(doc_id=doc_id, page_num=1, seq=5, block_type=BlockType.PARAGRAPH, content=long_para, section_id=sec2.section_id),
    ]
    doc = Document(
        document_id=doc_id,
        owner_id="alice",
        filename="thermo.pdf",
        content_type="application/pdf",
        file_format=DocumentFormat.PDF,
        file_size_bytes=1000,
        sha256="abc",
        page_count=1,
        pages=[Page(page_id=f"{doc_id}_p0001", document_id=doc_id, page_number=1, width=595.0, height=842.0, blocks=blocks)],
        sections=[sec1, sec2],
    )

    tx = BlockTranslationRecord(
        translation_id="tx_1",
        document_id=doc_id,
        owner_id="alice",
        block_id=blocks[1].block_id,
        page_number=1,
        source_language="en",
        target_language="hi",
        original_content_ref=blocks[1].to_source_reference(),
        sanitized_source_text=blocks[1].content or "",
        translated_content="एन्ट्रॉपी सूक्ष्म अव्यवस्था को मापती है।",
        model_id="stub",
        prompt_version="v1",
        glossary_version="v1",
        translation_status=TranslationStatus.COMPLETED,
    )
    glo = GlossaryEntry(
        glossary_entry_id="glo_1",
        owner_id="alice",
        term="entropy",
        source_language="en",
        target_language="hi",
        translated_term="एन्ट्रॉपी",
        preferred_translation="एन्ट्रॉपी",
        subject="physics",
        definition="Measure of disorder",
    )

    chunker = StructureAwareChunker(max_chars=260, overlap_chars=60)
    chunks = chunker.build_chunks(
        document=doc,
        source_language="en",
        embedding_model="test",
        index_version="idx_1",
        translations=[tx],
        glossary_entries=[glo],
    )

    # Heading attached to paragraph
    assert any("1.1 Second Law" in c.text and "Entropy measures" in c.text for c in chunks)
    # Section path hierarchy preserved
    assert any(c.section_path == ["1. Thermodynamics", "1.1 Second Law"] for c in chunks)
    # Equation paired with immediate explanation
    assert any("dS = dQ / T" in c.text and "reversible heat transfer" in c.text for c in chunks)
    # Table rows split preserving header on each table chunk
    table_chunks = [c for c in chunks if c.block_type == BlockType.TABLE.value]
    assert len(table_chunks) >= 2
    assert all(c.text.startswith("| State | Energy | Entropy |") for c in table_chunks)
    # Long paragraph split into overlapping chunks preserving source_block_id
    long_chunks = [c for c in chunks if c.source_block_id == blocks[5].block_id]
    assert len(long_chunks) >= 3
    # Multilingual translated and glossary chunks preserved
    assert any(c.provenance == ContentProvenance.TRANSLATED and c.content_language == "hi" and c.translation_id == "tx_1" for c in chunks)
    assert any(c.provenance == ContentProvenance.GLOSSARY for c in chunks)


def test_embedding_provider_graceful_error_and_cross_lingual_similarity() -> None:
    missing = SentenceTransformerEmbeddingProvider(
        model_name="nonexistent/missing-local-model-xyz",
        local_files_only=True,
    )
    with pytest.raises(EmbeddingModelUnavailableError):
        missing.embed_texts(["hello"])

    test_emb = DeterministicTestEmbeddingProvider()
    v_en, v_hi, v_unrelated = test_emb.embed_texts(
        [
            "Entropy in thermodynamics",
            "एन्ट्रॉपी क्या है",
            "Bananas and apples recipe",
        ]
    )
    sim_cross = sum(a * b for a, b in zip(v_en, v_hi)) / (
        math.sqrt(sum(a * a for a in v_en)) * math.sqrt(sum(b * b for b in v_hi))
    )
    sim_unrel = sum(a * b for a, b in zip(v_en, v_unrelated)) / (
        math.sqrt(sum(a * a for a in v_en)) * math.sqrt(sum(b * b for b in v_unrelated))
    )
    assert sim_cross > sim_unrel
