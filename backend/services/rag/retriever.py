"""Hybrid semantic + lexical retrieval engine enforcing document and user isolation."""

import math
import re
from collections import Counter

from backend.core.interfaces import EmbeddingProviderProtocol
from backend.schemas.document import SourceReference
from backend.schemas.rag import (
    RagChunk,
    RagSearchRequest,
    RetrievalResultItem,
)
from backend.services.rag.vector_store import ChromaVectorStore

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)


class HybridRetriever:
    """Combines ChromaDB semantic vector scores with normalized BM25-like lexical matching."""

    def __init__(
        self,
        *,
        embedding_provider: EmbeddingProviderProtocol,
        vector_store: ChromaVectorStore,
    ) -> None:
        self.embedding_provider = embedding_provider
        self.vector_store = vector_store

    def retrieve(
        self,
        *,
        request: RagSearchRequest,
        authorized_chunks: list[RagChunk],
        owner_id: str | None,
        document_ids: list[str] | None,
    ) -> list[RetrievalResultItem]:
        """Run hybrid retrieval across authorized chunks and return ranked results with citations."""
        if not authorized_chunks:
            return []

        filtered_chunks = self._filter_chunks(
            authorized_chunks,
            section_id=request.section_id,
            content_language=request.content_language,
        )
        if not filtered_chunks:
            return []

        chunk_by_id = {c.chunk_id: c for c in filtered_chunks}

        # 1. Semantic vector search via ChromaDB
        query_vec = self.embedding_provider.embed_texts([request.query])[0]
        semantic_hits = self.vector_store.query(
            query_embedding=query_vec,
            owner_id=owner_id,
            document_ids=document_ids,
            content_language=request.content_language,
            section_id=request.section_id,
            top_k=max(request.top_k * 3, 15),
        )
        semantic_scores: dict[str, float] = {
            cid: score for cid, score in semantic_hits if cid in chunk_by_id
        }

        # 2. Lexical BM25-style keyword scoring over filtered authorized chunks
        keyword_scores = self._compute_lexical_scores(request.query, filtered_chunks)

        # 3. Combine, deduplicate, threshold, and rank
        total_weight = (request.semantic_weight + request.keyword_weight) or 1.0
        w_sem = request.semantic_weight / total_weight
        w_kw = request.keyword_weight / total_weight

        scored: list[tuple[float, float, float, RagChunk]] = []
        for cid, chunk in chunk_by_id.items():
            s_score = semantic_scores.get(cid, 0.0)
            k_score = keyword_scores.get(cid, 0.0)
            combined = round(w_sem * s_score + w_kw * k_score, 4)
            if combined >= request.min_score:
                scored.append((combined, s_score, k_score, chunk))

        scored.sort(key=lambda item: (-item[0], -item[1], item[3].page_number))

        results: list[RetrievalResultItem] = []
        seen_text_keys: set[tuple[str, str]] = set()
        for combined, s_score, k_score, chunk in scored:
            dedup_key = (chunk.source_block_id, chunk.content_language)
            if dedup_key in seen_text_keys and len(results) >= request.top_k:
                continue
            seen_text_keys.add(dedup_key)

            excerpt = chunk.text[:240]
            src_ref = SourceReference(
                document_id=chunk.document_id,
                page_id=f"{chunk.document_id}_p{chunk.page_number:04d}",
                page_number=chunk.page_number,
                block_id=chunk.source_block_id,
                section_id=chunk.section_id,
                bounding_box=chunk.bounding_box,
                excerpt=excerpt,
            )
            results.append(
                RetrievalResultItem(
                    chunk_id=chunk.chunk_id,
                    text=chunk.text,
                    relevance_score=min(1.0, combined),
                    semantic_score=s_score,
                    keyword_score=k_score,
                    source_document_id=chunk.document_id,
                    source_block_id=chunk.source_block_id,
                    linked_block_ids=chunk.linked_block_ids,
                    page_number=chunk.page_number,
                    section_id=chunk.section_id,
                    section_title=chunk.section_title,
                    section_path=chunk.section_path,
                    content_language=chunk.content_language,
                    original_language=chunk.original_language,
                    provenance=chunk.provenance,
                    translation_id=chunk.translation_id,
                    bounding_box=chunk.bounding_box,
                    source_reference=src_ref,
                )
            )
            if len(results) >= request.top_k:
                break

        return results

    @staticmethod
    def _filter_chunks(
        chunks: list[RagChunk],
        *,
        section_id: str | None,
        content_language: str | None,
    ) -> list[RagChunk]:
        out = chunks
        if section_id:
            out = [c for c in out if c.section_id == section_id]
        if content_language:
            lang = content_language.strip().lower()
            out = [c for c in out if c.content_language.lower() == lang]
        return out

    @staticmethod
    def _compute_lexical_scores(query: str, chunks: list[RagChunk]) -> dict[str, float]:
        q_tokens = [t.lower() for t in _TOKEN_RE.findall(query) if len(t) >= 2]
        if not q_tokens or not chunks:
            return {}

        doc_tokens = [[t.lower() for t in _TOKEN_RE.findall(c.text)] for c in chunks]
        avg_dl = max(1.0, sum(len(dt) for dt in doc_tokens) / len(doc_tokens))
        n_docs = len(chunks)

        df: Counter[str] = Counter()
        for dt in doc_tokens:
            df.update(set(dt))

        k1 = 1.5
        b = 0.75
        raw_scores: dict[str, float] = {}
        max_raw = 0.0

        for chunk, dt in zip(chunks, doc_tokens):
            tf = Counter(dt)
            dl = len(dt)
            score = 0.0
            for qt in q_tokens:
                if qt not in tf:
                    continue
                idf = math.log(1.0 + (n_docs - df[qt] + 0.5) / (df[qt] + 0.5))
                freq = tf[qt]
                denom = freq + k1 * (1.0 - b + b * (dl / avg_dl))
                score += idf * (freq * (k1 + 1.0)) / max(denom, 1e-6)
            if score > 0:
                raw_scores[chunk.chunk_id] = score
                max_raw = max(max_raw, score)

        if max_raw <= 0:
            return {}
        return {cid: round(val / max_raw, 4) for cid, val in raw_scores.items()}
