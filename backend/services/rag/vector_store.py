"""Persistent ChromaDB vector store with metadata filtering and user/document isolation."""

from pathlib import Path
from typing import Any

import chromadb

from backend.schemas.rag import RagChunk


class ChromaVectorStore:
    """Manages persistent ChromaDB collections with strict owner and document isolation."""

    def __init__(
        self,
        *,
        persist_dir: Path | str,
        collection_name: str = "matlp_academic_chunks",
    ) -> None:
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name
        self._client = chromadb.PersistentClient(path=str(self.persist_dir))
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def upsert_document_chunks(
        self,
        *,
        document_id: str,
        owner_id: str | None,
        chunks: list[RagChunk],
        embeddings: list[list[float]],
    ) -> int:
        """Atomically replace all vector chunks for a document so stale chunks never remain."""
        self.delete_document_chunks(document_id=document_id, owner_id=owner_id)
        if not chunks:
            return 0

        owner_scope = owner_id or "anonymous"
        ids: list[str] = []
        docs: list[str] = []
        metadatas: list[dict[str, str | int | float | bool]] = []

        for chunk in chunks:
            ids.append(chunk.chunk_id)
            docs.append(chunk.text)
            metadatas.append(
                {
                    "document_id": chunk.document_id,
                    "owner_scope": owner_scope,
                    "source_block_id": chunk.source_block_id,
                    "original_language": chunk.original_language,
                    "content_language": chunk.content_language,
                    "section_id": chunk.section_id or "",
                    "section_title": chunk.section_title or "",
                    "page_number": int(chunk.page_number),
                    "block_type": chunk.block_type,
                    "provenance": chunk.provenance.value,
                    "translation_id": chunk.translation_id or "",
                    "embedding_model": chunk.embedding_model,
                    "index_version": chunk.index_version,
                }
            )

        self._collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=docs,
            metadatas=metadatas,
        )
        return len(ids)

    def delete_document_chunks(self, *, document_id: str, owner_id: str | None) -> None:
        """Delete all vector chunks belonging to a document within its owner scope."""
        owner_scope = owner_id or "anonymous"
        self._collection.delete(
            where={
                "$and": [
                    {"document_id": {"$eq": document_id}},
                    {"owner_scope": {"$eq": owner_scope}},
                ]
            }
        )

    def count_document_chunks(self, *, document_id: str, owner_id: str | None) -> int:
        owner_scope = owner_id or "anonymous"
        res = self._collection.get(
            where={
                "$and": [
                    {"document_id": {"$eq": document_id}},
                    {"owner_scope": {"$eq": owner_scope}},
                ]
            },
            include=[],
        )
        return len(res.get("ids") or [])

    def query(
        self,
        *,
        query_embedding: list[float],
        owner_id: str | None,
        document_ids: list[str] | None = None,
        content_language: str | None = None,
        section_id: str | None = None,
        top_k: int = 5,
    ) -> list[tuple[str, float]]:
        """Query ChromaDB with strict owner_scope filtering, returning [(chunk_id, cosine_sim)]."""
        owner_scope = owner_id or "anonymous"
        clauses: list[dict[str, Any]] = [{"owner_scope": {"$eq": owner_scope}}]

        if document_ids:
            if len(document_ids) == 1:
                clauses.append({"document_id": {"$eq": document_ids[0]}})
            else:
                clauses.append({"document_id": {"$in": document_ids}})
        if content_language:
            clauses.append({"content_language": {"$eq": content_language.strip().lower()}})
        if section_id:
            clauses.append({"section_id": {"$eq": section_id}})

        where_filter: dict[str, Any] = clauses[0] if len(clauses) == 1 else {"$and": clauses}

        total_in_collection = self._collection.count()
        if total_in_collection == 0:
            return []

        n_results = min(max(1, top_k), total_in_collection)
        raw = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            where=where_filter,
            include=["distances"],
        )
        ids_list = (raw.get("ids") or [[]])[0]
        dist_list = (raw.get("distances") or [[]])[0]

        hits: list[tuple[str, float]] = []
        for cid, dist in zip(ids_list, dist_list):
            # Chroma cosine distance = 1 - cosine_similarity -> map cleanly to [0, 1]
            sim = max(0.0, min(1.0, 1.0 - float(dist)))
            hits.append((str(cid), round(sim, 4)))
        return hits
