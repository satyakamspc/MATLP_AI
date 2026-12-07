"""Structure-aware academic chunker preserving headings, tables, equations, and traceability."""

import hashlib
import re

from backend.schemas.common import BlockType
from backend.schemas.document import Block, Document, Section
from backend.schemas.glossary import GlossaryEntry
from backend.schemas.rag import ContentProvenance, RagChunk
from backend.schemas.translation import BlockTranslationRecord, TranslationStatus

_DEFINITION_CUE_RE = re.compile(
    r"^(?:definition|theorem|lemma|axiom|corollary|proposition)\b|\b(?:is defined as|refers to|means that)\b",
    re.IGNORECASE,
)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?।॥])\s+")


class StructureAwareChunker:
    """Converts normalized Document blocks, translations, and glossary items into RagChunks."""

    def __init__(self, *, max_chars: int = 900, overlap_chars: int = 150) -> None:
        self.max_chars = max(200, max_chars)
        self.overlap_chars = max(0, min(overlap_chars, self.max_chars // 2))

    def build_chunks(
        self,
        *,
        document: Document,
        source_language: str,
        embedding_model: str,
        index_version: str,
        sanitized_map: dict[str, str] | None = None,
        translations: list[BlockTranslationRecord] | None = None,
        glossary_entries: list[GlossaryEntry] | None = None,
    ) -> list[RagChunk]:
        """Build structure-aware chunks from document blocks, translations, and glossary entries."""
        section_by_id = {s.section_id: s for s in document.sections}
        section_paths = self._build_section_paths(document.sections)
        san_map = sanitized_map or {}

        chunks: list[RagChunk] = []
        seen_signatures: set[tuple[str, str, str]] = set()

        for page in document.pages:
            raw_units = self._group_page_blocks(page.blocks, san_map=san_map)
            for unit_blocks, combined_text, unit_type in raw_units:
                anchor = unit_blocks[0]
                provenance = self._resolve_block_provenance(anchor)
                sec_id = anchor.section_id
                sec_title = section_by_id[sec_id].title if sec_id and sec_id in section_by_id else None
                sec_path = section_paths.get(sec_id, []) if sec_id else []

                if unit_type == BlockType.TABLE.value:
                    sub_texts = self._split_table_safely(combined_text)
                else:
                    sub_texts = self._split_long_text(combined_text)

                total_parts = len(sub_texts)
                for part_idx, part_text in enumerate(sub_texts):
                    sig = (anchor.block_id, source_language, part_text)
                    if sig in seen_signatures:
                        continue
                    seen_signatures.add(sig)
                    chunks.append(
                        RagChunk(
                            chunk_id=self._stable_chunk_id(
                                document_id=document.document_id,
                                key=f"{anchor.block_id}:{source_language}:{provenance.value}:{part_idx}",
                            ),
                            document_id=document.document_id,
                            owner_id=document.owner_id,
                            source_block_id=anchor.block_id,
                            linked_block_ids=[b.block_id for b in unit_blocks],
                            original_language=source_language,
                            content_language=source_language,
                            section_id=sec_id,
                            section_title=sec_title,
                            section_path=sec_path,
                            page_number=page.page_number,
                            block_type=unit_type,
                            bounding_box=anchor.bounding_box,
                            provenance=provenance,
                            text=part_text,
                            chunk_index=part_idx,
                            total_chunks_for_block=total_parts,
                            embedding_model=embedding_model,
                            index_version=index_version,
                        )
                    )

        # Index approved/completed translated content alongside original chunks
        block_by_id = {b.block_id: b for p in document.pages for b in p.blocks}
        for tx in translations or []:
            if tx.translation_status not in {TranslationStatus.COMPLETED, TranslationStatus.NEEDS_REVIEW}:
                continue
            tx_text = (tx.translated_content or "").strip()
            if not tx_text:
                continue
            src_blk = block_by_id.get(tx.block_id)
            if src_blk is None or src_blk.block_type in {BlockType.HEADER, BlockType.FOOTER, BlockType.IMAGE}:
                continue

            sec_id = src_blk.section_id
            sec_title = section_by_id[sec_id].title if sec_id and sec_id in section_by_id else None
            sec_path = section_paths.get(sec_id, []) if sec_id else []
            sub_texts = self._split_long_text(tx_text)
            for part_idx, part_text in enumerate(sub_texts):
                sig = (tx.block_id, tx.target_language, part_text)
                if sig in seen_signatures:
                    continue
                seen_signatures.add(sig)
                chunks.append(
                    RagChunk(
                        chunk_id=self._stable_chunk_id(
                            document_id=document.document_id,
                            key=f"{tx.block_id}:{tx.target_language}:{tx.translation_id}:{part_idx}",
                        ),
                        document_id=document.document_id,
                        owner_id=document.owner_id,
                        source_block_id=tx.block_id,
                        linked_block_ids=[tx.block_id],
                        original_language=tx.source_language,
                        content_language=tx.target_language,
                        translation_id=tx.translation_id,
                        section_id=sec_id,
                        section_title=sec_title,
                        section_path=sec_path,
                        page_number=tx.page_number,
                        block_type=src_blk.block_type.value,
                        bounding_box=src_blk.bounding_box,
                        provenance=ContentProvenance.TRANSLATED,
                        text=part_text,
                        chunk_index=part_idx,
                        total_chunks_for_block=len(sub_texts),
                        embedding_model=embedding_model,
                        index_version=index_version,
                    )
                )

        # Index relevant glossary entries scoped to the document
        for entry in glossary_entries or []:
            text = (
                f"Glossary ({entry.subject}): {entry.term} [{entry.source_language} -> {entry.target_language}] "
                f"= {entry.preferred_translation}."
            )
            if entry.definition:
                text += f" Definition: {entry.definition}"
            if entry.example:
                text += f" Example: {entry.example}"

            chunks.append(
                RagChunk(
                    chunk_id=self._stable_chunk_id(
                        document_id=document.document_id,
                        key=f"glossary:{entry.glossary_entry_id}:v{entry.version}",
                    ),
                    document_id=document.document_id,
                    owner_id=document.owner_id,
                    source_block_id=f"glossary:{entry.glossary_entry_id}",
                    linked_block_ids=[],
                    original_language=entry.source_language,
                    content_language=entry.target_language,
                    section_title=f"Glossary ({entry.subject})",
                    section_path=["Glossary", entry.subject],
                    page_number=1,
                    block_type="glossary_entry",
                    provenance=ContentProvenance.GLOSSARY,
                    text=text,
                    embedding_model=embedding_model,
                    index_version=index_version,
                )
            )

        return chunks

    def _group_page_blocks(
        self,
        blocks: list[Block],
        *,
        san_map: dict[str, str],
    ) -> list[tuple[list[Block], str, str]]:
        """Group headings, definitions, and equations with adjacent context within max_chars."""
        eligible = [
            b
            for b in blocks
            if b.block_type not in {BlockType.IMAGE, BlockType.HEADER, BlockType.FOOTER}
            and (san_map.get(b.block_id, b.content or "")).strip()
        ]
        if not eligible:
            return []

        units: list[tuple[list[Block], str, str]] = []
        idx = 0
        while idx < len(eligible):
            curr = eligible[idx]
            curr_text = san_map.get(curr.block_id, curr.content or "").strip()

            # Keep tables intact as standalone units
            if curr.block_type == BlockType.TABLE:
                units.append(([curr], curr_text, BlockType.TABLE.value))
                idx += 1
                continue

            group_blocks = [curr]
            group_parts = [curr_text]
            group_type = curr.block_type.value

            # Attach heading to following content in same section
            if curr.block_type == BlockType.HEADING and idx + 1 < len(eligible):
                nxt = eligible[idx + 1]
                nxt_text = san_map.get(nxt.block_id, nxt.content or "").strip()
                if (
                    nxt.block_type != BlockType.TABLE
                    and nxt.section_id == curr.section_id
                    and len(curr_text) + len(nxt_text) + 2 <= self.max_chars
                ):
                    group_blocks.append(nxt)
                    group_parts.append(nxt_text)
                    group_type = nxt.block_type.value
                    idx += 1
            # Keep equations paired with immediate explanation when compact
            elif curr.block_type == BlockType.EQUATION and idx + 1 < len(eligible):
                nxt = eligible[idx + 1]
                nxt_text = san_map.get(nxt.block_id, nxt.content or "").strip()
                if (
                    nxt.block_type == BlockType.PARAGRAPH
                    and nxt.section_id == curr.section_id
                    and len(curr_text) + len(nxt_text) + 2 <= self.max_chars
                ):
                    group_blocks.append(nxt)
                    group_parts.append(nxt_text)
                    idx += 1
            # Keep short definition/prose with following equation or explanation
            elif idx + 1 < len(eligible):
                nxt = eligible[idx + 1]
                nxt_text = san_map.get(nxt.block_id, nxt.content or "").strip()
                combined_len = len(curr_text) + len(nxt_text) + 2
                should_merge = (
                    (nxt.block_type == BlockType.EQUATION and combined_len <= self.max_chars)
                    or (
                        _DEFINITION_CUE_RE.search(curr_text)
                        and nxt.block_type in {BlockType.PARAGRAPH, BlockType.LIST_ITEM}
                        and combined_len <= self.max_chars
                    )
                    or (len(curr_text) < 40 and nxt.block_type != BlockType.HEADING and combined_len <= self.max_chars)
                )
                if should_merge and nxt.section_id == curr.section_id:
                    group_blocks.append(nxt)
                    group_parts.append(nxt_text)
                    idx += 1

            combined = "\n\n".join(group_parts).strip()
            # Merge tiny trailing fragment into previous non-table unit if same section
            if (
                len(combined) < 25
                and units
                and units[-1][2] != BlockType.TABLE.value
                and units[-1][0][0].section_id == group_blocks[0].section_id
                and len(units[-1][1]) + len(combined) + 2 <= int(self.max_chars * 1.2)
            ):
                prev_blks, prev_txt, prev_type = units[-1]
                units[-1] = (prev_blks + group_blocks, f"{prev_txt}\n\n{combined}", prev_type)
            else:
                units.append((group_blocks, combined, group_type))
            idx += 1

        return units

    def _split_long_text(self, text: str) -> list[str]:
        cleaned = text.strip()
        if len(cleaned) <= self.max_chars:
            return [cleaned]

        sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(cleaned) if s.strip()]
        if len(sentences) <= 1:
            return self._hard_split_with_overlap(cleaned)

        chunks: list[str] = []
        current: list[str] = []
        current_len = 0

        for sent in sentences:
            if len(sent) > self.max_chars:
                if current:
                    chunks.append(" ".join(current))
                    current = []
                    current_len = 0
                chunks.extend(self._hard_split_with_overlap(sent))
                continue

            added = len(sent) + (1 if current else 0)
            if current and current_len + added > self.max_chars:
                chunks.append(" ".join(current))
                # Carry sentence-level overlap within overlap_chars budget
                overlap_parts: list[str] = []
                overlap_len = 0
                for prev_s in reversed(current):
                    if overlap_len + len(prev_s) + 1 <= self.overlap_chars:
                        overlap_parts.insert(0, prev_s)
                        overlap_len += len(prev_s) + 1
                    else:
                        break
                current = overlap_parts + [sent]
                current_len = sum(len(s) for s in current) + max(0, len(current) - 1)
            else:
                current.append(sent)
                current_len += added

        if current:
            chunks.append(" ".join(current))
        return chunks

    def _hard_split_with_overlap(self, text: str) -> list[str]:
        words = text.split()
        if not words:
            return [text]
        chunks: list[str] = []
        start = 0
        while start < len(words):
            buf: list[str] = []
            buf_len = 0
            idx = start
            while idx < len(words):
                w = words[idx]
                if buf and buf_len + len(w) + 1 > self.max_chars:
                    break
                buf.append(w)
                buf_len += len(w) + (1 if len(buf) > 1 else 0)
                idx += 1
            chunks.append(" ".join(buf))
            if idx >= len(words):
                break
            # Step back by overlap characters
            back_chars = 0
            back_idx = idx
            while back_idx > start + 1 and back_chars < self.overlap_chars:
                back_idx -= 1
                back_chars += len(words[back_idx]) + 1
            start = max(start + 1, back_idx)
        return chunks

    def _split_table_safely(self, markdown_table: str) -> list[str]:
        if len(markdown_table) <= int(self.max_chars * 1.5):
            return [markdown_table]
        lines = [ln for ln in markdown_table.splitlines() if ln.strip()]
        if len(lines) <= 3:
            return [markdown_table]

        header_block = lines[:2]  # | col | ...\n| --- | ...
        header_len = sum(len(h) + 1 for h in header_block)
        parts: list[str] = []
        curr_rows: list[str] = list(header_block)
        curr_len = header_len

        for row in lines[2:]:
            if len(curr_rows) > 2 and curr_len + len(row) + 1 > self.max_chars:
                parts.append("\n".join(curr_rows))
                curr_rows = list(header_block) + [row]
                curr_len = header_len + len(row) + 1
            else:
                curr_rows.append(row)
                curr_len += len(row) + 1
        if len(curr_rows) > 2:
            parts.append("\n".join(curr_rows))
        return parts or [markdown_table]

    @staticmethod
    def _resolve_block_provenance(block: Block) -> ContentProvenance:
        if block.ocr_metadata is None:
            return ContentProvenance.ORIGINAL
        if block.ocr_metadata.corrected_at is not None:
            return ContentProvenance.OCR_CORRECTED
        return ContentProvenance.OCR_RAW

    @staticmethod
    def _build_section_paths(sections: list[Section]) -> dict[str, list[str]]:
        by_id = {s.section_id: s for s in sections}
        paths: dict[str, list[str]] = {}
        for sec in sections:
            chain: list[str] = []
            curr: Section | None = sec
            visited: set[str] = set()
            while curr is not None and curr.section_id not in visited:
                visited.add(curr.section_id)
                chain.append(curr.title)
                curr = by_id.get(curr.parent_section_id) if curr.parent_section_id else None
            paths[sec.section_id] = list(reversed(chain))
        return paths

    @staticmethod
    def _stable_chunk_id(*, document_id: str, key: str) -> str:
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]
        return f"{document_id}_chk_{digest}"
