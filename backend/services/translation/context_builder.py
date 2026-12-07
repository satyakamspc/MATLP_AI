"""Bounded academic context builder for context-aware block translation."""

from dataclasses import dataclass, field

from backend.schemas.common import BlockType
from backend.schemas.document import Block, Document, Section
from backend.schemas.glossary import GlossaryEntry
from backend.services.translation.glossary_service import GlossaryService


@dataclass(frozen=True)
class TranslationContext:
    """Structured bounded context assembled for translating a single Block."""

    document_title: str | None
    subject: str
    chapter_or_section: str | None
    previous_paragraph: str | None
    current_text: str
    following_paragraph: str | None
    glossary_entries: list[GlossaryEntry] = field(default_factory=list)
    glossary_version: str = "v0_empty"
    related_equations: list[str] = field(default_factory=list)
    existing_term_translations: dict[str, str] = field(default_factory=dict)


class AcademicContextBuilder:
    """Collects bounded document, section, neighbor, glossary, and equation context."""

    def __init__(self, *, max_neighbor_chars: int = 400) -> None:
        self.max_neighbor_chars = max_neighbor_chars

    def build(
        self,
        *,
        document: Document,
        target_block: Block,
        sanitized_map: dict[str, str],
        glossary_service: GlossaryService,
        source_language: str,
        target_language: str,
        subject: str,
        use_glossary: bool = True,
        prior_translations: dict[str, str] | None = None,
        preloaded_glossary: list[GlossaryEntry] | None = None,
        section_by_id: dict[str, Section] | None = None,
        ordered_blocks: list[Block] | None = None,
    ) -> TranslationContext:
        """Assemble bounded academic context without passing the entire document."""
        if section_by_id is None:
            section_by_id = {s.section_id: s for s in document.sections}
        if ordered_blocks is None:
            ordered_blocks = [
                blk
                for page in document.pages
                for blk in page.blocks
                if blk.block_type != BlockType.IMAGE and (blk.content or "").strip()
            ]

        idx = next(
            (i for i, b in enumerate(ordered_blocks) if b.block_id == target_block.block_id),
            None,
        )
        prev_text = None
        next_text = None
        if idx is not None:
            if idx > 0:
                prev_blk = ordered_blocks[idx - 1]
                prev_text = self._clip(sanitized_map.get(prev_blk.block_id, prev_blk.content or ""))
            if idx + 1 < len(ordered_blocks):
                next_blk = ordered_blocks[idx + 1]
                next_text = self._clip(sanitized_map.get(next_blk.block_id, next_blk.content or ""))

        current_text = sanitized_map.get(target_block.block_id, target_block.content or "")
        section_title = (
            section_by_id[target_block.section_id].title
            if target_block.section_id and target_block.section_id in section_by_id
            else None
        )

        # Collect nearby equations in the same page/section
        related_equations: list[str] = []
        for page in document.pages:
            if page.page_number != target_block.page_number:
                continue
            for blk in page.blocks:
                if blk.block_type == BlockType.EQUATION and blk.content:
                    related_equations.append(self._clip(blk.content, limit=180))

        glossary_entries: list[GlossaryEntry] = []
        glossary_version = "disabled"
        if use_glossary:
            glossary_entries, glossary_version = glossary_service.lookup_relevant_entries(
                text=current_text,
                source_language=source_language,
                target_language=target_language,
                subject=subject,
                owner_id=document.owner_id,
                preloaded_entries=preloaded_glossary,
            )

        existing_terms: dict[str, str] = {}
        if prior_translations and glossary_entries:
            # Surface already-confirmed translations for terms seen in earlier section blocks
            for entry in glossary_entries:
                existing_terms[entry.term] = entry.preferred_translation

        return TranslationContext(
            document_title=document.title or document.filename,
            subject=subject,
            chapter_or_section=section_title,
            previous_paragraph=prev_text,
            current_text=current_text,
            following_paragraph=next_text,
            glossary_entries=glossary_entries,
            glossary_version=glossary_version,
            related_equations=related_equations[:3],
            existing_term_translations=existing_terms,
        )

    def _clip(self, text: str, limit: int | None = None) -> str:
        cap = limit or self.max_neighbor_chars
        cleaned = " ".join(text.split())
        if len(cleaned) <= cap:
            return cleaned
        return cleaned[: cap - 3] + "..."
