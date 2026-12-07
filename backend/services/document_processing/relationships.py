"""Semantic block classification, section hierarchy building, and image-caption linking."""

import re

from backend.schemas.common import BlockRelationship, BlockType, RelationshipType
from backend.schemas.document import Block, Page, Section

_CAPTION_PREFIX_RE = re.compile(
    r"^(?:fig(?:ure)?|table|diagram|chart|plate|image|photo|exhibit)\s*\d*[\.:–-]?\s+",
    re.IGNORECASE,
)
_TABLE_CAPTION_RE = re.compile(r"^table\s*\d*", re.IGNORECASE)
_NUMBERED_HEADING_RE = re.compile(r"^(?:(\d+(?:\.\d+)*)\.?\s+\S|(?:chapter|section|unit|module)\s+\d+\b)", re.IGNORECASE)
_LIST_ITEM_RE = re.compile(r"^(?:[•\-\*▪◦]|\(?\d+[.)]|[a-zA-Z][.)])\s+")
_EQ_CONTEXT_RE = re.compile(r"\b(?:eq(?:uation)?\.?|formula|where|denotes|defined\s+as|given\s+by)\b", re.IGNORECASE)


class BlockClassifierAndLinker:
    """Classifies text blocks, constructs sections, and links images, captions, and reading flow."""

    def process(
        self,
        *,
        document_id: str,
        pages: list[Page],
        body_font_size: float,
    ) -> list[Section]:
        """Classify blocks, build Section tree, and attach typed relationships."""
        for page in pages:
            self._classify_page_blocks(page=page, body_font_size=body_font_size)
            self._link_visuals_and_captions(page=page)
            self._link_equations_and_notes(page=page)
            self._link_sequential_flow(page=page)

        return self._build_sections(document_id=document_id, pages=pages, body_font_size=body_font_size)

    def _classify_page_blocks(self, *, page: Page, body_font_size: float) -> None:
        preserved_types = {
            BlockType.IMAGE,
            BlockType.TABLE,
            BlockType.EQUATION,
            BlockType.SPEAKER_NOTES,
        }
        for block in page.blocks:
            if block.block_type in preserved_types or not block.content:
                continue
            if block.source_metadata.get("explicit_block_type"):
                continue

            text = block.content.strip()
            meta = block.source_metadata
            font_size = float(meta.get("dominant_font_size", body_font_size))
            is_bold = bool(meta.get("is_bold", False))
            word_count = len(text.split())
            line_count = int(meta.get("line_count", 1))

            if _CAPTION_PREFIX_RE.match(text):
                block.block_type = BlockType.CAPTION
                continue

            # Conservative margin header/footer check
            if word_count <= 10 and font_size <= body_font_size * 0.92:
                if block.bounding_box.y1 <= page.height * 0.07:
                    block.block_type = BlockType.HEADER
                    continue
                if block.bounding_box.y0 >= page.height * 0.93:
                    block.block_type = BlockType.FOOTER
                    continue

            if self._looks_like_heading(
                text=text,
                font_size=font_size,
                body_font_size=body_font_size,
                is_bold=is_bold,
                word_count=word_count,
                line_count=line_count,
            ):
                block.block_type = BlockType.HEADING
                continue

            if _LIST_ITEM_RE.match(text):
                block.block_type = BlockType.LIST_ITEM
                continue

            block.block_type = BlockType.PARAGRAPH

    @staticmethod
    def _looks_like_heading(
        *,
        text: str,
        font_size: float,
        body_font_size: float,
        is_bold: bool,
        word_count: int,
        line_count: int,
    ) -> bool:
        if word_count > 16 or line_count > 3:
            return False
        if font_size >= body_font_size * 1.18:
            return True
        if is_bold and font_size >= body_font_size * 0.98 and not text.endswith((".", "?", "!")):
            return True
        if _NUMBERED_HEADING_RE.match(text) and word_count <= 12 and not text.endswith("."):
            return True
        return False

    def _link_visuals_and_captions(self, *, page: Page) -> None:
        images = [b for b in page.blocks if b.block_type == BlockType.IMAGE]
        tables = [b for b in page.blocks if b.block_type == BlockType.TABLE]
        if not images and not tables:
            return

        captions = [b for b in page.blocks if b.block_type == BlockType.CAPTION]
        used_targets: set[str] = set()

        for cap in captions:
            is_table_cap = bool(_TABLE_CAPTION_RE.match((cap.content or "").strip()))
            candidate_pool = (tables or images) if is_table_cap else (images or tables)
            best_target: Block | None = None
            best_score = float("inf")
            best_placement = "below"

            for target in candidate_pool:
                if target.block_id in used_targets:
                    continue
                score, placement = self._caption_image_distance(img=target, cap=cap)
                if score is not None and score < best_score:
                    best_score = score
                    best_target = target
                    best_placement = placement

            if best_target is not None:
                used_targets.add(best_target.block_id)
                rel_meta = {
                    "distance_pt": round(best_score, 2),
                    "placement": best_placement,
                    "target_type": best_target.block_type.value,
                }
                cap.relationships.append(
                    BlockRelationship(
                        target_block_id=best_target.block_id,
                        relationship_type=RelationshipType.CAPTION_FOR,
                        confidence=0.95,
                        metadata=rel_meta,
                    )
                )
                best_target.relationships.append(
                    BlockRelationship(
                        target_block_id=cap.block_id,
                        relationship_type=RelationshipType.DESCRIBED_BY,
                        confidence=0.95,
                        metadata=rel_meta,
                    )
                )

    @staticmethod
    def _link_equations_and_notes(*, page: Page) -> None:
        ordered = page.blocks
        for idx, block in enumerate(ordered):
            if block.block_type == BlockType.EQUATION:
                for neighbor_idx in (idx - 1, idx + 1):
                    if 0 <= neighbor_idx < len(ordered):
                        neighbor = ordered[neighbor_idx]
                        if neighbor.block_type in (BlockType.PARAGRAPH, BlockType.LIST_ITEM) and neighbor.content:
                            has_cue = bool(_EQ_CONTEXT_RE.search(neighbor.content))
                            rel_type = RelationshipType.EXPLAINS if has_cue or neighbor_idx > idx else RelationshipType.REFERENCES
                            neighbor.relationships.append(
                                BlockRelationship(
                                    target_block_id=block.block_id,
                                    relationship_type=rel_type,
                                    confidence=0.85 if has_cue else 0.7,
                                )
                            )
                            block.relationships.append(
                                BlockRelationship(
                                    target_block_id=neighbor.block_id,
                                    relationship_type=RelationshipType.DESCRIBED_BY,
                                    confidence=0.85 if has_cue else 0.7,
                                )
                            )
            elif block.block_type == BlockType.SPEAKER_NOTES:
                lead = next((b for b in ordered if b.block_type != BlockType.SPEAKER_NOTES), None)
                if lead is not None:
                    block.relationships.append(
                        BlockRelationship(
                            target_block_id=lead.block_id,
                            relationship_type=RelationshipType.EXPLAINS,
                            confidence=0.9,
                            metadata={"scope": "slide"},
                        )
                    )

    @staticmethod
    def _caption_image_distance(*, img: Block, cap: Block) -> tuple[float | None, str]:
        ib = img.bounding_box
        cb = cap.bounding_box

        horizontal_overlap = min(ib.x1, cb.x1) - max(ib.x0, cb.x0)
        center_dx = abs(ib.center_x - cb.center_x)
        if horizontal_overlap <= -40.0 and center_dx > max(ib.width, cb.width):
            return None, ""

        # Caption below image (most common in academic papers)
        if 0.0 <= (cb.y0 - ib.y1) <= 85.0:
            return (cb.y0 - ib.y1) + center_dx * 0.15, "below"
        # Caption above image
        if 0.0 <= (ib.y0 - cb.y1) <= 65.0:
            return (ib.y0 - cb.y1) + center_dx * 0.15 + 5.0, "above"
        return None, ""

    @staticmethod
    def _link_sequential_flow(*, page: Page) -> None:
        ordered = page.blocks
        for idx, block in enumerate(ordered):
            if idx > 0:
                block.relationships.append(
                    BlockRelationship(
                        target_block_id=ordered[idx - 1].block_id,
                        relationship_type=RelationshipType.FOLLOWS,
                        confidence=1.0,
                    )
                )
            if idx + 1 < len(ordered):
                block.relationships.append(
                    BlockRelationship(
                        target_block_id=ordered[idx + 1].block_id,
                        relationship_type=RelationshipType.PRECEDES,
                        confidence=1.0,
                    )
                )

    def _build_sections(
        self,
        *,
        document_id: str,
        pages: list[Page],
        body_font_size: float,
    ) -> list[Section]:
        sections: list[Section] = []
        section_stack: list[Section] = []
        section_counter = 0

        for page in pages:
            for block in page.blocks:
                if block.block_type == BlockType.HEADING and block.content:
                    section_counter += 1
                    level = self._infer_heading_level(block, body_font_size)
                    while section_stack and section_stack[-1].level >= level:
                        section_stack.pop()

                    parent_id = section_stack[-1].section_id if section_stack else None
                    section = Section(
                        section_id=f"sec_{document_id}_{section_counter:04d}",
                        document_id=document_id,
                        title=block.content.replace("\n", " ").strip(),
                        level=level,
                        parent_section_id=parent_id,
                        start_page=page.page_number,
                        end_page=page.page_number,
                        heading_block_id=block.block_id,
                        block_ids=[block.block_id],
                    )
                    sections.append(section)
                    section_stack.append(section)
                    block.section_id = section.section_id
                    block.source_metadata["heading_level"] = level
                elif section_stack:
                    active = section_stack[-1]
                    block.section_id = active.section_id
                    active.block_ids.append(block.block_id)
                    active.end_page = max(active.end_page, page.page_number)

        return sections

    @staticmethod
    def _infer_heading_level(block: Block, body_font_size: float) -> int:
        text = (block.content or "").strip()
        num_match = re.match(r"^(\d+(?:\.\d+)*)\b", text)
        if num_match:
            depth = num_match.group(1).count(".") + 1
            return min(max(depth, 1), 6)

        font_size = float(block.source_metadata.get("dominant_font_size", body_font_size))
        ratio = font_size / max(body_font_size, 1.0)
        if ratio >= 1.55:
            return 1
        if ratio >= 1.28:
            return 2
        return 3
