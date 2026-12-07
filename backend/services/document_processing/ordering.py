"""Physical column detection and logical reading-order resolution for heterogeneous blocks."""

from backend.schemas.common import BlockType
from backend.schemas.document import Block, Page


class ReadingOrderResolver:
    """Orders heterogeneous blocks per page into logical reading order while preserving physical coordinates."""

    def resolve(self, pages: list[Page]) -> list[Page]:
        """Assign column metadata, per-page reading_order, and document-wide global_reading_order."""
        global_order = 0
        for page in pages:
            ordered_blocks, column_count = self._order_page_blocks(page)
            for idx, block in enumerate(ordered_blocks):
                block.reading_order = idx
                block.global_reading_order = global_order
                global_order += 1

            page.blocks = ordered_blocks
            page.extraction_metrics.column_count = column_count
        return pages

    def _order_page_blocks(self, page: Page) -> tuple[list[Block], int]:
        blocks = list(page.blocks)
        notes_blocks = [b for b in blocks if b.block_type == BlockType.SPEAKER_NOTES]
        content_blocks = [b for b in blocks if b.block_type != BlockType.SPEAKER_NOTES]
        if len(content_blocks) <= 1:
            for block in content_blocks:
                block.physical_position.column_index = 0
                block.physical_position.is_full_width = len(content_blocks) == 1 and block.bounding_box.width >= page.width * 0.6
            return content_blocks + notes_blocks, 1

        gutter_x = self._detect_two_column_gutter(content_blocks, page.width)
        if gutter_x is None:
            sorted_blocks = sorted(content_blocks, key=lambda b: (round(b.bounding_box.y0 / 4.0), b.bounding_box.x0))
            for block in sorted_blocks:
                block.physical_position.column_index = 0
                block.physical_position.is_full_width = block.bounding_box.width >= page.width * 0.65
            return sorted_blocks + notes_blocks, 1

        tolerance = page.width * 0.02
        full_width: list[Block] = []
        column_blocks: list[tuple[int, Block]] = []

        for block in content_blocks:
            bbox = block.bounding_box
            if bbox.x1 <= gutter_x + tolerance:
                block.physical_position.column_index = 0
                block.physical_position.is_full_width = False
                column_blocks.append((0, block))
            elif bbox.x0 >= gutter_x - tolerance:
                block.physical_position.column_index = 1
                block.physical_position.is_full_width = False
                column_blocks.append((1, block))
            else:
                block.physical_position.column_index = 0
                block.physical_position.is_full_width = True
                full_width.append(block)

        full_width.sort(key=lambda b: (b.bounding_box.y0, b.bounding_box.x0))

        # Partition column blocks into vertical bands separated by full-width blocks
        ordered: list[Block] = []
        remaining = list(column_blocks)

        for fw in full_width:
            above = [(col, blk) for col, blk in remaining if blk.bounding_box.center_y < fw.bounding_box.y0]
            remaining = [(col, blk) for col, blk in remaining if blk.bounding_box.center_y >= fw.bounding_box.y0]
            ordered.extend(self._sort_two_column_band(above))
            ordered.append(fw)

        ordered.extend(self._sort_two_column_band(remaining))
        return ordered + notes_blocks, 2

    @staticmethod
    def _sort_two_column_band(items: list[tuple[int, Block]]) -> list[Block]:
        left = sorted((blk for col, blk in items if col == 0), key=lambda b: (b.bounding_box.y0, b.bounding_box.x0))
        right = sorted((blk for col, blk in items if col == 1), key=lambda b: (b.bounding_box.y0, b.bounding_box.x0))
        return left + right

    @staticmethod
    def _detect_two_column_gutter(blocks: list[Block], page_width: float) -> float | None:
        if page_width <= 0:
            return None

        narrow = [b for b in blocks if b.bounding_box.width <= page_width * 0.48]
        if len(narrow) < 4:
            return None

        best_gutter: float | None = None
        best_score = 0

        for frac in (0.46, 0.48, 0.50, 0.52, 0.54):
            candidate = page_width * frac
            tol = page_width * 0.015
            left_count = sum(1 for b in narrow if b.bounding_box.x1 <= candidate + tol)
            right_count = sum(1 for b in narrow if b.bounding_box.x0 >= candidate - tol)
            crossing_narrow = sum(
                1 for b in narrow if b.bounding_box.x0 < candidate - tol and b.bounding_box.x1 > candidate + tol
            )
            if left_count >= 2 and right_count >= 2 and crossing_narrow == 0:
                score = min(left_count, right_count) * 10 + (left_count + right_count)
                if score > best_score:
                    best_score = score
                    best_gutter = candidate

        return best_gutter
