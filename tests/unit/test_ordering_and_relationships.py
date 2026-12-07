"""Unit tests for physical/logical reading order and block relationships."""

from backend.schemas.common import BlockType, BoundingBox, PhysicalPosition, RelationshipType
from backend.schemas.document import Block, Page
from backend.services.document_processing.ordering import ReadingOrderResolver
from backend.services.document_processing.relationships import BlockClassifierAndLinker


def _make_block(
    *,
    block_id: str,
    block_type: BlockType,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    content: str | None,
    raw_index: int,
    font_size: float = 11.0,
    is_bold: bool = False,
) -> Block:
    return Block(
        block_id=block_id,
        document_id="doc_test",
        page_id="doc_test_p0001",
        page_number=1,
        block_type=block_type,
        content=content,
        asset_id="ast_1" if block_type == BlockType.IMAGE else None,
        bounding_box=BoundingBox.from_page_coords(x0, y0, x1, y1, 600.0, 800.0),
        physical_position=PhysicalPosition(
            page_number=1,
            x0=x0,
            y0=y0,
            x1=x1,
            y1=y1,
            raw_index=raw_index,
        ),
        reading_order=raw_index,
        source_metadata={"dominant_font_size": font_size, "is_bold": is_bold, "line_count": 1},
    )


def test_two_column_reading_order_keeps_full_width_banner_first() -> None:
    # Intentionally shuffled raw order: right-top, left-bottom, banner, left-top, right-bottom
    blocks = [
        _make_block(block_id="r_top", block_type=BlockType.PARAGRAPH, x0=320, y0=150, x1=550, y1=190, content="R1", raw_index=0),
        _make_block(block_id="l_bot", block_type=BlockType.PARAGRAPH, x0=50, y0=250, x1=270, y1=290, content="L2", raw_index=1),
        _make_block(block_id="banner", block_type=BlockType.PARAGRAPH, x0=50, y0=60, x1=550, y1=100, content="Title", raw_index=2, font_size=18.0),
        _make_block(block_id="l_top", block_type=BlockType.PARAGRAPH, x0=50, y0=150, x1=270, y1=190, content="L1", raw_index=3),
        _make_block(block_id="r_bot", block_type=BlockType.PARAGRAPH, x0=320, y0=250, x1=550, y1=290, content="R2", raw_index=4),
    ]
    page = Page(page_id="doc_test_p0001", document_id="doc_test", page_number=1, width=600.0, height=800.0, blocks=blocks)

    resolved = ReadingOrderResolver().resolve([page])[0]
    ordered_ids = [b.block_id for b in resolved.blocks]

    assert ordered_ids == ["banner", "l_top", "l_bot", "r_top", "r_bot"]
    assert resolved.extraction_metrics.column_count == 2
    assert resolved.blocks[0].physical_position.is_full_width is True
    assert resolved.blocks[1].physical_position.column_index == 0
    assert resolved.blocks[3].physical_position.column_index == 1


def test_caption_and_section_relationships() -> None:
    blocks = [
        _make_block(block_id="h1", block_type=BlockType.PARAGRAPH, x0=50, y0=60, x1=400, y1=85, content="1. Overview", raw_index=0, font_size=16.0, is_bold=True),
        _make_block(block_id="img1", block_type=BlockType.IMAGE, x0=100, y0=110, x1=450, y1=250, content=None, raw_index=1),
        _make_block(block_id="cap1", block_type=BlockType.PARAGRAPH, x0=100, y0=265, x1=450, y1=285, content="Figure 1: System layout", raw_index=2, font_size=10.0),
    ]
    page = Page(page_id="doc_test_p0001", document_id="doc_test", page_number=1, width=600.0, height=800.0, blocks=blocks)
    ReadingOrderResolver().resolve([page])

    sections = BlockClassifierAndLinker().process(document_id="doc_test", pages=[page], body_font_size=11.0)

    assert len(sections) == 1
    assert sections[0].title == "1. Overview"
    assert sections[0].block_ids == ["h1", "img1", "cap1"]

    img_block = page.blocks[1]
    cap_block = page.blocks[2]
    assert cap_block.block_type == BlockType.CAPTION
    assert any(r.relationship_type == RelationshipType.DESCRIBED_BY and r.target_block_id == "cap1" for r in img_block.relationships)
    assert any(r.relationship_type == RelationshipType.CAPTION_FOR and r.target_block_id == "img1" for r in cap_block.relationships)
