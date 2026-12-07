"""Unit tests for shared schemas and coordinate primitives."""

import pytest
from pydantic import ValidationError

from backend.schemas.common import BoundingBox


def test_bounding_box_clamps_and_normalizes() -> None:
    bbox = BoundingBox.from_page_coords(-10.0, 20.0, 700.0, 400.0, page_width=600.0, page_height=800.0)
    assert bbox.x0 == 0.0
    assert bbox.y0 == 20.0
    assert bbox.x1 == 600.0
    assert bbox.y1 == 400.0
    assert bbox.normalized_x0 == 0.0
    assert bbox.normalized_x1 == 1.0
    assert bbox.normalized_y1 == 0.5
    assert bbox.width == 600.0
    assert bbox.height == 380.0


def test_bounding_box_rejects_inverted_coords() -> None:
    with pytest.raises(ValidationError):
        BoundingBox(x0=100.0, y0=10.0, x1=50.0, y1=20.0)
    with pytest.raises(ValidationError):
        BoundingBox(x0=10.0, y0=100.0, x1=50.0, y1=20.0)
