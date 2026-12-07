"""Selective OCR target detection using Module 1 extraction results."""

from dataclasses import dataclass, field

import cv2
import numpy as np

from backend.schemas.common import BlockType
from backend.schemas.document import Asset, Block, Document, Page
from backend.storage.base import StorageBackend


@dataclass(frozen=True)
class OcrTarget:
    """Represents either a full page or an image region on a page selected for OCR."""

    page_number: int
    mode: str  # "full_page" | "image_region"
    reason: str
    block_id: str | None = None
    asset_id: str | None = None


@dataclass
class OcrDetectionPlan:
    """Pages and regions selected for OCR alongside skipped digital pages."""

    targets: list[OcrTarget] = field(default_factory=list)
    skipped_pages: dict[int, str] = field(default_factory=dict)


class OcrTargetDetector:
    """Decides which pages or embedded image regions require OCR, skipping reliable digital pages."""

    def __init__(self, storage: StorageBackend) -> None:
        self.storage = storage

    def build_plan(
        self,
        document: Document,
        *,
        page_numbers: list[int] | None = None,
        force: bool = False,
    ) -> OcrDetectionPlan:
        """Inspect Module 1 pages/metrics and identify targets needing OCR."""
        plan = OcrDetectionPlan()
        asset_by_id = {asset.asset_id: asset for asset in document.assets}
        requested = set(page_numbers) if page_numbers else None

        for page in document.pages:
            if requested is not None and page.page_number not in requested:
                plan.skipped_pages[page.page_number] = "not_in_requested_pages"
                continue

            if force:
                plan.targets.append(
                    OcrTarget(
                        page_number=page.page_number,
                        mode="full_page",
                        reason="forced_full_page_ocr",
                    )
                )
                continue

            metrics = page.extraction_metrics
            if page.needs_ocr or metrics.needs_ocr:
                reason = metrics.ocr_reason or "flagged_needs_ocr"
                plan.targets.append(
                    OcrTarget(
                        page_number=page.page_number,
                        mode="full_page",
                        reason=reason,
                    )
                )
                continue

            if metrics.char_count < 30 and metrics.image_block_count > 0:
                plan.targets.append(
                    OcrTarget(
                        page_number=page.page_number,
                        mode="full_page",
                        reason="low_extractable_text_with_images",
                    )
                )
                continue

            # Mixed digital page check: inspect large image blocks for text-like visual regions
            region_targets = self._detect_text_bearing_image_regions(page, asset_by_id)
            if region_targets:
                plan.targets.extend(region_targets)
            else:
                plan.skipped_pages[page.page_number] = "reliable_digital_text_present"

        return plan

    def _detect_text_bearing_image_regions(
        self,
        page: Page,
        asset_by_id: dict[str, Asset],
    ) -> list[OcrTarget]:
        targets: list[OcrTarget] = []
        for block in page.blocks:
            if block.block_type != BlockType.IMAGE or not block.asset_id:
                continue
            if block.bounding_box.width < 120.0 or block.bounding_box.height < 60.0:
                continue
            asset = asset_by_id.get(block.asset_id)
            if asset is None or not self.storage.exists(asset.storage_key):
                continue

            try:
                img_bytes = self.storage.read_bytes(asset.storage_key)
                if self._has_text_like_edges(img_bytes):
                    targets.append(
                        OcrTarget(
                            page_number=page.page_number,
                            mode="image_region",
                            reason="mixed_page_image_region_potential_text",
                            block_id=block.block_id,
                            asset_id=asset.asset_id,
                        )
                    )
            except Exception:
                continue
        return targets

    @staticmethod
    def _has_text_like_edges(image_bytes: bytes) -> bool:
        """Heuristic using horizontal morphological gradient to spot text-dense image regions."""
        arr = np.frombuffer(image_bytes, dtype=np.uint8)
        gray = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
        if gray is None or gray.size == 0:
            return False
        h, w = gray.shape[:2]
        if w < 100 or h < 40:
            return False

        edges = cv2.Canny(gray, 80, 180)
        edge_density = float(np.count_nonzero(edges)) / float(edges.size)
        # Uniform fills/simple boxes have very low edge density; dense text/scans sit in ~0.03..0.45
        return 0.025 <= edge_density <= 0.50
