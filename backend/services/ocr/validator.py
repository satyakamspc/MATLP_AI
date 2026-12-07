"""OCR extraction quality assessment and duplicate-text detection against digital blocks."""

from difflib import SequenceMatcher
import re

from backend.schemas.common import BlockType, BoundingBox, OcrReviewStatus, ValidationSeverity
from backend.schemas.document import Block, Page, ValidationIssue

_WS_RE = re.compile(r"\s+")


def _normalize_text(text: str) -> str:
    return _WS_RE.sub(" ", text).strip().lower()


def _bbox_overlap_ratio(a: BoundingBox, b: BoundingBox) -> float:
    ix0 = max(a.x0, b.x0)
    iy0 = max(a.y0, b.y0)
    ix1 = min(a.x1, b.x1)
    iy1 = min(a.y1, b.y1)
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    min_area = max(min(a.area, b.area), 1.0)
    return inter / min_area


class OcrQualityAndDuplicateValidator:
    """Evaluates OCR confidence, low-confidence word ratios, and digital duplicate overlaps."""

    def validate_page_ocr(
        self,
        *,
        page: Page,
        ocr_blocks: list[Block],
        confidence_threshold: float = 65.0,
    ) -> list[ValidationIssue]:
        """Inspect OCR blocks on a page, flag uncertainties/duplicates, and return issues."""
        issues: list[ValidationIssue] = []
        existing_digital = [
            b
            for b in page.blocks
            if b.ocr_metadata is None and b.block_type != BlockType.IMAGE and (b.content or "").strip()
        ]

        for ocr_blk in ocr_blocks:
            meta = ocr_blk.ocr_metadata
            if meta is None:
                continue

            reasons: list[str] = list(meta.uncertainty_reasons)
            text = (ocr_blk.content or "").strip()
            if not text:
                reasons.append("empty_ocr_output")

            if meta.confidence < confidence_threshold:
                reasons.append("low_ocr_confidence")

            if meta.words:
                low_words = sum(1 for w in meta.words if w.confidence < confidence_threshold)
                if (low_words / len(meta.words)) >= 0.40:
                    reasons.append("excessive_low_confidence_words")

            dup_block_id, dup_sim = self._find_duplicate(ocr_blk, existing_digital)
            if dup_block_id is not None:
                meta.duplicate_of_block_id = dup_block_id
                meta.duplicate_similarity = dup_sim
                reasons.append("duplicate_of_digital_block")
                issues.append(
                    ValidationIssue(
                        severity=ValidationSeverity.WARNING,
                        code="ocr_duplicate_text_detected",
                        message=(
                            f"OCR block {ocr_blk.block_id} on page {page.page_number} duplicates "
                            f"digital block {dup_block_id} (similarity={dup_sim})."
                        ),
                        page_number=page.page_number,
                        block_id=ocr_blk.block_id,
                    )
                )

            deduped_reasons = list(dict.fromkeys(reasons))
            meta.uncertainty_reasons = deduped_reasons
            meta.uncertain = bool(deduped_reasons)
            meta.review_status = (
                OcrReviewStatus.PENDING_REVIEW if meta.uncertain else OcrReviewStatus.ACCEPTED
            )

            if meta.uncertain and "duplicate_of_digital_block" not in deduped_reasons:
                issues.append(
                    ValidationIssue(
                        severity=ValidationSeverity.WARNING,
                        code="ocr_uncertain_region",
                        message=(
                            f"OCR block {ocr_blk.block_id} on page {page.page_number} flagged for review "
                            f"(confidence={meta.confidence:.1f}%, reasons={', '.join(deduped_reasons)})."
                        ),
                        page_number=page.page_number,
                        block_id=ocr_blk.block_id,
                    )
                )

        return issues

    @staticmethod
    def _find_duplicate(
        ocr_blk: Block,
        digital_blocks: list[Block],
    ) -> tuple[str | None, float | None]:
        ocr_norm = _normalize_text(ocr_blk.content or "")
        if not ocr_norm:
            return None, None

        best_id: str | None = None
        best_sim = 0.0
        for dig in digital_blocks:
            dig_norm = _normalize_text(dig.content or "")
            if not dig_norm:
                continue
            overlap = _bbox_overlap_ratio(ocr_blk.bounding_box, dig.bounding_box)
            sim = SequenceMatcher(None, ocr_norm, dig_norm).ratio()
            if (overlap >= 0.35 and sim >= 0.70) or (sim >= 0.88 and min(len(ocr_norm), len(dig_norm)) >= 12):
                if sim > best_sim:
                    best_sim = sim
                    best_id = dig.block_id

        if best_id is not None:
            return best_id, round(best_sim, 3)
        return None, None
