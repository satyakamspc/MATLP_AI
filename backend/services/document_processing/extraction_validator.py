"""Post-extraction structural validation and OCR-need diagnostics."""

from backend.schemas.common import BlockType, ValidationSeverity
from backend.schemas.document import (
    Document,
    Page,
    PageExtractionMetrics,
    ValidationIssue,
    ValidationReport,
)
from backend.storage.base import StorageBackend


class ExtractionValidator:
    """Validates extracted Document structure, asset integrity, and OCR triggers."""

    def __init__(self, storage: StorageBackend) -> None:
        self.storage = storage

    def validate(
        self,
        document: Document,
        *,
        extra_issues: list[ValidationIssue] | None = None,
    ) -> ValidationReport:
        """Compute page metrics, verify structural invariants, and flag pages requiring OCR."""
        issues: list[ValidationIssue] = list(extra_issues or [])
        pages_needing_ocr: list[int] = []
        asset_by_id = {asset.asset_id: asset for asset in document.assets}

        if len(document.pages) != document.page_count:
            issues.append(
                ValidationIssue(
                    severity=ValidationSeverity.ERROR,
                    code="page_count_mismatch",
                    message=f"Expected {document.page_count} pages, extracted {len(document.pages)}.",
                )
            )

        total_blocks = 0
        for page in document.pages:
            metrics = self._compute_page_metrics(page)
            page.extraction_metrics = metrics
            page.needs_ocr = metrics.needs_ocr
            if metrics.needs_ocr:
                pages_needing_ocr.append(page.page_number)
                issues.append(
                    ValidationIssue(
                        severity=ValidationSeverity.WARNING,
                        code="page_needs_ocr",
                        message=f"Page {page.page_number} flagged for OCR ({metrics.ocr_reason}).",
                        page_number=page.page_number,
                    )
                )

            expected_orders = list(range(len(page.blocks)))
            actual_orders = [b.reading_order for b in page.blocks]
            if actual_orders != expected_orders:
                issues.append(
                    ValidationIssue(
                        severity=ValidationSeverity.ERROR,
                        code="non_contiguous_reading_order",
                        message=f"Page {page.page_number} reading_order is not contiguous 0..{len(page.blocks) - 1}.",
                        page_number=page.page_number,
                    )
                )

            for block in page.blocks:
                total_blocks += 1
                self._validate_block(
                    page=page,
                    block_id=block.block_id,
                    block_type=block.block_type,
                    asset_id=block.asset_id,
                    bbox=block.bounding_box,
                    asset_by_id=asset_by_id,
                    issues=issues,
                )

        has_errors = any(issue.severity == ValidationSeverity.ERROR for issue in issues)
        has_warnings = any(issue.severity == ValidationSeverity.WARNING for issue in issues)

        return ValidationReport(
            is_valid=not has_errors,
            has_warnings=has_warnings,
            pages_needing_ocr=pages_needing_ocr,
            total_blocks=total_blocks,
            total_assets=len(document.assets),
            issues=issues,
        )

    def _validate_block(
        self,
        *,
        page: Page,
        block_id: str,
        block_type: BlockType,
        asset_id: str | None,
        bbox,
        asset_by_id: dict,
        issues: list[ValidationIssue],
    ) -> None:
        if bbox.x0 < -1.0 or bbox.y0 < -1.0 or bbox.x1 > page.width + 1.0 or bbox.y1 > page.height + 1.0:
            issues.append(
                ValidationIssue(
                    severity=ValidationSeverity.ERROR,
                    code="bbox_out_of_bounds",
                    message=f"Block {block_id} bounding box exceeds page {page.page_number} dimensions.",
                    page_number=page.page_number,
                    block_id=block_id,
                )
            )

        if block_type == BlockType.IMAGE or asset_id is not None:
            if not asset_id or asset_id not in asset_by_id:
                issues.append(
                    ValidationIssue(
                        severity=ValidationSeverity.ERROR,
                        code="missing_image_asset_record",
                        message=f"Block {block_id} references unknown asset '{asset_id}'.",
                        page_number=page.page_number,
                        block_id=block_id,
                    )
                )
            else:
                asset = asset_by_id[asset_id]
                if not self.storage.exists(asset.storage_key):
                    issues.append(
                        ValidationIssue(
                            severity=ValidationSeverity.ERROR,
                            code="missing_asset_file",
                            message=f"Asset '{asset_id}' file missing at '{asset.storage_key}'.",
                            page_number=page.page_number,
                            block_id=block_id,
                        )
                    )

    @staticmethod
    def _compute_page_metrics(page: Page) -> PageExtractionMetrics:
        page_area = max(page.width * page.height, 1.0)
        text_blocks = [b for b in page.blocks if b.block_type != BlockType.IMAGE and b.content]
        image_blocks = [b for b in page.blocks if b.block_type == BlockType.IMAGE]

        char_count = sum(len((b.content or "").strip()) for b in text_blocks)
        word_count = sum(len((b.content or "").split()) for b in text_blocks)
        text_area = sum(b.bounding_box.area for b in text_blocks)
        image_area = sum(b.bounding_box.area for b in image_blocks)

        text_coverage = min(1.0, round(text_area / page_area, 4))
        image_coverage = min(1.0, round(image_area / page_area, 4))

        needs_ocr = False
        ocr_reason: str | None = None
        if len(page.blocks) == 0:
            needs_ocr = True
            ocr_reason = "empty_page_no_extractable_blocks"
        elif char_count == 0 and len(image_blocks) > 0:
            needs_ocr = True
            ocr_reason = "image_only_page_no_text"
        elif char_count < 25 and image_coverage >= 0.45:
            needs_ocr = True
            ocr_reason = "scanned_page_low_text_high_image_coverage"

        return PageExtractionMetrics(
            block_count=len(page.blocks),
            text_block_count=len(text_blocks),
            image_block_count=len(image_blocks),
            char_count=char_count,
            word_count=word_count,
            column_count=page.extraction_metrics.column_count,
            text_coverage_ratio=text_coverage,
            image_coverage_ratio=image_coverage,
            needs_ocr=needs_ocr,
            ocr_reason=ocr_reason,
        )
