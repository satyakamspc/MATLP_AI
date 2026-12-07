"""Orchestration workflow for Module 2 selective OCR and correction."""

from backend.schemas.api import (
    OcrCorrectionRequest,
    OcrCorrectionResponse,
    OcrReviewQueueResponse,
    OcrRunRequest,
    OcrRunResponse,
)
from backend.services.ocr.service import OcrService


class OcrPipeline:
    """Coordinates selective OCR execution and human review workflows independently of ingestion."""

    def __init__(self, *, ocr_service: OcrService) -> None:
        self.ocr_service = ocr_service

    def run_for_document(
        self,
        document_id: str,
        request: OcrRunRequest | None = None,
        *,
        current_user_id: str | None = None,
        check_owner: bool = False,
        is_admin: bool = False,
    ) -> OcrRunResponse:
        return self.ocr_service.run_ocr(
            document_id,
            request,
            current_user_id=current_user_id,
            check_owner=check_owner,
            is_admin=is_admin,
        )

    def get_review_queue(
        self,
        document_id: str,
        *,
        current_user_id: str | None = None,
        check_owner: bool = False,
        is_admin: bool = False,
    ) -> OcrReviewQueueResponse:
        return self.ocr_service.get_review_queue(
            document_id,
            current_user_id=current_user_id,
            check_owner=check_owner,
            is_admin=is_admin,
        )

    def apply_correction(
        self,
        document_id: str,
        block_id: str,
        request: OcrCorrectionRequest,
        *,
        current_user_id: str | None = None,
        check_owner: bool = False,
        is_admin: bool = False,
    ) -> OcrCorrectionResponse:
        return self.ocr_service.apply_correction(
            document_id,
            block_id,
            request,
            current_user_id=current_user_id,
            check_owner=check_owner,
            is_admin=is_admin,
        )
