"""Module 2 REST API endpoints for selective OCR and user correction review with ownership."""

from fastapi import APIRouter, Body, Depends

from backend.api.dependencies import get_current_user_id, get_is_admin, get_ocr_pipeline
from backend.core.security_middleware import validate_identifier
from backend.orchestration.ocr_pipeline import OcrPipeline
from backend.schemas.api import (
    OcrCorrectionRequest,
    OcrCorrectionResponse,
    OcrReviewQueueResponse,
    OcrRunRequest,
    OcrRunResponse,
)

router = APIRouter(prefix="/api/v1/ocr", tags=["ocr"])


@router.post("/documents/{document_id}/run", response_model=OcrRunResponse)
def run_document_ocr(
    document_id: str,
    request: OcrRunRequest | None = Body(default=None),
    user_id: str | None = Depends(get_current_user_id),
    is_admin: bool = Depends(get_is_admin),
    pipeline: OcrPipeline = Depends(get_ocr_pipeline),
) -> OcrRunResponse:
    """Execute selective OCR only on flagged pages or text-bearing image regions."""
    doc_id = validate_identifier(document_id, field_name="document_id")
    return pipeline.run_for_document(
        doc_id,
        request,
        current_user_id=user_id,
        check_owner=True,
        is_admin=is_admin,
    )


@router.get("/documents/{document_id}/review", response_model=OcrReviewQueueResponse)
def get_ocr_review_queue(
    document_id: str,
    user_id: str | None = Depends(get_current_user_id),
    is_admin: bool = Depends(get_is_admin),
    pipeline: OcrPipeline = Depends(get_ocr_pipeline),
) -> OcrReviewQueueResponse:
    """Inspect OCR-extracted blocks, confidence scores, duplicates, and uncertainty flags."""
    doc_id = validate_identifier(document_id, field_name="document_id")
    return pipeline.get_review_queue(
        doc_id,
        current_user_id=user_id,
        check_owner=True,
        is_admin=is_admin,
    )


@router.patch("/documents/{document_id}/blocks/{block_id}", response_model=OcrCorrectionResponse)
def correct_ocr_block(
    document_id: str,
    block_id: str,
    request: OcrCorrectionRequest,
    user_id: str | None = Depends(get_current_user_id),
    is_admin: bool = Depends(get_is_admin),
    pipeline: OcrPipeline = Depends(get_ocr_pipeline),
) -> OcrCorrectionResponse:
    """Submit a user correction or acceptance for an OCR block while preserving provenance."""
    doc_id = validate_identifier(document_id, field_name="document_id")
    blk_id = validate_identifier(block_id, field_name="block_id")
    return pipeline.apply_correction(
        doc_id,
        blk_id,
        request,
        current_user_id=user_id,
        check_owner=True,
        is_admin=is_admin,
    )
