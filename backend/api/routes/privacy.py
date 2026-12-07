"""Module 3 REST API endpoints for Privacy Detection, Review, and Sanitization."""

from fastapi import APIRouter, Body, Depends, Query

from backend.api.dependencies import get_current_user_id, get_privacy_service
from backend.core.security_middleware import validate_identifier
from backend.schemas.privacy import (
    MaskingConfigRequest,
    PrivacyDetection,
    PrivacyReport,
    PrivacyRestoreRequest,
    PrivacyRestoreResponse,
    PrivacyReviewRequest,
    PrivacyReviewStatus,
    PrivacySanitizeResponse,
    PrivacyScanRequest,
    SanitizationHistoryResponse,
    SanitizeRequest,
)
from backend.services.privacy.service import PrivacyService

router = APIRouter(prefix="/api/v1/privacy", tags=["privacy"])


@router.post("/documents/{document_id}/scan", response_model=PrivacyReport)
def scan_document_privacy(
    document_id: str,
    request: PrivacyScanRequest | None = Body(default=None),
    user_id: str | None = Depends(get_current_user_id),
    service: PrivacyService = Depends(get_privacy_service),
) -> PrivacyReport:
    """Run privacy detection on all text blocks of a document."""
    doc_id = validate_identifier(document_id, field_name="document_id")
    return service.scan_document(doc_id, request, current_user_id=user_id)


@router.get("/documents/{document_id}/report", response_model=PrivacyReport)
def get_privacy_report(
    document_id: str,
    user_id: str | None = Depends(get_current_user_id),
    service: PrivacyService = Depends(get_privacy_service),
) -> PrivacyReport:
    """Retrieve the privacy scan report for a document."""
    doc_id = validate_identifier(document_id, field_name="document_id")
    return service.get_report(doc_id, current_user_id=user_id)


@router.get("/documents/{document_id}/detections", response_model=list[PrivacyDetection])
def list_privacy_detections(
    document_id: str,
    entity_type: str | None = Query(default=None),
    review_status: PrivacyReviewStatus | None = Query(default=None),
    user_id: str | None = Depends(get_current_user_id),
    service: PrivacyService = Depends(get_privacy_service),
) -> list[PrivacyDetection]:
    """Retrieve detected sensitive entities filtered by type or review status."""
    doc_id = validate_identifier(document_id, field_name="document_id")
    return service.get_detections(
        doc_id,
        entity_type=entity_type,
        review_status=review_status,
        current_user_id=user_id,
    )


@router.post("/documents/{document_id}/review", response_model=PrivacyReport)
def review_privacy_detections(
    document_id: str,
    request: PrivacyReviewRequest,
    user_id: str | None = Depends(get_current_user_id),
    service: PrivacyService = Depends(get_privacy_service),
) -> PrivacyReport:
    """Approve or reject detected entities."""
    doc_id = validate_identifier(document_id, field_name="document_id")
    return service.review_detections(doc_id, request, current_user_id=user_id)


@router.put("/documents/{document_id}/rules", response_model=PrivacyReport)
def configure_masking_rules(
    document_id: str,
    request: MaskingConfigRequest,
    user_id: str | None = Depends(get_current_user_id),
    service: PrivacyService = Depends(get_privacy_service),
) -> PrivacyReport:
    """Configure entity masking strategies and custom regex patterns."""
    doc_id = validate_identifier(document_id, field_name="document_id")
    return service.update_masking_config(doc_id, request, current_user_id=user_id)


@router.post("/documents/{document_id}/sanitize", response_model=PrivacySanitizeResponse)
def sanitize_document_content(
    document_id: str,
    request: SanitizeRequest | None = Body(default=None),
    user_id: str | None = Depends(get_current_user_id),
    service: PrivacyService = Depends(get_privacy_service),
) -> PrivacySanitizeResponse:
    """Generate sanitized block text for external AI processing."""
    doc_id = validate_identifier(document_id, field_name="document_id")
    req = request or SanitizeRequest()
    return service.sanitize_document(
        doc_id,
        include_pending=req.include_pending,
        strategy_overrides=req.strategy_overrides,
        current_user_id=user_id,
    )


@router.get("/documents/{document_id}/sanitizations", response_model=SanitizationHistoryResponse)
def get_sanitization_history(
    document_id: str,
    user_id: str | None = Depends(get_current_user_id),
    service: PrivacyService = Depends(get_privacy_service),
) -> SanitizationHistoryResponse:
    """Retrieve sanitization history for a document."""
    doc_id = validate_identifier(document_id, field_name="document_id")
    return service.get_sanitization_history(doc_id, current_user_id=user_id)


@router.post("/documents/{document_id}/restore", response_model=PrivacyRestoreResponse)
def restore_sanitized_values(
    document_id: str,
    request: PrivacyRestoreRequest,
    user_id: str | None = Depends(get_current_user_id),
    service: PrivacyService = Depends(get_privacy_service),
) -> PrivacyRestoreResponse:
    """Restore anonymized placeholder tokens back to original values strictly for authorized users."""
    doc_id = validate_identifier(document_id, field_name="document_id")
    return service.restore_sanitized_outputs(doc_id, request, current_user_id=user_id)
