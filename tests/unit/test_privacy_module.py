"""Unit tests for Module 3 Privacy Detection, Masking, NLP fallback, and Authorization."""

import builtins
import pytest

from backend.core.config import Settings
from backend.core.exceptions import AuthorizationError
from backend.schemas.privacy import (
    CustomRegexRule,
    MaskingConfigRequest,
    MaskingRule,
    MaskingStrategy,
    PrivacyReviewDecisionItem,
    PrivacyReviewRequest,
    PrivacyReviewStatus,
    PrivacyScanRequest,
)
from backend.services.document_processing.service import DocumentProcessingService
from backend.services.privacy.detector import PrivacyDetectionEngine
from backend.services.privacy.service import PrivacyService
from backend.storage.local import LocalFilesystemStorage
from tests.conftest import build_academic_pdf_bytes


def test_privacy_engine_detects_email_phone_person_custom_and_overlaps() -> None:
    engine = PrivacyDetectionEngine(spacy_model="en_core_web_sm")
    status = engine.get_status()
    assert status.presidio_available is True
    assert status.spacy_model_available is True

    text = (
        "Contact Dr. Rajesh Sharma at rajesh.sharma@university.edu or +91 9876543210. "
        "Student ID: STU-48291."
    )
    custom_rules = [
        CustomRegexRule(
            rule_id="student_id",
            name="University Student ID",
            entity_type="STUDENT_ID",
            pattern=r"\bSTU-\d{5}\b",
            confidence=0.95,
        ),
        CustomRegexRule(
            rule_id="overlap_email",
            name="Weak Email Overlap",
            entity_type="WEAK_CONTACT",
            pattern=r"rajesh\.sharma@university",
            confidence=0.40,
        ),
    ]
    spans = engine.scan_text(text, custom_rules=custom_rules, min_confidence=0.35)
    entity_types = {s.entity_type for s in spans}
    assert "EMAIL_ADDRESS" in entity_types
    assert "PHONE_NUMBER" in entity_types
    assert "STUDENT_ID" in entity_types
    assert "PERSON" in entity_types

    # Overlapping weaker span must be resolved cleanly (no overlapping offsets)
    for i in range(len(spans) - 1):
        assert spans[i].end_offset <= spans[i + 1].start_offset


def test_privacy_engine_reports_missing_spacy_model_clearly() -> None:
    engine = PrivacyDetectionEngine(spacy_model="non_existent_spacy_model_xx")
    status = engine.get_status()
    assert status.spacy_model_available is False
    assert status.presidio_available is True
    assert any("non_existent_spacy_model_xx" in w for w in status.warnings)

    spans = engine.scan_text("Reach me at student@college.edu")
    assert any(s.entity_type == "EMAIL_ADDRESS" for s in spans)


def test_privacy_engine_reports_missing_presidio_clearly(monkeypatch: pytest.MonkeyPatch) -> None:
    real_import = builtins.__import__

    def _blocked_presidio(name: str, *args, **kwargs):
        if name.startswith("presidio_analyzer"):
            raise ImportError("Simulated missing presidio_analyzer")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _blocked_presidio)
    engine = PrivacyDetectionEngine(spacy_model="en_core_web_sm")
    status = engine.get_status()
    assert status.presidio_available is False
    assert any("Presidio Analyzer" in w for w in status.warnings)

    # Regex fallback still detects email/phone safely
    spans = engine.scan_text("Email alice.khan@iit.ac.in or +91 9811122233")
    types = {s.entity_type for s in spans}
    assert "EMAIL_ADDRESS" in types
    assert "PHONE_NUMBER" in types


def test_academic_citation_context_flag_and_user_review_masking(
    test_settings: Settings,
    tmp_storage: LocalFilesystemStorage,
) -> None:
    doc_service = DocumentProcessingService(settings=test_settings, storage=tmp_storage)
    privacy_service = PrivacyService(
        settings=test_settings,
        storage=tmp_storage,
        document_service=doc_service,
    )

    # Create PDF containing both genuine PII and an academic reference
    import pymupdf

    pdf = pymupdf.open()
    page = pdf.new_page()
    page.insert_text(
        (72, 80),
        "Submitted by Priya Verma (priya.verma@uni.edu) and Priya Verma.",
        fontsize=11,
    )
    page.insert_text(
        (72, 120),
        "Reference: Alan Turing (1950), Proceedings of Mind, pp. 433-460.",
        fontsize=11,
    )
    pdf_bytes = pdf.tobytes()
    pdf.close()

    outcome = doc_service.process_upload(
        filename="assignment.pdf",
        content_type="application/pdf",
        data=pdf_bytes,
        owner_id="user_alice",
    )
    doc_id = outcome.document.document_id

    report = privacy_service.scan_document(doc_id, current_user_id="user_alice")
    assert report.total_detections >= 2
    # Check raw sensitive value is NOT stored verbatim in detection audit fields
    for det in report.detections:
        assert det.value_preview != "priya.verma@uni.edu"
        assert det.value_hash

    # Reject any PERSON detection in the citation block if detected; approve email
    decisions: list[PrivacyReviewDecisionItem] = []
    for det in report.detections:
        if det.entity_type == "EMAIL_ADDRESS":
            decisions.append(PrivacyReviewDecisionItem(detection_id=det.detection_id, decision=PrivacyReviewStatus.APPROVED))
        elif "b0001" in det.block_id and det.entity_type == "PERSON":
            decisions.append(PrivacyReviewDecisionItem(detection_id=det.detection_id, decision=PrivacyReviewStatus.REJECTED))

    if decisions:
        privacy_service.review_detections(
            doc_id,
            PrivacyReviewRequest(decisions=decisions, reviewed_by="user_alice"),
            current_user_id="user_alice",
        )

    # Configure deterministic pseudonym for PERSON and placeholder for EMAIL
    privacy_service.update_masking_config(
        doc_id,
        MaskingConfigRequest(
            masking_rules={
                "PERSON": MaskingRule(entity_type="PERSON", strategy=MaskingStrategy.PSEUDONYM, min_confidence=0.45),
                "EMAIL_ADDRESS": MaskingRule(entity_type="EMAIL_ADDRESS", strategy=MaskingStrategy.PLACEHOLDER, min_confidence=0.45),
            }
        ),
        current_user_id="user_alice",
    )

    san = privacy_service.sanitize_document(doc_id, current_user_id="user_alice")
    first_blk_san = san.blocks[0].sanitized_content
    assert "priya.verma@uni.edu" not in first_blk_san
    assert "[EMAIL_ADDRESS]" in first_blk_san
    # Original block in Document must remain completely untouched
    reloaded = doc_service.get_document(doc_id)
    assert "priya.verma@uni.edu" in (reloaded.pages[0].blocks[0].content or "")

    # Cross-user authorization check
    with pytest.raises(AuthorizationError):
        privacy_service.get_report(doc_id, current_user_id="user_bob")
