"""Module 3 service: privacy scanning, review workflow, masking rules, and sanitization history."""

import base64
from collections import Counter
import hashlib
import json
from uuid import uuid4

from cryptography.fernet import Fernet

from backend.core.config import Settings
from backend.core.exceptions import ResourceNotFoundError
from backend.core.logging import get_logger
from backend.db.session import DatabaseManager, get_database_manager
from backend.repositories.helpers import ensure_legacy_owner_if_allowed
from backend.repositories.privacy_translation_repo import PrivacyRepository
from backend.schemas.common import BlockType
from backend.schemas.document import Document, utc_now
from backend.schemas.privacy import (
    CustomRegexRule,
    MaskingConfigRequest,
    MaskingRule,
    MaskingStrategy,
    PrivacyDetection,
    PrivacyReport,
    PrivacyRestoreRequest,
    PrivacyRestoreResponse,
    PrivacyReview,
    PrivacyReviewRequest,
    PrivacyReviewStatus,
    PrivacySanitizeResponse,
    PrivacyScanRequest,
    SanitizationHistoryResponse,
    SanitizationRecord,
    SanitizedBlockComparison,
)
from backend.services.auth.authorization import assert_resource_access
from backend.services.document_processing.service import DocumentProcessingService
from backend.services.privacy.detector import (
    PrivacyDetectionEngine,
    mask_preview,
    value_digest,
)
from backend.services.privacy.masker import PrivacyMasker
from backend.storage.base import StorageBackend

logger = get_logger(__name__)

_DEFAULT_RULES: dict[str, MaskingRule] = {
    "PERSON": MaskingRule(entity_type="PERSON", strategy=MaskingStrategy.PSEUDONYM, min_confidence=0.55),
    "EMAIL_ADDRESS": MaskingRule(entity_type="EMAIL_ADDRESS", strategy=MaskingStrategy.PLACEHOLDER, min_confidence=0.45),
    "PHONE_NUMBER": MaskingRule(entity_type="PHONE_NUMBER", strategy=MaskingStrategy.PLACEHOLDER, min_confidence=0.45),
    "PHYSICAL_ADDRESS": MaskingRule(entity_type="PHYSICAL_ADDRESS", strategy=MaskingStrategy.PLACEHOLDER, min_confidence=0.50),
    "DATE_OF_BIRTH": MaskingRule(entity_type="DATE_OF_BIRTH", strategy=MaskingStrategy.PSEUDONYM, min_confidence=0.50),
    "GOVERNMENT_ID": MaskingRule(entity_type="GOVERNMENT_ID", strategy=MaskingStrategy.PSEUDONYM, min_confidence=0.50),
    "FINANCIAL_IDENTIFIER": MaskingRule(entity_type="FINANCIAL_IDENTIFIER", strategy=MaskingStrategy.PSEUDONYM, min_confidence=0.50),
    "ORG": MaskingRule(entity_type="ORG", strategy=MaskingStrategy.RETAIN, enabled=False, min_confidence=0.65),
}


class PrivacyService:
    """Manages PII detection, human review, rule configuration, and document sanitization."""

    def __init__(
        self,
        *,
        settings: Settings,
        storage: StorageBackend,
        document_service: DocumentProcessingService,
        detection_engine: PrivacyDetectionEngine | None = None,
        db: DatabaseManager | None = None,
    ) -> None:
        self.settings = settings
        self.storage = storage
        self.document_service = document_service
        self.db = db or document_service.db or get_database_manager(settings)
        self.engine = detection_engine or PrivacyDetectionEngine(spacy_model=settings.spacy_model)
        self.masker = PrivacyMasker()

    def scan_document(
        self,
        document_id: str,
        request: PrivacyScanRequest | None = None,
        *,
        current_user_id: str | None = None,
    ) -> PrivacyReport:
        """Scan every text block in a document without mutating the original document."""
        req = request or PrivacyScanRequest()
        document = self._load_authorized_document(document_id, current_user_id=current_user_id)

        existing_report = self._load_existing_report(document_id)
        masking_rules = (
            dict(existing_report.masking_rules)
            if existing_report and existing_report.masking_rules
            else {k: v.model_copy() for k, v in _DEFAULT_RULES.items()}
        )
        custom_rules = (
            req.custom_rules
            if req.custom_rules is not None
            else (list(existing_report.custom_rules) if existing_report else [])
        )
        min_conf = (
            req.min_confidence
            if req.min_confidence is not None
            else self.settings.privacy_default_min_confidence
        )

        status = self.engine.get_status()
        detections: list[PrivacyDetection] = []
        blocks_scanned = 0

        for page in document.pages:
            for block in page.blocks:
                if block.block_type == BlockType.IMAGE or not (block.content or "").strip():
                    continue
                blocks_scanned += 1
                spans = self.engine.scan_text(
                    block.content or "",
                    language=req.language,
                    entities=req.entities,
                    min_confidence=min_conf,
                    custom_rules=custom_rules,
                )
                for span in spans:
                    detections.append(
                        PrivacyDetection(
                            detection_id=f"det_{uuid4().hex[:12]}",
                            document_id=document_id,
                            block_id=block.block_id,
                            page_number=page.page_number,
                            entity_type=span.entity_type,
                            start_offset=span.start_offset,
                            end_offset=span.end_offset,
                            value_preview=mask_preview(span.text),
                            value_hash=value_digest(document_id, span.text),
                            recognizer=span.recognizer,
                            confidence_score=span.confidence_score,
                            context_flag=span.context_flag,
                            review_status=PrivacyReviewStatus.PENDING,
                        )
                    )

        report = PrivacyReport(
            report_id=f"priv_{uuid4().hex[:12]}",
            document_id=document_id,
            owner_id=document.owner_id,
            nlp_engine="presidio",
            spacy_model=status.spacy_model,
            spacy_model_available=status.spacy_model_available,
            presidio_available=status.presidio_available,
            warnings=status.warnings,
            total_blocks_scanned=blocks_scanned,
            total_detections=len(detections),
            counts_by_entity_type=dict(Counter(d.entity_type for d in detections)),
            counts_by_review_status=dict(Counter(d.review_status.value for d in detections)),
            detections=detections,
            masking_rules=masking_rules,
            custom_rules=custom_rules,
        )
        self._save_report(report)
        # Never log raw PII values; log aggregate counts only
        logger.info(
            "Privacy scan completed for %s (blocks=%s, detections=%s)",
            document_id,
            blocks_scanned,
            len(detections),
        )
        return report

    def get_report(self, document_id: str, *, current_user_id: str | None = None) -> PrivacyReport:
        """Retrieve the current PrivacyReport for an authorized user."""
        self._load_authorized_document(document_id, current_user_id=current_user_id)
        report = self._load_existing_report(document_id)
        if report is None:
            raise ResourceNotFoundError(
                f"No privacy report found for document '{document_id}'. Run privacy scan first.",
                details={"document_id": document_id},
            )
        return report

    def get_detections(
        self,
        document_id: str,
        *,
        entity_type: str | None = None,
        review_status: PrivacyReviewStatus | None = None,
        current_user_id: str | None = None,
    ) -> list[PrivacyDetection]:
        """List filtered privacy detections for a document."""
        report = self.get_report(document_id, current_user_id=current_user_id)
        results = report.detections
        if entity_type:
            results = [d for d in results if d.entity_type == entity_type]
        if review_status:
            results = [d for d in results if d.review_status == review_status]
        return results

    def review_detections(
        self,
        document_id: str,
        request: PrivacyReviewRequest,
        *,
        current_user_id: str | None = None,
    ) -> PrivacyReport:
        """Approve or reject detected entities and record review audit events."""
        report = self.get_report(document_id, current_user_id=current_user_id)
        by_id = {d.detection_id: d for d in report.detections}
        reviews_log = self._load_reviews(document_id)

        for item in request.decisions:
            det = by_id.get(item.detection_id)
            if det is None:
                raise ResourceNotFoundError(
                    f"Detection '{item.detection_id}' not found in document '{document_id}'",
                    details={"detection_id": item.detection_id},
                )
            now = utc_now()
            det.review_status = item.decision
            det.reviewed_by = request.reviewed_by or current_user_id or "user"
            det.reviewed_at = now
            det.review_note = item.note
            reviews_log.append(
                PrivacyReview(
                    review_id=f"prev_{uuid4().hex[:10]}",
                    document_id=document_id,
                    detection_id=det.detection_id,
                    decision=item.decision,
                    reviewed_by=det.reviewed_by,
                    note=item.note,
                    reviewed_at=now,
                )
            )

        report.counts_by_review_status = dict(Counter(d.review_status.value for d in report.detections))
        report.updated_at = utc_now()
        self._save_report(report)
        self._save_reviews(document_id, reviews_log)
        return report

    def update_masking_config(
        self,
        document_id: str,
        request: MaskingConfigRequest,
        *,
        current_user_id: str | None = None,
    ) -> PrivacyReport:
        """Configure masking strategies and custom regex rules for a document."""
        self._load_authorized_document(document_id, current_user_id=current_user_id)
        report = self._load_existing_report(document_id)
        if report is None:
            report = PrivacyReport(
                report_id=f"priv_{uuid4().hex[:12]}",
                document_id=document_id,
                owner_id=current_user_id,
                masking_rules={k: v.model_copy() for k, v in _DEFAULT_RULES.items()},
            )

        for entity_type, rule in request.masking_rules.items():
            report.masking_rules[entity_type] = rule
        if request.custom_rules is not None:
            report.custom_rules = request.custom_rules
        report.updated_at = utc_now()
        self._save_report(report)
        return report

    def sanitize_document(
        self,
        document_id: str,
        request: dict | None = None,
        *,
        include_pending: bool = True,
        strategy_overrides: dict[str, MaskingStrategy] | None = None,
        current_user_id: str | None = None,
    ) -> PrivacySanitizeResponse:
        """Produce sanitized block text ready for external AI calls while preserving original document."""
        resp, _ = self.sanitize_document_with_mappings(
            document_id,
            include_pending=include_pending,
            strategy_overrides=strategy_overrides,
            current_user_id=current_user_id,
        )
        return resp

    def sanitize_document_with_mappings(
        self,
        document_id: str,
        *,
        include_pending: bool = True,
        strategy_overrides: dict[str, MaskingStrategy] | None = None,
        current_user_id: str | None = None,
    ) -> tuple[PrivacySanitizeResponse, dict[str, list[dict[str, str]]]]:
        """Sanitize document and persist an encrypted server-side placeholder mapping."""
        document = self._load_authorized_document(document_id, current_user_id=current_user_id)
        report = self._load_existing_report(document_id)
        if report is None:
            report = self.scan_document(document_id, current_user_id=current_user_id)

        detections_by_block: dict[str, list[PrivacyDetection]] = {}
        for det in report.detections:
            detections_by_block.setdefault(det.block_id, []).append(det)

        pseudonym_lookup: dict[str, str] = {}
        entity_counters: dict[str, int] = {}
        sanitized_map: dict[str, str] = {}
        block_mappings: dict[str, list[dict[str, str]]] = {}
        comparisons: list[SanitizedBlockComparison] = []
        strategy_summary: dict[str, str] = {}
        total_masked = 0

        for page in document.pages:
            for block in page.blocks:
                if block.block_type == BlockType.IMAGE or not (block.content or ""):
                    continue
                orig_text = block.content or ""
                blk_dets = detections_by_block.get(block.block_id, [])
                sanitized_text, masked_cnt, used_strats, blk_map = self.masker.mask_block_text_with_mappings(
                    text=orig_text,
                    detections=blk_dets,
                    masking_rules=report.masking_rules,
                    pseudonym_lookup=pseudonym_lookup,
                    entity_counters=entity_counters,
                    include_pending=include_pending,
                    strategy_overrides=strategy_overrides,
                )
                sanitized_map[block.block_id] = sanitized_text
                if blk_map:
                    block_mappings[block.block_id] = blk_map
                total_masked += masked_cnt
                strategy_summary.update(used_strats)
                comparisons.append(
                    SanitizedBlockComparison(
                        block_id=block.block_id,
                        page_number=page.page_number,
                        original_content=orig_text,
                        sanitized_content=sanitized_text,
                        masked_count=masked_cnt,
                    )
                )

        record = SanitizationRecord(
            sanitization_id=f"san_{uuid4().hex[:12]}",
            document_id=document_id,
            owner_id=document.owner_id,
            strategy_summary=strategy_summary,
            total_masked_spans=total_masked,
            pseudonym_count=len(pseudonym_lookup),
            sanitized_blocks=sanitized_map,
        )
        encrypted_blob = self._encrypt_mappings(document_id, block_mappings)
        history = self._load_sanitization_history(document_id)
        history.append(record)
        self._save_sanitization_history(document_id, history, encrypted_mappings=encrypted_blob)
        return PrivacySanitizeResponse(record=record, blocks=comparisons), block_mappings

    def restore_sanitized_outputs(
        self,
        document_id: str,
        request: PrivacyRestoreRequest,
        *,
        current_user_id: str | None = None,
    ) -> PrivacyRestoreResponse:
        """Restore anonymized placeholders back to original values strictly for authorized users."""
        self._load_authorized_document(document_id, current_user_id=current_user_id)
        with self.db.session_scope() as session:
            found = PrivacyRepository(session).get_encrypted_mappings(
                document_id,
                sanitization_id=request.sanitization_id,
            )
        if found is None:
            raise ResourceNotFoundError(
                f"No reversible privacy mapping found for document '{document_id}'.",
                details={"document_id": document_id},
            )
        san_id, blob = found
        block_mappings = self._decrypt_mappings(document_id, blob)

        restored_count = 0
        restored_text: str | None = None
        if request.text is not None:
            if request.block_id and request.block_id in block_mappings:
                entries = block_mappings[request.block_id]
            else:
                entries = [m for entries_list in block_mappings.values() for m in entries_list]
            restored_text, cnt = self.masker.restore_text(request.text, entries)
            restored_count += cnt

        restored_blocks: dict[str, str] = {}
        if request.block_texts:
            for blk_id, blk_txt in request.block_texts.items():
                entries = block_mappings.get(blk_id, [])
                r_txt, cnt = self.masker.restore_text(blk_txt, entries)
                restored_blocks[blk_id] = r_txt
                restored_count += cnt

        return PrivacyRestoreResponse(
            document_id=document_id,
            sanitization_id=san_id,
            restored_text=restored_text,
            restored_blocks=restored_blocks,
            restored_count=restored_count,
        )

    def get_latest_sanitized_map(
        self,
        document_id: str,
        *,
        include_pending: bool = True,
        current_user_id: str | None = None,
    ) -> dict[str, str]:
        """Return latest sanitized block map, generating one if needed."""
        history = self.get_sanitization_history(document_id, current_user_id=current_user_id).records
        if history:
            return history[-1].sanitized_blocks
        resp = self.sanitize_document(
            document_id,
            include_pending=include_pending,
            current_user_id=current_user_id,
        )
        return resp.record.sanitized_blocks

    def get_sanitization_history(
        self,
        document_id: str,
        *,
        current_user_id: str | None = None,
    ) -> SanitizationHistoryResponse:
        """Return sanitization records for an authorized user."""
        self._load_authorized_document(document_id, current_user_id=current_user_id)
        records = self._load_sanitization_history(document_id)
        return SanitizationHistoryResponse(
            document_id=document_id,
            records=records,
            total=len(records),
        )

    def _load_authorized_document(self, document_id: str, *, current_user_id: str | None) -> Document:
        document = self.document_service.get_document(document_id)
        assert_resource_access(
            resource_owner_id=document.owner_id,
            current_user_id=current_user_id,
            resource_name="Document",
            hide_inaccessible_as_404=self.settings.hide_inaccessible_as_404,
        )
        return document

    def _load_existing_report(self, document_id: str) -> PrivacyReport | None:
        with self.db.session_scope() as session:
            return PrivacyRepository(session).get_report(document_id)

    def _save_report(self, report: PrivacyReport) -> None:
        with self.db.session_scope() as session:
            ensure_legacy_owner_if_allowed(session, self.settings, report.owner_id)
            PrivacyRepository(session).save_report(report)

    def _load_reviews(self, document_id: str) -> list[PrivacyReview]:
        with self.db.session_scope() as session:
            return PrivacyRepository(session).load_reviews(document_id)

    def _save_reviews(self, document_id: str, reviews: list[PrivacyReview]) -> None:
        with self.db.session_scope() as session:
            PrivacyRepository(session).save_reviews(document_id, reviews)

    def _load_sanitization_history(self, document_id: str) -> list[SanitizationRecord]:
        with self.db.session_scope() as session:
            return PrivacyRepository(session).list_sanitizations(document_id)

    def _save_sanitization_history(
        self,
        document_id: str,
        records: list[SanitizationRecord],
        *,
        encrypted_mappings: str | None = None,
    ) -> None:
        if not records:
            return
        latest = records[-1]
        doc = self.document_service.get_document(document_id)
        with self.db.session_scope() as session:
            ensure_legacy_owner_if_allowed(session, self.settings, doc.owner_id)
            PrivacyRepository(session).add_sanitization(
                document_id,
                doc.owner_id,
                latest,
                encrypted_mappings=encrypted_mappings,
            )

    def _fernet_for_document(self, document_id: str) -> Fernet:
        secret_obj = self.settings.jwt_secret_key
        secret = (
            secret_obj.get_secret_value()
            if secret_obj is not None and secret_obj.get_secret_value()
            else "matlp-local-dev-privacy-key"
        )
        digest = hashlib.sha256(f"{secret}::privacy-mapping::{document_id}".encode("utf-8")).digest()
        return Fernet(base64.urlsafe_b64encode(digest))

    def _encrypt_mappings(self, document_id: str, mappings: dict[str, list[dict[str, str]]]) -> str:
        raw = json.dumps(mappings, ensure_ascii=False).encode("utf-8")
        return self._fernet_for_document(document_id).encrypt(raw).decode("ascii")

    def _decrypt_mappings(self, document_id: str, token: str) -> dict[str, list[dict[str, str]]]:
        raw = self._fernet_for_document(document_id).decrypt(token.encode("ascii"))
        return json.loads(raw.decode("utf-8"))
