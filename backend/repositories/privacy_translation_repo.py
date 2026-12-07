"""Repositories for Privacy Reports/Sanitizations, Glossary Entries, and Versioned Translations."""

from sqlalchemy import delete, func, or_, select, update
from sqlalchemy.orm import Session

from backend.models.privacy_translation import (
    GlossaryEntryModel,
    PrivacyDetectionModel,
    PrivacyReportModel,
    PrivacySanitizationModel,
    TranslationRecordModel,
)
from backend.schemas.glossary import GlossaryEntry
from backend.schemas.privacy import PrivacyReport, PrivacyReview, SanitizationRecord
from backend.schemas.translation import BlockTranslationRecord


class PrivacyRepository:
    """Persists PrivacyReports, normalized detection rows, reviews, and sanitization records."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def get_report(self, document_id: str) -> PrivacyReport | None:
        stmt = select(PrivacyReportModel).where(PrivacyReportModel.document_id == document_id)
        row = self.session.execute(stmt).scalar_one_or_none()
        if row is None:
            return None
        payload = dict(row.report_payload_json or {})
        payload.pop("_reviews", None)
        return PrivacyReport.model_validate(payload)

    def save_report(self, report: PrivacyReport) -> PrivacyReport:
        stmt = select(PrivacyReportModel).where(PrivacyReportModel.document_id == report.document_id)
        row = self.session.execute(stmt).scalar_one_or_none()
        existing_reviews: list[dict] = []
        if row is None:
            row = PrivacyReportModel(id=report.report_id, document_id=report.document_id)
            self.session.add(row)
        else:
            existing_reviews = list((row.report_payload_json or {}).get("_reviews") or [])
            self.session.execute(
                delete(PrivacyDetectionModel).where(PrivacyDetectionModel.report_id == row.id)
            )
        row.owner_id = report.owner_id
        row.nlp_engine = report.nlp_engine
        row.spacy_model = report.spacy_model
        row.spacy_model_available = report.spacy_model_available
        row.presidio_available = report.presidio_available
        row.total_blocks_scanned = report.total_blocks_scanned
        row.total_detections = report.total_detections
        payload = report.model_dump(mode="json")
        if existing_reviews:
            payload["_reviews"] = existing_reviews
        row.report_payload_json = payload
        self.session.flush()

        for det in report.detections:
            self.session.add(
                PrivacyDetectionModel(
                    id=det.detection_id,
                    report_id=row.id,
                    document_id=report.document_id,
                    block_id=det.block_id,
                    page_number=det.page_number,
                    entity_type=det.entity_type,
                    start_offset=det.start_offset,
                    end_offset=det.end_offset,
                    value_preview=det.value_preview,
                    value_hash=det.value_hash,
                    recognizer=det.recognizer,
                    confidence_score=det.confidence_score,
                    context_flag=det.context_flag,
                    review_status=det.review_status.value,
                )
            )
        self.session.flush()
        return report

    def load_reviews(self, document_id: str) -> list[PrivacyReview]:
        stmt = select(PrivacyReportModel).where(PrivacyReportModel.document_id == document_id)
        row = self.session.execute(stmt).scalar_one_or_none()
        if row is None:
            return []
        return [PrivacyReview.model_validate(item) for item in ((row.report_payload_json or {}).get("_reviews") or [])]

    def save_reviews(self, document_id: str, reviews: list[PrivacyReview]) -> None:
        stmt = select(PrivacyReportModel).where(PrivacyReportModel.document_id == document_id)
        row = self.session.execute(stmt).scalar_one_or_none()
        if row is None:
            return
        payload = dict(row.report_payload_json or {})
        payload["_reviews"] = [r.model_dump(mode="json") for r in reviews]
        row.report_payload_json = payload
        self.session.flush()

    def add_sanitization(
        self,
        document_id: str,
        owner_id: str | None,
        record: SanitizationRecord,
        *,
        encrypted_mappings: str | None = None,
    ) -> None:
        next_ver = len(self.list_sanitizations(document_id)) + 1
        payload = record.model_dump(mode="json")
        if encrypted_mappings is not None:
            payload["_encrypted_mappings"] = encrypted_mappings
        self.session.add(
            PrivacySanitizationModel(
                id=record.sanitization_id,
                document_id=document_id,
                owner_id=owner_id,
                content_version=next_ver,
                record_payload_json=payload,
                created_at=record.created_at,
            )
        )
        self.session.flush()

    def list_sanitizations(self, document_id: str) -> list[SanitizationRecord]:
        stmt = (
            select(PrivacySanitizationModel)
            .where(PrivacySanitizationModel.document_id == document_id)
            .order_by(PrivacySanitizationModel.content_version.asc(), PrivacySanitizationModel.created_at.asc())
        )
        return [
            SanitizationRecord.model_validate(
                {k: v for k, v in (r.record_payload_json or {}).items() if not k.startswith("_")}
            )
            for r in self.session.execute(stmt).scalars().all()
        ]

    def get_encrypted_mappings(
        self,
        document_id: str,
        *,
        sanitization_id: str | None = None,
    ) -> tuple[str, str] | None:
        """Retrieve server-side encrypted placeholder mapping for authorized restoration."""
        stmt = select(PrivacySanitizationModel).where(
            PrivacySanitizationModel.document_id == document_id
        )
        if sanitization_id:
            stmt = stmt.where(PrivacySanitizationModel.id == sanitization_id)
        stmt = stmt.order_by(
            PrivacySanitizationModel.content_version.desc(),
            PrivacySanitizationModel.created_at.desc(),
        )
        row = self.session.execute(stmt).scalars().first()
        if row is None:
            return None
        blob = (row.record_payload_json or {}).get("_encrypted_mappings")
        if not isinstance(blob, str) or not blob:
            return None
        return row.id, blob


class GlossaryRepository:
    """User-isolated & system-shared Academic Glossary repository."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def get_raw(self, glossary_entry_id: str) -> GlossaryEntry | None:
        row = self.session.get(GlossaryEntryModel, glossary_entry_id)
        return self._to_schema(row) if row is not None else None

    def list_all_raw(self) -> list[GlossaryEntry]:
        stmt = select(GlossaryEntryModel).order_by(GlossaryEntryModel.subject, GlossaryEntryModel.source_term)
        return [self._to_schema(r) for r in self.session.execute(stmt).scalars().all()]

    def list_accessible(self, *, owner_id: str | None) -> list[GlossaryEntry]:
        if owner_id is None:
            stmt = select(GlossaryEntryModel).where(GlossaryEntryModel.owner_id.is_(None))
        else:
            stmt = select(GlossaryEntryModel).where(
                or_(GlossaryEntryModel.owner_id == owner_id, GlossaryEntryModel.owner_id.is_(None))
            )
        stmt = stmt.order_by(GlossaryEntryModel.subject, GlossaryEntryModel.source_term)
        return [self._to_schema(r) for r in self.session.execute(stmt).scalars().all()]

    def upsert(self, entry: GlossaryEntry) -> GlossaryEntry:
        row = self.session.get(GlossaryEntryModel, entry.glossary_entry_id)
        if row is None:
            row = GlossaryEntryModel(id=entry.glossary_entry_id, created_at=entry.created_at)
            self.session.add(row)
        row.owner_id = entry.owner_id
        row.subject = entry.subject
        row.source_language = entry.source_language
        row.target_language = entry.target_language
        row.source_term = entry.term
        row.preferred_translation = entry.preferred_translation
        row.alternative_translations_json = list(entry.alternatives)
        row.definition = entry.definition
        row.example_sentence = entry.example
        row.notes = entry.translated_term
        row.version = entry.version
        row.updated_at = entry.updated_at
        self.session.flush()
        return entry

    def delete(self, glossary_entry_id: str) -> bool:
        row = self.session.get(GlossaryEntryModel, glossary_entry_id)
        if row is None:
            return False
        self.session.delete(row)
        self.session.flush()
        return True

    @staticmethod
    def _to_schema(row: GlossaryEntryModel) -> GlossaryEntry:
        return GlossaryEntry(
            glossary_entry_id=row.id,
            owner_id=row.owner_id,
            term=row.source_term,
            source_language=row.source_language,
            target_language=row.target_language,
            translated_term=row.notes or row.preferred_translation,
            subject=row.subject,
            definition=row.definition,
            example=row.example_sentence,
            preferred_translation=row.preferred_translation,
            alternatives=list(row.alternative_translations_json or []),
            version=row.version,
            created_at=row.created_at,
            updated_at=row.updated_at,
        )


class TranslationRepository:
    """Versioned block translation persistence preserving historical revisions."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def get_active_for_document(
        self,
        document_id: str,
        *,
        target_language: str | None = None,
        sort: str = "newest",
    ) -> list[BlockTranslationRecord]:
        stmt = select(TranslationRecordModel).where(
            TranslationRecordModel.document_id == document_id,
            TranslationRecordModel.is_active.is_(True),
        )
        if target_language:
            stmt = stmt.where(TranslationRecordModel.target_language == target_language.strip().lower())
        if sort == "oldest":
            stmt = stmt.order_by(TranslationRecordModel.created_at.asc(), TranslationRecordModel.id.asc())
        else:
            stmt = stmt.order_by(TranslationRecordModel.created_at.desc(), TranslationRecordModel.id.desc())
        return [
            BlockTranslationRecord.model_validate(r.record_payload_json)
            for r in self.session.execute(stmt).scalars().all()
        ]

    def get_history_for_document(
        self,
        document_id: str,
        *,
        block_id: str | None = None,
        sort: str = "newest",
    ) -> list[BlockTranslationRecord]:
        stmt = select(TranslationRecordModel).where(TranslationRecordModel.document_id == document_id)
        if block_id:
            stmt = stmt.where(TranslationRecordModel.block_id == block_id)
        if sort == "oldest":
            stmt = stmt.order_by(
                TranslationRecordModel.created_at.asc(),
                TranslationRecordModel.version.asc(),
                TranslationRecordModel.id.asc(),
            )
        else:
            stmt = stmt.order_by(
                TranslationRecordModel.created_at.desc(),
                TranslationRecordModel.version.desc(),
                TranslationRecordModel.id.desc(),
            )
        return [
            BlockTranslationRecord.model_validate(r.record_payload_json)
            for r in self.session.execute(stmt).scalars().all()
        ]

    def list_recent_active_for_user(
        self,
        *,
        owner_id: str | None,
        limit: int = 20,
        sort: str = "newest",
    ) -> list[BlockTranslationRecord]:
        stmt = select(TranslationRecordModel).where(TranslationRecordModel.is_active.is_(True))
        if owner_id is None:
            stmt = stmt.where(TranslationRecordModel.owner_id.is_(None))
        else:
            stmt = stmt.where(TranslationRecordModel.owner_id == owner_id)
        if sort == "oldest":
            stmt = stmt.order_by(TranslationRecordModel.created_at.asc(), TranslationRecordModel.id.asc())
        else:
            stmt = stmt.order_by(TranslationRecordModel.created_at.desc(), TranslationRecordModel.id.desc())
        stmt = stmt.limit(limit)
        return [
            BlockTranslationRecord.model_validate(r.record_payload_json)
            for r in self.session.execute(stmt).scalars().all()
        ]

    def get_orm(self, translation_id: str) -> TranslationRecordModel | None:
        """Fetch raw ORM row for ownership verification and targeted deletion."""
        return self.session.get(TranslationRecordModel, translation_id)

    def delete_orm(self, row: TranslationRecordModel) -> None:
        """Delete a single translation record row without affecting parent document or siblings."""
        self.session.delete(row)
        self.session.flush()

    def delete_for_page(
        self,
        document_id: str,
        page_number: int,
        *,
        target_language: str | None = None,
    ) -> list[str]:
        """Delete stored translation records for a document page and return deleted IDs."""
        stmt = select(TranslationRecordModel).where(
            TranslationRecordModel.document_id == document_id,
        )
        if target_language:
            stmt = stmt.where(TranslationRecordModel.target_language == target_language.strip().lower())
        rows = self.session.execute(stmt).scalars().all()
        deleted_ids: list[str] = []
        for r in rows:
            rec = BlockTranslationRecord.model_validate(r.record_payload_json)
            if rec.page_number == page_number:
                deleted_ids.append(r.id)
                self.session.delete(r)
        self.session.flush()
        return deleted_ids

    def upsert_active_record(
        self,
        record: BlockTranslationRecord,
        *,
        job_id: str | None = None,
        owner_id: str | None = None,
        archive_previous: bool = True,
    ) -> BlockTranslationRecord:
        existing_self = self.session.get(TranslationRecordModel, record.translation_id)
        max_ver_stmt = select(func.coalesce(func.max(TranslationRecordModel.version), 0)).where(
            TranslationRecordModel.document_id == record.document_id,
            TranslationRecordModel.block_id == record.block_id,
            TranslationRecordModel.target_language == record.target_language,
        )
        max_ver = int(self.session.execute(max_ver_stmt).scalar_one() or 0)

        if archive_previous:
            self.session.execute(
                update(TranslationRecordModel)
                .where(
                    TranslationRecordModel.document_id == record.document_id,
                    TranslationRecordModel.block_id == record.block_id,
                    TranslationRecordModel.target_language == record.target_language,
                    TranslationRecordModel.is_active.is_(True),
                    TranslationRecordModel.id != record.translation_id,
                )
                .values(is_active=False)
            )

        if existing_self is None:
            row = TranslationRecordModel(
                id=record.translation_id,
                version=max_ver + 1,
                created_at=record.created_at,
            )
            self.session.add(row)
        else:
            row = existing_self

        row.document_id = record.document_id
        row.block_id = record.block_id
        row.owner_id = owner_id if owner_id is not None else record.owner_id
        row.job_id = job_id
        row.source_language = record.source_language
        row.target_language = record.target_language
        row.subject = record.subject
        row.source_content_hash = record.sanitized_source_text[:64]
        row.source_text = record.sanitized_source_text
        row.translated_text = record.translated_content
        row.model_id = record.model_id
        row.prompt_version = record.prompt_version
        row.status = record.translation_status.value
        row.is_active = True
        row.is_stale = record.stale
        row.stale_reason = record.stale_reason
        row.glossary_digest = record.glossary_version
        row.validation_report_json = (
            record.validation_report.model_dump(mode="json") if record.validation_report else None
        )
        row.record_payload_json = record.model_dump(mode="json")
        row.updated_at = record.updated_at
        self.session.flush()
        return record
