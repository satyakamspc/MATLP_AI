"""Repositories for Export Jobs (Module 7) and Voice Audio/Transcriptions (Module 8)."""

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.models.reconstruction_voice import (
    AudioAssetModel,
    ExportJobModel,
    VoiceTranscriptionModel,
)
from backend.schemas.reconstruction import ExportJob
from backend.schemas.voice import AudioMetadata, TranscriptionRecord


class ExportJobRepository:
    """Persists Module 7 export jobs and opaque artifact storage references."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def upsert(self, job: ExportJob, *, artifact_storage_key: str | None = None) -> ExportJob:
        row = self.session.get(ExportJobModel, job.job_id)
        if row is None:
            row = ExportJobModel(id=job.job_id, created_at=job.created_at)
            self.session.add(row)
        row.user_id = job.user_id
        row.document_id = job.document_id
        row.output_format = job.output_format.value
        row.mode = job.mode.value
        row.translation_policy = job.translation_policy.value
        row.target_language = job.target_language
        row.status = job.status.value
        row.progress_percent = job.progress_percent
        row.artifact_id = job.artifact_id
        if artifact_storage_key is not None or job.artifact_id is None:
            row.artifact_storage_key = artifact_storage_key
        row.download_filename = job.download_filename
        row.mime_type = job.mime_type
        row.file_size_bytes = job.file_size_bytes
        row.validation_report_json = (
            job.validation_report.model_dump(mode="json") if job.validation_report else None
        )
        row.warnings_json = [w.model_dump(mode="json") for w in job.warnings]
        row.job_payload_json = job.model_dump(mode="json")
        row.error_message = job.error_message
        row.started_at = job.started_at
        row.completed_at = job.completed_at
        self.session.flush()
        return job

    def get(self, job_id: str) -> tuple[ExportJob, str | None] | None:
        row = self.session.get(ExportJobModel, job_id)
        if row is None:
            return None
        return ExportJob.model_validate(row.job_payload_json), row.artifact_storage_key

    def list_for_user(
        self,
        *,
        user_id: str | None,
        document_id: str | None = None,
    ) -> list[ExportJob]:
        stmt = select(ExportJobModel).order_by(ExportJobModel.created_at.desc())
        if user_id is None:
            stmt = stmt.where(ExportJobModel.user_id.is_(None))
        else:
            stmt = stmt.where(ExportJobModel.user_id == user_id)
        if document_id is not None:
            stmt = stmt.where(ExportJobModel.document_id == document_id)
        return [
            ExportJob.model_validate(r.job_payload_json)
            for r in self.session.execute(stmt).scalars().all()
        ]

    def delete(self, job_id: str) -> bool:
        row = self.session.get(ExportJobModel, job_id)
        if row is None:
            return False
        self.session.delete(row)
        self.session.flush()
        return True


class VoiceRepository:
    """Persists AudioMetadata and VoiceTranscriptions while keeping audio bytes on StorageBackend."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def upsert_audio(self, meta: AudioMetadata, *, storage_key: str | None) -> AudioMetadata:
        row = self.session.get(AudioAssetModel, meta.audio_id)
        if row is None:
            row = AudioAssetModel(id=meta.audio_id, created_at=meta.created_at)
            self.session.add(row)
        row.user_id = meta.user_id
        row.document_id = meta.document_id
        row.conversation_id = meta.conversation_id
        row.role = meta.role
        row.filename = meta.filename
        row.audio_format = meta.audio_format.value
        row.mime_type = meta.mime_type
        row.file_size_bytes = meta.file_size_bytes
        row.duration_seconds = meta.duration_seconds
        row.channels = meta.channels
        row.sample_rate = meta.sample_rate
        row.sha256 = meta.sha256
        row.storage_key = storage_key
        row.retained = meta.retained
        row.metadata_json = meta.model_dump(mode="json")
        self.session.flush()
        return meta

    def get_audio(self, audio_id: str) -> tuple[AudioMetadata, str | None] | None:
        row = self.session.get(AudioAssetModel, audio_id)
        if row is None:
            return None
        return AudioMetadata.model_validate(row.metadata_json), row.storage_key

    def delete_audio(self, audio_id: str) -> bool:
        row = self.session.get(AudioAssetModel, audio_id)
        if row is None:
            return False
        self.session.delete(row)
        self.session.flush()
        return True

    def upsert_transcription(self, rec: TranscriptionRecord) -> TranscriptionRecord:
        row = self.session.get(VoiceTranscriptionModel, rec.transcription_id)
        if row is None:
            row = VoiceTranscriptionModel(id=rec.transcription_id, created_at=rec.created_at)
            self.session.add(row)
        row.user_id = rec.user_id
        row.document_id = rec.document_id
        row.conversation_id = rec.conversation_id
        row.audio_id = rec.audio_id
        row.job_id = rec.job_id
        row.original_text = rec.original_text
        row.corrected_text = rec.corrected_text
        row.effective_text = rec.effective_text
        row.is_corrected = rec.is_corrected
        row.detected_language = rec.detected_language
        row.requested_language = rec.requested_language
        row.transcription_language = rec.transcription_language
        row.preferred_response_language = rec.preferred_response_language
        row.stt_provider = rec.stt_provider
        row.model_id = rec.model_id
        row.status = rec.status.value
        row.payload_json = rec.model_dump(mode="json")
        row.updated_at = rec.updated_at
        self.session.flush()
        return rec

    def get_transcription(self, transcription_id: str) -> TranscriptionRecord | None:
        row = self.session.get(VoiceTranscriptionModel, transcription_id)
        return TranscriptionRecord.model_validate(row.payload_json) if row is not None else None

    def delete_transcription(self, transcription_id: str) -> bool:
        row = self.session.get(VoiceTranscriptionModel, transcription_id)
        if row is None:
            return False
        self.session.delete(row)
        self.session.flush()
        return True

    def list_audio_for_user(
        self,
        *,
        user_id: str | None,
        limit: int = 50,
    ) -> list[AudioMetadata]:
        stmt = select(AudioAssetModel).order_by(AudioAssetModel.created_at.desc()).limit(limit)
        if user_id is None:
            stmt = stmt.where(AudioAssetModel.user_id.is_(None))
        else:
            stmt = stmt.where(AudioAssetModel.user_id == user_id)
        return [
            AudioMetadata.model_validate(r.metadata_json)
            for r in self.session.execute(stmt).scalars().all()
        ]

    def list_transcriptions_for_user(
        self,
        *,
        user_id: str | None,
        limit: int = 50,
    ) -> list[TranscriptionRecord]:
        stmt = select(VoiceTranscriptionModel).order_by(VoiceTranscriptionModel.created_at.desc()).limit(limit)
        if user_id is None:
            stmt = stmt.where(VoiceTranscriptionModel.user_id.is_(None))
        else:
            stmt = stmt.where(VoiceTranscriptionModel.user_id == user_id)
        return [
            TranscriptionRecord.model_validate(r.payload_json)
            for r in self.session.execute(stmt).scalars().all()
        ]
