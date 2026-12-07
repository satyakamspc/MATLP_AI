"""Voice job lifecycle management persisted in PostgreSQL via ProcessingJobRepository."""

from typing import Any
from uuid import uuid4

from backend.core.config import Settings, get_settings
from backend.core.exceptions import ResourceNotFoundError, ValidationError
from backend.db.session import DatabaseManager, get_database_manager
from backend.repositories.document_repo import ProcessingJobRepository
from backend.repositories.helpers import ensure_legacy_owner_if_allowed
from backend.schemas.common import JobStatus
from backend.schemas.document import ProcessingJob, utc_now
from backend.schemas.voice import VoiceJobStatusResponse
from backend.services.auth.authorization import assert_resource_access
from backend.storage.base import StorageBackend

_TERMINAL_STATES = {
    JobStatus.COMPLETED,
    JobStatus.COMPLETED_WITH_WARNINGS,
    JobStatus.FAILED,
    JobStatus.CANCELLED,
}


class VoiceJobService:
    """Manages persistent voice processing jobs reusing ProcessingJobRepository."""

    def __init__(
        self,
        *,
        storage: StorageBackend,
        settings: Settings | None = None,
        db: DatabaseManager | None = None,
    ) -> None:
        self.storage = storage
        self.settings = settings or get_settings()
        self.db = db or get_database_manager(self.settings)

    def create_job(
        self,
        *,
        user_id: str | None = None,
        document_id: str | None = None,
        conversation_id: str | None = None,
        stage: str = "validating_audio",
        stt_provider: str | None = None,
        stt_model: str | None = None,
        tts_provider: str | None = None,
    ) -> ProcessingJob:
        job = ProcessingJob(
            job_id=f"vjob_{uuid4().hex[:12]}",
            document_id=document_id,
            conversation_id=conversation_id,
            owner_id=user_id,
            stage=stage,
            status=JobStatus.VALIDATING,
            progress_percent=5,
            metadata={
                "audio_asset_id": None,
                "transcription_id": None,
                "tts_audio_id": None,
                "stt_provider": stt_provider,
                "stt_model": stt_model,
                "tts_provider": tts_provider,
                "tts_model": None,
                "warnings": [],
            },
        )
        self._save(job)
        return job

    def get_job(self, job_id: str, *, current_user_id: str | None = None) -> ProcessingJob:
        with self.db.session_scope() as session:
            job = ProcessingJobRepository(session).get(job_id)
        if job is None:
            raise ResourceNotFoundError(f"Voice job '{job_id}' not found")
        assert_resource_access(
            resource_owner_id=job.owner_id,
            current_user_id=current_user_id,
            resource_name="Voice job",
            hide_inaccessible_as_404=self.settings.hide_inaccessible_as_404,
        )
        return job

    def get_job_view(self, job_id: str, *, current_user_id: str | None = None) -> VoiceJobStatusResponse:
        return self.to_response(self.get_job(job_id, current_user_id=current_user_id))

    def list_jobs_for_user(
        self,
        *,
        current_user_id: str | None = None,
        limit: int = 50,
    ) -> list[VoiceJobStatusResponse]:
        with self.db.session_scope() as session:
            jobs = ProcessingJobRepository(session).list_voice_jobs_for_user(
                owner_id=current_user_id,
                limit=max(1, min(limit, 100)),
            )
        return [self.to_response(j) for j in jobs]

    def find_job_by_transcription(
        self,
        transcription_id: str,
        *,
        current_user_id: str | None = None,
    ) -> ProcessingJob | None:
        with self.db.session_scope() as session:
            return ProcessingJobRepository(session).find_voice_job_by_transcription(
                transcription_id,
                owner_id=current_user_id,
            )

    def transition(
        self,
        job_id: str,
        *,
        status: JobStatus,
        stage: str,
        progress_percent: int,
        document_id: str | None = None,
        conversation_id: str | None = None,
        error_message: str | None = None,
        metadata_updates: dict[str, Any] | None = None,
    ) -> ProcessingJob:
        with self.db.session_scope() as session:
            repo = ProcessingJobRepository(session)
            job = repo.get(job_id)
            if job is None:
                raise ResourceNotFoundError(f"Voice job '{job_id}' not found")
            job.status = status
            job.stage = stage
            job.progress_percent = max(0, min(100, progress_percent))
            if document_id is not None:
                job.document_id = document_id
            if conversation_id is not None:
                job.conversation_id = conversation_id
            if error_message is not None:
                job.error_message = error_message
            if metadata_updates:
                job.metadata.update(metadata_updates)
            job.updated_at = utc_now()
            if status in _TERMINAL_STATES:
                job.completed_at = job.updated_at
            repo.upsert(job)
            return job

    def cancel_job(self, job_id: str, *, current_user_id: str | None = None) -> VoiceJobStatusResponse:
        job = self.get_job(job_id, current_user_id=current_user_id)
        if job.status in {JobStatus.COMPLETED, JobStatus.COMPLETED_WITH_WARNINGS, JobStatus.FAILED}:
            raise ValidationError(
                f"Cannot cancel voice job in terminal state '{job.status.value}'.",
                code="voice_job_not_cancellable",
            )
        updated = self.transition(
            job.job_id,
            status=JobStatus.CANCELLED,
            stage="cancelled",
            progress_percent=job.progress_percent or 0,
            error_message="Cancelled by user.",
        )
        return self.to_response(updated)

    def delete_job(self, job_id: str, *, current_user_id: str | None = None) -> bool:
        job = self.get_job(job_id, current_user_id=current_user_id)
        with self.db.session_scope() as session:
            return ProcessingJobRepository(session).delete(job.job_id)

    @staticmethod
    def to_response(job: ProcessingJob) -> VoiceJobStatusResponse:
        meta = job.metadata or {}
        return VoiceJobStatusResponse(
            job_id=job.job_id,
            document_id=job.document_id,
            conversation_id=job.conversation_id,
            user_id=job.owner_id,
            status=job.status,
            current_stage=job.stage,
            progress_percent=job.progress_percent,
            audio_asset_id=meta.get("audio_asset_id"),
            transcription_id=meta.get("transcription_id"),
            tts_audio_id=meta.get("tts_audio_id"),
            stt_provider=meta.get("stt_provider"),
            stt_model=meta.get("stt_model"),
            tts_provider=meta.get("tts_provider"),
            tts_model=meta.get("tts_model"),
            error_message=job.error_message,
            warnings=list(meta.get("warnings") or []),
            created_at=job.created_at,
            updated_at=job.updated_at,
            completed_at=job.completed_at,
        )

    def _save(self, job: ProcessingJob) -> None:
        with self.db.session_scope() as session:
            ensure_legacy_owner_if_allowed(session, self.settings, job.owner_id)
            ProcessingJobRepository(session).upsert(job)
