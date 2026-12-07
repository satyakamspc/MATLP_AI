"""Ownership-scoped local audio storage backed by PostgreSQL metadata + StorageBackend binaries."""

from pathlib import Path
from uuid import uuid4

from backend.core.config import Settings, get_settings
from backend.core.exceptions import ResourceNotFoundError
from backend.core.logging import get_logger
from backend.db.session import DatabaseManager, get_database_manager
from backend.repositories.helpers import ensure_legacy_owner_if_allowed
from backend.repositories.reconstruction_voice_repo import VoiceRepository
from backend.schemas.voice import AudioFormat, AudioMetadata
from backend.services.auth.authorization import assert_resource_access
from backend.services.voice.audio_validation import ValidatedAudio
from backend.storage.base import StorageBackend

logger = get_logger(__name__)


class VoiceAudioStorage:
    """Persists audio metadata in PostgreSQL and binaries in StorageBackend without exposing paths."""

    def __init__(
        self,
        *,
        storage: StorageBackend,
        base_prefix: str = "voice/audio",
        settings: Settings | None = None,
        db: DatabaseManager | None = None,
    ) -> None:
        self.storage = storage
        self.base_prefix = base_prefix.strip("/") or "voice/audio"
        self.settings = settings or get_settings()
        self.db = db or get_database_manager(self.settings)

    def save_audio(
        self,
        *,
        validated: ValidatedAudio,
        audio_bytes: bytes,
        role: str,
        user_id: str | None = None,
        document_id: str | None = None,
        conversation_id: str | None = None,
        retain: bool = True,
    ) -> AudioMetadata:
        """Persist audio bytes atomically on disk and metadata in PostgreSQL."""
        audio_id = f"aud_{uuid4().hex[:12]}"
        storage_key = self._blob_key(audio_id, validated.audio_format)
        meta = AudioMetadata(
            audio_id=audio_id,
            user_id=user_id,
            document_id=document_id,
            conversation_id=conversation_id,
            role=role,
            filename=Path(validated.safe_filename).name,
            audio_format=validated.audio_format,
            mime_type=validated.mime_type,
            file_size_bytes=validated.file_size_bytes,
            duration_seconds=validated.duration_seconds,
            channels=validated.channels,
            sample_rate=validated.sample_rate,
            sha256=validated.sha256,
            decoder_available=validated.decoder_available,
            retained=retain,
            warnings=list(validated.warnings),
        )
        if retain:
            self.storage.save_bytes(storage_key, audio_bytes)
        try:
            with self.db.session_scope() as session:
                ensure_legacy_owner_if_allowed(session, self.settings, user_id)
                VoiceRepository(session).upsert_audio(meta, storage_key=storage_key if retain else None)
        except Exception:
            if retain:
                self.storage.delete_prefix(f"{self.base_prefix}/{audio_id}")
            raise

        logger.info(
            "Saved voice audio metadata %s (role=%s, format=%s, retained=%s)",
            audio_id,
            role,
            validated.audio_format.value,
            retain,
        )
        return meta

    def get_metadata(self, audio_id: str, *, current_user_id: str | None = None) -> AudioMetadata:
        """Load audio metadata from PostgreSQL after enforcing ownership."""
        with self.db.session_scope() as session:
            found = VoiceRepository(session).get_audio(audio_id)
        if found is None:
            raise ResourceNotFoundError(f"Audio asset '{audio_id}' not found")
        meta, _ = found
        assert_resource_access(
            resource_owner_id=meta.user_id,
            current_user_id=current_user_id,
            resource_name="Audio asset",
            hide_inaccessible_as_404=self.settings.hide_inaccessible_as_404,
        )
        return meta

    def list_audio_for_user(
        self,
        *,
        current_user_id: str | None = None,
        limit: int = 50,
    ) -> list[AudioMetadata]:
        """List stored audio metadata belonging to the authenticated user."""
        with self.db.session_scope() as session:
            return VoiceRepository(session).list_audio_for_user(
                user_id=current_user_id,
                limit=max(1, min(limit, 100)),
            )

    def read_audio_bytes(
        self,
        audio_id: str,
        *,
        current_user_id: str | None = None,
    ) -> tuple[AudioMetadata, bytes]:
        """Read validated audio bytes for authorized playback/download."""
        with self.db.session_scope() as session:
            found = VoiceRepository(session).get_audio(audio_id)
        if found is None:
            raise ResourceNotFoundError(f"Audio asset '{audio_id}' not found")
        meta, db_key = found
        assert_resource_access(
            resource_owner_id=meta.user_id,
            current_user_id=current_user_id,
            resource_name="Audio asset",
            hide_inaccessible_as_404=self.settings.hide_inaccessible_as_404,
        )
        if not meta.retained:
            raise ResourceNotFoundError(
                f"Audio payload for '{audio_id}' was purged per retention policy.",
                details={"audio_id": audio_id, "retained": False},
            )
        blob_key = db_key or self._blob_key(audio_id, meta.audio_format)
        if not self.storage.exists(blob_key):
            raise ResourceNotFoundError(f"Audio binary for '{audio_id}' not found")
        return meta, self.storage.read_bytes(blob_key)

    def purge_binary_keep_metadata(
        self,
        audio_id: str,
        *,
        current_user_id: str | None = None,
    ) -> AudioMetadata:
        """Delete binary audio payload when retention is disabled, retaining DB metadata."""
        meta = self.get_metadata(audio_id, current_user_id=current_user_id)
        blob_key = self._blob_key(audio_id, meta.audio_format)
        if self.storage.exists(blob_key):
            self.storage.delete_prefix(blob_key)
        meta.retained = False
        with self.db.session_scope() as session:
            VoiceRepository(session).upsert_audio(meta, storage_key=None)
        return meta

    def delete_audio(self, audio_id: str, *, current_user_id: str | None = None) -> dict[str, object]:
        """Permanently delete both DB record and stored binary for an authorized user."""
        meta = self.get_metadata(audio_id, current_user_id=current_user_id)
        with self.db.session_scope() as session:
            db_deleted = VoiceRepository(session).delete_audio(meta.audio_id)
        file_deleted = self.storage.delete_prefix(f"{self.base_prefix}/{meta.audio_id}")
        logger.info("Deleted voice audio %s (deleted_keys=%s)", audio_id, file_deleted)
        return {"audio_id": audio_id, "deleted": db_deleted or file_deleted > 0}

    def _blob_key(self, audio_id: str, audio_format: AudioFormat) -> str:
        return f"{self.base_prefix}/{audio_id}/audio.{audio_format.value}"
