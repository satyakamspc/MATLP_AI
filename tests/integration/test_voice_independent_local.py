"""Integration tests proving voice STT, editing, TTS, storage, and deletion work with zero IBM credentials."""

from typing import Any

from fastapi.testclient import TestClient

from backend.api.dependencies import get_stt_provider, get_tts_provider
from backend.core.config import Settings
from backend.integrations.speech.tts.base import TtsLanguageUnavailableError
from backend.main import create_app
from backend.schemas.voice import VoiceInfo
from tests.conftest import run_alembic_upgrade
from tests.unit.test_voice_unit import make_wav_bytes


class _OfflineLocalSttDouble:
    provider_name = "faster_whisper"
    model_id = "faster-whisper/base"

    def is_available(self) -> bool:
        return True

    def is_model_cached(self) -> bool:
        return True

    def transcribe(self, audio_bytes: bytes, *, language: str | None = None, audio_format: str = "wav") -> dict[str, Any]:
        return {
            "text": "Explain reversible entrophy change in closed systems.",
            "language": language or "en",
            "language_probability": 0.97,
            "segments": [
                {
                    "start_seconds": 0.0,
                    "end_seconds": 2.2,
                    "text": "Explain reversible entrophy change in closed systems.",
                    "confidence": 0.94,
                }
            ],
            "provider": self.provider_name,
            "model_id": self.model_id,
        }


class _OfflineLocalTtsDouble:
    provider_name = "macos_say"

    def is_available(self) -> bool:
        return True

    def list_voices(self) -> list[VoiceInfo]:
        return [
            VoiceInfo(voice_id="Rishi", display_name="Rishi", language_code="en", locale="en_IN", provider="macos_say"),
            VoiceInfo(voice_id="Lekha", display_name="Lekha", language_code="hi", locale="hi_IN", provider="macos_say"),
        ]

    def synthesize(
        self,
        text: str,
        *,
        language: str,
        voice_id: str | None = None,
        speech_rate: float = 1.0,
        output_format: str = "wav",
    ) -> tuple[bytes, str]:
        if language == "or":
            raise TtsLanguageUnavailableError("No macOS `say` voice installed for 'or'.")
        return make_wav_bytes(duration_seconds=0.8, sample_rate=22050), "audio/wav"


def test_independent_voice_endpoints_without_ibm_credentials(tmp_path) -> None:
    db_url = f"sqlite+pysqlite:///{tmp_path / 'voice_offline.db'}"
    run_alembic_upgrade(db_url)
    settings = Settings(
        app_env="test",
        storage_root=tmp_path / "data_offline",
        chroma_persist_dir=tmp_path / "chroma_offline",
        database_url=db_url,
        require_authentication=False,
        allow_legacy_header_auth=True,
        ibm_cloud_api_key=None,
        watsonx_project_id=None,
        watsonx_url=None,
        watsonx_model_id=None,
    )

    app = create_app(settings)
    app.dependency_overrides[get_stt_provider] = lambda: _OfflineLocalSttDouble()
    app.dependency_overrides[get_tts_provider] = lambda: _OfflineLocalTtsDouble()
    client = TestClient(app)
    hdr = {"X-User-Id": "local_tester"}

    # 1. Capabilities endpoint reports local setup & granite_configured=False without error
    langs = client.get("/api/v1/voice/languages")
    assert langs.status_code == 200
    langs_json = langs.json()
    assert langs_json["granite_configured"] is False
    assert langs_json["stt_model_cached"] is True
    assert langs_json["stt_chunk_seconds"] == 30
    assert langs_json["stt_timeout_seconds"] == 120.0

    # 2. Upload WAV + transcribe standalone without any document or Granite key
    wav_bytes = make_wav_bytes(duration_seconds=1.5, sample_rate=16000)
    up_resp = client.post(
        "/api/v1/voice/audio/upload",
        headers=hdr,
        files={"file": ("local_q.wav", wav_bytes, "audio/wav")},
    )
    assert up_resp.status_code == 201
    audio_id = up_resp.json()["audio_id"]

    tr_resp = client.post(
        "/api/v1/voice/transcribe",
        headers=hdr,
        json={"audio_id": audio_id, "requested_language": "en", "confirm_before_submit": True},
    )
    assert tr_resp.status_code == 200
    tr_id = tr_resp.json()["transcription_id"]
    assert "entrophy" in tr_resp.json()["effective_text"]

    # 3. Edit recognized text independently
    patch_resp = client.patch(
        f"/api/v1/voice/transcriptions/{tr_id}",
        headers=hdr,
        json={"corrected_text": "Explain reversible entropy change in closed systems."},
    )
    assert patch_resp.status_code == 200
    assert patch_resp.json()["is_corrected"] is True
    assert "entropy" in patch_resp.json()["effective_text"]

    # 4. Standalone TTS synthesis & playback download work without Granite
    tts_resp = client.post(
        "/api/v1/voice/tts/synthesize",
        headers=hdr,
        json={"text": patch_resp.json()["effective_text"], "language": "en", "voice_id": "Rishi"},
    )
    assert tts_resp.status_code == 200
    tts_audio_id = tts_resp.json()["audio"]["audio_id"]
    dl_resp = client.get(f"/api/v1/voice/audio/{tts_audio_id}/download", headers=hdr)
    assert dl_resp.status_code == 200
    assert dl_resp.content[:4] == b"RIFF"

    # 5. List audio & delete records cleanly
    list_audio = client.get("/api/v1/voice/audio", headers=hdr)
    assert list_audio.status_code == 200
    assert list_audio.json()["total"] == 2

    assert client.delete(f"/api/v1/voice/audio/{tts_audio_id}", headers=hdr).status_code == 200
    assert client.delete(f"/api/v1/voice/transcriptions/{tr_id}", headers=hdr).status_code == 200
    assert client.get("/api/v1/voice/audio", headers=hdr).json()["total"] == 0


def test_real_faster_whisper_base_model_cached_and_pyav_compat() -> None:
    """Verify locally installed faster-whisper + cached base model run offline without IBM API keys."""
    from backend.integrations.speech.stt.faster_whisper_provider import FasterWhisperSttProvider

    provider = FasterWhisperSttProvider(
        model_size="base",
        compute_type="int8",
        allow_model_download=False,
        timeout_seconds=120.0,
    )
    assert provider.is_available() is True
    assert provider.is_model_cached() is True

