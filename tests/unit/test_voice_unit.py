"""Unit tests for Phase 6 (Module 8): audio validation, STT, speech normalization, and TTS."""

from io import BytesIO
import logging
import math
import struct
import sys
from types import SimpleNamespace
import wave

import pytest

from backend.core.config import Settings
from backend.core.exceptions import (
    CorruptedDocumentError,
    FileTooLargeError,
    UnsupportedFormatError,
    ValidationError,
)
from backend.integrations.speech.stt.base import SttModelLoadError, SttTimeoutError, SttUnavailableError
from backend.integrations.speech.stt.faster_whisper_provider import FasterWhisperSttProvider
from backend.integrations.speech.tts.base import (
    TtsLanguageUnavailableError,
    TtsSynthesisError,
    TtsUnavailableError,
    TtsVoiceUnsupportedError,
)
from backend.integrations.speech.tts.macos_say_provider import MacOsSayTtsProvider
from backend.integrations.speech.tts.piper_provider import PiperTtsProvider
from backend.schemas.voice import AudioFormat, CorrectTranscriptionRequest, TtsPlaybackStatus, VoiceInfo
from backend.services.document_processing.service import DocumentProcessingService
from backend.services.privacy.service import PrivacyService
from backend.services.voice.audio_storage import VoiceAudioStorage
from backend.services.voice.audio_validation import AudioValidator, split_wav_chunks
from backend.services.voice.speech_normalizer import AcademicSpeechNormalizer
from backend.services.voice.speech_to_text import SpeechToTextService
from backend.services.voice.text_to_speech import TextToSpeechService
from backend.storage.local import LocalFilesystemStorage


def make_wav_bytes(*, duration_seconds: float = 0.5, sample_rate: int = 16000, channels: int = 1) -> bytes:
    """Create a valid PCM 16-bit mono/stereo WAV file for tests."""
    buf = BytesIO()
    nframes = max(1, int(sample_rate * duration_seconds))
    with wave.open(buf, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        sample = struct.pack("<h", 1200) * channels
        w.writeframes(sample * nframes)
    return buf.getvalue()


def make_mp3_bytes(payload_size: int = 4096) -> bytes:
    """Build valid ID3v2 + MPEG-1 Layer-III 128 kbps 44.1 kHz mono header bytes."""
    id3 = b"ID3\x03\x00\x00\x00\x00\x00\x00"
    # 0xFF 0xFB = MPEG1 Layer3 no CRC; 0x90 = 128kbps, 44100Hz; 0xC0 = mono
    frame_hdr = bytes([0xFF, 0xFB, 0x90, 0xC0])
    return id3 + frame_hdr + (b"\x00" * max(64, payload_size))


def make_flac_bytes(*, sample_rate: int = 16000, channels: int = 1, total_samples: int = 16000) -> bytes:
    """Build a minimal valid fLaC header + STREAMINFO metadata block."""
    packed = (
        ((sample_rate & 0xFFFFF) << 44)
        | (((channels - 1) & 0x7) << 41)
        | ((15 & 0x1F) << 36)  # 16 bps
        | (total_samples & 0xFFFFFFFFF)
    )
    streaminfo = bytearray(34)
    streaminfo[10:18] = packed.to_bytes(8, "big")
    block_hdr = bytes([0x80]) + (34).to_bytes(3, "big")
    return b"fLaC" + block_hdr + bytes(streaminfo) + b"\x00" * 32


def make_m4a_bytes(*, duration_seconds: float = 2.0, timescale: int = 44100) -> bytes:
    """Build a minimal valid ISO-BMFF ftyp + moov/mvhd header."""
    ftyp = struct.pack(">I", 20) + b"ftyp" + b"M4A " + struct.pack(">I", 0) + b"isom"
    mvhd_payload = bytearray(24)
    mvhd_payload[0] = 0
    struct.pack_into(">I", mvhd_payload, 12, timescale)
    struct.pack_into(">I", mvhd_payload, 16, int(duration_seconds * timescale))
    mvhd_box = struct.pack(">I", 8 + len(mvhd_payload)) + b"mvhd" + bytes(mvhd_payload)
    moov_box = struct.pack(">I", 8 + len(mvhd_box)) + b"moov" + mvhd_box
    return ftyp + moov_box


def make_webm_bytes(size: int = 1200) -> bytes:
    """Build a minimal valid EBML/WebM header."""
    hdr = b"\x1a\x45\xdf\xa3\x9f\x42\x86\x81\x01\x42\x82\x84webm"
    return hdr + (b"\x00" * max(64, size - len(hdr)))


class _FakeSttProvider:
    provider_name = "fake_stt"
    model_id = "fake-whisper-base"

    def __init__(self, *, detected_language: str = "en", prob: float = 0.94, empty: bool = False) -> None:
        self.detected_language = detected_language
        self.prob = prob
        self.empty = empty
        self.calls: list[dict[str, object]] = []

    def is_available(self) -> bool:
        return True

    def transcribe(self, audio_bytes: bytes, *, language: str | None = None) -> dict[str, object]:
        self.calls.append({"size": len(audio_bytes), "language": language})
        if self.empty:
            return {"text": "", "language": self.detected_language, "segments": []}
        idx = len(self.calls)
        return {
            "text": f"Explain entrophy and enthalpy transfer {idx}",
            "language": language or self.detected_language,
            "language_probability": self.prob,
            "segments": [
                {
                    "start_seconds": 0.0,
                    "end_seconds": 1.25,
                    "text": f"Explain entrophy and enthalpy transfer {idx}",
                    "confidence": 0.88,
                }
            ],
            "provider": self.provider_name,
            "model_id": self.model_id,
        }


class _FakeTtsProvider:
    provider_name = "fake_tts"

    def __init__(self, *, supported_langs: set[str] | None = None, return_invalid: bool = False) -> None:
        self.supported_langs = supported_langs or {"en", "hi"}
        self.return_invalid = return_invalid
        self.calls: list[dict[str, object]] = []

    def is_available(self) -> bool:
        return True

    def list_voices(self) -> list[VoiceInfo]:
        voices = []
        if "en" in self.supported_langs:
            voices.append(VoiceInfo(voice_id="TestEn", display_name="TestEn", language_code="en", provider="fake_tts"))
        if "hi" in self.supported_langs:
            voices.append(VoiceInfo(voice_id="TestHi", display_name="TestHi", language_code="hi", provider="fake_tts"))
        return voices

    def synthesize(
        self,
        text: str,
        *,
        language: str,
        voice_id: str | None = None,
        speech_rate: float = 1.0,
        output_format: str = "wav",
    ) -> tuple[bytes, str]:
        self.calls.append({"text": text, "language": language, "voice_id": voice_id, "speech_rate": speech_rate})
        if voice_id and voice_id == "NonExistentVoice":
            raise TtsVoiceUnsupportedError("Unsupported voice requested")
        if language not in self.supported_langs:
            raise TtsLanguageUnavailableError(f"Language '{language}' lacks TTS voice")
        if self.return_invalid:
            return b"CORRUPT", "audio/wav"
        dur = max(0.25, 0.5 / max(0.5, speech_rate))
        return make_wav_bytes(duration_seconds=dur, sample_rate=22050), "audio/wav"


# ---------------------------------------------------------------------------
# Audio validation tests
# ---------------------------------------------------------------------------


def test_audio_validator_accepts_valid_containers_and_rejects_bad_inputs() -> None:
    validator = AudioValidator(max_size_bytes=50_000, max_duration_seconds=10)

    wav_info = validator.validate(filename="q.wav", content_type="audio/wav", data=make_wav_bytes(duration_seconds=1.5))
    assert wav_info.audio_format == AudioFormat.WAV
    assert wav_info.duration_seconds == pytest.approx(1.5, abs=0.02)
    assert wav_info.sample_rate == 16000
    assert wav_info.channels == 1

    mp3_info = validator.validate(filename="q.mp3", content_type="audio/mpeg", data=make_mp3_bytes())
    assert mp3_info.audio_format == AudioFormat.MP3
    assert mp3_info.sample_rate == 44100

    flac_info = validator.validate(filename="q.flac", content_type="audio/flac", data=make_flac_bytes())
    assert flac_info.audio_format == AudioFormat.FLAC
    assert flac_info.duration_seconds == pytest.approx(1.0, abs=0.01)

    m4a_info = validator.validate(filename="q.m4a", content_type="audio/mp4", data=make_m4a_bytes(duration_seconds=2.0))
    assert m4a_info.audio_format == AudioFormat.M4A
    assert m4a_info.duration_seconds == pytest.approx(2.0, abs=0.05)

    webm_info = validator.validate(filename="q.webm", content_type="audio/webm", data=make_webm_bytes())
    assert webm_info.audio_format == AudioFormat.WEBM

    # Unsupported extension
    with pytest.raises(UnsupportedFormatError):
        validator.validate(filename="notes.txt", content_type="text/plain", data=b"hello")

    # Invalid MIME despite .wav
    with pytest.raises(UnsupportedFormatError):
        validator.validate(filename="q.wav", content_type="text/plain", data=make_wav_bytes())

    # Empty bytes
    with pytest.raises(CorruptedDocumentError):
        validator.validate(filename="empty.wav", content_type="audio/wav", data=b"")

    # Fake content despite .wav / .mp3 extension
    with pytest.raises(CorruptedDocumentError):
        validator.validate(filename="fake.wav", content_type="audio/wav", data=b"NOT_A_WAV_FILE_CONTENT" * 10)
    with pytest.raises(CorruptedDocumentError):
        validator.validate(filename="fake.mp3", content_type="audio/mpeg", data=b"plain text disguised as mp3")

    # Corrupted 0-frame WAV header
    bad_wav = bytearray(make_wav_bytes(duration_seconds=0.5))
    struct.pack_into("<I", bad_wav, 40, 0)
    with pytest.raises(CorruptedDocumentError):
        validator.validate(filename="zero_frames.wav", content_type="audio/wav", data=bytes(bad_wav))

    # Oversized file
    with pytest.raises(FileTooLargeError):
        validator.validate(filename="huge.wav", content_type="audio/wav", data=b"RIFF" + b"\x00" * 60_000)

    # Excessive duration (>10s limit)
    small_val = AudioValidator(max_size_bytes=5_000_000, max_duration_seconds=2)
    with pytest.raises(ValidationError) as exc_dur:
        small_val.validate(filename="long.wav", content_type="audio/wav", data=make_wav_bytes(duration_seconds=4.0))
    assert exc_dur.value.code == "audio_duration_exceeded"


# ---------------------------------------------------------------------------
# STT provider & service tests
# ---------------------------------------------------------------------------


def test_faster_whisper_provider_errors_cleanly_when_missing_or_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    provider = FasterWhisperSttProvider(model_size="base", allow_model_download=False, timeout_seconds=0.05)
    monkeypatch.setattr("importlib.util.find_spec", lambda name: None if name == "faster_whisper" else SimpleNamespace())
    assert provider.is_available() is False
    with pytest.raises(SttUnavailableError):
        provider.transcribe(make_wav_bytes())

    # Simulate faster_whisper installed but WhisperModel fails to load
    monkeypatch.setattr("importlib.util.find_spec", lambda name: SimpleNamespace())

    class _FailingModule:
        class WhisperModel:
            def __init__(self, *args, **kwargs):
                raise RuntimeError("weights missing locally")

    monkeypatch.setitem(sys.modules, "faster_whisper", _FailingModule)
    FasterWhisperSttProvider.unload_models()
    with pytest.raises(SttModelLoadError):
        provider.transcribe(make_wav_bytes())

    # Simulate timeout in inference
    import time

    class _SlowModelModule:
        class WhisperModel:
            def __init__(self, *args, **kwargs):
                pass

            def transcribe(self, *args, **kwargs):
                time.sleep(0.3)
                return [], SimpleNamespace(language="en", language_probability=0.9)

    monkeypatch.setitem(sys.modules, "faster_whisper", _SlowModelModule)
    FasterWhisperSttProvider.unload_models()
    with pytest.raises(SttTimeoutError):
        provider.transcribe(make_wav_bytes())


def test_stt_service_chunking_correction_privacy_and_no_sensitive_logging(
    test_settings: Settings,
    tmp_storage: LocalFilesystemStorage,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO)
    doc_service = DocumentProcessingService(settings=test_settings, storage=tmp_storage)
    privacy_service = PrivacyService(settings=test_settings, storage=tmp_storage, document_service=doc_service)
    audio_storage = VoiceAudioStorage(storage=tmp_storage, settings=test_settings)

    fake_stt = _FakeSttProvider(detected_language="hi", prob=0.52)
    stt_service = SpeechToTextService(
        settings=test_settings.model_copy(update={"stt_chunk_seconds": 5}),
        storage=tmp_storage,
        audio_storage=audio_storage,
        stt_provider=fake_stt,
        privacy_service=privacy_service,
    )

    # 11 seconds WAV -> should split into 3 chunks with increasing timestamps
    long_wav = make_wav_bytes(duration_seconds=11.0, sample_rate=8000)
    assert len(split_wav_chunks(long_wav, chunk_seconds=5)) == 3

    record, _, _ = stt_service.transcribe_audio_bytes(
        filename="long_question.wav",
        content_type="audio/wav",
        data=long_wav,
        user_id="student1",
        requested_language=None,
        preferred_response_language="en",
    )
    assert len(fake_stt.calls) == 3
    assert len(record.segments) == 3
    assert record.segments[0].start_seconds == 0.0
    assert record.segments[1].start_seconds == pytest.approx(5.0, abs=0.05)
    assert record.segments[2].start_seconds == pytest.approx(10.0, abs=0.05)
    assert record.language_uncertain is True  # prob 0.52 < 0.65
    assert record.detected_language == "hi"
    assert record.preferred_response_language == "en"

    # Non-destructive terminology correction preserves original_text & timestamps
    orig = record.original_text
    corrected = stt_service.correct_transcription(
        record.transcription_id,
        CorrectTranscriptionRequest(
            terminology_replacements={"entrophy": "entropy"},
            corrected_language="en",
            edit_note="Fixed ASR misspelling of entropy",
        ),
        current_user_id="student1",
    )
    assert corrected.original_text == orig
    assert "entropy" in corrected.effective_text
    assert corrected.is_corrected is True
    assert corrected.transcription_language == "en"
    assert corrected.segments[1].start_seconds == pytest.approx(5.0, abs=0.05)
    assert "entropy" in corrected.segments[0].text
    assert all("Explain" not in rec_log.message for rec_log in caplog.records)

    # Unsupported language rejects cleanly
    with pytest.raises(ValidationError) as exc_lang:
        stt_service.transcribe_audio_bytes(
            filename="q.wav",
            content_type="audio/wav",
            data=make_wav_bytes(),
            requested_language="xx_bad",
        )
    assert exc_lang.value.code == "unsupported_language"

    # Empty transcription rejects cleanly
    empty_stt = SpeechToTextService(
        settings=test_settings,
        storage=tmp_storage,
        audio_storage=audio_storage,
        stt_provider=_FakeSttProvider(empty=True),
        privacy_service=privacy_service,
    )
    with pytest.raises(ValidationError) as exc_empty:
        empty_stt.transcribe_audio_bytes(filename="silent.wav", content_type="audio/wav", data=make_wav_bytes())
    assert exc_empty.value.code == "empty_transcription"


# ---------------------------------------------------------------------------
# Speech normalization & TTS tests
# ---------------------------------------------------------------------------


def test_academic_speech_normalizer_preserves_technical_meaning() -> None:
    norm = AcademicSpeechNormalizer()
    norm.register_rule(name="kcl_term", pattern=r"\bKCL\b", replacement="Kirchhoff's Current Law")
    src = (
        "According to Eq. 2 [C1], acceleration a₁ = Δv / t ≈ 9.8 m/s² for x² + x³ "
        "in H₂O with θ = π/2 and KCL; see https://example.edu/paper."
    )
    out = norm.normalize(src, language_code="en")

    assert out.original_text == src  # Never modified
    assert "meters per second squared" in out.spoken_text
    assert "x squared" in out.spoken_text
    assert "x cubed" in out.spoken_text
    assert "H 2 O" in out.spoken_text
    assert "delta" in out.spoken_text
    assert "theta" in out.spoken_text
    assert "pi" in out.spoken_text
    assert "Kirchhoff's Current Law" in out.spoken_text
    assert "[C1]" not in out.spoken_text
    assert "https://example.edu" not in out.spoken_text


def test_tts_service_and_providers_handle_rates_missing_voices_and_bad_audio(
    test_settings: Settings,
    tmp_storage: LocalFilesystemStorage,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    audio_storage = VoiceAudioStorage(storage=tmp_storage, settings=test_settings)
    fake_tts = _FakeTtsProvider(supported_langs={"en", "hi"})
    svc = TextToSpeechService(settings=test_settings, audio_storage=audio_storage, tts_provider=fake_tts)

    res = svc.synthesize(text="Entropy increases when x² > 0", language="en", user_id="u1", speech_rate=1.5)
    assert res.tts_status == TtsPlaybackStatus.GENERATED
    assert res.audio is not None
    assert "x squared" in str(fake_tts.calls[0]["text"])
    assert fake_tts.calls[0]["speech_rate"] == 1.5

    # Unsupported voice rejects explicitly
    with pytest.raises(TtsVoiceUnsupportedError):
        svc.synthesize(text="Hello", language="en", voice_id="NonExistentVoice")

    # Unsupported language never silently falls back to English
    with pytest.raises(TtsLanguageUnavailableError):
        svc.synthesize(text="नमस्ते", language="or", strict=True)
    soft_unavail = svc.synthesize(text="ଅନୁବାଦ", language="or", strict=False)
    assert soft_unavail.tts_status == TtsPlaybackStatus.UNAVAILABLE

    # Corrupted/invalid generated audio rejected cleanly
    bad_svc = TextToSpeechService(
        settings=test_settings,
        audio_storage=audio_storage,
        tts_provider=_FakeTtsProvider(return_invalid=True),
    )
    with pytest.raises(TtsSynthesisError):
        bad_svc.synthesize(text="Test", language="en", strict=True)
    assert bad_svc.synthesize(text="Test", language="en", strict=False).tts_status == TtsPlaybackStatus.FAILED

    # Missing Piper / macOS say availability handling
    piper = PiperTtsProvider(model_dir=test_settings.storage_root / "no_piper_models")
    monkeypatch.setattr("shutil.which", lambda _: None)
    monkeypatch.setattr("importlib.util.find_spec", lambda _: None)
    assert piper.is_available() is False
    with pytest.raises(TtsUnavailableError):
        piper.synthesize("hello", language="en")

    say = MacOsSayTtsProvider()
    assert say.is_available() is False
    with pytest.raises(TtsUnavailableError):
        say.synthesize("hello", language="en")
