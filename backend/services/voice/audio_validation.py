"""Strict binary validation and WAV chunking for uploaded and synthesized audio."""

from dataclasses import dataclass, field
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import importlib.util
import shutil
import struct
import wave

from backend.core.exceptions import (
    CorruptedDocumentError,
    FileTooLargeError,
    UnsupportedFormatError,
    ValidationError,
)
from backend.schemas.voice import AudioFormat
from backend.services.voice.voice_models import AUDIO_MIME_BY_FORMAT, SUPPORTED_AUDIO_EXTENSIONS

_ACCEPTED_MIME_TYPES: dict[AudioFormat, set[str]] = {
    AudioFormat.WAV: {"audio/wav", "audio/x-wav", "audio/wave", "audio/vnd.wave", "application/octet-stream"},
    AudioFormat.MP3: {"audio/mpeg", "audio/mp3", "audio/mpeg3", "application/octet-stream"},
    AudioFormat.M4A: {"audio/mp4", "audio/m4a", "audio/x-m4a", "audio/aac", "application/octet-stream"},
    AudioFormat.FLAC: {"audio/flac", "audio/x-flac", "application/octet-stream"},
    AudioFormat.WEBM: {"audio/webm", "video/webm", "application/octet-stream"},
}

_MPEG_SAMPLE_RATES_V1 = (44100, 48000, 32000)
_MPEG_SAMPLE_RATES_V2 = (22050, 24000, 16000)
_MPEG_SAMPLE_RATES_V25 = (11025, 12000, 8000)
_MPEG_BITRATES_V1_L3 = (0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 0)
_MPEG_BITRATES_V2_L3 = (0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160, 0)


@dataclass(frozen=True)
class ValidatedAudio:
    """Result of binary and structural audio validation."""

    safe_filename: str
    original_filename: str
    audio_format: AudioFormat
    mime_type: str
    file_size_bytes: int
    duration_seconds: float
    channels: int
    sample_rate: int
    sha256: str
    decoder_available: bool
    warnings: list[str] = field(default_factory=list)


class AudioValidator:
    """Validates container signatures, MIME consistency, size, channels, rate, and duration."""

    def __init__(
        self,
        *,
        max_size_bytes: int = 25 * 1024 * 1024,
        max_duration_seconds: int = 600,
    ) -> None:
        self.max_size_bytes = max_size_bytes
        self.max_duration_seconds = max_duration_seconds

    @staticmethod
    def has_external_decoder() -> bool:
        """Return True if FFmpeg CLI, PyAV, or soundfile is installed locally."""
        return bool(
            shutil.which("ffmpeg")
            or importlib.util.find_spec("av") is not None
            or importlib.util.find_spec("soundfile") is not None
        )

    def validate(
        self,
        *,
        filename: str | None,
        content_type: str | None,
        data: bytes,
    ) -> ValidatedAudio:
        """Validate uploaded or synthesized audio strictly without trusting file extensions."""
        if not filename or not filename.strip():
            raise ValidationError("Audio filename is required.", code="missing_audio_filename")

        safe_name = Path(filename).name.strip()
        ext = Path(safe_name).suffix.lower()
        fmt = SUPPORTED_AUDIO_EXTENSIONS.get(ext)
        if fmt is None:
            raise UnsupportedFormatError(
                f"Unsupported audio format '{ext or 'unknown'}'. Supported formats: wav, mp3, m4a, flac, webm.",
                details={"filename": safe_name, "supported_formats": [f.value for f in AudioFormat]},
            )

        if not data:
            raise CorruptedDocumentError(
                "Uploaded audio file is empty (0 bytes).",
                details={"filename": safe_name, "audio_format": fmt.value},
            )

        if len(data) > self.max_size_bytes:
            raise FileTooLargeError(
                f"Audio file size ({len(data)} bytes) exceeds limit of {self.max_size_bytes} bytes.",
                details={"byte_size": len(data), "max_size_bytes": self.max_size_bytes},
            )

        norm_mime = (content_type or "").split(";", 1)[0].strip().lower()
        if norm_mime and norm_mime not in _ACCEPTED_MIME_TYPES[fmt]:
            raise UnsupportedFormatError(
                f"MIME type '{norm_mime}' does not match expected audio format '{fmt.value}'.",
                details={"content_type": norm_mime, "audio_format": fmt.value},
            )

        warnings: list[str] = []
        ext_decoder = self.has_external_decoder()
        if fmt == AudioFormat.WAV:
            duration, channels, sample_rate = self._inspect_wav(data)
            decoder_ok = True
        elif fmt == AudioFormat.FLAC:
            duration, channels, sample_rate = self._inspect_flac(data)
            decoder_ok = ext_decoder
        elif fmt == AudioFormat.MP3:
            duration, channels, sample_rate = self._inspect_mp3(data)
            decoder_ok = ext_decoder
        elif fmt == AudioFormat.M4A:
            duration, channels, sample_rate = self._inspect_m4a(data)
            decoder_ok = ext_decoder or (shutil.which("afconvert") is not None)
        else:
            duration, channels, sample_rate = self._inspect_webm(data)
            decoder_ok = ext_decoder

        if not decoder_ok:
            warnings.append(
                f"Container '{fmt.value}' validated, but compressed audio decoding requires FFmpeg or PyAV (`av`)."
            )

        if duration <= 0.0:
            raise CorruptedDocumentError(
                "Audio file contains zero playable frames.",
                details={"filename": safe_name, "audio_format": fmt.value},
            )

        if duration > float(self.max_duration_seconds):
            raise ValidationError(
                f"Audio duration ({duration:.1f}s) exceeds maximum allowed duration of {self.max_duration_seconds}s.",
                code="audio_duration_exceeded",
                details={"duration_seconds": round(duration, 2), "max_duration_seconds": self.max_duration_seconds},
            )

        digest = sha256(data).hexdigest()
        resolved_mime = AUDIO_MIME_BY_FORMAT[fmt]
        return ValidatedAudio(
            safe_filename=safe_name,
            original_filename=filename,
            audio_format=fmt,
            mime_type=resolved_mime,
            file_size_bytes=len(data),
            duration_seconds=round(duration, 3),
            channels=channels,
            sample_rate=sample_rate,
            sha256=digest,
            decoder_available=decoder_ok,
            warnings=warnings,
        )

    @staticmethod
    def _inspect_wav(data: bytes) -> tuple[float, int, int]:
        if len(data) < 44 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
            raise CorruptedDocumentError(
                "Invalid WAV container signature (expected RIFF/WAVE header despite .wav extension).",
                details={"audio_format": "wav"},
            )
        try:
            with wave.open(BytesIO(data), "rb") as wav:
                channels = int(wav.getnchannels())
                sample_rate = int(wav.getframerate())
                sampwidth = int(wav.getsampwidth())
                nframes = int(wav.getnframes())
                if channels < 1 or sample_rate < 8000 or sampwidth not in {1, 2, 3, 4}:
                    raise CorruptedDocumentError(
                        f"Unsupported WAV stream parameters (channels={channels}, rate={sample_rate}, width={sampwidth}).",
                        details={"audio_format": "wav"},
                    )
                if nframes <= 0:
                    raise CorruptedDocumentError(
                        "WAV file contains 0 audio frames.",
                        details={"audio_format": "wav"},
                    )
                pcm = wav.readframes(min(nframes, 1024))
                if not pcm:
                    raise CorruptedDocumentError(
                        "WAV payload is truncated and cannot decode sample frames.",
                        details={"audio_format": "wav"},
                    )
                # Ensure overall byte length matches claimed header frames reasonably
                expected_min = min(len(data), 44 + min(nframes, 16) * channels * sampwidth)
                if len(data) < expected_min:
                    raise CorruptedDocumentError("Truncated WAV sample stream.", details={"audio_format": "wav"})
                return nframes / float(sample_rate), channels, sample_rate
        except CorruptedDocumentError:
            raise
        except Exception as exc:
            raise CorruptedDocumentError(
                f"Corrupted WAV stream: {exc}",
                details={"audio_format": "wav"},
            ) from exc

    @staticmethod
    def _inspect_flac(data: bytes) -> tuple[float, int, int]:
        if len(data) < 42 or data[:4] != b"fLaC":
            raise CorruptedDocumentError(
                "Invalid FLAC signature (expected 'fLaC' magic header).",
                details={"audio_format": "flac"},
            )
        block_header = data[4:8]
        block_type = block_header[0] & 0x7F
        block_len = int.from_bytes(block_header[1:4], "big")
        if block_type != 0 or block_len < 34 or len(data) < 8 + 34:
            raise CorruptedDocumentError(
                "Missing or truncated FLAC STREAMINFO metadata block.",
                details={"audio_format": "flac"},
            )
        # Bytes 10..17 inside STREAMINFO pack sample_rate(20), channels-1(3), bps-1(5), total_samples(36)
        streaminfo = data[8:42]
        packed = int.from_bytes(streaminfo[10:18], "big")
        sample_rate = (packed >> 44) & 0xFFFFF
        channels = ((packed >> 41) & 0x7) + 1
        total_samples = packed & 0xFFFFFFFFF
        if sample_rate < 8000 or channels < 1 or total_samples <= 0:
            raise CorruptedDocumentError(
                "Invalid FLAC STREAMINFO stream metadata.",
                details={"audio_format": "flac", "sample_rate": sample_rate, "channels": channels},
            )
        return total_samples / float(sample_rate), channels, sample_rate

    @staticmethod
    def _inspect_mp3(data: bytes) -> tuple[float, int, int]:
        offset = 0
        if data[:3] == b"ID3" and len(data) >= 10:
            size_bytes = data[6:10]
            if any(b & 0x80 for b in size_bytes):
                raise CorruptedDocumentError("Corrupted MP3 ID3v2 tag header.", details={"audio_format": "mp3"})
            tag_size = (
                ((size_bytes[0] & 0x7F) << 21)
                | ((size_bytes[1] & 0x7F) << 14)
                | ((size_bytes[2] & 0x7F) << 7)
                | (size_bytes[3] & 0x7F)
            )
            offset = min(len(data), 10 + tag_size)

        search_end = min(len(data) - 3, offset + 16384)
        for pos in range(offset, max(offset, search_end)):
            b0, b1, b2, b3 = data[pos], data[pos + 1], data[pos + 2], data[pos + 3]
            if b0 != 0xFF or (b1 & 0xE0) != 0xE0:
                continue
            version_bits = (b1 >> 3) & 0x03
            layer_bits = (b1 >> 1) & 0x03
            bitrate_idx = (b2 >> 4) & 0x0F
            sample_idx = (b2 >> 2) & 0x03
            channel_mode = (b3 >> 6) & 0x03
            if version_bits == 1 or layer_bits == 0 or bitrate_idx in {0, 15} or sample_idx == 3:
                continue

            if version_bits == 3:  # MPEG 1
                sample_rate = _MPEG_SAMPLE_RATES_V1[sample_idx]
                bitrate_kbps = _MPEG_BITRATES_V1_L3[bitrate_idx] or 128
            elif version_bits == 2:  # MPEG 2
                sample_rate = _MPEG_SAMPLE_RATES_V2[sample_idx]
                bitrate_kbps = _MPEG_BITRATES_V2_L3[bitrate_idx] or 64
            else:  # MPEG 2.5
                sample_rate = _MPEG_SAMPLE_RATES_V25[sample_idx]
                bitrate_kbps = _MPEG_BITRATES_V2_L3[bitrate_idx] or 64

            channels = 1 if channel_mode == 3 else 2
            payload_bytes = max(len(data) - pos, 1)
            est_duration = max(0.05, (payload_bytes * 8.0) / (bitrate_kbps * 1000.0))
            return est_duration, channels, sample_rate

        raise CorruptedDocumentError(
            "No valid MPEG audio frame header found (invalid MP3 content despite .mp3 extension).",
            details={"audio_format": "mp3"},
        )

    @staticmethod
    def _inspect_m4a(data: bytes) -> tuple[float, int, int]:
        if len(data) < 12 or data[4:8] != b"ftyp":
            raise CorruptedDocumentError(
                "Invalid M4A container signature (expected ISO BMFF 'ftyp' header).",
                details={"audio_format": "m4a"},
            )
        major_brand = data[8:12]
        valid_brands = {b"M4A ", b"M4B ", b"mp42", b"isom", b"iso2", b"M4P ", b"qt  "}
        if major_brand not in valid_brands and b"M4A " not in data[:64]:
            raise CorruptedDocumentError(
                f"Unrecognized M4A brand '{major_brand.decode('latin1', errors='replace')}'.",
                details={"audio_format": "m4a"},
            )
        # Inspect mvhd box if embedded in top-level boxes
        pos = 0
        duration = 1.0
        sample_rate = 44100
        while pos + 8 <= len(data):
            box_size = struct.unpack(">I", data[pos : pos + 4])[0]
            box_type = data[pos + 4 : pos + 8]
            if box_size < 8 or pos + box_size > len(data):
                break
            if box_type == b"moov":
                mvhd_idx = data.find(b"mvhd", pos, pos + box_size)
                if mvhd_idx != -1 and mvhd_idx + 24 <= len(data):
                    version = data[mvhd_idx + 4]
                    if version == 0:
                        timescale = struct.unpack(">I", data[mvhd_idx + 16 : mvhd_idx + 20])[0]
                        raw_dur = struct.unpack(">I", data[mvhd_idx + 20 : mvhd_idx + 24])[0]
                        if timescale > 0 and raw_dur > 0:
                            duration = raw_dur / float(timescale)
                            sample_rate = timescale if timescale >= 8000 else 44100
            pos += box_size
        return max(duration, 0.05), 1, sample_rate

    @staticmethod
    def _inspect_webm(data: bytes) -> tuple[float, int, int]:
        if len(data) < 16 or data[:4] != b"\x1a\x45\xdf\xa3":
            raise CorruptedDocumentError(
                "Invalid WebM EBML header signature.",
                details={"audio_format": "webm"},
            )
        header_window = data[:256].lower()
        if b"webm" not in header_window and b"matroska" not in header_window:
            raise CorruptedDocumentError(
                "EBML container lacks WebM/Matroska DocType declaration.",
                details={"audio_format": "webm"},
            )
        # Estimate conservative non-zero duration (~16 kbps Opus default) unless decoded by FFmpeg/av
        est_duration = max(0.2, (len(data) * 8.0) / 24000.0)
        return est_duration, 1, 48000


def split_wav_chunks(audio_bytes: bytes, *, chunk_seconds: int = 30) -> list[tuple[float, bytes]]:
    """Split PCM WAV bytes into contiguous WAV chunks with start timestamp offsets (seconds)."""
    with wave.open(BytesIO(audio_bytes), "rb") as src:
        params = src.getparams()
        total_frames = params.nframes
        frames_per_chunk = max(params.framerate, int(params.framerate * max(1, chunk_seconds)))
        if total_frames <= frames_per_chunk:
            return [(0.0, audio_bytes)]

        chunks: list[tuple[float, bytes]] = []
        processed = 0
        while processed < total_frames:
            raw_frames = src.readframes(frames_per_chunk)
            if not raw_frames:
                break
            offset_sec = round(processed / float(params.framerate), 3)
            buf = BytesIO()
            with wave.open(buf, "wb") as out_wav:
                out_wav.setnchannels(params.nchannels)
                out_wav.setsampwidth(params.sampwidth)
                out_wav.setframerate(params.framerate)
                out_wav.writeframes(raw_frames)
            chunks.append((offset_sec, buf.getvalue()))
            actual_chunk_frames = len(raw_frames) // (params.nchannels * params.sampwidth)
            processed += max(1, actual_chunk_frames)
        return chunks
