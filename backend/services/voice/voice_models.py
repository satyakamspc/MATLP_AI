"""Shared domain constants and helper dataclasses for Module 8 Voice Processing."""

from backend.schemas.voice import AudioFormat, TranscriptionRecord, VoiceInteractionMode, VoiceLanguageCapability

SUPPORTED_AUDIO_EXTENSIONS: dict[str, AudioFormat] = {
    ".wav": AudioFormat.WAV,
    ".mp3": AudioFormat.MP3,
    ".m4a": AudioFormat.M4A,
    ".flac": AudioFormat.FLAC,
    ".webm": AudioFormat.WEBM,
}

AUDIO_MIME_BY_FORMAT: dict[AudioFormat, str] = {
    AudioFormat.WAV: "audio/wav",
    AudioFormat.MP3: "audio/mpeg",
    AudioFormat.M4A: "audio/mp4",
    AudioFormat.FLAC: "audio/flac",
    AudioFormat.WEBM: "audio/webm",
}

__all__ = [
    "AUDIO_MIME_BY_FORMAT",
    "SUPPORTED_AUDIO_EXTENSIONS",
    "AudioFormat",
    "TranscriptionRecord",
    "VoiceInteractionMode",
    "VoiceLanguageCapability",
]