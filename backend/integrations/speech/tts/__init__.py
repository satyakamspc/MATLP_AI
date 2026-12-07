"""Text-to-speech (TTS) provider interfaces and local implementations."""

from backend.integrations.speech.tts.base import (
    TtsAuthError,
    TtsLanguageUnavailableError,
    TtsQuotaError,
    TtsSynthesisError,
    TtsSynthesisResult,
    TtsUnavailableError,
    TtsVoiceUnsupportedError,
)
from backend.integrations.speech.tts.elevenlabs_provider import ElevenLabsTtsProvider
from backend.integrations.speech.tts.macos_say_provider import MacOsSayTtsProvider
from backend.integrations.speech.tts.piper_provider import PiperTtsProvider
from backend.integrations.speech.tts.sarvam_provider import SarvamTtsProvider

__all__ = [
    "ElevenLabsTtsProvider",
    "MacOsSayTtsProvider",
    "PiperTtsProvider",
    "SarvamTtsProvider",
    "TtsAuthError",
    "TtsLanguageUnavailableError",
    "TtsQuotaError",
    "TtsSynthesisError",
    "TtsSynthesisResult",
    "TtsUnavailableError",
    "TtsVoiceUnsupportedError",
]