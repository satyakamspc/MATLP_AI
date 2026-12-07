"""Speech-to-text (STT) provider interfaces and local implementations."""

from backend.integrations.speech.stt.base import (
    SttAuthError,
    SttInferenceError,
    SttLanguageUnsupportedError,
    SttModelLoadError,
    SttQuotaError,
    SttSegmentResult,
    SttTimeoutError,
    SttTranscriptionResult,
    SttUnavailableError,
)
from backend.integrations.speech.stt.faster_whisper_provider import FasterWhisperSttProvider
from backend.integrations.speech.stt.groq_provider import GroqSttProvider
from backend.integrations.speech.stt.sarvam_provider import SarvamSttProvider

__all__ = [
    "FasterWhisperSttProvider",
    "GroqSttProvider",
    "SarvamSttProvider",
    "SttAuthError",
    "SttInferenceError",
    "SttLanguageUnsupportedError",
    "SttModelLoadError",
    "SttQuotaError",
    "SttSegmentResult",
    "SttTimeoutError",
    "SttTranscriptionResult",
    "SttUnavailableError",
]