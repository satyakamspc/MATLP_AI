"""Local Piper ONNX neural TTS adapter (zero auto-download, local voice directory)."""

from __future__ import annotations

import importlib.util
from io import BytesIO
from pathlib import Path
import shutil
import subprocess
from threading import Lock
from typing import Any
import wave

from backend.integrations.speech.tts.base import (
    TtsLanguageUnavailableError,
    TtsSynthesisError,
    TtsUnavailableError,
    TtsVoiceUnsupportedError,
)
from backend.schemas.voice import VoiceInfo
from backend.services.voice.math_to_speech import preprocess_math_for_tts_provider


class PiperTtsProvider:
    """Optional cross-platform local Piper TTS adapter backed by `.onnx` models.

    Requires local `piper` binary or Python `piper` package plus `.onnx` files
    placed under ``model_dir``. Never downloads large voice archives automatically.
    """

    provider_name = "piper"
    _voice_cache: dict[str, Any] = {}
    _cache_lock: Lock = Lock()

    def __init__(
        self,
        *,
        model_dir: Path = Path("./data/models/tts"),
        default_voice: str | None = None,
        timeout_seconds: float = 45.0,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.default_voice = default_voice
        self.timeout_seconds = timeout_seconds

    def is_available(self) -> bool:
        """Return True if either `piper` CLI or Python `piper` package is installed."""
        return shutil.which("piper") is not None or importlib.util.find_spec("piper") is not None

    def list_voices(self) -> list[VoiceInfo]:
        """Inspect locally present Piper `.onnx` models without downloading anything."""
        if not self.model_dir.exists() or not self.model_dir.is_dir():
            return []

        voices: list[VoiceInfo] = []
        for onnx_path in sorted(self.model_dir.glob("*.onnx")):
            stem = onnx_path.stem
            # Standard Piper naming: e.g., hi_IN-rohan-medium or en_US-lessac-medium
            locale = stem.split("-", 1)[0] if "-" in stem else stem
            lang_code = locale.split("_", 1)[0].split("-", 1)[0].lower()
            voices.append(
                VoiceInfo(
                    voice_id=stem,
                    display_name=stem,
                    language_code=lang_code,
                    locale=locale if "_" in locale else None,
                    provider=self.provider_name,
                    sample_rate=22050,
                    installed=True,
                    quality_note="Local Piper ONNX voice model",
                )
            )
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
        """Synthesize WAV audio via local Piper CLI or cached PiperVoice."""
        if not self.is_available():
            raise TtsUnavailableError(
                "Piper TTS is not installed (`piper` binary or `piper-tts` package missing).",
                details={"provider": self.provider_name, "model_dir": str(self.model_dir)},
            )
        if output_format.lower() != "wav":
            raise TtsSynthesisError(
                f"Piper TTS outputs WAV audio; requested '{output_format}' requires conversion.",
                details={"output_format": output_format},
            )

        voices = self.list_voices()
        req_lang = language.strip().lower()
        chosen_name = voice_id or self.default_voice
        selected: VoiceInfo | None = None
        if chosen_name:
            selected = next((v for v in voices if v.voice_id == chosen_name), None)
            if selected is None:
                raise TtsVoiceUnsupportedError(
                    f"Piper voice model '{chosen_name}' was not found locally.",
                    details={"voice_id": chosen_name, "installed_voices": [v.voice_id for v in voices]},
                )
            if selected.language_code != req_lang:
                raise TtsVoiceUnsupportedError(
                    f"Piper voice '{selected.voice_id}' ({selected.language_code}) does not match '{req_lang}'.",
                    details={"voice_id": selected.voice_id, "language": req_lang},
                )
        else:
            selected = next((v for v in voices if v.language_code == req_lang), None)
            if selected is None:
                raise TtsLanguageUnavailableError(
                    f"No local Piper voice model found for language '{req_lang}'.",
                    details={"language": req_lang, "provider": self.provider_name},
                )

        spoken_text = preprocess_math_for_tts_provider((text or "").strip(), language_code=language)
        model_path = self.model_dir / f"{selected.voice_id}.onnx"
        piper_bin = shutil.which("piper")
        if piper_bin:
            try:
                length_scale = round(1.0 / max(0.5, min(2.0, speech_rate)), 3)
                proc = subprocess.run(
                    [
                        piper_bin,
                        "--model",
                        str(model_path),
                        "--length_scale",
                        str(length_scale),
                        "--output-raw",
                    ],
                    input=spoken_text.encode("utf-8"),
                    capture_output=True,
                    timeout=self.timeout_seconds,
                    check=True,
                )
                if not proc.stdout:
                    raise TtsSynthesisError("Piper CLI returned empty audio stream.")
                buf = BytesIO()
                with wave.open(buf, "wb") as wav:
                    wav.setnchannels(1)
                    wav.setsampwidth(2)
                    wav.setframerate(22050)
                    wav.writeframes(proc.stdout)
                return buf.getvalue(), "audio/wav"
            except TtsSynthesisError:
                raise
            except Exception as exc:
                raise TtsSynthesisError(f"Piper CLI synthesis failed: {exc}") from exc

        # Python piper fallback with model cache reuse
        try:
            from piper.voice import PiperVoice  # type: ignore[import-not-found]
        except ImportError as exc:
            raise TtsUnavailableError(f"Unable to import piper.voice: {exc}") from exc

        key = str(model_path.resolve())
        with self._cache_lock:
            voice_obj = self._voice_cache.get(key)
            if voice_obj is None:
                voice_obj = PiperVoice.load(str(model_path))
                self._voice_cache[key] = voice_obj

        buf = BytesIO()
        with wave.open(buf, "wb") as wav:
            voice_obj.synthesize(spoken_text, wav)
        data = buf.getvalue()
        if not data:
            raise TtsSynthesisError("Piper Python voice synthesis produced empty WAV.")
        return data, "audio/wav"
