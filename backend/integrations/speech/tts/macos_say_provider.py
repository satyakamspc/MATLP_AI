"""macOS native `say` local TTS provider with strict voice & output validation."""

from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import wave
from typing import Any

from backend.integrations.speech.tts.base import (
    TtsLanguageUnavailableError,
    TtsSynthesisError,
    TtsUnavailableError,
    TtsVoiceUnsupportedError,
)
from backend.schemas.voice import VoiceInfo
from backend.services.voice.math_to_speech import preprocess_math_for_tts_provider

# Prioritize clear academic/Indian voices when multiple voices exist for a language
_PREFERRED_VOICE_ORDER: dict[str, list[str]] = {
    "en": ["Rishi", "Samantha", "Daniel", "Albert", "Karen"],
    "hi": ["Lekha"],
    "bn": ["Piya"],
    "ta": ["Vani"],
    "te": ["Geeta"],
    "kn": ["Soumya"],
    "es": ["Mónica", "Paulina"],
    "fr": ["Thomas", "Amélie"],
    "de": ["Anna"],
    "ja": ["Kyoko"],
}

_VOICE_LINE_RE = re.compile(r"^(.+?)\s+([a-z]{2,3}[_-][A-Za-z0-9]+)\s+#")


class MacOsSayTtsProvider:
    """Local macOS speech synthesis adapter using `/usr/bin/say`.

    Implements ``TextToSpeechProtocol`` (``synthesize(text, language=...) -> (bytes, mime_type)``).
    Never silently substitutes an unrelated language when a language has no installed voice.
    """

    provider_name = "macos_say"

    def __init__(self, *, default_voice: str | None = None, timeout_seconds: float = 30.0) -> None:
        self.default_voice = default_voice
        self.timeout_seconds = timeout_seconds
        self._voices_cache: list[VoiceInfo] | None = None

    def is_available(self) -> bool:
        """Return True if macOS `say` command is available on this host."""
        return shutil.which("say") is not None

    def list_voices(self, *, refresh: bool = False) -> list[VoiceInfo]:
        """Discover installed macOS `say` voices and their real language codes."""
        if not self.is_available():
            return []
        if self._voices_cache is not None and not refresh:
            return list(self._voices_cache)

        try:
            proc = subprocess.run(
                ["say", "-v", "?"],
                capture_output=True,
                text=True,
                timeout=10.0,
                check=True,
            )
        except Exception:
            return []

        discovered: list[VoiceInfo] = []
        for line in proc.stdout.splitlines():
            m = _VOICE_LINE_RE.match(line.rstrip())
            if not m:
                continue
            name = m.group(1).strip()
            locale = m.group(2).strip()
            lang_code = locale.split("_", 1)[0].split("-", 1)[0].lower()
            discovered.append(
                VoiceInfo(
                    voice_id=name,
                    display_name=name,
                    language_code=lang_code,
                    locale=locale,
                    provider=self.provider_name,
                    sample_rate=22050,
                    installed=True,
                    quality_note=f"macOS system voice ({locale})",
                )
            )
        self._voices_cache = discovered
        return list(discovered)

    def resolve_voice(self, *, language: str, voice_id: str | None = None) -> VoiceInfo:
        """Resolve an explicit or language-matched voice without cross-language fallback."""
        if not self.is_available():
            raise TtsUnavailableError(
                "macOS `say` command is not installed on this host.",
                details={"provider": self.provider_name},
            )

        voices = self.list_voices()
        req_lang = language.strip().lower()
        chosen = voice_id or self.default_voice
        if chosen:
            for v in voices:
                if v.voice_id.lower() == chosen.strip().lower():
                    if v.language_code != req_lang:
                        raise TtsVoiceUnsupportedError(
                            f"Voice '{v.voice_id}' ({v.locale}) does not match requested language '{req_lang}'.",
                            details={"voice_id": v.voice_id, "voice_language": v.language_code, "requested_language": req_lang},
                        )
                    return v
            raise TtsVoiceUnsupportedError(
                f"Voice '{chosen}' is not installed on macOS `say`.",
                details={"voice_id": chosen, "available_voices": [v.voice_id for v in voices[:20]]},
            )

        matching = [v for v in voices if v.language_code == req_lang]
        if not matching:
            raise TtsLanguageUnavailableError(
                f"No macOS `say` voice is installed for language '{req_lang}'.",
                details={"language": req_lang, "provider": self.provider_name},
            )

        preferred = _PREFERRED_VOICE_ORDER.get(req_lang, [])
        for pref_name in preferred:
            for v in matching:
                if v.voice_id == pref_name:
                    return v
        return matching[0]

    def synthesize(
        self,
        text: str,
        *,
        language: str,
        voice_id: str | None = None,
        speech_rate: float = 1.0,
        output_format: str = "wav",
    ) -> tuple[bytes, str]:
        """Synthesize spoken audio locally via macOS `say` into validated WAV/M4A bytes."""
        if output_format.lower() not in {"wav", "m4a"}:
            raise TtsSynthesisError(
                f"macOS `say` provider supports 'wav' or 'm4a' output, got '{output_format}'.",
                details={"output_format": output_format},
            )

        voice = self.resolve_voice(language=language, voice_id=voice_id)
        spoken_text = preprocess_math_for_tts_provider((text or "").strip(), language_code=language)
        wpm = max(90, min(360, int(round(175 * speech_rate))))

        tmp_wav: str | None = None
        tmp_m4a: str | None = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as f:
                tmp_wav = f.name
            subprocess.run(
                [
                    "say",
                    "-v",
                    voice.voice_id,
                    "-r",
                    str(wpm),
                    "-o",
                    tmp_wav,
                    "--data-format=LEI16@22050",
                    spoken_text,
                ],
                capture_output=True,
                text=True,
                timeout=self.timeout_seconds,
                check=True,
            )

            wav_bytes = Path(tmp_wav).read_bytes()
            if not wav_bytes:
                raise TtsSynthesisError("macOS `say` produced an empty audio file.")
            with wave.open(tmp_wav, "rb") as w:
                if w.getnframes() <= 0:
                    raise TtsSynthesisError(
                        "macOS `say` wrote a zero-frame WAV file (CoreAudio speech synthesis daemon may be unavailable in headless/sandbox sessions).",
                        details={"voice_id": voice.voice_id, "provider": self.provider_name},
                    )

            if output_format.lower() == "wav":
                return wav_bytes, "audio/wav"

            afconvert = shutil.which("afconvert")
            if not afconvert:
                raise TtsSynthesisError("`afconvert` is required for M4A conversion from macOS `say`.")
            with tempfile.NamedTemporaryFile(delete=False, suffix=".m4a") as f_m4a:
                tmp_m4a = f_m4a.name
            subprocess.run(
                [afconvert, "-f", "m4af", "-d", "aac", tmp_wav, tmp_m4a],
                capture_output=True,
                text=True,
                timeout=self.timeout_seconds,
                check=True,
            )
            m4a_bytes = Path(tmp_m4a).read_bytes()
            if not m4a_bytes:
                raise TtsSynthesisError("`afconvert` produced empty M4A output.")
            return m4a_bytes, "audio/mp4"
        except (TtsUnavailableError, TtsLanguageUnavailableError, TtsVoiceUnsupportedError, TtsSynthesisError):
            raise
        except Exception as exc:
            raise TtsSynthesisError(
                f"macOS speech synthesis failed: {exc}",
                details={"voice_id": voice.voice_id, "language": language},
            ) from exc
        finally:
            for p in (tmp_wav, tmp_m4a):
                if p and os.path.exists(p):
                    try:
                        os.unlink(p)
                    except OSError:
                        pass
