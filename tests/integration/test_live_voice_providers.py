"""Live API verification suite for Sarvam AI, Groq, and ElevenLabs (skipped if keys are unset)."""

from __future__ import annotations

import os
import pytest

from backend.integrations.speech.stt.groq_provider import GroqSttProvider
from backend.integrations.speech.stt.sarvam_provider import SarvamSttProvider
from backend.integrations.speech.tts.elevenlabs_provider import ElevenLabsTtsProvider
from backend.integrations.speech.tts.sarvam_provider import SarvamTtsProvider

SARVAM_KEY = (os.environ.get("SARVAM_API_KEY") or "").strip()
GROQ_KEY = (os.environ.get("GROQ_API_KEY") or "").strip()
ELEVENLABS_KEY = (os.environ.get("ELEVENLABS_API_KEY") or "").strip()


@pytest.mark.skipif(not SARVAM_KEY, reason="SARVAM_API_KEY is not set for live Sarvam API verification")
def test_live_sarvam_tts_and_stt_roundtrip() -> None:
    tts = SarvamTtsProvider(api_key=SARVAM_KEY)
    stt = SarvamSttProvider(api_key=SARVAM_KEY)
    for lang, text in [
        ("en", "Entropy increases in closed thermodynamic systems."),
        ("hi", "ऊष्मागतिकी में एन्ट्रॉपी का महत्व बहुत अधिक है।"),
        ("or", "ନମସ୍କାର, ଆଜି ଆମେ ବିଜ୍ଞାନ ପଢିବା।"),
    ]:
        audio, _ = tts.synthesize(text, language=lang)
        assert len(audio) > 100
        stt_out = stt.transcribe(audio, language=lang, mode="transcribe")
        assert stt_out["text"].strip()


@pytest.mark.skipif(not (SARVAM_KEY and GROQ_KEY), reason="SARVAM_API_KEY and GROQ_API_KEY required for live comparison")
def test_live_compare_sarvam_and_groq_same_audio() -> None:
    tts = SarvamTtsProvider(api_key=SARVAM_KEY)
    sarvam_stt = SarvamSttProvider(api_key=SARVAM_KEY)
    groq_stt = GroqSttProvider(api_key=GROQ_KEY)

    audio, _ = tts.synthesize("Today we study entropy and heat capacity.", language="en")
    s_out = sarvam_stt.transcribe(audio, language="en", mode="transcribe")
    g_out = groq_stt.transcribe(audio, language="en", mode="transcribe")
    assert s_out["text"].strip() and g_out["text"].strip()


@pytest.mark.skipif(not ELEVENLABS_KEY, reason="ELEVENLABS_API_KEY is not set for live ElevenLabs API verification")
def test_live_elevenlabs_voices_quota_and_tts() -> None:
    el = ElevenLabsTtsProvider(api_key=ELEVENLABS_KEY)
    voices = el.list_voices()
    assert len(voices) >= 1
    quota = el.get_quota_info()
    assert quota is not None
    audio, mime = el.synthesize("Hello from ElevenLabs multilingual verification.", language="en", voice_id=voices[0].voice_id)
    assert mime == "audio/mpeg" and len(audio) > 100
