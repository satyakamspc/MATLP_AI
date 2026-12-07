"""Mocked tests for Sarvam AI, Groq, and ElevenLabs speech integrations, workflow, errors, and fallback."""

from __future__ import annotations

import base64
import json
import logging
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from backend.api.dependencies import get_stt_provider, get_translation_model, get_tts_provider
from backend.core.config import Settings
from backend.core.exceptions import ValidationError
from backend.integrations.speech.stt.base import (
    SttAuthError,
    SttInferenceError,
    SttLanguageUnsupportedError,
    SttQuotaError,
    SttTimeoutError,
    SttUnavailableError,
)
from backend.integrations.speech.stt.groq_provider import GroqSttProvider
from backend.integrations.speech.stt.sarvam_provider import SarvamSttProvider
from backend.integrations.speech.tts.base import (
    TtsAuthError,
    TtsLanguageUnavailableError,
    TtsQuotaError,
    TtsSynthesisError,
    TtsUnavailableError,
    TtsVoiceUnsupportedError,
)
from backend.integrations.speech.tts.elevenlabs_provider import ElevenLabsTtsProvider
from backend.integrations.speech.tts.sarvam_provider import SarvamTtsProvider
from backend.main import create_app
from tests.conftest import run_alembic_upgrade
from tests.unit.test_voice_unit import make_mp3_bytes, make_wav_bytes


class _StubTranslationGranite:
    model_id = "stub/ibm-granite-translate"

    def __init__(self, *, configured: bool = True) -> None:
        self._configured = configured

    def is_configured(self) -> bool:
        return self._configured

    def generate(self, prompt: str, *, parameters: dict[str, Any] | None = None) -> str:
        return json.dumps(
            {"translated_text": "ପାଣିପାଗ ବିଜ୍ଞାନରେ ଏଣ୍ଟ୍ରୋପି ବିଶୃଙ୍ଖଳା ମାପେ।", "notes": ""},
            ensure_ascii=False,
        )


def test_sarvam_stt_languages_modes_and_errors(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO)
    seen_requests: list[tuple[str, dict[str, str], str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body_str = request.content.decode("latin1", errors="ignore")
        seen_requests.append((str(request.url), dict(request.headers), body_str))
        if "mode\"\r\n\r\ntranslate" in body_str:
            return httpx.Response(200, json={"transcript": "Entropy measures disorder.", "language_code": "hi-IN", "language_probability": 0.95})
        if "language_code\"\r\n\r\nod-IN" in body_str:
            return httpx.Response(200, json={"transcript": "ଏଣ୍ଟ୍ରୋପି ବିଶୃଙ୍ଖଳା ମାପେ।", "language_code": "od-IN", "language_probability": 0.91})
        if "mode\"\r\n\r\ncodemix" in body_str:
            return httpx.Response(200, json={"transcript": "Aaj thermodynamics ka entropy topic padhenge.", "language_code": "hi-IN", "language_probability": 0.93})
        return httpx.Response(200, json={"transcript": "Entropy measures disorder in closed systems.", "language_code": "en-IN", "language_probability": 0.98})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    stt = SarvamSttProvider(api_key="sk_sarvam_secret_test", http_client=client, fallback_provider_configured=True)

    wav = make_wav_bytes(duration_seconds=1.0)
    en_res = stt.transcribe(wav, language="en", mode="transcribe")
    assert en_res["provider"] == "sarvam"
    assert en_res["model_id"] == "saaras:v4"
    assert en_res["language"] == "en"
    assert seen_requests[-1][1].get("api-subscription-key") == "sk_sarvam_secret_test"

    or_res = stt.transcribe(wav, language="or", mode="transcribe")
    assert or_res["language"] == "or"
    assert "language_code\"\r\n\r\nod-IN" in seen_requests[-1][2]

    mix_res = stt.transcribe(wav, language="auto", mode="codemix")
    assert mix_res["language"] == "hi"
    assert "Aaj thermodynamics" in mix_res["text"]

    tr_res = stt.transcribe(wav, language="hi", mode="translate")
    assert tr_res["language"] == "en"

    # Unsupported European language fails before calling API
    with pytest.raises(SttLanguageUnsupportedError):
        stt.transcribe(wav, language="es")

    # Missing key
    no_key = SarvamSttProvider(api_key=None)
    assert no_key.is_available() is False
    with pytest.raises(SttUnavailableError):
        no_key.transcribe(wav, language="en")

    # 401 invalid credentials -> auth error, can_offer_alternative False, no key leaked
    auth_client = httpx.Client(transport=httpx.MockTransport(lambda req: httpx.Response(401, json={"message": "Invalid subscription key"})))
    with pytest.raises(SttAuthError) as exc_auth:
        SarvamSttProvider(api_key="bad_secret_123", http_client=auth_client, fallback_provider_configured=True).transcribe(wav, language="en")
    assert exc_auth.value.details["can_offer_alternative"] is False
    assert "bad_secret_123" not in exc_auth.value.message

    # 429 quota exhausted -> quota error, no silent fallback
    quota_client = httpx.Client(transport=httpx.MockTransport(lambda req: httpx.Response(429, json={"error": {"message": "Insufficient quota balance"}})))
    with pytest.raises(SttQuotaError) as exc_quota:
        SarvamSttProvider(api_key="sk_test", http_client=quota_client, fallback_provider_configured=True).transcribe(wav, language="en")
    assert exc_quota.value.code == "stt_quota_exhausted"
    assert exc_quota.value.details["can_offer_alternative"] is False

    # 503 temporary outage -> bounded retry then transient failure offering Groq alternative
    calls = {"n": 0}

    def outage_handler(req: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(503, json={"message": "Upstream overloaded"})

    outage_client = httpx.Client(transport=httpx.MockTransport(outage_handler))
    with pytest.raises(SttInferenceError) as exc_out:
        SarvamSttProvider(api_key="sk_test", http_client=outage_client, max_retries=1, fallback_provider_configured=True).transcribe(wav, language="en")
    assert calls["n"] == 2
    assert exc_out.value.details["can_offer_alternative"] is True
    assert exc_out.value.details["alternative_provider"] == "groq"

    # Timeout -> SttTimeoutError offering Groq
    def timeout_handler(req: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out")

    timeout_client = httpx.Client(transport=httpx.MockTransport(timeout_handler))
    with pytest.raises(SttTimeoutError) as exc_to:
        SarvamSttProvider(api_key="sk_test", http_client=timeout_client, fallback_provider_configured=True).transcribe(wav, language="en")
    assert exc_to.value.details["can_offer_alternative"] is True

    # Malformed JSON
    bad_json_client = httpx.Client(transport=httpx.MockTransport(lambda req: httpx.Response(200, text="NOT_JSON")))
    with pytest.raises(SttInferenceError):
        SarvamSttProvider(api_key="sk_test", http_client=bad_json_client).transcribe(wav, language="en")


def test_groq_stt_endpoints_and_errors() -> None:
    seen_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        body = request.content.decode("latin1", errors="ignore")
        assert "whisper-large-v3" in body
        assert "whisper-large-v3-turbo" not in body
        if str(request.url).endswith("/audio/translations"):
            return httpx.Response(200, json={"text": "What is entropy?", "language": "english", "segments": []})
        return httpx.Response(
            200,
            json={
                "text": "ଓଡ଼ିଆରେ ଏଣ୍ଟ୍ରୋପି କଣ?",
                "language": "odia",
                "segments": [{"start": 0.0, "end": 1.8, "text": "ଓଡ଼ିଆରେ ଏଣ୍ଟ୍ରୋପି କଣ?", "avg_logprob": -0.2}],
            },
        )

    groq = GroqSttProvider(api_key="gsk_secret", http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    wav = make_wav_bytes(duration_seconds=1.0)

    res_tr = groq.transcribe(wav, language="or", mode="transcribe")
    assert seen_urls[-1].endswith("/audio/transcriptions")
    assert res_tr["language"] == "or"
    assert res_tr["model_id"] == "whisper-large-v3"
    assert len(res_tr["segments"]) == 1

    res_tl = groq.transcribe(wav, language="or", mode="translate")
    assert seen_urls[-1].endswith("/audio/translations")
    assert res_tl["language"] == "en"

    # Sarvam-only modes rejected cleanly on Groq
    with pytest.raises(ValidationError):
        groq.transcribe(wav, language="hi", mode="codemix")

    # Missing key / 401 / 429
    with pytest.raises(SttUnavailableError):
        GroqSttProvider(api_key=None).transcribe(wav)

    auth_err = httpx.Client(transport=httpx.MockTransport(lambda req: httpx.Response(403, json={"error": {"message": "Forbidden"}})))
    with pytest.raises(SttAuthError):
        GroqSttProvider(api_key="gsk_bad", http_client=auth_err).transcribe(wav)

    rate_err = httpx.Client(transport=httpx.MockTransport(lambda req: httpx.Response(429, json={"error": {"message": "Rate limit exceeded"}})))
    with pytest.raises(SttQuotaError):
        GroqSttProvider(api_key="gsk_ok", http_client=rate_err).transcribe(wav)


def test_sarvam_and_elevenlabs_tts_adapters() -> None:
    wav_b64 = base64.b64encode(make_wav_bytes(duration_seconds=0.8, sample_rate=22050)).decode("ascii")

    def sarvam_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        assert body["model"] == "bulbul:v4-flash"
        assert body["language_code"] in {"en-IN", "hi-IN", "od-IN", "bn-IN", "te-IN", "ta-IN"}
        return httpx.Response(200, json={"request_id": "req_1", "audios": [wav_b64]})

    sarvam_tts = SarvamTtsProvider(
        api_key="sk_sarvam_tts",
        http_client=httpx.Client(transport=httpx.MockTransport(sarvam_handler)),
        fallback_provider_configured=True,
    )
    for lang_code in ("en", "hi", "or", "bn", "te", "ta"):
        audio, mime = sarvam_tts.synthesize("Test speech", language=lang_code)
        assert audio[:4] == b"RIFF"
        assert mime == "audio/wav"

    # Length > 2500 rejected before HTTP call
    with pytest.raises(ValidationError) as exc_len:
        sarvam_tts.synthesize("A" * 2501, language="en")
    assert exc_len.value.code == "tts_text_too_long"

    # Unsupported European language rejected before HTTP call
    with pytest.raises(TtsLanguageUnavailableError):
        sarvam_tts.synthesize("Hola", language="es")

    # ElevenLabs dynamic voice discovery, voice-language verification, quota & synthesis
    mp3_bytes = make_mp3_bytes()

    def el_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/voices"):
            return httpx.Response(
                200,
                json={
                    "voices": [
                        {
                            "voice_id": "v_multi_indic",
                            "name": "Asha Multi",
                            "verified_languages": [{"language": "en"}, {"language": "hi"}, {"language": "or"}],
                        },
                        {
                            "voice_id": "v_en_only",
                            "name": "English Only",
                            "verified_languages": [{"language": "en"}],
                        },
                    ]
                },
            )
        if request.url.path.endswith("/user/subscription"):
            return httpx.Response(200, json={"character_count": 1200, "character_limit": 10000, "next_character_count_reset_unix": 1900000000})
        if "/text-to-speech/v_multi_indic" in request.url.path:
            payload = json.loads(request.content.decode("utf-8"))
            assert payload["model_id"] == "eleven_v4"
            assert "speed" not in payload  # eleven_v4 docs: speed unsupported
            return httpx.Response(200, content=mp3_bytes, headers={"content-type": "audio/mpeg"})
        return httpx.Response(404, json={"detail": {"message": "Not found"}})

    el_tts = ElevenLabsTtsProvider(
        api_key="el_secret",
        http_client=httpx.Client(transport=httpx.MockTransport(el_handler)),
    )
    voices = el_tts.list_voices(language="or")
    assert [v.voice_id for v in voices] == ["v_multi_indic"]
    quota = el_tts.get_quota_info()
    assert quota is not None and quota["remaining_characters"] == 8800

    # Voice language mismatch check
    with pytest.raises(TtsVoiceUnsupportedError):
        el_tts.synthesize("नमस्ते", language="hi", voice_id="v_en_only")

    el_audio, el_mime = el_tts.synthesize("ନମସ୍କାର", language="or", voice_id="v_multi_indic")
    assert el_mime == "audio/mpeg" and el_audio == mp3_bytes

    # Quota 429 check
    el_quota = ElevenLabsTtsProvider(
        api_key="el_secret",
        http_client=httpx.Client(
            transport=httpx.MockTransport(
                lambda r: httpx.Response(200, json={"voices": [{"voice_id": "v1", "name": "V1", "verified_languages": []}]})
                if r.url.path.endswith("/voices")
                else httpx.Response(429, json={"detail": {"message": "Quota exceeded for billing period"}})
            )
        ),
    )
    with pytest.raises(TtsQuotaError):
        el_quota.synthesize("Hello", language="en", voice_id="v1")


def test_end_to_end_four_provider_workflow_granite_decoupled_and_fallback(tmp_path) -> None:
    db_url = f"sqlite+pysqlite:///{tmp_path / 'four_voice.db'}"
    run_alembic_upgrade(db_url)
    settings = Settings(
        app_env="test",
        storage_root=tmp_path / "data_four",
        chroma_persist_dir=tmp_path / "chroma_four",
        database_url=db_url,
        require_authentication=False,
        allow_legacy_header_auth=True,
        allow_external_speech_providers=False,
        sarvam_api_key="sk_sarvam_live_mock",
        groq_api_key="gsk_groq_live_mock",
        elevenlabs_api_key="el_live_mock",
    )

    sarvam_calls = {"stt": 0}
    wav_b64 = base64.b64encode(make_wav_bytes(duration_seconds=0.8, sample_rate=22050)).decode("ascii")
    mp3_bytes = make_mp3_bytes()

    def sarvam_stt_handler(req: httpx.Request) -> httpx.Response:
        sarvam_calls["stt"] += 1
        if sarvam_calls["stt"] <= 2:
            return httpx.Response(503, json={"message": "Sarvam temporary outage"})
        return httpx.Response(200, json={"transcript": "Entrophy increases in closed systems", "language_code": "en-IN", "language_probability": 0.94})

    sarvam_stt = SarvamSttProvider(
        api_key="sk_sarvam_live_mock",
        http_client=httpx.Client(transport=httpx.MockTransport(sarvam_stt_handler)),
        max_retries=1,
        fallback_provider_configured=True,
    )
    groq_stt = GroqSttProvider(
        api_key="gsk_groq_live_mock",
        http_client=httpx.Client(
            transport=httpx.MockTransport(
                lambda r: httpx.Response(200, json={"text": "Entrophy in closed systems", "language": "english", "segments": []})
            )
        ),
    )
    sarvam_tts = SarvamTtsProvider(
        api_key="sk_sarvam_live_mock",
        http_client=httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, json={"audios": [wav_b64]}))),
        fallback_provider_configured=True,
    )
    el_tts = ElevenLabsTtsProvider(
        api_key="el_live_mock",
        http_client=httpx.Client(
            transport=httpx.MockTransport(
                lambda r: httpx.Response(200, json={"voices": [{"voice_id": "v_el_1", "name": "Rachel", "verified_languages": [{"language": "en"}, {"language": "or"}]}]})
                if r.url.path.endswith("/voices")
                else httpx.Response(200, json={"character_count": 100, "character_limit": 5000})
                if r.url.path.endswith("/user/subscription")
                else httpx.Response(200, content=mp3_bytes, headers={"content-type": "audio/mpeg"})
            )
        ),
    )

    from backend.api.dependencies import get_stt_providers, get_tts_providers

    # 1. With Granite unconfigured, STT + editing + TTS still work 100%, while /translate returns 503 cleanly
    app = create_app(settings)
    stub_granite = _StubTranslationGranite(configured=True)
    app.dependency_overrides[get_translation_model] = lambda: stub_granite
    app.dependency_overrides[get_stt_provider] = lambda: sarvam_stt
    app.dependency_overrides[get_tts_provider] = lambda: sarvam_tts
    app.dependency_overrides[get_stt_providers] = lambda: {"sarvam": sarvam_stt, "groq": groq_stt}
    app.dependency_overrides[get_tts_providers] = lambda: {"sarvam": sarvam_tts, "elevenlabs": el_tts}

    client = TestClient(app)
    hdr = {"X-User-Id": "multi_user"}

    caps = client.get("/api/v1/voice/languages")
    assert caps.status_code == 200
    assert [p["provider_id"] for p in caps.json()["stt_providers"]] == ["sarvam", "groq"]
    assert [p["provider_id"] for p in caps.json()["tts_providers"]] == ["sarvam", "elevenlabs"]

    wav = make_wav_bytes(duration_seconds=1.2)

    # Without allow_external_provider consent, blocked cleanly (403)
    blocked = client.post(
        "/api/v1/voice/interact",
        headers=hdr,
        data={"stt_provider": "sarvam", "interaction_mode": "confirm_before_submit"},
        files={"file": ("q.wav", wav, "audio/wav")},
    )
    assert blocked.status_code == 403

    # Sarvam STT temporary outage -> returns 502 with alternative_provider=groq (does NOT auto-send to Groq!)
    failed_sarvam = client.post(
        "/api/v1/voice/interact",
        headers=hdr,
        data={"stt_provider": "sarvam", "allow_external_provider": "true", "interaction_mode": "confirm_before_submit"},
        files={"file": ("q.wav", wav, "audio/wav")},
    )
    assert failed_sarvam.status_code == 502
    assert failed_sarvam.json()["details"]["alternative_provider"] == "groq"
    assert failed_sarvam.json()["details"]["can_offer_alternative"] is True

    # User explicitly selects Groq fallback -> succeeds cleanly
    groq_ok = client.post(
        "/api/v1/voice/interact",
        headers=hdr,
        data={"stt_provider": "groq", "allow_external_provider": "true", "interaction_mode": "confirm_before_submit"},
        files={"file": ("q.wav", wav, "audio/wav")},
    )
    assert groq_ok.status_code == 200
    tr_id = groq_ok.json()["transcription"]["transcription_id"]
    assert groq_ok.json()["transcription"]["stt_provider"] == "groq"

    # Edit transcript -> Confirm -> Translate to Odia via translation subsystem
    patch_resp = client.patch(
        f"/api/v1/voice/transcriptions/{tr_id}",
        headers=hdr,
        json={"corrected_text": "Entropy increases in closed systems."},
    )
    assert patch_resp.status_code == 200

    # If Granite unavailable -> /translate returns 503 while STT & TTS remain operational
    stub_granite._configured = False
    unavail_tx = client.post(
        f"/api/v1/voice/transcriptions/{tr_id}/translate",
        headers=hdr,
        json={"target_language": "or"},
    )
    assert unavail_tx.status_code == 503
    assert unavail_tx.json()["error_code"] == "watsonx_not_configured"

    # Re-enable Granite -> /translate succeeds separately from STT and TTS
    stub_granite._configured = True
    tx_resp = client.post(
        f"/api/v1/voice/transcriptions/{tr_id}/translate",
        headers=hdr,
        json={"target_language": "or"},
    )
    assert tx_resp.status_code == 200
    translated_odia = tx_resp.json()["translated_text"]
    assert tx_resp.json()["target_language"] == "or"

    # Step 10: Synthesize translated Odia text via Sarvam Bulbul AND via ElevenLabs fallback
    tts_sarvam_resp = client.post(
        "/api/v1/voice/tts/synthesize",
        headers=hdr,
        json={"text": translated_odia, "language": "or", "tts_provider": "sarvam", "allow_external_provider": True},
    )
    assert tts_sarvam_resp.status_code == 200
    assert tts_sarvam_resp.json()["provider"] == "sarvam"

    tts_el_resp = client.post(
        "/api/v1/voice/tts/synthesize",
        headers=hdr,
        json={"text": translated_odia, "language": "or", "tts_provider": "elevenlabs", "voice_id": "v_el_1", "allow_external_provider": True},
    )
    assert tts_el_resp.status_code == 200
    assert tts_el_resp.json()["provider"] == "elevenlabs"
