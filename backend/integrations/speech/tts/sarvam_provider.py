"""Sarvam AI Bulbul (`bulbul:v4-flash`) Text-to-Speech adapter."""

from __future__ import annotations

import base64
from typing import Any

import httpx

from backend.core.exceptions import ValidationError
from backend.integrations.speech.http_utils import (
    build_fallback_details,
    execute_with_bounded_retry,
    extract_safe_error_message,
    is_quota_error_payload,
)
from backend.integrations.speech.tts.base import (
    TtsAuthError,
    TtsLanguageUnavailableError,
    TtsQuotaError,
    TtsSynthesisError,
    TtsUnavailableError,
    TtsVoiceUnsupportedError,
)
from backend.schemas.voice import VoiceInfo
from backend.services.voice.math_to_speech import preprocess_math_for_tts_provider

# Sarvam Bulbul supports 11 BCP-47 languages (10 Indian languages including Odia `od-IN` + English `en-IN`).
_MATLP_TO_SARVAM_TTS_LANG: dict[str, str] = {
    "en": "en-IN",
    "hi": "hi-IN",
    "or": "od-IN",
    "bn": "bn-IN",
    "ta": "ta-IN",
    "te": "te-IN",
    "kn": "kn-IN",
    "ml": "ml-IN",
    "mr": "mr-IN",
    "gu": "gu-IN",
    "pa": "pa-IN",
}

# Verified documented bulbul:v4-flash persona voices from docs.sarvam.ai
_BULBUL_V4_VOICES: tuple[dict[str, str], ...] = (
    {
        "voice_id": "shubh_enhi_ads",
        "display_name": "Shubh (Multilingual / En-Hi Persona)",
        "language_code": "hi",
        "locale": "hi-IN",
        "quality_note": "Default bulbul:v4-flash persona voice",
    },
    {
        "voice_id": "simran_en_customer",
        "display_name": "Simran (English Persona)",
        "language_code": "en",
        "locale": "en-IN",
        "quality_note": "bulbul:v4-flash English customer persona",
    },
    {
        "voice_id": "kavya_hi_conversational",
        "display_name": "Kavya (Hindi Conversational)",
        "language_code": "hi",
        "locale": "hi-IN",
        "quality_note": "bulbul:v4-flash Hindi conversational persona",
    },
    {
        "voice_id": "ishita_hi_devotional",
        "display_name": "Ishita (Hindi Expressive)",
        "language_code": "hi",
        "locale": "hi-IN",
        "quality_note": "bulbul:v4-flash Hindi expressive persona",
    },
)

_MAX_SARVAM_TTS_CHARS = 2500
_CODEC_MIME = {
    "wav": "audio/wav",
    "mp3": "audio/mpeg",
    "flac": "audio/flac",
}


class SarvamTtsProvider:
    """Sarvam AI Bulbul v4 Flash REST TTS adapter."""

    provider_name = "sarvam"
    is_local = False

    def __init__(
        self,
        *,
        api_key: str | None,
        model_id: str = "bulbul:v4-flash",
        default_speaker: str = "shubh_enhi_ads",
        base_url: str = "https://api.sarvam.ai",
        timeout_seconds: float = 45.0,
        max_retries: int = 1,
        http_client: httpx.Client | None = None,
        fallback_provider_configured: bool = False,
    ) -> None:
        self._api_key = (api_key or "").strip() or None
        self.model_id = model_id
        self.default_speaker = default_speaker
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self._http_client = http_client
        self.fallback_provider_configured = fallback_provider_configured

    def is_available(self) -> bool:
        """Return True only when SARVAM_API_KEY is configured."""
        return self._api_key is not None

    @staticmethod
    def supported_languages() -> tuple[str, ...]:
        return tuple(_MATLP_TO_SARVAM_TTS_LANG.keys())

    def list_voices(self, *, language: str | None = None) -> list[VoiceInfo]:
        """Return documented Bulbul v4-flash persona voices for supported Sarvam languages."""
        if not self.is_available():
            return []
        norm_filter = (language or "").strip().lower() or None
        out: list[VoiceInfo] = []
        # Include cross-language persona entries for every supported language when unfiltered or matched
        seen_ids: set[str] = set()
        for item in _BULBUL_V4_VOICES:
            if norm_filter and item["language_code"] != norm_filter:
                continue
            seen_ids.add(item["voice_id"])
            out.append(
                VoiceInfo(
                    voice_id=item["voice_id"],
                    display_name=item["display_name"],
                    language_code=item["language_code"],
                    locale=item["locale"],
                    provider=self.provider_name,
                    sample_rate=22050,
                    installed=True,
                    quality_note=item["quality_note"],
                )
            )
        # Ensure all 11 Sarvam TTS languages (including Odia `od-IN`) expose at least the default persona
        for lang_code, bcp47 in _MATLP_TO_SARVAM_TTS_LANG.items():
            if norm_filter and lang_code != norm_filter:
                continue
            if not any(v.language_code == lang_code for v in out):
                out.append(
                    VoiceInfo(
                        voice_id=self.default_speaker,
                        display_name=f"Shubh ({lang_code.upper()} via {bcp47})",
                        language_code=lang_code,
                        locale=bcp47,
                        provider=self.provider_name,
                        sample_rate=22050,
                        installed=True,
                        quality_note="Default bulbul:v4-flash persona",
                    )
                )
        return out

    def resolve_language_code(self, language: str) -> str:
        norm = (language or "").strip().lower()
        if norm in _MATLP_TO_SARVAM_TTS_LANG:
            return _MATLP_TO_SARVAM_TTS_LANG[norm]
        raise TtsLanguageUnavailableError(
            f"Sarvam Bulbul ({self.model_id}) does not support language '{norm}'. "
            f"Supported languages: {', '.join(_MATLP_TO_SARVAM_TTS_LANG.keys())}.",
            details=build_fallback_details(
                provider=self.provider_name,
                failure_category="unsupported_language",
                alternative_provider="elevenlabs",
                alternative_configured=self.fallback_provider_configured,
                extra={"requested_language": norm, "supported_languages": list(_MATLP_TO_SARVAM_TTS_LANG.keys())},
            ),
        )

    def resolve_speaker(self, *, language: str, voice_id: str | None) -> str:
        norm_lang = (language or "").strip().lower()
        if voice_id and voice_id.strip():
            chosen = voice_id.strip()
            for item in _BULBUL_V4_VOICES:
                if item["voice_id"] == chosen and chosen != self.default_speaker:
                    if item["language_code"] != norm_lang and not (
                        chosen == "shubh_enhi_ads" and norm_lang in {"en", "hi"}
                    ):
                        raise TtsVoiceUnsupportedError(
                            f"Sarvam speaker '{chosen}' is tagged for '{item['language_code']}', not '{norm_lang}'.",
                            details={"voice_id": chosen, "requested_language": norm_lang},
                        )
            return chosen
        if norm_lang == "en":
            return "simran_en_customer"
        if norm_lang == "hi":
            return "kavya_hi_conversational"
        return self.default_speaker

    def synthesize(
        self,
        text: str,
        *,
        language: str,
        voice_id: str | None = None,
        speech_rate: float = 1.0,
        output_format: str = "wav",
    ) -> tuple[bytes, str]:
        """Synthesize spoken speech via POST https://api.sarvam.ai/text-to-speech."""
        if not self._api_key:
            raise TtsUnavailableError(
                "Sarvam Bulbul TTS is not configured (missing SARVAM_API_KEY).",
                code="tts_provider_unconfigured",
                details=build_fallback_details(
                    provider=self.provider_name,
                    failure_category="missing_credentials",
                    alternative_provider="elevenlabs",
                    alternative_configured=self.fallback_provider_configured,
                ),
            )

        cleaned_text = preprocess_math_for_tts_provider((text or "").strip(), language_code=language)
        if not cleaned_text:
            raise ValidationError("TTS input text cannot be empty.", code="missing_tts_input")
        if len(cleaned_text) > _MAX_SARVAM_TTS_CHARS:
            raise ValidationError(
                f"Sarvam Bulbul REST API allows at most {_MAX_SARVAM_TTS_CHARS} characters per request (got {len(cleaned_text)}).",
                code="tts_text_too_long",
                details={"max_chars": _MAX_SARVAM_TTS_CHARS, "actual_chars": len(cleaned_text)},
            )

        sarvam_lang = self.resolve_language_code(language)
        speaker = self.resolve_speaker(language=language, voice_id=voice_id)

        codec = (output_format or "wav").lower().lstrip(".")
        if codec not in _CODEC_MIME:
            codec = "wav"
        pace = round(max(0.5, min(2.0, float(speech_rate))), 2)

        payload: dict[str, Any] = {
            "text": cleaned_text,
            "language_code": sarvam_lang,
            "model": self.model_id,
            "speaker": speaker,
            "pace": pace,
            "output_audio_codec": codec,
        }
        url = f"{self.base_url}/text-to-speech"
        headers = {
            "api-subscription-key": self._api_key,
            "Content-Type": "application/json",
        }

        try:
            resp = execute_with_bounded_retry(
                method="POST",
                url=url,
                headers=headers,
                timeout_seconds=self.timeout_seconds,
                max_retries=self.max_retries,
                http_client=self._http_client,
                json=payload,
            )
        except httpx.TimeoutException as exc:
            raise TtsSynthesisError(
                f"Sarvam Bulbul TTS timed out after {self.timeout_seconds:.1f}s.",
                details=build_fallback_details(
                    provider=self.provider_name,
                    failure_category="timeout",
                    alternative_provider="elevenlabs",
                    alternative_configured=self.fallback_provider_configured,
                ),
            ) from exc
        except httpx.RequestError as exc:
            raise TtsSynthesisError(
                f"Unable to reach Sarvam Bulbul TTS service: {exc.__class__.__name__}.",
                details=build_fallback_details(
                    provider=self.provider_name,
                    failure_category="temporary_outage",
                    alternative_provider="elevenlabs",
                    alternative_configured=self.fallback_provider_configured,
                ),
            ) from exc

        return self._parse_response(resp, expected_mime=_CODEC_MIME[codec], requested_language=language)

    def _parse_response(
        self,
        resp: httpx.Response,
        *,
        expected_mime: str,
        requested_language: str,
    ) -> tuple[bytes, str]:
        status = resp.status_code
        if status in {401, 403}:
            msg = extract_safe_error_message(resp, fallback="Sarvam API key was rejected.")
            if is_quota_error_payload(resp, msg):
                raise TtsQuotaError(
                    f"Sarvam TTS quota or credits exhausted: {msg}",
                    details=build_fallback_details(
                        provider=self.provider_name,
                        failure_category="quota_exhausted",
                        alternative_provider="elevenlabs",
                        alternative_configured=self.fallback_provider_configured,
                    ),
                )
            raise TtsAuthError(
                f"Sarvam TTS authentication failed (HTTP {status}): {msg}",
                status_code=status,
                details=build_fallback_details(
                    provider=self.provider_name,
                    failure_category="auth_error",
                    alternative_provider="elevenlabs",
                    alternative_configured=self.fallback_provider_configured,
                ),
            )
        if status in {402, 429}:
            msg = extract_safe_error_message(resp, fallback="Sarvam TTS rate limit or quota exceeded.")
            code = "tts_quota_exhausted" if is_quota_error_payload(resp, msg) else "tts_rate_limited"
            retry_after = resp.headers.get("retry-after")
            raise TtsQuotaError(
                f"Sarvam TTS limit reached (HTTP {status}): {msg}",
                code=code,
                status_code=429 if status == 429 else 402,
                details=build_fallback_details(
                    provider=self.provider_name,
                    failure_category="quota_exhausted",
                    alternative_provider="elevenlabs",
                    alternative_configured=self.fallback_provider_configured,
                    extra={"retry_after": retry_after} if retry_after else None,
                ),
            )
        if status in {400, 422}:
            msg = extract_safe_error_message(resp, fallback="Sarvam TTS rejected synthesis parameters.")
            lower = msg.lower()
            if "language" in lower or "od-in" in lower or "ml-in" in lower:
                raise TtsLanguageUnavailableError(
                    f"Sarvam TTS does not support language '{requested_language}' on model '{self.model_id}': {msg}",
                    details=build_fallback_details(
                        provider=self.provider_name,
                        failure_category="unsupported_language",
                        alternative_provider="elevenlabs",
                        alternative_configured=self.fallback_provider_configured,
                    ),
                )
            if "speaker" in lower or "voice" in lower:
                raise TtsVoiceUnsupportedError(
                    f"Sarvam TTS rejected speaker selection: {msg}",
                    details=build_fallback_details(
                        provider=self.provider_name,
                        failure_category="unsupported_voice",
                        alternative_provider="elevenlabs",
                        alternative_configured=self.fallback_provider_configured,
                    ),
                )
            raise ValidationError(
                f"Sarvam TTS validation error (HTTP {status}): {msg}",
                code="tts_provider_validation_error",
            )
        if status >= 500:
            msg = extract_safe_error_message(resp, fallback="Sarvam TTS service temporarily unavailable.")
            raise TtsSynthesisError(
                f"Sarvam TTS temporary outage (HTTP {status}): {msg}",
                details=build_fallback_details(
                    provider=self.provider_name,
                    failure_category="temporary_outage",
                    alternative_provider="elevenlabs",
                    alternative_configured=self.fallback_provider_configured,
                ),
            )
        if status != 200:
            msg = extract_safe_error_message(resp, fallback=f"Unexpected Sarvam TTS status {status}.")
            raise TtsSynthesisError(f"Sarvam TTS error (HTTP {status}): {msg}")

        try:
            payload = resp.json()
        except Exception as exc:
            raise TtsSynthesisError("Sarvam TTS returned malformed JSON.") from exc

        audios = payload.get("audios") if isinstance(payload, dict) else None
        if not isinstance(audios, list) or not audios or not isinstance(audios[0], str):
            raise TtsSynthesisError("Sarvam TTS response lacked base64 `audios` payload.")

        try:
            audio_bytes = base64.b64decode(audios[0], validate=True)
        except Exception as exc:
            raise TtsSynthesisError("Sarvam TTS returned invalid base64 audio bytes.") from exc

        if not audio_bytes:
            raise TtsSynthesisError("Sarvam TTS produced empty audio bytes.")
        return audio_bytes, expected_mime
