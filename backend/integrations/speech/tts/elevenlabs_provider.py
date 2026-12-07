"""ElevenLabs (`eleven_v4`) fallback Text-to-Speech adapter."""

from __future__ import annotations

from hashlib import sha256
from threading import Lock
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

# ElevenLabs eleven_v4 supports 90+ languages using ISO 639-1 codes, including all 16 MATLP_AI languages.
_ELEVENLABS_SUPPORTED_LANGS: frozenset[str] = frozenset(
    {"en", "hi", "or", "bn", "as", "mr", "gu", "ta", "te", "kn", "ml", "pa", "es", "fr", "de", "ja"}
)
_MAX_ELEVENLABS_CHARS = 5000


class ElevenLabsTtsProvider:
    """ElevenLabs REST TTS adapter (`eleven_v4`) with dynamic voice discovery and language check."""

    provider_name = "elevenlabs"
    is_local = False

    def __init__(
        self,
        *,
        api_key: str | None,
        model_id: str = "eleven_v4",
        default_voice_id: str | None = None,
        base_url: str = "https://api.elevenlabs.io/v1",
        timeout_seconds: float = 45.0,
        max_retries: int = 1,
        http_client: httpx.Client | None = None,
    ) -> None:
        self._api_key = (api_key or "").strip() or None
        self.model_id = model_id
        self.default_voice_id = (default_voice_id or "").strip() or None
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self._http_client = http_client
        self._voices_cache: dict[str, list[dict[str, Any]]] = {}
        self._cache_lock = Lock()

    def is_available(self) -> bool:
        """Return True only when ELEVENLABS_API_KEY is configured."""
        return self._api_key is not None

    @staticmethod
    def supported_languages() -> tuple[str, ...]:
        return tuple(sorted(_ELEVENLABS_SUPPORTED_LANGS))

    def _key_cache_id(self) -> str:
        assert self._api_key is not None
        return sha256(self._api_key.encode("utf-8")).hexdigest()[:16]

    def _fetch_raw_voices(self, *, refresh: bool = False) -> list[dict[str, Any]]:
        if not self._api_key:
            return []
        cache_id = self._key_cache_id()
        with self._cache_lock:
            if not refresh and cache_id in self._voices_cache:
                return list(self._voices_cache[cache_id])

        url = f"{self.base_url}/voices"
        headers = {"xi-api-key": self._api_key}
        try:
            resp = execute_with_bounded_retry(
                method="GET",
                url=url,
                headers=headers,
                timeout_seconds=min(self.timeout_seconds, 20.0),
                max_retries=self.max_retries,
                http_client=self._http_client,
            )
        except httpx.TimeoutException as exc:
            raise TtsSynthesisError(
                "Timed out retrieving available ElevenLabs voices.",
                details=build_fallback_details(provider=self.provider_name, failure_category="timeout", alternative_provider=None),
            ) from exc
        except httpx.RequestError as exc:
            raise TtsSynthesisError(
                f"Unable to reach ElevenLabs `/voices`: {exc.__class__.__name__}.",
                details=build_fallback_details(provider=self.provider_name, failure_category="temporary_outage", alternative_provider=None),
            ) from exc

        if resp.status_code in {401, 403}:
            msg = extract_safe_error_message(resp, fallback="ElevenLabs API key was rejected.")
            raise TtsAuthError(f"ElevenLabs authentication failed (HTTP {resp.status_code}): {msg}", status_code=resp.status_code)
        if resp.status_code != 200:
            msg = extract_safe_error_message(resp, fallback=f"ElevenLabs `/voices` returned HTTP {resp.status_code}.")
            raise TtsSynthesisError(msg)

        try:
            payload = resp.json()
            raw_voices = payload.get("voices") if isinstance(payload, dict) else None
            if not isinstance(raw_voices, list):
                raise ValueError("Missing voices list")
        except Exception as exc:
            raise TtsSynthesisError("ElevenLabs `/voices` returned malformed JSON.") from exc

        cleaned = [v for v in raw_voices if isinstance(v, dict) and v.get("voice_id")]
        with self._cache_lock:
            self._voices_cache[cache_id] = cleaned
        return list(cleaned)

    @staticmethod
    def _extract_verified_languages(raw_voice: dict[str, Any]) -> set[str]:
        langs: set[str] = set()
        verified = raw_voice.get("verified_languages")
        if isinstance(verified, list):
            for item in verified:
                if isinstance(item, dict) and item.get("language"):
                    langs.add(str(item["language"]).strip().lower().split("-", 1)[0])
        labels = raw_voice.get("labels")
        if not langs and isinstance(labels, dict) and labels.get("language"):
            langs.add(str(labels["language"]).strip().lower().split("-", 1)[0])
        return langs

    def list_voices(self, *, language: str | None = None, refresh: bool = False) -> list[VoiceInfo]:
        """List voices available to ELEVENLABS_API_KEY without raising if unconfigured."""
        if not self._api_key:
            return []
        try:
            raw_voices = self._fetch_raw_voices(refresh=refresh)
        except Exception:
            return []

        norm_filter = (language or "").strip().lower() or None
        results: list[VoiceInfo] = []
        for rv in raw_voices:
            vid = str(rv["voice_id"])
            name = str(rv.get("name") or vid)
            verified_langs = self._extract_verified_languages(rv)
            if norm_filter and verified_langs and norm_filter not in verified_langs:
                continue
            primary_lang = norm_filter or (sorted(verified_langs)[0] if verified_langs else "en")
            note = (
                f"Verified languages: {', '.join(sorted(verified_langs))}"
                if verified_langs
                else f"Multilingual ({self.model_id})"
            )
            results.append(
                VoiceInfo(
                    voice_id=vid,
                    display_name=name,
                    language_code=primary_lang,
                    locale=None,
                    provider=self.provider_name,
                    sample_rate=44100,
                    installed=True,
                    quality_note=note,
                )
            )
        return results

    def get_quota_info(self) -> dict[str, Any] | None:
        """Fetch character quota usage via GET /v1/user/subscription without exposing credentials."""
        if not self._api_key:
            return None
        try:
            resp = execute_with_bounded_retry(
                method="GET",
                url=f"{self.base_url}/user/subscription",
                headers={"xi-api-key": self._api_key},
                timeout_seconds=10.0,
                max_retries=0,
                http_client=self._http_client,
            )
            if resp.status_code != 200:
                return None
            data = resp.json()
            if not isinstance(data, dict):
                return None
            used = data.get("character_count")
            limit = data.get("character_limit")
            remaining = (int(limit) - int(used)) if isinstance(used, int) and isinstance(limit, int) else None
            return {
                "provider": self.provider_name,
                "character_count": used,
                "character_limit": limit,
                "remaining_characters": remaining,
                "next_reset_unix": data.get("next_character_count_reset_unix"),
            }
        except Exception:
            return None

    def resolve_and_verify_voice(self, *, language: str, voice_id: str | None) -> str:
        """Select a voice owned/accessible by the API key and verify requested language support."""
        req_lang = (language or "").strip().lower()
        if req_lang not in _ELEVENLABS_SUPPORTED_LANGS:
            raise TtsLanguageUnavailableError(
                f"Language '{req_lang}' is not supported by ElevenLabs model '{self.model_id}'.",
                details={"language": req_lang, "provider": self.provider_name},
            )

        raw_voices = self._fetch_raw_voices()
        if not raw_voices:
            raise TtsUnavailableError(
                "No ElevenLabs voices are available to the configured API key.",
                details={"provider": self.provider_name},
            )

        chosen_id = (voice_id or self.default_voice_id or "").strip() or None
        if chosen_id:
            match = next((v for v in raw_voices if str(v["voice_id"]) == chosen_id), None)
            if match is None:
                raise TtsVoiceUnsupportedError(
                    f"ElevenLabs voice '{chosen_id}' is not available to this API key.",
                    details={"voice_id": chosen_id, "available_voices": [str(v["voice_id"]) for v in raw_voices[:15]]},
                )
            verified_langs = self._extract_verified_languages(match)
            if verified_langs and req_lang not in verified_langs:
                raise TtsVoiceUnsupportedError(
                    f"Selected ElevenLabs voice '{match.get('name', chosen_id)}' supports {sorted(verified_langs)}, not '{req_lang}'.",
                    details={"voice_id": chosen_id, "supported_languages": sorted(verified_langs), "requested_language": req_lang},
                )
            return chosen_id

        # Auto-pick first voice supporting req_lang cleanly
        for rv in raw_voices:
            verified_langs = self._extract_verified_languages(rv)
            if not verified_langs or req_lang in verified_langs:
                return str(rv["voice_id"])
        raise TtsLanguageUnavailableError(
            f"None of the {len(raw_voices)} voices on this ElevenLabs API key are verified for '{req_lang}'.",
            details={"language": req_lang, "provider": self.provider_name},
        )

    def synthesize(
        self,
        text: str,
        *,
        language: str,
        voice_id: str | None = None,
        speech_rate: float = 1.0,
        output_format: str = "mp3",
    ) -> tuple[bytes, str]:
        """Synthesize speech via POST https://api.elevenlabs.io/v1/text-to-speech/{voice_id}."""
        if not self._api_key:
            raise TtsUnavailableError(
                "ElevenLabs TTS is not configured (missing ELEVENLABS_API_KEY).",
                code="tts_provider_unconfigured",
                details=build_fallback_details(
                    provider=self.provider_name,
                    failure_category="missing_credentials",
                    alternative_provider=None,
                ),
            )

        cleaned_text = preprocess_math_for_tts_provider((text or "").strip(), language_code=language)
        if not cleaned_text:
            raise ValidationError("TTS input text cannot be empty.", code="missing_tts_input")
        if len(cleaned_text) > _MAX_ELEVENLABS_CHARS:
            raise ValidationError(
                f"ElevenLabs TTS input exceeds {_MAX_ELEVENLABS_CHARS} characters (got {len(cleaned_text)}).",
                code="tts_text_too_long",
                details={"max_chars": _MAX_ELEVENLABS_CHARS, "actual_chars": len(cleaned_text)},
            )

        resolved_voice_id = self.resolve_and_verify_voice(language=language, voice_id=voice_id)
        req_lang = (language or "").strip().lower()
        fmt = "mp3_44100_128"
        mime = "audio/mpeg"

        url = f"{self.base_url}/text-to-speech/{resolved_voice_id}"
        headers = {
            "xi-api-key": self._api_key,
            "Content-Type": "application/json",
            "Accept": mime,
        }
        payload: dict[str, Any] = {
            "text": cleaned_text,
            "model_id": self.model_id,
            "language_code": req_lang,
            "voice_settings": {
                "stability": 0.5,
                "similarity_boost": 0.75,
            },
        }

        try:
            resp = execute_with_bounded_retry(
                method="POST",
                url=url,
                headers=headers,
                timeout_seconds=self.timeout_seconds,
                max_retries=self.max_retries,
                http_client=self._http_client,
                params={"output_format": fmt},
                json=payload,
            )
        except httpx.TimeoutException as exc:
            raise TtsSynthesisError(
                f"ElevenLabs TTS timed out after {self.timeout_seconds:.1f}s.",
                details=build_fallback_details(provider=self.provider_name, failure_category="timeout", alternative_provider=None),
            ) from exc
        except httpx.RequestError as exc:
            raise TtsSynthesisError(
                f"Unable to reach ElevenLabs TTS service: {exc.__class__.__name__}.",
                details=build_fallback_details(provider=self.provider_name, failure_category="temporary_outage", alternative_provider=None),
            ) from exc

        return self._parse_response(resp, expected_mime=mime)

    def _parse_response(self, resp: httpx.Response, *, expected_mime: str) -> tuple[bytes, str]:
        status = resp.status_code
        if status in {401, 403}:
            msg = extract_safe_error_message(resp, fallback="ElevenLabs API key was rejected.")
            if is_quota_error_payload(resp, msg):
                raise TtsQuotaError(f"ElevenLabs quota exhausted: {msg}")
            raise TtsAuthError(f"ElevenLabs authentication failed (HTTP {status}): {msg}", status_code=status)
        if status in {402, 429}:
            msg = extract_safe_error_message(resp, fallback="ElevenLabs rate limit or character quota exceeded.")
            code = "tts_quota_exhausted" if is_quota_error_payload(resp, msg) else "tts_rate_limited"
            retry_after = resp.headers.get("retry-after")
            raise TtsQuotaError(
                f"ElevenLabs limit reached (HTTP {status}): {msg}",
                code=code,
                status_code=429 if status == 429 else 402,
                details={"retry_after": retry_after} if retry_after else {},
            )
        if status in {400, 422}:
            msg = extract_safe_error_message(resp, fallback="ElevenLabs rejected synthesis parameters.")
            if "voice" in msg.lower():
                raise TtsVoiceUnsupportedError(f"ElevenLabs voice error: {msg}")
            if "language" in msg.lower():
                raise TtsLanguageUnavailableError(f"ElevenLabs language error: {msg}")
            raise ValidationError(f"ElevenLabs TTS validation error (HTTP {status}): {msg}", code="tts_provider_validation_error")
        if status >= 500:
            msg = extract_safe_error_message(resp, fallback="ElevenLabs service temporarily unavailable.")
            raise TtsSynthesisError(
                f"ElevenLabs temporary outage (HTTP {status}): {msg}",
                details=build_fallback_details(provider=self.provider_name, failure_category="temporary_outage", alternative_provider=None),
            )
        if status != 200:
            msg = extract_safe_error_message(resp, fallback=f"Unexpected ElevenLabs status {status}.")
            raise TtsSynthesisError(f"ElevenLabs TTS error (HTTP {status}): {msg}")

        audio_bytes = resp.content
        if not audio_bytes:
            raise TtsSynthesisError("ElevenLabs returned empty audio bytes.")
        return audio_bytes, expected_mime
