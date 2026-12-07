"""Voice capability registry and conservative STT/response language resolution."""

from dataclasses import dataclass
from typing import Any

from backend.core.exceptions import ValidationError
from backend.schemas.voice import (
    VoiceInfo,
    VoiceLanguageCapability,
    VoiceLanguagesResponse,
    VoiceProviderInfo,
)
from backend.services.translation.language_registry import LanguageCapabilityRegistry

# Realistic, conservative notes on Whisper STT coverage for supported MATLP_AI languages
_WHISPER_STT_SUPPORT: dict[str, tuple[str, list[str]]] = {
    "en": ("supported_strong", ["High accuracy for academic English with Faster-Whisper base/small."]),
    "hi": ("supported_good", ["Good Whisper coverage in Hindi; technical English loanwords may mix scripts."]),
    "or": (
        "experimental_limited",
        ["Whisper has limited training coverage for Odia (`or`); confirm transcription before submitting."],
    ),
    "bn": ("supported_moderate", ["Moderate Whisper support for Bengali; technical terms should be reviewed."]),
    "as": (
        "experimental_limited",
        ["Assamese (`as`) is low-resource in Whisper and may confuse with Bengali script; user review recommended."],
    ),
    "mr": ("supported_moderate", ["Moderate Whisper support for Marathi; verify technical Devanagari vocabulary."]),
    "gu": ("supported_moderate", ["Moderate Whisper support for Gujarati; confirm domain terms."]),
    "ta": ("supported_moderate", ["Moderate Whisper support for Tamil; confirm compound technical words."]),
    "te": ("supported_moderate", ["Moderate Whisper support for Telugu; confirm domain terms."]),
    "kn": ("supported_moderate", ["Moderate Whisper support for Kannada; confirm domain terms."]),
    "ml": ("supported_moderate", ["Moderate Whisper support for Malayalam; confirm domain terms."]),
    "pa": ("supported_moderate", ["Moderate Whisper support for Punjabi; confirm Gurmukhi domain terms."]),
    "es": ("supported_strong", []),
    "fr": ("supported_strong", []),
    "de": ("supported_strong", []),
    "ja": ("supported_good", []),
}


@dataclass(frozen=True)
class ResolvedVoiceLanguages:
    """Distinguishes detected, user-requested, transcription, and response languages."""

    detected_language: str | None
    detected_probability: float | None
    requested_language: str | None
    transcription_language: str
    preferred_response_language: str
    language_uncertain: bool
    warnings: list[str]


class VoiceLanguageRegistry:
    """Combines LanguageCapabilityRegistry with live local STT/TTS voice inspection."""

    @classmethod
    def build_capabilities(
        cls,
        *,
        stt_provider_name: str,
        stt_model: str,
        stt_available: bool,
        tts_provider_name: str,
        tts_available: bool,
        installed_voices: list[VoiceInfo],
        stt_providers: list[VoiceProviderInfo] | None = None,
        tts_providers: list[VoiceProviderInfo] | None = None,
        stt_model_cached: bool | None = None,
        stt_chunk_seconds: int = 30,
        stt_timeout_seconds: float = 120.0,
        stt_allow_model_download: bool = False,
        audio_retention_enabled: bool = True,
        granite_configured: bool = False,
    ) -> VoiceLanguagesResponse:
        voices_by_lang: dict[str, list[VoiceInfo]] = {}
        for v in installed_voices:
            voices_by_lang.setdefault(v.language_code.lower(), []).append(v)

        stt_infos = list(stt_providers or [])
        tts_infos = list(tts_providers or [])

        caps: list[VoiceLanguageCapability] = []
        for lang in LanguageCapabilityRegistry.list_languages():
            stt_status, notes = _WHISPER_STT_SUPPORT.get(
                lang.code,
                ("requires_evaluation", ["Verify STT coverage for this language."]),
            )
            if stt_infos:
                supporting_stt = [p for p in stt_infos if lang.code in p.supported_languages]
                configured_stt = [p for p in supporting_stt if p.configured]
                if configured_stt:
                    stt_display = f"supported ({', '.join(p.provider_id for p in configured_stt)})"
                elif supporting_stt:
                    stt_display = f"provider_unconfigured ({', '.join(p.provider_id for p in supporting_stt)})"
                else:
                    stt_display = "unsupported"
            elif not stt_available:
                stt_display = f"{stt_status}_uninstalled_engine"
            else:
                stt_display = stt_status

            lang_voices = voices_by_lang.get(lang.code, [])
            if tts_infos:
                supporting_tts = [p for p in tts_infos if lang.code in p.supported_languages]
                configured_tts = [p for p in supporting_tts if p.configured]
                if configured_tts and (lang_voices or any(p.provider_id == "elevenlabs" for p in configured_tts)):
                    tts_status = "available"
                    tts_notes = list(notes)
                elif supporting_tts:
                    tts_status = "provider_unconfigured" if not configured_tts else "available"
                    tts_notes = list(notes) + [
                        f"Configure {', '.join(p.display_name for p in supporting_tts)} API key to synthesize '{lang.name}' ({lang.code})."
                    ]
                else:
                    tts_status = "unavailable"
                    tts_notes = list(notes) + [f"No integrated TTS provider supports '{lang.name}' ({lang.code})."]
            elif not tts_available:
                tts_status = "provider_unavailable"
                tts_notes = list(notes) + [f"TTS provider '{tts_provider_name}' is unavailable."]
            elif lang_voices:
                tts_status = "available"
                tts_notes = list(notes)
            else:
                tts_status = "unavailable"
                tts_notes = list(notes) + [
                    f"No TTS voice available for '{lang.name}' ({lang.code}) under '{tts_provider_name}'. "
                    "Text answers remain available; silent cross-language voice substitution is disabled."
                ]

            caps.append(
                VoiceLanguageCapability(
                    language_code=lang.code,
                    language_name=lang.name,
                    native_name=lang.native_name,
                    script=lang.script,
                    stt_support_status=stt_display,
                    tts_support_status=tts_status,
                    available_voices=lang_voices,
                    stt_provider=stt_provider_name,
                    tts_provider=tts_provider_name,
                    known_limitations=tts_notes,
                )
            )

        return VoiceLanguagesResponse(
            stt_provider=stt_provider_name,
            stt_model=stt_model,
            stt_available=stt_available,
            stt_model_cached=stt_model_cached,
            stt_chunk_seconds=stt_chunk_seconds,
            stt_timeout_seconds=stt_timeout_seconds,
            stt_allow_model_download=stt_allow_model_download,
            tts_provider=tts_provider_name,
            tts_available=tts_available,
            audio_retention_enabled=audio_retention_enabled,
            granite_configured=granite_configured,
            stt_providers=stt_infos,
            tts_providers=tts_infos,
            languages=caps,
            local_hardware_note=(
                "Primary STT: Sarvam AI (saaras:v4) with Groq fallback (whisper-large-v3). "
                "Primary TTS: Sarvam Bulbul (bulbul:v4-flash) with ElevenLabs fallback (eleven_v4). "
                "IBM Granite is only required for translation / Learning Assistant responses."
            ),
        )


class VoiceLanguageDetector:
    """Reconciles STT detected language, explicit user choice, and uncertainty flags."""

    def resolve(
        self,
        *,
        recognized_text: str,
        requested_language: str | None,
        provider_detected_language: str | None,
        provider_probability: float | None,
        preferred_response_language: str | None,
    ) -> ResolvedVoiceLanguages:
        warnings: list[str] = []
        req_norm = (requested_language or "").strip().lower() or None
        if req_norm and req_norm != "auto":
            # Validate explicit user-requested language against existing Phase 3 registry
            LanguageCapabilityRegistry.get(req_norm)

        det_norm = (provider_detected_language or "").strip().lower() or None
        if det_norm == "auto":
            det_norm = None

        uncertain = False
        if req_norm and req_norm != "auto":
            transcription_lang = req_norm
            if det_norm and det_norm != req_norm:
                warnings.append(
                    f"Audio detected as '{det_norm}' while '{req_norm}' was requested; using requested language."
                )
        elif det_norm:
            # Verify detected code is registered, otherwise fallback safely with warning
            try:
                LanguageCapabilityRegistry.get(det_norm)
                transcription_lang = det_norm
            except ValidationError:
                transcription_lang = LanguageCapabilityRegistry.resolve_source_language(recognized_text, "auto")
                uncertain = True
                warnings.append(
                    f"STT detected language '{det_norm}' is outside registered academic languages; inferred '{transcription_lang}'."
                )
        else:
            transcription_lang = LanguageCapabilityRegistry.resolve_source_language(recognized_text, "auto")
            uncertain = True
            warnings.append("STT provider did not return language detection; please confirm transcription language.")

        if provider_probability is not None and provider_probability < 0.65:
            uncertain = True
            warnings.append(
                f"Detected language confidence is low ({provider_probability:.2f}); confirm or correct language."
            )

        stt_info = _WHISPER_STT_SUPPORT.get(transcription_lang)
        if stt_info and stt_info[0] == "experimental_limited":
            uncertain = True
            warnings.extend(stt_info[1])

        resp_norm = (preferred_response_language or "").strip().lower() or transcription_lang
        LanguageCapabilityRegistry.get(resp_norm)

        return ResolvedVoiceLanguages(
            detected_language=det_norm,
            detected_probability=provider_probability,
            requested_language=req_norm,
            transcription_language=transcription_lang,
            preferred_response_language=resp_norm,
            language_uncertain=uncertain,
            warnings=warnings,
        )
