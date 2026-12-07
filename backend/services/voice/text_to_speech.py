"""Provider-independent Text-to-Speech service with academic speech normalization and validation."""

from io import BytesIO
import wave

from backend.core.config import Settings
from backend.core.exceptions import AppError, ValidationError
from backend.core.interfaces import TextToSpeechProtocol
from backend.core.logging import get_logger
from backend.integrations.speech.tts.base import (
    TtsAuthError,
    TtsLanguageUnavailableError,
    TtsQuotaError,
    TtsSynthesisError,
    TtsUnavailableError,
    TtsVoiceUnsupportedError,
)
from backend.schemas.voice import (
    AudioFormat,
    AudioMetadata,
    SpeechNormalizationResult,
    SynthesizeSpeechResponse,
    TtsPlaybackStatus,
    VoiceInfo,
)
from backend.services.ai import AIErrorClassifier, AIProviderHealthManager
from backend.services.translation.language_registry import LanguageCapabilityRegistry
from backend.services.voice.audio_storage import VoiceAudioStorage
from backend.services.voice.audio_validation import AudioValidator
from backend.services.voice.speech_normalizer import AcademicSpeechNormalizer
from backend.services.voice.voice_models import AUDIO_MIME_BY_FORMAT

logger = get_logger(__name__)


class TextToSpeechService:
    """Coordinates speech normalization, local TTS execution, audio validation, and asset storage."""

    def __init__(
        self,
        *,
        settings: Settings,
        audio_storage: VoiceAudioStorage,
        tts_provider: TextToSpeechProtocol,
        tts_providers: dict[str, TextToSpeechProtocol] | None = None,
        normalizer: AcademicSpeechNormalizer | None = None,
        health_manager: AIProviderHealthManager | None = None,
    ) -> None:
        self.settings = settings
        self.audio_storage = audio_storage
        self.tts_provider = tts_provider
        self.tts_providers: dict[str, TextToSpeechProtocol] = dict(tts_providers or {})
        default_name = str(getattr(tts_provider, "provider_name", type(tts_provider).__name__)).lower()
        self.tts_providers.setdefault(default_name, tts_provider)
        self.normalizer = normalizer or AcademicSpeechNormalizer()
        self.health_manager = health_manager or AIProviderHealthManager(
            quota_cooldown_seconds=settings.watsonx_quota_cooldown_seconds
        )
        for pname, prov_obj in self.tts_providers.items():
            if pname in {"sarvam", "elevenlabs"}:
                avail_fn = getattr(prov_obj, "is_available", None)
                self.health_manager.set_configured(f"{pname}_tts", bool(avail_fn()) if callable(avail_fn) else True)
        self.validator = AudioValidator(
            max_size_bytes=settings.audio_max_size_bytes,
            max_duration_seconds=settings.audio_max_duration_seconds,
        )

    def resolve_provider(self, provider_name: str | None = None) -> TextToSpeechProtocol:
        """Resolve requested TTS provider (or configured primary when unset / 'auto')."""
        if not provider_name or not provider_name.strip() or provider_name.strip().lower() == "auto":
            return self.tts_provider
        key = provider_name.strip().lower()
        if key in self.tts_providers:
            return self.tts_providers[key]
        raise ValidationError(
            f"Unsupported TTS provider '{provider_name}'. Available providers: {', '.join(sorted(self.tts_providers.keys()))}.",
            code="unsupported_tts_provider",
            details={"requested_provider": provider_name, "available_providers": sorted(self.tts_providers.keys())},
        )

    @property
    def provider_name(self) -> str:
        return str(getattr(self.tts_provider, "provider_name", type(self.tts_provider).__name__))

    def is_available(self) -> bool:
        fn = getattr(self.tts_provider, "is_available", None)
        return bool(fn()) if callable(fn) else True

    def list_voices(self, *, language: str | None = None, provider: str | None = None) -> list[VoiceInfo]:
        """Return installed/accessible voices reported by the chosen or active TTS provider."""
        target = self.resolve_provider(provider)
        fn = getattr(target, "list_voices", None)
        if not callable(fn):
            return []
        try:
            voices = list(fn(language=language))
        except TypeError:
            voices = list(fn())
            if language:
                norm = language.strip().lower()
                LanguageCapabilityRegistry.get(norm)
                voices = [v for v in voices if v.language_code.lower() == norm]
        return voices

    def synthesize(
        self,
        *,
        text: str,
        language: str,
        user_id: str | None = None,
        document_id: str | None = None,
        conversation_id: str | None = None,
        provider_name: str | None = None,
        voice_id: str | None = None,
        speech_rate: float = 1.0,
        output_format: AudioFormat = AudioFormat.WAV,
        normalize_academic_text: bool = True,
        strict: bool = True,
    ) -> SynthesizeSpeechResponse:
        """Synthesize normalized spoken audio, validate produced audio, and store safely."""
        clean_text = (text or "").strip()
        if not clean_text:
            raise ValidationError("Cannot synthesize speech for empty text.", code="empty_tts_text")

        lang = language.strip().lower()
        LanguageCapabilityRegistry.get(lang)
        active_provider = self.resolve_provider(provider_name)
        allow_fallback = (
            provider_name is None
            or not provider_name.strip()
            or provider_name.strip().lower() == "auto"
        )
        active_provider_name = str(getattr(active_provider, "provider_name", self.provider_name))

        norm_result: SpeechNormalizationResult | None = None
        text_to_speak = clean_text
        if normalize_academic_text:
            norm_result = self.normalizer.normalize(clean_text, language_code=lang)
            text_to_speak = norm_result.spoken_text or clean_text

        chosen_voice = voice_id or (self.settings.tts_voice if active_provider is self.tts_provider else None)
        primary_health_id = f"{active_provider_name.lower()}_tts"
        primary_attempted = active_provider_name
        used_provider_name = active_provider_name
        fallback_triggered = False
        fallback_reason: str | None = None

        def _synth_and_validate(target_prov: TextToSpeechProtocol, v_id: str | None) -> tuple[bytes, AudioMetadata | object]:
            t_name = str(getattr(target_prov, "provider_name", type(target_prov).__name__)).lower()
            max_batch_chars = 2400 if t_name == "sarvam" else (4800 if t_name == "elevenlabs" else 3500)
            segments = (
                list(norm_result.speech_segments)
                if norm_result is not None and norm_result.speech_segments
                else [text_to_speak]
            )
            if len(text_to_speak) > max_batch_chars and output_format == AudioFormat.WAV and len(segments) > 1:
                batches = self._pack_speech_segments(segments, max_chars=max_batch_chars)
                audio_chunks: list[bytes] = []
                last_mime = "audio/wav"
                for batch in batches:
                    chunk_bytes, last_mime = self._invoke_provider(
                        target_prov,
                        batch,
                        language=lang,
                        voice_id=v_id,
                        speech_rate=speech_rate,
                        output_format=output_format.value,
                    )
                    audio_chunks.append(chunk_bytes)
                if "wav" in last_mime.lower():
                    raw = self._stitch_wav_chunks(audio_chunks)
                else:
                    raw = b"".join(audio_chunks)
                mime = last_mime
            else:
                raw, mime = self._invoke_provider(
                    target_prov,
                    text_to_speak,
                    language=lang,
                    voice_id=v_id,
                    speech_rate=speech_rate,
                    output_format=output_format.value,
                )
            out_fmt = self._format_from_mime(mime, fallback=output_format)
            val = self.validator.validate(
                filename=f"tts_response.{out_fmt.value}",
                content_type=AUDIO_MIME_BY_FORMAT[out_fmt],
                data=raw,
            )
            return raw, val

        try:
            raw_bytes, validated = _synth_and_validate(active_provider, chosen_voice)
            self.health_manager.record_success(primary_health_id)
        except Exception as exc:
            classified = AIErrorClassifier.classify(
                exc,
                provider=primary_health_id,
                allow_unavailable_fallback=True,
                allow_rate_limit_fallback=True,
            )
            self.health_manager.record_failure(
                primary_health_id,
                category=classified.category.value,
                reason=classified.message,
                mark_quota_exhausted=classified.marks_quota_exhausted,
            )
            can_fallback = (
                allow_fallback
                and isinstance(exc, (TtsQuotaError, TtsUnavailableError, TtsLanguageUnavailableError, TtsSynthesisError))
                and not isinstance(exc, (TtsAuthError, TtsVoiceUnsupportedError, ValidationError))
            )
            fb_succeeded = False
            if can_fallback:
                for cand_name, cand_prov in self.tts_providers.items():
                    if cand_name == active_provider_name.lower():
                        continue
                    avail_fn = getattr(cand_prov, "is_available", None)
                    if callable(avail_fn) and not avail_fn():
                        continue
                    langs_fn = getattr(cand_prov, "supported_languages", None)
                    if callable(langs_fn) and lang not in set(langs_fn()):
                        continue
                    cand_voice = None
                    voices_fn = getattr(cand_prov, "list_voices", None)
                    if callable(voices_fn):
                        try:
                            cand_voices = list(voices_fn(language=lang))
                        except TypeError:
                            cand_voices = [v for v in voices_fn() if v.language_code.lower() == lang]
                        if cand_voices:
                            cand_voice = cand_voices[0].voice_id
                    alt_health_id = f"{cand_name}_tts"
                    try:
                        raw_bytes, validated = _synth_and_validate(cand_prov, cand_voice)
                        self.health_manager.record_success(alt_health_id)
                        used_provider_name = cand_name
                        chosen_voice = cand_voice
                        fallback_triggered = True
                        fallback_reason = (
                            f"{active_provider_name.upper()} TTS unavailable ({classified.code}). "
                            f"Automatically switched to {cand_name.upper()}."
                        )
                        fb_succeeded = True
                        break
                    except Exception as fb_exc:
                        fb_cls = AIErrorClassifier.classify(fb_exc, provider=alt_health_id)
                        self.health_manager.record_failure(
                            alt_health_id,
                            category=fb_cls.category.value,
                            reason=fb_cls.message,
                            mark_quota_exhausted=fb_cls.marks_quota_exhausted,
                        )
                        exc = fb_exc

            if not fb_succeeded:
                if isinstance(exc, (TtsLanguageUnavailableError, TtsUnavailableError, TtsAuthError, TtsQuotaError)):
                    if strict:
                        raise exc
                    return SynthesizeSpeechResponse(
                        tts_status=TtsPlaybackStatus.UNAVAILABLE,
                        audio=None,
                        download_url=None,
                        language=lang,
                        voice_id=chosen_voice,
                        provider=active_provider_name,
                        normalized=norm_result,
                        warnings=[exc.message],
                    )
                if isinstance(exc, (TtsVoiceUnsupportedError, ValidationError)):
                    raise exc
                if strict:
                    if isinstance(exc, TtsSynthesisError):
                        raise exc
                    raise TtsSynthesisError(f"Generated TTS audio failed validation or synthesis: {exc}") from exc
                return SynthesizeSpeechResponse(
                    tts_status=TtsPlaybackStatus.FAILED,
                    audio=None,
                    download_url=None,
                    language=lang,
                    voice_id=chosen_voice,
                    provider=active_provider_name,
                    normalized=norm_result,
                    warnings=[f"Speech synthesis failed: {exc}"],
                )

        audio_meta: AudioMetadata = self.audio_storage.save_audio(
            validated=validated,
            audio_bytes=raw_bytes,
            role="tts_output",
            user_id=user_id,
            document_id=document_id,
            conversation_id=conversation_id,
            retain=True,
        )
        logger.info(
            "Synthesized TTS audio %s (lang=%s, duration=%.2fs, provider=%s, fallback=%s)",
            audio_meta.audio_id,
            lang,
            audio_meta.duration_seconds,
            used_provider_name,
            fallback_triggered,
        )
        warn_list = list(audio_meta.warnings)
        if fallback_reason:
            warn_list.append(fallback_reason)
        return SynthesizeSpeechResponse(
            tts_status=TtsPlaybackStatus.GENERATED,
            audio=audio_meta,
            download_url=f"/api/v1/voice/audio/{audio_meta.audio_id}/download",
            language=lang,
            voice_id=chosen_voice,
            provider=used_provider_name,
            primary_provider_attempted=primary_attempted if fallback_triggered else None,
            fallback_triggered=fallback_triggered,
            fallback_reason=fallback_reason,
            normalized=norm_result,
            warnings=warn_list,
        )

    def _invoke_provider(
        self,
        provider: TextToSpeechProtocol,
        text: str,
        *,
        language: str,
        voice_id: str | None,
        speech_rate: float,
        output_format: str,
    ) -> tuple[bytes, str]:
        """Support full optional TTS kwargs while remaining compatible with 2-arg mocks."""
        try:
            return provider.synthesize(  # type: ignore[call-arg]
                text,
                language=language,
                voice_id=voice_id,
                speech_rate=speech_rate,
                output_format=output_format,
            )
        except TypeError:
            return provider.synthesize(text, language=language)

    @staticmethod
    def _pack_speech_segments(segments: list[str], *, max_chars: int) -> list[str]:
        """Group ordered speech segments into batches respecting provider char ceilings."""
        batches: list[str] = []
        buf = ""
        for seg in segments:
            s = seg.strip()
            if not s:
                continue
            if len(s) > max_chars:
                if buf:
                    batches.append(buf)
                    buf = ""
                batches.append(s[:max_chars])
                continue
            if buf and len(buf) + 1 + len(s) > max_chars:
                batches.append(buf)
                buf = s
            else:
                buf = f"{buf} {s}".strip()
        if buf:
            batches.append(buf)
        return batches or [""]

    @staticmethod
    def _stitch_wav_chunks(chunks: list[bytes]) -> bytes:
        """Concatenate PCM WAV chunks in reading order into a single valid WAV byte stream."""
        if len(chunks) == 1:
            return chunks[0]
        params: tuple[int, int, int, str, str] | None = None
        frames: list[bytes] = []
        for chunk in chunks:
            with wave.open(BytesIO(chunk), "rb") as w_in:
                p = w_in.getparams()
                sig = (p.nchannels, p.sampwidth, p.framerate, p.comptype, p.compname)
                if params is None:
                    params = sig
                elif sig != params:
                    raise TtsSynthesisError("Segmented TTS WAV chunks returned mismatched audio parameters.")
                frames.append(w_in.readframes(w_in.getnframes()))
        assert params is not None
        out_buf = BytesIO()
        with wave.open(out_buf, "wb") as w_out:
            w_out.setnchannels(params[0])
            w_out.setsampwidth(params[1])
            w_out.setframerate(params[2])
            w_out.writeframes(b"".join(frames))
        return out_buf.getvalue()

    @staticmethod
    def _format_from_mime(mime_type: str, *, fallback: AudioFormat) -> AudioFormat:
        norm = (mime_type or "").split(";", 1)[0].strip().lower()
        for fmt, m in AUDIO_MIME_BY_FORMAT.items():
            if norm == m:
                return fmt
        if "mpeg" in norm or "mp3" in norm:
            return AudioFormat.MP3
        if "mp4" in norm or "m4a" in norm:
            return AudioFormat.M4A
        if "flac" in norm:
            return AudioFormat.FLAC
        if "webm" in norm:
            return AudioFormat.WEBM
        return fallback
