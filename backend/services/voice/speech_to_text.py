"""Speech-to-text orchestration, long-audio chunking, privacy scanning, and correction workflow."""

import re
from typing import Any
from uuid import uuid4

from backend.core.config import Settings
from backend.core.exceptions import ResourceNotFoundError, ValidationError
from backend.core.interfaces import SpeechToTextProtocol
from backend.core.logging import get_logger
from backend.db.session import DatabaseManager, get_database_manager
from backend.integrations.speech.stt.base import (
    SttInferenceError,
    SttLanguageUnsupportedError,
    SttQuotaError,
    SttTimeoutError,
    SttUnavailableError,
)
from backend.repositories.helpers import ensure_legacy_owner_if_allowed
from backend.repositories.reconstruction_voice_repo import VoiceRepository
from backend.schemas.document import utc_now
from backend.schemas.voice import (
    AudioFormat,
    ConfirmTranscriptionRequest,
    CorrectTranscriptionRequest,
    TerminologyCorrection,
    TranscriptionPrivacySummary,
    TranscriptionRecord,
    TranscriptionSegment,
    TranscriptionStatus,
)
from backend.services.ai import AIErrorClassifier, AIProviderHealthManager
from backend.services.auth.authorization import assert_resource_access
from backend.services.privacy.service import PrivacyService
from backend.services.translation.language_registry import LanguageCapabilityRegistry
from backend.services.voice.audio_storage import VoiceAudioStorage
from backend.services.voice.audio_validation import AudioValidator, ValidatedAudio, split_wav_chunks
from backend.services.voice.language_detection import VoiceLanguageDetector
from backend.storage.base import StorageBackend

logger = get_logger(__name__)


class SpeechToTextService:
    """Runs validated local STT, preserves original transcripts, scans PII, and manages edits."""

    def __init__(
        self,
        *,
        settings: Settings,
        storage: StorageBackend,
        audio_storage: VoiceAudioStorage,
        stt_provider: SpeechToTextProtocol,
        stt_providers: dict[str, SpeechToTextProtocol] | None = None,
        privacy_service: PrivacyService,
        health_manager: AIProviderHealthManager | None = None,
        db: DatabaseManager | None = None,
    ) -> None:
        self.settings = settings
        self.storage = storage
        self.audio_storage = audio_storage
        self.stt_provider = stt_provider
        self.stt_providers: dict[str, SpeechToTextProtocol] = dict(stt_providers or {})
        default_name = str(getattr(stt_provider, "provider_name", type(stt_provider).__name__)).lower()
        self.stt_providers.setdefault(default_name, stt_provider)
        self.privacy_service = privacy_service
        self.health_manager = health_manager or AIProviderHealthManager(
            quota_cooldown_seconds=settings.watsonx_quota_cooldown_seconds
        )
        for pname, prov_obj in self.stt_providers.items():
            if pname in {"sarvam", "groq"}:
                avail_fn = getattr(prov_obj, "is_available", None)
                self.health_manager.set_configured(f"{pname}_stt", bool(avail_fn()) if callable(avail_fn) else True)
        self.db = db or audio_storage.db or get_database_manager(settings)
        self.validator = AudioValidator(
            max_size_bytes=settings.audio_max_size_bytes,
            max_duration_seconds=settings.audio_max_duration_seconds,
        )
        self.language_detector = VoiceLanguageDetector()

    def resolve_provider(self, provider_name: str | None = None) -> SpeechToTextProtocol:
        """Resolve requested STT provider (or configured primary when unset / 'auto')."""
        if not provider_name or not provider_name.strip() or provider_name.strip().lower() == "auto":
            return self.stt_provider
        key = provider_name.strip().lower()
        if key in self.stt_providers:
            return self.stt_providers[key]
        raise ValidationError(
            f"Unsupported STT provider '{provider_name}'. Available providers: {', '.join(sorted(self.stt_providers.keys()))}.",
            code="unsupported_stt_provider",
            details={"requested_provider": provider_name, "available_providers": sorted(self.stt_providers.keys())},
        )

    @property
    def provider_name(self) -> str:
        return str(getattr(self.stt_provider, "provider_name", type(self.stt_provider).__name__))

    @property
    def model_id(self) -> str:
        return str(getattr(self.stt_provider, "model_id", self.settings.stt_model))

    def is_available(self) -> bool:
        fn = getattr(self.stt_provider, "is_available", None)
        return bool(fn()) if callable(fn) else True

    def is_model_cached(self) -> bool | None:
        fn = getattr(self.stt_provider, "is_model_cached", None)
        return bool(fn()) if callable(fn) else None

    def transcribe_audio_bytes(
        self,
        *,
        filename: str | None,
        content_type: str | None,
        data: bytes,
        user_id: str | None = None,
        document_id: str | None = None,
        conversation_id: str | None = None,
        requested_language: str | None = None,
        preferred_response_language: str | None = None,
        confirm_before_submit: bool = True,
        chunk_seconds: int | None = None,
        retain_audio: bool | None = None,
        stt_provider_name: str | None = None,
        stt_mode: str = "transcribe",
    ) -> tuple[TranscriptionRecord, ValidatedAudio, str | None]:
        """Validate, optionally retain audio, invoke STT (chunked for long WAV), and save transcript."""
        validated = self.validator.validate(filename=filename, content_type=content_type, data=data)
        if requested_language and requested_language.strip().lower() != "auto":
            LanguageCapabilityRegistry.get(requested_language)
        if preferred_response_language:
            LanguageCapabilityRegistry.get(preferred_response_language)

        keep_audio = self.settings.audio_retention_enabled if retain_audio is None else retain_audio
        audio_meta = self.audio_storage.save_audio(
            validated=validated,
            audio_bytes=data,
            role="user_input",
            user_id=user_id,
            document_id=document_id,
            conversation_id=conversation_id,
            retain=keep_audio,
        )

        record = self._run_stt_and_build_record(
            audio_bytes=data,
            audio_format=validated.audio_format,
            duration_seconds=validated.duration_seconds,
            audio_id=audio_meta.audio_id,
            user_id=user_id,
            document_id=document_id,
            conversation_id=conversation_id,
            requested_language=requested_language,
            preferred_response_language=preferred_response_language,
            confirm_before_submit=confirm_before_submit,
            chunk_seconds=chunk_seconds or self.settings.stt_chunk_seconds,
            pre_warnings=validated.warnings,
            stt_provider_name=stt_provider_name,
            stt_mode=stt_mode,
        )
        return record, validated, audio_meta.audio_id

    def transcribe_existing_audio(
        self,
        *,
        audio_id: str,
        user_id: str | None = None,
        document_id: str | None = None,
        conversation_id: str | None = None,
        requested_language: str | None = None,
        preferred_response_language: str | None = None,
        confirm_before_submit: bool = True,
        chunk_seconds: int | None = None,
        stt_provider_name: str | None = None,
        stt_mode: str = "transcribe",
    ) -> TranscriptionRecord:
        """Transcribe a previously uploaded audio asset owned by the caller."""
        meta, audio_bytes = self.audio_storage.read_audio_bytes(audio_id, current_user_id=user_id)
        if requested_language and requested_language.strip().lower() != "auto":
            LanguageCapabilityRegistry.get(requested_language)
        if preferred_response_language:
            LanguageCapabilityRegistry.get(preferred_response_language)

        return self._run_stt_and_build_record(
            audio_bytes=audio_bytes,
            audio_format=meta.audio_format,
            duration_seconds=meta.duration_seconds,
            audio_id=meta.audio_id,
            user_id=user_id,
            document_id=document_id or meta.document_id,
            conversation_id=conversation_id or meta.conversation_id,
            requested_language=requested_language,
            preferred_response_language=preferred_response_language,
            confirm_before_submit=confirm_before_submit,
            chunk_seconds=chunk_seconds or self.settings.stt_chunk_seconds,
            pre_warnings=meta.warnings,
            stt_provider_name=stt_provider_name,
            stt_mode=stt_mode,
        )

    def _run_stt_and_build_record(
        self,
        *,
        audio_bytes: bytes,
        audio_format: AudioFormat,
        duration_seconds: float,
        audio_id: str,
        user_id: str | None,
        document_id: str | None,
        conversation_id: str | None,
        requested_language: str | None,
        preferred_response_language: str | None,
        confirm_before_submit: bool,
        chunk_seconds: int,
        pre_warnings: list[str],
        stt_provider_name: str | None = None,
        stt_mode: str = "transcribe",
    ) -> TranscriptionRecord:
        warnings = list(pre_warnings)
        active_provider = self.resolve_provider(stt_provider_name)
        allow_fallback = (
            stt_provider_name is None
            or not stt_provider_name.strip()
            or stt_provider_name.strip().lower() == "auto"
        )
        active_provider_name = str(getattr(active_provider, "provider_name", self.provider_name))
        active_model_id = str(getattr(active_provider, "model_id", self.model_id))
        norm_mode = (stt_mode or "transcribe").strip().lower()

        req_lang = (requested_language or "").strip().lower() or None
        stt_lang_arg = None if not req_lang or req_lang == "auto" else req_lang

        def _execute_stt_with(
            target_prov: SpeechToTextProtocol,
            target_name: str,
            target_model: str,
        ) -> tuple[list[TranscriptionSegment], list[str], str | None, float | None, str, str, list[str]]:
            local_warnings: list[str] = []
            eff_chunk = min(chunk_seconds, 30) if target_name.lower() == "sarvam" else chunk_seconds
            if target_name.lower() == "sarvam" and audio_format != AudioFormat.WAV and duration_seconds > 30.0:
                raise ValidationError(
                    "Sarvam synchronous STT supports up to 30 seconds for compressed containers; upload a WAV file for automatic 30s chunking or trim to <= 30s.",
                    code="audio_duration_exceeded",
                    details={"duration_seconds": duration_seconds, "max_duration_seconds": 30, "provider": "sarvam"},
                )

            if audio_format == AudioFormat.WAV and duration_seconds > float(eff_chunk):
                wav_chunks = split_wav_chunks(audio_bytes, chunk_seconds=eff_chunk)
                if len(wav_chunks) > 1:
                    local_warnings.append(
                        f"Processed long WAV audio in {len(wav_chunks)} segments of up to {eff_chunk}s."
                    )
            else:
                wav_chunks = [(0.0, audio_bytes)]

            segs_out: list[TranscriptionSegment] = []
            txt_chunks: list[str] = []
            det_lang: str | None = None
            det_prob: float | None = None
            used_prov = target_name
            used_model = target_model
            seg_idx = 0
            for offset_sec, chunk_bytes in wav_chunks:
                raw = self._invoke_provider(
                    target_prov,
                    chunk_bytes,
                    language=stt_lang_arg,
                    audio_format=audio_format.value,
                    mode=norm_mode,
                )
                chunk_text = str(raw.get("text") or "").strip()
                if chunk_text:
                    txt_chunks.append(chunk_text)
                if det_lang is None:
                    det_lang = raw.get("language") or raw.get("detected_language")
                if det_prob is None and isinstance(raw.get("language_probability"), (int, float)):
                    det_prob = float(raw["language_probability"])
                used_prov = str(raw.get("provider") or used_prov)
                used_model = str(raw.get("model_id") or used_model)

                raw_segs = raw.get("segments") or []
                if raw_segs:
                    for item in raw_segs:
                        seg_txt = str(item.get("text") or "").strip()
                        if not seg_txt:
                            continue
                        raw_conf = item.get("confidence")
                        conf_val = (
                            round(max(0.0, min(1.0, float(raw_conf))), 4)
                            if isinstance(raw_conf, (int, float))
                            else None
                        )
                        segs_out.append(
                            TranscriptionSegment(
                                segment_id=f"seg_{seg_idx:04d}",
                                index=seg_idx,
                                start_seconds=round(offset_sec + float(item.get("start_seconds", item.get("start", 0.0))), 3),
                                end_seconds=round(offset_sec + float(item.get("end_seconds", item.get("end", 0.0))), 3),
                                text=seg_txt,
                                confidence=conf_val,
                                language=item.get("language") or det_lang,
                            )
                        )
                        seg_idx += 1
                elif chunk_text:
                    segs_out.append(
                        TranscriptionSegment(
                            segment_id=f"seg_{seg_idx:04d}",
                            index=seg_idx,
                            start_seconds=offset_sec,
                            end_seconds=round(min(duration_seconds, offset_sec + eff_chunk), 3),
                            text=chunk_text,
                            confidence=None,
                            language=det_lang,
                        )
                    )
                    seg_idx += 1
            return segs_out, txt_chunks, det_lang, det_prob, used_prov, used_model, local_warnings

        primary_health_id = f"{active_provider_name.lower()}_stt"
        fallback_triggered = False
        fallback_reason: str | None = None
        primary_attempted = active_provider_name

        try:
            (
                segments_out,
                text_chunks,
                detected_lang,
                detected_prob,
                provider_used,
                model_used,
                exec_warnings,
            ) = _execute_stt_with(active_provider, active_provider_name, active_model_id)
            warnings.extend(exec_warnings)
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
            lang_fallback_eligible = isinstance(exc, SttLanguageUnsupportedError)
            can_fallback = (
                allow_fallback
                and (classified.fallback_eligible or lang_fallback_eligible)
                and isinstance(exc, (SttQuotaError, SttUnavailableError, SttTimeoutError, SttInferenceError, SttLanguageUnsupportedError))
            )
            alt_prov = None
            alt_name = None
            if can_fallback:
                for cand_name, cand_prov in self.stt_providers.items():
                    if cand_name == active_provider_name.lower():
                        continue
                    avail_fn = getattr(cand_prov, "is_available", None)
                    if callable(avail_fn) and not avail_fn():
                        continue
                    modes_fn = getattr(cand_prov, "supported_modes", None)
                    if callable(modes_fn) and norm_mode not in set(modes_fn()):
                        continue
                    langs_fn = getattr(cand_prov, "supported_languages", None)
                    if stt_lang_arg and callable(langs_fn) and stt_lang_arg not in set(langs_fn()):
                        continue
                    alt_prov = cand_prov
                    alt_name = cand_name
                    break

            if alt_prov is None or alt_name is None:
                raise

            alt_model = str(getattr(alt_prov, "model_id", alt_name))
            alt_health_id = f"{alt_name}_stt"
            try:
                (
                    segments_out,
                    text_chunks,
                    detected_lang,
                    detected_prob,
                    provider_used,
                    model_used,
                    exec_warnings,
                ) = _execute_stt_with(alt_prov, alt_name, alt_model)
                warnings.extend(exec_warnings)
                self.health_manager.record_success(alt_health_id)
                fallback_triggered = True
                fallback_reason = (
                    f"{active_provider_name.upper()} STT unavailable ({classified.code}). "
                    f"Automatically switched to {alt_name.upper()}."
                )
                warnings.append(fallback_reason)
            except Exception as fb_exc:
                fb_classified = AIErrorClassifier.classify(fb_exc, provider=alt_health_id)
                self.health_manager.record_failure(
                    alt_health_id,
                    category=fb_classified.category.value,
                    reason=fb_classified.message,
                    mark_quota_exhausted=fb_classified.marks_quota_exhausted,
                )
                raise

        recognized_text = " ".join(text_chunks).strip()
        if not recognized_text:
            raise ValidationError(
                "No recognizable speech was detected in the uploaded audio.",
                code="empty_transcription",
                details={"audio_id": audio_id, "provider": provider_used, "model_id": model_used},
            )

        if norm_mode == "translate":
            warnings.append("Audio-to-English translation mode (`translate`) was explicitly requested.")
        resolved = self.language_detector.resolve(
            recognized_text=recognized_text,
            requested_language="en" if norm_mode == "translate" else requested_language,
            provider_detected_language=detected_lang,
            provider_probability=detected_prob,
            preferred_response_language=preferred_response_language,
        )
        warnings.extend(resolved.warnings)

        privacy_summary = self._scan_privacy(recognized_text, language=resolved.transcription_language)
        if privacy_summary.has_sensitive_entities:
            warnings.append(
                f"Detected {privacy_summary.detection_count} sensitive entity/entities "
                f"({', '.join(privacy_summary.entity_types)}). Review or mask before sending to an external LLM."
            )

        status = (
            TranscriptionStatus.AWAITING_CONFIRMATION
            if (confirm_before_submit or privacy_summary.requires_user_review)
            else TranscriptionStatus.CONFIRMED
        )
        record = TranscriptionRecord(
            transcription_id=f"tr_{uuid4().hex[:12]}",
            user_id=user_id,
            document_id=document_id,
            conversation_id=conversation_id,
            audio_id=audio_id,
            original_text=recognized_text,
            corrected_text=None,
            effective_text=recognized_text,
            is_corrected=False,
            detected_language=resolved.detected_language,
            detected_language_probability=resolved.detected_probability,
            language_uncertain=resolved.language_uncertain,
            requested_language=resolved.requested_language,
            transcription_language=resolved.transcription_language,
            preferred_response_language=resolved.preferred_response_language,
            segments=segments_out,
            stt_provider=provider_used,
            stt_mode=norm_mode,
            model_id=model_used,
            primary_provider_attempted=primary_attempted if fallback_triggered else None,
            fallback_triggered=fallback_triggered,
            fallback_reason=fallback_reason,
            status=status,
            privacy=privacy_summary,
            warnings=list(dict.fromkeys(warnings)),
        )
        self._save_record(record)
        logger.info(
            "Saved transcription %s (lang=%s, segments=%s, pii_count=%s)",
            record.transcription_id,
            record.transcription_language,
            len(record.segments),
            record.privacy.detection_count,
        )
        return record

    def _invoke_provider(
        self,
        provider: SpeechToTextProtocol,
        audio_bytes: bytes,
        *,
        language: str | None,
        audio_format: str,
        mode: str = "transcribe",
    ) -> dict[str, Any]:
        """Call SpeechToTextProtocol supporting optional audio_format and mode without breaking simple mocks."""
        try:
            return provider.transcribe(  # type: ignore[call-arg]
                audio_bytes,
                language=language,
                audio_format=audio_format,
                mode=mode,
            )
        except TypeError:
            try:
                return provider.transcribe(audio_bytes, language=language, audio_format=audio_format)  # type: ignore[call-arg]
            except TypeError:
                return provider.transcribe(audio_bytes, language=language)

    def _scan_privacy(self, text: str, *, language: str) -> TranscriptionPrivacySummary:
        """Reuse Module 3 PrivacyDetectionEngine on transcript without mutating original_text."""
        engine = self.privacy_service.engine
        status = engine.get_status()
        spans = engine.scan_text(text, language=language if language in {"en"} else "en", min_confidence=0.45)
        entity_types = sorted({s.entity_type for s in spans})
        return TranscriptionPrivacySummary(
            scanned=True,
            has_sensitive_entities=len(spans) > 0,
            detection_count=len(spans),
            entity_types=entity_types,
            requires_user_review=len(spans) > 0,
            masked_applied=False,
            warnings=list(status.warnings),
        )

    def get_transcription(
        self,
        transcription_id: str,
        *,
        current_user_id: str | None = None,
    ) -> TranscriptionRecord:
        """Retrieve a transcription record from PostgreSQL enforcing user isolation."""
        with self.db.session_scope() as session:
            rec = VoiceRepository(session).get_transcription(transcription_id)
        if rec is None:
            raise ResourceNotFoundError(f"Transcription '{transcription_id}' not found")
        assert_resource_access(
            resource_owner_id=rec.user_id,
            current_user_id=current_user_id,
            resource_name="Transcription",
            hide_inaccessible_as_404=self.settings.hide_inaccessible_as_404,
        )
        return rec

    def correct_transcription(
        self,
        transcription_id: str,
        request: CorrectTranscriptionRequest,
        *,
        current_user_id: str | None = None,
    ) -> TranscriptionRecord:
        """Apply user corrections or technical terminology fixes while preserving original_text."""
        rec = self.get_transcription(transcription_id, current_user_id=current_user_id)
        base_text = rec.corrected_text if rec.corrected_text is not None else rec.original_text
        updated_text = request.corrected_text.strip() if request.corrected_text is not None else base_text

        if not updated_text:
            raise ValidationError("Corrected transcription text cannot be empty.", code="empty_transcription_edit")

        term_edits: list[TerminologyCorrection] = list(rec.terminology_edits)
        if request.terminology_replacements:
            for wrong, right in request.terminology_replacements.items():
                if not wrong.strip() or not right.strip():
                    continue
                pattern = re.compile(re.escape(wrong.strip()), flags=re.IGNORECASE)
                new_text, count = pattern.subn(right.strip(), updated_text)
                updated_text = new_text
                # Also update matching segments without losing timestamps
                for seg in rec.segments:
                    seg.text = pattern.sub(right.strip(), seg.text)
                term_edits.append(
                    TerminologyCorrection(
                        original_term=wrong.strip(),
                        corrected_term=right.strip(),
                        occurrences_replaced=count,
                    )
                )

        if request.corrected_language:
            norm_lang = request.corrected_language.strip().lower()
            LanguageCapabilityRegistry.get(norm_lang)
            rec.transcription_language = norm_lang
            rec.language_uncertain = False

        if request.apply_privacy_masking:
            spans = self.privacy_service.engine.scan_text(updated_text, language="en", min_confidence=0.45)
            if spans:
                # Reverse offset masking so indices never shift
                chars = updated_text
                for sp in sorted(spans, key=lambda s: s.start_offset, reverse=True):
                    chars = f"{chars[:sp.start_offset]}[{sp.entity_type}]{chars[sp.end_offset:]}"
                updated_text = chars
                rec.privacy.masked_applied = True
                rec.privacy.requires_user_review = False

        rec.corrected_text = updated_text
        rec.effective_text = updated_text
        rec.is_corrected = True
        rec.terminology_edits = term_edits
        rec.privacy = self._refresh_privacy_after_edit(updated_text, previous=rec.privacy)
        rec.correction_history.append(
            {
                "timestamp": utc_now().isoformat(),
                "edit_note": request.edit_note,
                "terminology_count": len(request.terminology_replacements),
                "language": rec.transcription_language,
            }
        )
        rec.updated_at = utc_now()
        self._save_record(rec)
        return rec

    def confirm_transcription(
        self,
        transcription_id: str,
        request: ConfirmTranscriptionRequest,
        *,
        current_user_id: str | None = None,
    ) -> TranscriptionRecord:
        """Confirm a transcription (with optional inline fixes and privacy approval) before LLM submission."""
        if (
            request.corrected_text is not None
            or request.terminology_replacements
            or request.confirmed_language
            or request.apply_privacy_masking
        ):
            rec = self.correct_transcription(
                transcription_id,
                CorrectTranscriptionRequest(
                    corrected_text=request.corrected_text,
                    terminology_replacements=request.terminology_replacements,
                    corrected_language=request.confirmed_language,
                    apply_privacy_masking=request.apply_privacy_masking,
                    edit_note="Confirmed with inline edit",
                ),
                current_user_id=current_user_id,
            )
        else:
            rec = self.get_transcription(transcription_id, current_user_id=current_user_id)

        if rec.privacy.requires_user_review and not request.approve_sensitive_transmission:
            raise ValidationError(
                "Transcription contains sensitive entities; mask them or set approve_sensitive_transmission=true.",
                code="transcription_privacy_review_required",
                details={"entity_types": rec.privacy.entity_types},
            )
        if request.approve_sensitive_transmission:
            rec.privacy.requires_user_review = False

        rec.status = TranscriptionStatus.CONFIRMED
        rec.updated_at = utc_now()
        self._save_record(rec)
        return rec

    def mark_submitted(
        self,
        transcription_id: str,
        *,
        conversation_id: str | None = None,
        document_id: str | None = None,
        current_user_id: str | None = None,
    ) -> TranscriptionRecord:
        """Update transcription status once delivered to the Learning Assistant."""
        rec = self.get_transcription(transcription_id, current_user_id=current_user_id)
        if conversation_id:
            rec.conversation_id = conversation_id
        if document_id:
            rec.document_id = document_id
        rec.status = TranscriptionStatus.SUBMITTED
        rec.updated_at = utc_now()
        self._save_record(rec)
        return rec

    def delete_transcription(
        self,
        transcription_id: str,
        *,
        delete_audio: bool = True,
        current_user_id: str | None = None,
    ) -> dict[str, object]:
        """Delete a transcription record (and optionally its audio) owned by the caller."""
        rec = self.get_transcription(transcription_id, current_user_id=current_user_id)
        deleted_audio = False
        if delete_audio and rec.audio_id:
            try:
                res = self.audio_storage.delete_audio(rec.audio_id, current_user_id=current_user_id)
                deleted_audio = bool(res.get("deleted"))
            except ResourceNotFoundError:
                deleted_audio = False
        with self.db.session_scope() as session:
            deleted = VoiceRepository(session).delete_transcription(rec.transcription_id)
        return {
            "transcription_id": transcription_id,
            "deleted": deleted,
            "audio_deleted": deleted_audio,
        }

    def list_transcriptions(
        self,
        *,
        current_user_id: str | None = None,
        limit: int = 50,
    ) -> list[TranscriptionRecord]:
        """List voice transcriptions belonging to the authenticated user."""
        with self.db.session_scope() as session:
            return VoiceRepository(session).list_transcriptions_for_user(
                user_id=current_user_id,
                limit=max(1, min(limit, 100)),
            )

    def _refresh_privacy_after_edit(
        self,
        text: str,
        *,
        previous: TranscriptionPrivacySummary,
    ) -> TranscriptionPrivacySummary:
        spans = self.privacy_service.engine.scan_text(text, language="en", min_confidence=0.45)
        entity_types = sorted({s.entity_type for s in spans})
        return TranscriptionPrivacySummary(
            scanned=True,
            has_sensitive_entities=len(spans) > 0,
            detection_count=len(spans),
            entity_types=entity_types,
            requires_user_review=(len(spans) > 0 and not previous.masked_applied),
            masked_applied=previous.masked_applied,
            warnings=previous.warnings,
        )

    def _save_record(self, rec: TranscriptionRecord) -> None:
        with self.db.session_scope() as session:
            ensure_legacy_owner_if_allowed(session, self.settings, rec.user_id)
            VoiceRepository(session).upsert_transcription(rec)
