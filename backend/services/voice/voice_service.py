"""Central Module 8 VoiceService integrating STT, Transcription Review, Learning Assistant, and TTS."""

import re

from backend.core.config import Settings
from backend.core.exceptions import AuthorizationError, ValidationError
from backend.core.logging import get_logger
from backend.integrations.watsonx.config import WatsonxConfig
from backend.schemas.common import JobStatus
from backend.schemas.learning import (
    AssistantAnswerResponse,
    ChatMessage,
    CitationItem,
    CompareConceptsRequest,
    CreateConversationRequest,
    ExplainSelectionRequest,
    GenerateQuizRequest,
    LearningMode,
    QuizSet,
    SendMessageRequest,
    SummarizeSectionRequest,
)
from backend.schemas.voice import (
    AudioMetadata,
    ConfirmTranscriptionRequest,
    CorrectTranscriptionRequest,
    SubmitVoiceQuestionRequest,
    SynthesizeSpeechRequest,
    SynthesizeSpeechResponse,
    TranscribeRequest,
    TranscriptionRecord,
    TranslateTranscriptionRequest,
    TranslateTranscriptionResponse,
    TtsPlaybackStatus,
    VoiceAssistantAction,
    VoiceInteractionMode,
    VoiceInteractionResult,
    VoiceJobListResponse,
    VoiceJobStatusResponse,
    VoiceLanguagesResponse,
    VoiceProviderInfo,
    VoicesListResponse,
)
from backend.services.document_processing.service import DocumentProcessingService
from backend.services.learning_assistant.service import LearningAssistantService
from backend.services.translation.language_registry import LanguageCapabilityRegistry
from backend.services.translation.service import TranslationService
from backend.services.voice.audio_storage import VoiceAudioStorage
from backend.services.voice.audio_validation import AudioValidator
from backend.services.voice.language_detection import VoiceLanguageRegistry
from backend.services.voice.speech_to_text import SpeechToTextService
from backend.services.voice.text_to_speech import TextToSpeechService
from backend.services.voice.voice_job_service import VoiceJobService
from backend.storage.base import StorageBackend

logger = get_logger(__name__)

_LOCAL_STT_PROVIDERS = {"faster_whisper", "whisper", "local", "disabled"}
_LOCAL_TTS_PROVIDERS = {"macos_say", "piper", "local", "disabled"}
_COMPARE_SPLIT_RE = re.compile(
    r"^\s*(?:please\s+)?(?:compare|contrast|difference\s+between)\s+(.+?)\s+(?:and|vs\.?|versus|with)\s+(.+?)[?.!]*$",
    re.IGNORECASE,
)


class VoiceService:
    """Orchestrates explicit voice capture -> STT -> review -> Phase 4 Learning Assistant -> TTS."""

    def __init__(
        self,
        *,
        settings: Settings,
        storage: StorageBackend,
        document_service: DocumentProcessingService,
        learning_service: LearningAssistantService,
        audio_storage: VoiceAudioStorage,
        stt_service: SpeechToTextService,
        tts_service: TextToSpeechService,
        job_service: VoiceJobService,
        translation_service: TranslationService | None = None,
    ) -> None:
        self.settings = settings
        self.storage = storage
        self.document_service = document_service
        self.learning_service = learning_service
        self.audio_storage = audio_storage
        self.stt_service = stt_service
        self.tts_service = tts_service
        self.job_service = job_service
        self.translation_service = translation_service
        self.audio_validator = AudioValidator(
            max_size_bytes=settings.audio_max_size_bytes,
            max_duration_seconds=settings.audio_max_duration_seconds,
        )

    def _build_stt_provider_infos(self) -> list[VoiceProviderInfo]:
        infos: list[VoiceProviderInfo] = []
        primary_id = self.stt_service.provider_name.lower()
        display_names = {"sarvam": "Sarvam AI", "groq": "Groq Whisper"}
        for pid, prov in self.stt_service.stt_providers.items():
            avail = bool(getattr(prov, "is_available", lambda: True)())
            langs_fn = getattr(prov, "supported_languages", None)
            modes_fn = getattr(prov, "supported_modes", None)
            langs = list(langs_fn()) if callable(langs_fn) else [c.code for c in LanguageCapabilityRegistry.list_languages()]
            modes = list(modes_fn()) if callable(modes_fn) else ["transcribe"]
            infos.append(
                VoiceProviderInfo(
                    provider_id=pid,
                    display_name=display_names.get(pid, pid),
                    role="primary" if pid == primary_id else "fallback",
                    model_id=str(getattr(prov, "model_id", "unknown")),
                    configured=avail,
                    supported_languages=langs,
                    supported_modes=modes,
                    notes=(
                        ["Supports original-language transcription, auto language detection, translate, verbatim, translit, and codemix modes (<=30s REST / auto WAV chunking)."]
                        if pid == "sarvam"
                        else (["Supports multilingual transcription and explicit audio-to-English translation."] if pid == "groq" else [])
                    ),
                )
            )
        return infos

    def _build_tts_provider_infos(self) -> list[VoiceProviderInfo]:
        infos: list[VoiceProviderInfo] = []
        primary_id = self.tts_service.provider_name.lower()
        display_names = {"sarvam": "Sarvam Bulbul", "elevenlabs": "ElevenLabs"}
        for pid, prov in self.tts_service.tts_providers.items():
            avail = bool(getattr(prov, "is_available", lambda: True)())
            langs_fn = getattr(prov, "supported_languages", None)
            if callable(langs_fn):
                langs = list(langs_fn())
            else:
                voices_fn = getattr(prov, "list_voices", None)
                langs = sorted({v.language_code.lower() for v in (voices_fn() if callable(voices_fn) else [])})
            quota_fn = getattr(prov, "get_quota_info", None)
            quota = quota_fn() if callable(quota_fn) and avail else None
            infos.append(
                VoiceProviderInfo(
                    provider_id=pid,
                    display_name=display_names.get(pid, pid),
                    role="primary" if pid == primary_id else "fallback",
                    model_id=str(getattr(prov, "model_id", "unknown")),
                    configured=avail,
                    supported_languages=langs,
                    quota=quota,
                    notes=(
                        ["Supports 11 Indian languages + English (`od-IN` for Odia); max 2,500 chars per request."]
                        if pid == "sarvam"
                        else (["Supports multilingual voices (90+ languages); verifies selected voice against requested language."] if pid == "elevenlabs" else [])
                    ),
                )
            )
        return infos

    def get_supported_languages(self) -> VoiceLanguagesResponse:
        granite_ok = WatsonxConfig.from_settings(self.settings).is_configured()
        stt_infos = self._build_stt_provider_infos()
        tts_infos = self._build_tts_provider_infos()
        return VoiceLanguageRegistry.build_capabilities(
            stt_provider_name=self.stt_service.provider_name,
            stt_model=self.stt_service.model_id,
            stt_available=any(p.configured for p in stt_infos) if stt_infos else self.stt_service.is_available(),
            stt_model_cached=self.stt_service.is_model_cached(),
            stt_chunk_seconds=self.settings.stt_chunk_seconds,
            stt_timeout_seconds=self.settings.stt_timeout_seconds,
            stt_allow_model_download=self.settings.stt_allow_model_download,
            tts_provider_name=self.tts_service.provider_name,
            tts_available=any(p.configured for p in tts_infos) if tts_infos else self.tts_service.is_available(),
            installed_voices=self.tts_service.list_voices(),
            stt_providers=stt_infos,
            tts_providers=tts_infos,
            audio_retention_enabled=self.settings.audio_retention_enabled,
            granite_configured=granite_ok,
        )

    def list_available_voices(self, *, language: str | None = None, provider: str | None = None) -> VoicesListResponse:
        target = self.tts_service.resolve_provider(provider)
        target_name = str(getattr(target, "provider_name", self.tts_service.provider_name))
        target_avail = bool(getattr(target, "is_available", lambda: True)())
        voices = self.tts_service.list_voices(language=language, provider=provider)
        quota_fn = getattr(target, "get_quota_info", None)
        quota = quota_fn() if callable(quota_fn) and target_avail else None
        return VoicesListResponse(
            provider=target_name,
            provider_available=target_avail,
            voices=voices,
            total=len(voices),
            quota=quota,
        )

    def upload_audio(
        self,
        *,
        filename: str | None,
        content_type: str | None,
        data: bytes,
        user_id: str | None = None,
        document_id: str | None = None,
        conversation_id: str | None = None,
    ) -> AudioMetadata:
        self._authorize_document_or_conversation(
            document_id=document_id,
            conversation_id=conversation_id,
            current_user_id=user_id,
        )
        validated = self.audio_validator.validate(filename=filename, content_type=content_type, data=data)
        return self.audio_storage.save_audio(
            validated=validated,
            audio_bytes=data,
            role="user_input",
            user_id=user_id,
            document_id=document_id,
            conversation_id=conversation_id,
            retain=True,
        )

    def transcribe_existing(
        self,
        request: TranscribeRequest,
        *,
        current_user_id: str | None = None,
    ) -> tuple[VoiceJobStatusResponse, TranscriptionRecord]:
        stt_prov = self.stt_service.resolve_provider(request.stt_provider)
        self._enforce_external_speech_policy(
            stt_provider=stt_prov,
            explicit_consent=request.allow_external_provider,
        )
        self._authorize_document_or_conversation(
            document_id=request.document_id,
            conversation_id=request.conversation_id,
            current_user_id=current_user_id,
        )
        stt_name = str(getattr(stt_prov, "provider_name", self.stt_service.provider_name))
        stt_model = str(getattr(stt_prov, "model_id", self.stt_service.model_id))
        job = self.job_service.create_job(
            user_id=current_user_id,
            document_id=request.document_id,
            conversation_id=request.conversation_id,
            stage="transcribing",
            stt_provider=stt_name,
            stt_model=stt_model,
            tts_provider=self.tts_service.provider_name,
        )
        self.job_service.transition(
            job.job_id,
            status=JobStatus.TRANSCRIBING,
            stage="transcribing",
            progress_percent=30,
            metadata_updates={"audio_asset_id": request.audio_id},
        )
        try:
            rec = self.stt_service.transcribe_existing_audio(
                audio_id=request.audio_id,
                user_id=current_user_id,
                document_id=request.document_id,
                conversation_id=request.conversation_id,
                requested_language=request.requested_language,
                preferred_response_language=request.preferred_response_language,
                confirm_before_submit=request.confirm_before_submit,
                chunk_seconds=request.chunk_seconds,
                stt_provider_name=request.stt_provider,
                stt_mode=request.stt_mode,
            )
            rec.job_id = job.job_id
            self.stt_service._save_record(rec)
            if not self.settings.audio_retention_enabled:
                self.audio_storage.purge_binary_keep_metadata(request.audio_id, current_user_id=current_user_id)
            next_status = (
                JobStatus.AWAITING_CONFIRMATION
                if rec.status.value == "awaiting_confirmation"
                else (JobStatus.COMPLETED_WITH_WARNINGS if rec.warnings else JobStatus.COMPLETED)
            )
            next_stage = "awaiting_confirmation" if next_status == JobStatus.AWAITING_CONFIRMATION else "transcribed"
            next_pct = 55 if next_status == JobStatus.AWAITING_CONFIRMATION else 100
            updated = self.job_service.transition(
                job.job_id,
                status=next_status,
                stage=next_stage,
                progress_percent=next_pct,
                document_id=rec.document_id,
                conversation_id=rec.conversation_id,
                metadata_updates={
                    "audio_asset_id": rec.audio_id,
                    "transcription_id": rec.transcription_id,
                    "warnings": list(rec.warnings),
                },
            )
            return self.job_service.to_response(updated), rec
        except Exception as exc:
            self.job_service.transition(
                job.job_id,
                status=JobStatus.FAILED,
                stage="transcribing_failed",
                progress_percent=100,
                error_message=str(exc),
            )
            raise

    def start_interaction(
        self,
        *,
        filename: str | None,
        content_type: str | None,
        data: bytes,
        user_id: str | None = None,
        document_id: str | None = None,
        conversation_id: str | None = None,
        interaction_mode: VoiceInteractionMode = VoiceInteractionMode.CONFIRM_BEFORE_SUBMIT,
        action: VoiceAssistantAction = VoiceAssistantAction.ASK_QUESTION,
        learning_mode: LearningMode | None = None,
        requested_language: str | None = None,
        preferred_response_language: str | None = None,
        section_id: str | None = None,
        page_number: int | None = None,
        compare_concept_b: str | None = None,
        num_quiz_questions: int = 3,
        synthesize_audio: bool = True,
        stt_provider: str | None = None,
        stt_mode: str = "transcribe",
        tts_provider: str | None = None,
        voice_id: str | None = None,
        speech_rate: float = 1.0,
        approve_sensitive_transmission: bool = False,
        allow_external_provider: bool = False,
    ) -> VoiceInteractionResult:
        """Execute explicit voice upload -> validate -> STT -> optional confirm or direct Learning Assistant + TTS."""
        if interaction_mode == VoiceInteractionMode.HANDS_FREE_STANDBY:
            raise ValidationError(
                "Always-on microphone listening is disabled in Phase 6; initiate turns via push_to_talk, confirm_before_submit, direct_question, or follow_up.",
                code="hands_free_requires_explicit_activation",
            )
        stt_prov = self.stt_service.resolve_provider(stt_provider)
        tts_prov = self.tts_service.resolve_provider(tts_provider) if synthesize_audio else None
        self._enforce_external_speech_policy(
            stt_provider=stt_prov,
            tts_provider=tts_prov,
            explicit_consent=allow_external_provider,
        )
        self._authorize_document_or_conversation(
            document_id=document_id,
            conversation_id=conversation_id,
            current_user_id=user_id,
        )

        stt_name = str(getattr(stt_prov, "provider_name", self.stt_service.provider_name))
        stt_model = str(getattr(stt_prov, "model_id", self.stt_service.model_id))
        tts_name = str(getattr(tts_prov, "provider_name", self.tts_service.provider_name)) if tts_prov else self.tts_service.provider_name

        job = self.job_service.create_job(
            user_id=user_id,
            document_id=document_id,
            conversation_id=conversation_id,
            stage="validating_audio",
            stt_provider=stt_name,
            stt_model=stt_model,
            tts_provider=tts_name,
        )

        audio_id: str | None = None
        try:
            self.job_service.transition(
                job.job_id,
                status=JobStatus.TRANSCRIBING,
                stage="transcribing",
                progress_percent=25,
            )
            confirm_required = interaction_mode in {
                VoiceInteractionMode.PUSH_TO_TALK,
                VoiceInteractionMode.CONFIRM_BEFORE_SUBMIT,
            }
            rec, _, audio_id = self.stt_service.transcribe_audio_bytes(
                filename=filename,
                content_type=content_type,
                data=data,
                user_id=user_id,
                document_id=document_id,
                conversation_id=conversation_id,
                requested_language=requested_language,
                preferred_response_language=preferred_response_language,
                confirm_before_submit=confirm_required,
                retain_audio=self.settings.audio_retention_enabled,
                stt_provider_name=stt_provider,
                stt_mode=stt_mode,
            )
            rec.job_id = job.job_id
            self.stt_service._save_record(rec)
        except Exception as exc:
            self.job_service.transition(
                job.job_id,
                status=JobStatus.FAILED,
                stage="stt_failed",
                progress_percent=100,
                error_message=str(exc),
                metadata_updates={"audio_asset_id": audio_id},
            )
            raise

        # Privacy & uncertain language always pause for user confirmation even in direct mode
        must_pause = (
            interaction_mode in {VoiceInteractionMode.PUSH_TO_TALK, VoiceInteractionMode.CONFIRM_BEFORE_SUBMIT}
            or (rec.privacy.requires_user_review and not approve_sensitive_transmission)
        )
        if must_pause:
            paused = self.job_service.transition(
                job.job_id,
                status=JobStatus.AWAITING_CONFIRMATION,
                stage="awaiting_confirmation",
                progress_percent=50,
                document_id=rec.document_id,
                conversation_id=rec.conversation_id,
                metadata_updates={
                    "audio_asset_id": rec.audio_id,
                    "transcription_id": rec.transcription_id,
                    "warnings": list(rec.warnings),
                },
            )
            return VoiceInteractionResult(
                job_id=paused.job_id,
                job_status=paused.status,
                interaction_mode=interaction_mode,
                requires_confirmation=True,
                transcription=rec,
                conversation_id=rec.conversation_id,
                document_id=rec.document_id,
                learning_mode=learning_mode,
                warnings=list(rec.warnings),
            )

        submit_req = SubmitVoiceQuestionRequest(
            document_id=document_id,
            conversation_id=conversation_id,
            action=action,
            learning_mode=learning_mode,
            preferred_response_language=preferred_response_language,
            section_id=section_id,
            page_number=page_number,
            compare_concept_b=compare_concept_b,
            num_quiz_questions=num_quiz_questions,
            synthesize_audio=synthesize_audio,
            voice_id=voice_id,
            speech_rate=speech_rate,
            approve_sensitive_transmission=approve_sensitive_transmission,
        )
        return self.submit_transcription(
            rec.transcription_id,
            submit_req,
            current_user_id=user_id,
            interaction_mode=interaction_mode,
            existing_job_id=job.job_id,
        )

    def submit_transcription(
        self,
        transcription_id: str,
        request: SubmitVoiceQuestionRequest,
        *,
        current_user_id: str | None = None,
        interaction_mode: VoiceInteractionMode = VoiceInteractionMode.CONFIRM_BEFORE_SUBMIT,
        existing_job_id: str | None = None,
    ) -> VoiceInteractionResult:
        """Send confirmed transcription to Phase 4 Learning Assistant and optionally synthesize TTS."""
        rec = self.stt_service.get_transcription(transcription_id, current_user_id=current_user_id)
        if rec.privacy.requires_user_review and not request.approve_sensitive_transmission:
            raise ValidationError(
                "Transcription contains unreviewed sensitive entities; edit/mask or approve before LLM transmission.",
                code="transcription_privacy_review_required",
                details={"entity_types": rec.privacy.entity_types},
            )

        doc_id = request.document_id or rec.document_id
        conv_id = request.conversation_id or rec.conversation_id
        if not doc_id and not conv_id:
            raise ValidationError(
                "Please select an academic document or active conversation before submitting a voice question.",
                code="missing_document_or_conversation",
            )

        conv = None
        if conv_id:
            conv = self.learning_service.get_conversation(conv_id, current_user_id=current_user_id)
            doc_id = doc_id or conv.document_id
            if doc_id != conv.document_id and doc_id not in conv.document_ids:
                raise ValidationError(
                    "Selected document does not belong to the specified conversation.",
                    code="document_conversation_mismatch",
                )
        elif doc_id:
            self._load_authorized_document(doc_id, current_user_id=current_user_id)

        job_obj = (
            self.job_service.get_job(existing_job_id, current_user_id=current_user_id)
            if existing_job_id
            else self.job_service.find_job_by_transcription(transcription_id, current_user_id=current_user_id)
        )
        if job_obj is None:
            job_obj = self.job_service.create_job(
                user_id=current_user_id,
                document_id=doc_id,
                conversation_id=conv_id,
                stage="generating_answer",
                stt_provider=rec.stt_provider,
                stt_model=rec.model_id,
                tts_provider=self.tts_service.provider_name,
            )

        self.job_service.transition(
            job_obj.job_id,
            status=JobStatus.GENERATING_ANSWER,
            stage="generating_answer",
            progress_percent=65,
            document_id=doc_id,
            conversation_id=conv_id,
            metadata_updates={
                "audio_asset_id": rec.audio_id,
                "transcription_id": rec.transcription_id,
            },
        )

        ans_lang = (
            (request.preferred_response_language or rec.preferred_response_language)
            or (conv.preferred_answer_language if conv else None)
            or rec.transcription_language
        ).strip().lower()
        LanguageCapabilityRegistry.get(ans_lang)

        question_text = rec.effective_text.strip()
        assistant_msg: ChatMessage | None = None
        assistant_resp: AssistantAnswerResponse | None = None
        quiz_obj: QuizSet | None = None
        citations: list[CitationItem] = []
        answer_text_for_tts = ""
        resolved_mode = request.learning_mode or (conv.learning_mode if conv else LearningMode.EXPLAIN)
        warnings = list(rec.warnings)

        try:
            if request.action in {VoiceAssistantAction.ASK_QUESTION, VoiceAssistantAction.WORKED_EXAMPLE}:
                if conv is None:
                    assert doc_id is not None
                    conv = self.learning_service.create_conversation(
                        CreateConversationRequest(
                            document_id=doc_id,
                            learning_mode=(
                                LearningMode.WORKED_EXAMPLE
                                if request.action == VoiceAssistantAction.WORKED_EXAMPLE
                                else resolved_mode
                            ),
                            preferred_answer_language=ans_lang,
                        ),
                        current_user_id=current_user_id,
                    )
                    conv_id = conv.conversation_id
                send_mode = (
                    LearningMode.WORKED_EXAMPLE
                    if request.action == VoiceAssistantAction.WORKED_EXAMPLE
                    else request.learning_mode
                )
                assistant_msg = self.learning_service.send_message(
                    conv.conversation_id,
                    SendMessageRequest(
                        question=question_text,
                        learning_mode=send_mode,
                        question_language=rec.transcription_language,
                        answer_language=ans_lang,
                        section_id=request.section_id,
                        subject=request.subject,
                        top_k=request.top_k,
                        include_external_resources=request.include_external_resources,
                    ),
                    current_user_id=current_user_id,
                )
                resolved_mode = assistant_msg.learning_mode
                citations = list(assistant_msg.citations)
                answer_text_for_tts = assistant_msg.content
                warnings.extend(assistant_msg.limitations)
            elif request.action == VoiceAssistantAction.EXPLAIN_CONCEPT:
                assert doc_id is not None
                assistant_resp = self.learning_service.explain_selection(
                    doc_id,
                    ExplainSelectionRequest(
                        selected_text=question_text,
                        mode=resolved_mode,
                        answer_language=ans_lang,
                        subject=request.subject,
                    ),
                    current_user_id=current_user_id,
                )
                citations = list(assistant_resp.citations)
                answer_text_for_tts = assistant_resp.answer
                warnings.extend(assistant_resp.limitations)
            elif request.action == VoiceAssistantAction.CHAPTER_SUMMARY:
                assert doc_id is not None
                assistant_resp = self.learning_service.summarize_section(
                    doc_id,
                    SummarizeSectionRequest(
                        section_id=request.section_id,
                        page_number=request.page_number,
                        answer_language=ans_lang,
                        subject=request.subject,
                    ),
                    current_user_id=current_user_id,
                )
                resolved_mode = LearningMode.CHAPTER_SUMMARY
                citations = list(assistant_resp.citations)
                answer_text_for_tts = assistant_resp.answer
                warnings.extend(assistant_resp.limitations)
            elif request.action == VoiceAssistantAction.COMPARE_CONCEPTS:
                assert doc_id is not None
                concept_a, concept_b = self._extract_comparison_pair(question_text, request.compare_concept_b)
                assistant_resp = self.learning_service.compare_concepts(
                    doc_id,
                    CompareConceptsRequest(
                        concept_a=concept_a,
                        concept_b=concept_b,
                        answer_language=ans_lang,
                        subject=request.subject,
                    ),
                    current_user_id=current_user_id,
                )
                resolved_mode = LearningMode.COMPARE
                citations = list(assistant_resp.citations)
                answer_text_for_tts = assistant_resp.answer
                warnings.extend(assistant_resp.limitations)
            elif request.action == VoiceAssistantAction.GENERATE_QUIZ:
                assert doc_id is not None
                quiz_obj = self.learning_service.generate_quiz(
                    doc_id,
                    GenerateQuizRequest(
                        section_id=request.section_id,
                        topic=question_text,
                        num_quiz_questions=request.num_quiz_questions,  # type: ignore[call-arg]
                        answer_language=ans_lang,
                        subject=request.subject,
                    )
                    if False
                    else GenerateQuizRequest(
                        section_id=request.section_id,
                        topic=question_text,
                        num_questions=request.num_quiz_questions,
                        answer_language=ans_lang,
                        subject=request.subject,
                    ),
                    current_user_id=current_user_id,
                )
                resolved_mode = LearningMode.QUIZ
                for q in quiz_obj.questions:
                    citations.extend(q.citations)
                answer_text_for_tts = f"Generated {len(quiz_obj.questions)} practice questions. " + " ".join(
                    f"Question {i}: {q.prompt}" for i, q in enumerate(quiz_obj.questions, start=1)
                )
        except Exception as exc:
            self.job_service.transition(
                job_obj.job_id,
                status=JobStatus.FAILED,
                stage="learning_assistant_failed",
                progress_percent=100,
                error_message=str(exc),
            )
            raise

        rec = self.stt_service.mark_submitted(
            rec.transcription_id,
            conversation_id=conv_id,
            document_id=doc_id,
            current_user_id=current_user_id,
        )

        tts_resp: SynthesizeSpeechResponse | None = None
        tts_audio_id: str | None = None
        if request.synthesize_audio and answer_text_for_tts.strip():
            self.job_service.transition(
                job_obj.job_id,
                status=JobStatus.SYNTHESIZING_AUDIO,
                stage="synthesizing_audio",
                progress_percent=85,
                document_id=doc_id,
                conversation_id=conv_id,
            )
            tts_resp = self.tts_service.synthesize(
                text=answer_text_for_tts,
                language=ans_lang,
                user_id=current_user_id,
                document_id=doc_id,
                conversation_id=conv_id,
                provider_name=request.tts_provider,
                voice_id=request.voice_id,
                speech_rate=request.speech_rate,
                output_format=request.tts_output_format,
                normalize_academic_text=True,
                strict=False,
            )
            if tts_resp.audio:
                tts_audio_id = tts_resp.audio.audio_id
            warnings.extend(tts_resp.warnings)
        elif not request.synthesize_audio:
            tts_resp = SynthesizeSpeechResponse(
                tts_status=TtsPlaybackStatus.SKIPPED,
                language=ans_lang,
                provider=self.tts_service.provider_name,
            )

        dedup_warnings = list(dict.fromkeys(warnings))
        final_status = JobStatus.COMPLETED_WITH_WARNINGS if dedup_warnings else JobStatus.COMPLETED
        finished_job = self.job_service.transition(
            job_obj.job_id,
            status=final_status,
            stage="completed",
            progress_percent=100,
            document_id=doc_id,
            conversation_id=conv_id,
            metadata_updates={
                "audio_asset_id": rec.audio_id,
                "transcription_id": rec.transcription_id,
                "tts_audio_id": tts_audio_id,
                "warnings": dedup_warnings,
            },
        )
        return VoiceInteractionResult(
            job_id=finished_job.job_id,
            job_status=finished_job.status,
            interaction_mode=interaction_mode,
            requires_confirmation=False,
            transcription=rec,
            conversation_id=conv_id,
            document_id=doc_id,
            learning_mode=resolved_mode,
            assistant_message=assistant_msg,
            assistant_response=assistant_resp,
            quiz=quiz_obj,
            citations=citations,
            tts=tts_resp,
            warnings=dedup_warnings,
        )

    def translate_transcription(
        self,
        transcription_id: str,
        request: TranslateTranscriptionRequest,
        *,
        current_user_id: str | None = None,
    ) -> TranslateTranscriptionResponse:
        """Translate a reviewed/confirmed voice transcript via the existing TranslationService."""
        if self.translation_service is None:
            raise ValidationError(
                "Translation service is unavailable in the current voice configuration.",
                code="translation_service_unavailable",
            )
        if (
            request.corrected_text is not None
            or request.apply_privacy_masking
            or request.approve_sensitive_transmission
        ):
            rec = self.stt_service.confirm_transcription(
                transcription_id,
                ConfirmTranscriptionRequest(
                    corrected_text=request.corrected_text,
                    confirmed_language=request.source_language,
                    approve_sensitive_transmission=request.approve_sensitive_transmission,
                    apply_privacy_masking=request.apply_privacy_masking,
                ),
                current_user_id=current_user_id,
            )
        else:
            rec = self.stt_service.get_transcription(transcription_id, current_user_id=current_user_id)

        if rec.privacy.requires_user_review and not request.approve_sensitive_transmission:
            raise ValidationError(
                "Transcription contains sensitive entities; mask them or approve transmission before translating.",
                code="transcription_privacy_review_required",
                details={"entity_types": rec.privacy.entity_types},
            )

        src_lang = (request.source_language or rec.transcription_language or "auto").strip().lower()
        res = self.translation_service.translate_text(
            text=rec.effective_text,
            source_language=src_lang,
            target_language=request.target_language,
            subject=request.subject,
            tone=request.tone,
            use_glossary=request.use_glossary,
            provider=request.provider,
            current_user_id=current_user_id,
        )
        return TranslateTranscriptionResponse(
            transcription=rec,
            source_language=res["source_language"],
            target_language=res["target_language"],
            original_text=res["original_text"],
            translated_text=res["translated_text"],
            model_id=res["model_id"],
            provider=res.get("provider"),
            fallback_triggered=bool(res.get("fallback_triggered", False)),
            fallback_reason=res.get("fallback_reason"),
            needs_review=bool(res["needs_review"]),
            issues=list(res["issues"]),
            warnings=list(rec.warnings),
        )

    def synthesize_response(
        self,
        request: SynthesizeSpeechRequest,
        *,
        current_user_id: str | None = None,
    ) -> SynthesizeSpeechResponse:
        """Synthesize spoken audio for an existing Learning Assistant message or custom academic text."""
        tts_prov = self.tts_service.resolve_provider(request.tts_provider)
        self._enforce_external_speech_policy(
            tts_provider=tts_prov,
            explicit_consent=request.allow_external_provider,
        )
        text_to_speak = (request.text or "").strip()
        lang = request.language.strip().lower()
        doc_id: str | None = None

        if request.conversation_id and request.message_id:
            conv = self.learning_service.get_conversation(request.conversation_id, current_user_id=current_user_id)
            doc_id = conv.document_id
            msg = next((m for m in conv.messages if m.message_id == request.message_id), None)
            if msg is None:
                raise ValidationError(
                    f"Message '{request.message_id}' not found in conversation '{request.conversation_id}'.",
                    code="message_not_found",
                )
            text_to_speak = text_to_speak or msg.content
            lang = msg.answer_language or lang
        elif request.conversation_id:
            conv = self.learning_service.get_conversation(request.conversation_id, current_user_id=current_user_id)
            doc_id = conv.document_id

        if not text_to_speak:
            raise ValidationError(
                "Provide either `text` or (`conversation_id` + `message_id`) to synthesize speech.",
                code="missing_tts_input",
            )

        return self.tts_service.synthesize(
            text=text_to_speak,
            language=lang,
            user_id=current_user_id,
            document_id=doc_id,
            conversation_id=request.conversation_id,
            provider_name=request.tts_provider,
            voice_id=request.voice_id,
            speech_rate=request.speech_rate,
            output_format=request.output_format,
            normalize_academic_text=request.normalize_academic_text,
            strict=True,
        )

    def _authorize_document_or_conversation(
        self,
        *,
        document_id: str | None,
        conversation_id: str | None,
        current_user_id: str | None,
    ) -> None:
        if document_id:
            self._load_authorized_document(document_id, current_user_id=current_user_id)
        if conversation_id:
            self.learning_service.get_conversation(conversation_id, current_user_id=current_user_id)

    def _load_authorized_document(self, document_id: str, *, current_user_id: str | None) -> None:
        doc = self.document_service.get_document(document_id)
        if doc.owner_id and current_user_id != doc.owner_id:
            raise AuthorizationError("Not authorized to access this document.")

    def _enforce_external_speech_policy(
        self,
        *,
        stt_provider: object | None = None,
        tts_provider: object | None = None,
        explicit_consent: bool = False,
    ) -> None:
        if self.settings.allow_external_speech_providers or explicit_consent:
            return
        if stt_provider is not None:
            stt_p = str(getattr(stt_provider, "provider_name", self.stt_service.provider_name)).lower()
            is_local = getattr(stt_provider, "is_local", stt_p not in {"sarvam", "groq", "elevenlabs"})
            if stt_p not in _LOCAL_STT_PROVIDERS and not is_local:
                raise AuthorizationError(
                    "External STT provider usage requires explicit user confirmation (`allow_external_provider=true`) or `MATLP_ALLOW_EXTERNAL_SPEECH_PROVIDERS=true`."
                )
        if tts_provider is not None:
            tts_p = str(getattr(tts_provider, "provider_name", self.tts_service.provider_name)).lower()
            is_local = getattr(tts_provider, "is_local", tts_p not in {"sarvam", "groq", "elevenlabs"})
            if tts_p not in _LOCAL_TTS_PROVIDERS and not is_local:
                raise AuthorizationError(
                    "External TTS provider usage requires explicit user confirmation (`allow_external_provider=true`) or `MATLP_ALLOW_EXTERNAL_SPEECH_PROVIDERS=true`."
                )

    @staticmethod
    def _extract_comparison_pair(question_text: str, explicit_b: str | None) -> tuple[str, str]:
        if explicit_b and explicit_b.strip():
            return question_text.strip(), explicit_b.strip()
        m = _COMPARE_SPLIT_RE.match(question_text)
        if m:
            return m.group(1).strip(), m.group(2).strip()
        raise ValidationError(
            "Comparison requires two concepts (for example, 'Compare entropy and enthalpy' or provide compare_concept_b).",
            code="comparison_concepts_required",
        )
