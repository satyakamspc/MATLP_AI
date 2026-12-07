"""Orchestration pipeline for Module 8 Multilingual Voice Processing."""

from backend.schemas.voice import (
    AudioListResponse,
    AudioMetadata,
    ConfirmTranscriptionRequest,
    CorrectTranscriptionRequest,
    SubmitVoiceQuestionRequest,
    SynthesizeSpeechRequest,
    SynthesizeSpeechResponse,
    TranscribeRequest,
    TranscriptionListResponse,
    TranscriptionRecord,
    TranslateTranscriptionRequest,
    TranslateTranscriptionResponse,
    VoiceAssistantAction,
    VoiceInteractionMode,
    VoiceInteractionResult,
    VoiceJobListResponse,
    VoiceJobStatusResponse,
    VoiceLanguagesResponse,
    VoicesListResponse,
)
from backend.schemas.learning import LearningMode
from backend.services.voice.voice_service import VoiceService


class VoicePipeline:
    """Facade exposed to FastAPI voice routes, keeping route handlers thin."""

    def __init__(self, *, voice_service: VoiceService) -> None:
        self.voice_service = voice_service

    def get_supported_languages(self) -> VoiceLanguagesResponse:
        return self.voice_service.get_supported_languages()

    def list_available_voices(self, *, language: str | None = None, provider: str | None = None) -> VoicesListResponse:
        return self.voice_service.list_available_voices(language=language, provider=provider)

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
        return self.voice_service.upload_audio(
            filename=filename,
            content_type=content_type,
            data=data,
            user_id=user_id,
            document_id=document_id,
            conversation_id=conversation_id,
        )

    def transcribe_existing(
        self,
        request: TranscribeRequest,
        *,
        current_user_id: str | None = None,
    ) -> tuple[VoiceJobStatusResponse, TranscriptionRecord]:
        return self.voice_service.transcribe_existing(request, current_user_id=current_user_id)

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
        return self.voice_service.start_interaction(
            filename=filename,
            content_type=content_type,
            data=data,
            user_id=user_id,
            document_id=document_id,
            conversation_id=conversation_id,
            interaction_mode=interaction_mode,
            action=action,
            learning_mode=learning_mode,
            requested_language=requested_language,
            preferred_response_language=preferred_response_language,
            section_id=section_id,
            page_number=page_number,
            compare_concept_b=compare_concept_b,
            num_quiz_questions=num_quiz_questions,
            synthesize_audio=synthesize_audio,
            stt_provider=stt_provider,
            stt_mode=stt_mode,
            tts_provider=tts_provider,
            voice_id=voice_id,
            speech_rate=speech_rate,
            approve_sensitive_transmission=approve_sensitive_transmission,
            allow_external_provider=allow_external_provider,
        )

    def get_transcription(self, transcription_id: str, *, current_user_id: str | None = None) -> TranscriptionRecord:
        return self.voice_service.stt_service.get_transcription(transcription_id, current_user_id=current_user_id)

    def correct_transcription(
        self,
        transcription_id: str,
        request: CorrectTranscriptionRequest,
        *,
        current_user_id: str | None = None,
    ) -> TranscriptionRecord:
        return self.voice_service.stt_service.correct_transcription(
            transcription_id,
            request,
            current_user_id=current_user_id,
        )

    def confirm_transcription(
        self,
        transcription_id: str,
        request: ConfirmTranscriptionRequest,
        *,
        current_user_id: str | None = None,
    ) -> TranscriptionRecord:
        return self.voice_service.stt_service.confirm_transcription(
            transcription_id,
            request,
            current_user_id=current_user_id,
        )

    def submit_transcription(
        self,
        transcription_id: str,
        request: SubmitVoiceQuestionRequest,
        *,
        current_user_id: str | None = None,
    ) -> VoiceInteractionResult:
        return self.voice_service.submit_transcription(
            transcription_id,
            request,
            current_user_id=current_user_id,
        )

    def translate_transcription(
        self,
        transcription_id: str,
        request: TranslateTranscriptionRequest,
        *,
        current_user_id: str | None = None,
    ) -> TranslateTranscriptionResponse:
        return self.voice_service.translate_transcription(
            transcription_id,
            request,
            current_user_id=current_user_id,
        )

    def delete_transcription(
        self,
        transcription_id: str,
        *,
        delete_audio: bool = True,
        current_user_id: str | None = None,
    ) -> dict[str, object]:
        return self.voice_service.stt_service.delete_transcription(
            transcription_id,
            delete_audio=delete_audio,
            current_user_id=current_user_id,
        )

    def synthesize_response(
        self,
        request: SynthesizeSpeechRequest,
        *,
        current_user_id: str | None = None,
    ) -> SynthesizeSpeechResponse:
        return self.voice_service.synthesize_response(request, current_user_id=current_user_id)

    def get_audio_metadata(self, audio_id: str, *, current_user_id: str | None = None) -> AudioMetadata:
        return self.voice_service.audio_storage.get_metadata(audio_id, current_user_id=current_user_id)

    def download_audio(self, audio_id: str, *, current_user_id: str | None = None) -> tuple[AudioMetadata, bytes]:
        return self.voice_service.audio_storage.read_audio_bytes(audio_id, current_user_id=current_user_id)

    def delete_audio(self, audio_id: str, *, current_user_id: str | None = None) -> dict[str, object]:
        return self.voice_service.audio_storage.delete_audio(audio_id, current_user_id=current_user_id)

    def get_job(self, job_id: str, *, current_user_id: str | None = None) -> VoiceJobStatusResponse:
        return self.voice_service.job_service.get_job_view(job_id, current_user_id=current_user_id)

    def list_transcriptions(
        self,
        *,
        current_user_id: str | None = None,
        limit: int = 50,
    ) -> TranscriptionListResponse:
        items = self.voice_service.stt_service.list_transcriptions(
            current_user_id=current_user_id,
            limit=limit,
        )
        return TranscriptionListResponse(transcriptions=items, total=len(items))

    def list_audio(
        self,
        *,
        current_user_id: str | None = None,
        limit: int = 50,
    ) -> AudioListResponse:
        items = self.voice_service.audio_storage.list_audio_for_user(
            current_user_id=current_user_id,
            limit=limit,
        )
        return AudioListResponse(audio_assets=items, total=len(items))

    def list_jobs(
        self,
        *,
        current_user_id: str | None = None,
        limit: int = 50,
    ) -> VoiceJobListResponse:
        items = self.voice_service.job_service.list_jobs_for_user(
            current_user_id=current_user_id,
            limit=limit,
        )
        return VoiceJobListResponse(jobs=items, total=len(items))

    def cancel_job(self, job_id: str, *, current_user_id: str | None = None) -> VoiceJobStatusResponse:
        return self.voice_service.job_service.cancel_job(job_id, current_user_id=current_user_id)
