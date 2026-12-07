"""Module 8 REST API endpoints for Voice Processing, STT Correction, Learning Assistant Integration, and TTS."""

from fastapi import APIRouter, Depends, File, Form, Query, Response, UploadFile, status

from backend.api.dependencies import get_current_user_id, get_voice_pipeline, rate_limit_voice_dep
from backend.core.security_middleware import validate_identifier
from backend.orchestration.voice_pipeline import VoicePipeline
from backend.schemas.learning import LearningMode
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

router = APIRouter(prefix="/api/v1/voice", tags=["voice"])


@router.get("/languages", response_model=VoiceLanguagesResponse)
def get_supported_voice_languages(
    pipeline: VoicePipeline = Depends(get_voice_pipeline),
) -> VoiceLanguagesResponse:
    """List STT and TTS support capabilities, voices, and limitations per language."""
    return pipeline.get_supported_languages()


@router.get("/voices", response_model=VoicesListResponse)
def list_available_voices(
    language: str | None = Query(default=None),
    provider: str | None = Query(default=None),
    pipeline: VoicePipeline = Depends(get_voice_pipeline),
) -> VoicesListResponse:
    """List available TTS voices (optionally filtered by ISO language code and TTS provider)."""
    return pipeline.list_available_voices(language=language, provider=provider)


@router.post("/audio/upload", response_model=AudioMetadata, status_code=status.HTTP_201_CREATED)
async def upload_voice_audio(
    file: UploadFile = File(...),
    document_id: str | None = Form(default=None),
    conversation_id: str | None = Form(default=None),
    user_id: str | None = Depends(get_current_user_id),
    pipeline: VoicePipeline = Depends(get_voice_pipeline),
) -> AudioMetadata:
    """Validate and upload a spoken audio recording for transcription."""
    data = await file.read()
    return pipeline.upload_audio(
        filename=file.filename,
        content_type=file.content_type,
        data=data,
        user_id=user_id,
        document_id=document_id,
        conversation_id=conversation_id,
    )


@router.post(
    "/transcribe",
    response_model=TranscriptionRecord,
    dependencies=[Depends(rate_limit_voice_dep)],
)
def transcribe_audio(
    request: TranscribeRequest,
    user_id: str | None = Depends(get_current_user_id),
    pipeline: VoicePipeline = Depends(get_voice_pipeline),
) -> TranscriptionRecord:
    """Transcribe a previously uploaded audio asset and return transcript + job link."""
    _, record = pipeline.transcribe_existing(request, current_user_id=user_id)
    return record


@router.post(
    "/interact",
    response_model=VoiceInteractionResult,
    dependencies=[Depends(rate_limit_voice_dep)],
)
async def start_voice_interaction(
    file: UploadFile = File(...),
    document_id: str | None = Form(default=None),
    conversation_id: str | None = Form(default=None),
    interaction_mode: VoiceInteractionMode = Form(default=VoiceInteractionMode.CONFIRM_BEFORE_SUBMIT),
    action: VoiceAssistantAction = Form(default=VoiceAssistantAction.ASK_QUESTION),
    learning_mode: LearningMode | None = Form(default=None),
    requested_language: str | None = Form(default=None),
    preferred_response_language: str | None = Form(default=None),
    section_id: str | None = Form(default=None),
    page_number: int | None = Form(default=None),
    compare_concept_b: str | None = Form(default=None),
    num_quiz_questions: int = Form(default=3),
    synthesize_audio: bool = Form(default=True),
    stt_provider: str | None = Form(default=None),
    stt_mode: str = Form(default="transcribe"),
    tts_provider: str | None = Form(default=None),
    voice_id: str | None = Form(default=None),
    speech_rate: float = Form(default=1.0),
    approve_sensitive_transmission: bool = Form(default=False),
    allow_external_provider: bool = Form(default=False),
    user_id: str | None = Depends(get_current_user_id),
    pipeline: VoicePipeline = Depends(get_voice_pipeline),
) -> VoiceInteractionResult:
    """Upload audio, transcribe speech, and pause for review or submit directly to the Learning Assistant."""
    data = await file.read()
    return pipeline.start_interaction(
        filename=file.filename,
        content_type=file.content_type,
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


@router.get("/transcriptions", response_model=TranscriptionListResponse)
def list_transcriptions(
    limit: int = Query(default=50, ge=1, le=100),
    user_id: str | None = Depends(get_current_user_id),
    pipeline: VoicePipeline = Depends(get_voice_pipeline),
) -> TranscriptionListResponse:
    """List voice transcriptions owned by the current user."""
    return pipeline.list_transcriptions(current_user_id=user_id, limit=limit)


@router.get("/transcriptions/{transcription_id}", response_model=TranscriptionRecord)
def get_transcription(
    transcription_id: str,
    user_id: str | None = Depends(get_current_user_id),
    pipeline: VoicePipeline = Depends(get_voice_pipeline),
) -> TranscriptionRecord:
    """Retrieve a transcription record owned by the current user."""
    tr_id = validate_identifier(transcription_id, field_name="transcription_id")
    return pipeline.get_transcription(tr_id, current_user_id=user_id)


@router.patch("/transcriptions/{transcription_id}", response_model=TranscriptionRecord)
def edit_transcription(
    transcription_id: str,
    request: CorrectTranscriptionRequest,
    user_id: str | None = Depends(get_current_user_id),
    pipeline: VoicePipeline = Depends(get_voice_pipeline),
) -> TranscriptionRecord:
    """Correct transcription text or domain terminology while preserving original_text."""
    tr_id = validate_identifier(transcription_id, field_name="transcription_id")
    return pipeline.correct_transcription(tr_id, request, current_user_id=user_id)


@router.post("/transcriptions/{transcription_id}/confirm", response_model=TranscriptionRecord)
def confirm_transcription(
    transcription_id: str,
    request: ConfirmTranscriptionRequest,
    user_id: str | None = Depends(get_current_user_id),
    pipeline: VoicePipeline = Depends(get_voice_pipeline),
) -> TranscriptionRecord:
    """Confirm a reviewed transcription before submitting to the Learning Assistant."""
    tr_id = validate_identifier(transcription_id, field_name="transcription_id")
    return pipeline.confirm_transcription(tr_id, request, current_user_id=user_id)


@router.post("/transcriptions/{transcription_id}/submit", response_model=VoiceInteractionResult)
def submit_transcription_to_assistant(
    transcription_id: str,
    request: SubmitVoiceQuestionRequest,
    user_id: str | None = Depends(get_current_user_id),
    pipeline: VoicePipeline = Depends(get_voice_pipeline),
) -> VoiceInteractionResult:
    """Submit a confirmed transcription to the Phase 4 Learning Assistant and optionally synthesize TTS."""
    tr_id = validate_identifier(transcription_id, field_name="transcription_id")
    return pipeline.submit_transcription(tr_id, request, current_user_id=user_id)


@router.post("/transcriptions/{transcription_id}/translate", response_model=TranslateTranscriptionResponse)
def translate_transcription_text(
    transcription_id: str,
    request: TranslateTranscriptionRequest,
    user_id: str | None = Depends(get_current_user_id),
    pipeline: VoicePipeline = Depends(get_voice_pipeline),
) -> TranslateTranscriptionResponse:
    """Translate a reviewed/confirmed voice transcript via the existing translation subsystem."""
    tr_id = validate_identifier(transcription_id, field_name="transcription_id")
    return pipeline.translate_transcription(tr_id, request, current_user_id=user_id)


@router.delete("/transcriptions/{transcription_id}")
def delete_transcription_record(
    transcription_id: str,
    delete_audio: bool = Query(default=True),
    user_id: str | None = Depends(get_current_user_id),
    pipeline: VoicePipeline = Depends(get_voice_pipeline),
) -> dict[str, object]:
    """Delete a transcription record (and optionally its linked audio) owned by the current user."""
    tr_id = validate_identifier(transcription_id, field_name="transcription_id")
    return pipeline.delete_transcription(
        tr_id,
        delete_audio=delete_audio,
        current_user_id=user_id,
    )


@router.post(
    "/tts/synthesize",
    response_model=SynthesizeSpeechResponse,
    dependencies=[Depends(rate_limit_voice_dep)],
)
def synthesize_speech(
    request: SynthesizeSpeechRequest,
    user_id: str | None = Depends(get_current_user_id),
    pipeline: VoicePipeline = Depends(get_voice_pipeline),
) -> SynthesizeSpeechResponse:
    """Synthesize spoken output for an assistant response or normalized academic text."""
    return pipeline.synthesize_response(request, current_user_id=user_id)


@router.get("/audio", response_model=AudioListResponse)
def list_audio_assets(
    limit: int = Query(default=50, ge=1, le=100),
    user_id: str | None = Depends(get_current_user_id),
    pipeline: VoicePipeline = Depends(get_voice_pipeline),
) -> AudioListResponse:
    """List stored audio assets owned by the current user."""
    return pipeline.list_audio(current_user_id=user_id, limit=limit)


@router.get("/audio/{audio_id}", response_model=AudioMetadata)
def get_audio_metadata(
    audio_id: str,
    user_id: str | None = Depends(get_current_user_id),
    pipeline: VoicePipeline = Depends(get_voice_pipeline),
) -> AudioMetadata:
    """Retrieve ownership-scoped audio metadata without exposing filesystem paths."""
    a_id = validate_identifier(audio_id, field_name="audio_id")
    return pipeline.get_audio_metadata(a_id, current_user_id=user_id)


@router.get("/audio/{audio_id}/download")
def download_audio(
    audio_id: str,
    user_id: str | None = Depends(get_current_user_id),
    pipeline: VoicePipeline = Depends(get_voice_pipeline),
) -> Response:
    """Download/stream validated user or synthesized TTS audio securely."""
    a_id = validate_identifier(audio_id, field_name="audio_id")
    meta, data = pipeline.download_audio(a_id, current_user_id=user_id)
    return Response(
        content=data,
        media_type=meta.mime_type,
        headers={"Content-Disposition": f'inline; filename="{meta.filename}"'},
    )


@router.delete("/audio/{audio_id}")
def delete_audio_asset(
    audio_id: str,
    user_id: str | None = Depends(get_current_user_id),
    pipeline: VoicePipeline = Depends(get_voice_pipeline),
) -> dict[str, object]:
    """Delete stored audio asset owned by the current user."""
    a_id = validate_identifier(audio_id, field_name="audio_id")
    return pipeline.delete_audio(a_id, current_user_id=user_id)


@router.get("/jobs", response_model=VoiceJobListResponse)
def list_voice_jobs(
    limit: int = Query(default=50, ge=1, le=100),
    user_id: str | None = Depends(get_current_user_id),
    pipeline: VoicePipeline = Depends(get_voice_pipeline),
) -> VoiceJobListResponse:
    """List voice pipeline jobs owned by the current user."""
    return pipeline.list_jobs(current_user_id=user_id, limit=limit)


@router.get("/jobs/{job_id}", response_model=VoiceJobStatusResponse)
def get_voice_job_status(
    job_id: str,
    user_id: str | None = Depends(get_current_user_id),
    pipeline: VoicePipeline = Depends(get_voice_pipeline),
) -> VoiceJobStatusResponse:
    """Retrieve status, stage, and metadata for a voice processing job."""
    j_id = validate_identifier(job_id, field_name="job_id")
    return pipeline.get_job(j_id, current_user_id=user_id)


@router.post("/jobs/{job_id}/cancel", response_model=VoiceJobStatusResponse)
def cancel_voice_job(
    job_id: str,
    user_id: str | None = Depends(get_current_user_id),
    pipeline: VoicePipeline = Depends(get_voice_pipeline),
) -> VoiceJobStatusResponse:
    """Cancel a non-terminal voice processing job."""
    j_id = validate_identifier(job_id, field_name="job_id")
    return pipeline.cancel_job(j_id, current_user_id=user_id)
