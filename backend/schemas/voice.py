"""Module 8 Multilingual Voice Processing & Speech-Integrated Learning Assistant schemas."""

from datetime import datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field

from backend.schemas.common import JobStatus
from backend.schemas.document import utc_now
from backend.schemas.learning import AssistantAnswerResponse, ChatMessage, CitationItem, LearningMode, QuizSet


class AudioFormat(StrEnum):
    """Supported spoken-audio container formats."""

    WAV = "wav"
    MP3 = "mp3"
    M4A = "m4a"
    FLAC = "flac"
    WEBM = "webm"


class VoiceInteractionMode(StrEnum):
    """Supported user-initiated voice interaction workflows (explicit activation only)."""

    PUSH_TO_TALK = "push_to_talk"
    CONFIRM_BEFORE_SUBMIT = "confirm_before_submit"
    DIRECT_QUESTION = "direct_question"
    LISTEN_TO_ANSWER = "listen_to_answer"
    FOLLOW_UP = "follow_up"
    HANDS_FREE_STANDBY = "hands_free_standby"


class VoiceAssistantAction(StrEnum):
    """Learning Assistant operations invokable from voice input."""

    ASK_QUESTION = "ask_question"
    EXPLAIN_CONCEPT = "explain_concept"
    CHAPTER_SUMMARY = "chapter_summary"
    COMPARE_CONCEPTS = "compare_concepts"
    WORKED_EXAMPLE = "worked_example"
    GENERATE_QUIZ = "generate_quiz"


class TranscriptionStatus(StrEnum):
    """Lifecycle states of an ASR transcription record."""

    TRANSCRIBED = "transcribed"
    AWAITING_CONFIRMATION = "awaiting_confirmation"
    CONFIRMED = "confirmed"
    SUBMITTED = "submitted"
    FAILED = "failed"
    CANCELLED = "cancelled"


class TtsPlaybackStatus(StrEnum):
    """Status of spoken audio synthesis for an assistant answer."""

    GENERATED = "generated"
    SKIPPED = "skipped"
    UNAVAILABLE = "unavailable"
    FAILED = "failed"


class AudioMetadata(BaseModel):
    """Validated binary metadata for stored user or synthesized audio (no filesystem paths)."""

    audio_id: str
    user_id: str | None = None
    document_id: str | None = None
    conversation_id: str | None = None
    role: str = Field(default="user_input", pattern="^(user_input|tts_output)$")
    filename: str
    audio_format: AudioFormat
    mime_type: str
    file_size_bytes: int = Field(..., ge=1)
    duration_seconds: float = Field(..., gt=0.0)
    channels: int = Field(..., ge=1)
    sample_rate: int = Field(..., ge=8000)
    sha256: str
    decoder_available: bool = True
    retained: bool = True
    warnings: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=utc_now)


class TranscriptionSegment(BaseModel):
    """Timed segment from speech-to-text recognition with optional confidence."""

    segment_id: str
    index: int = Field(..., ge=0)
    start_seconds: float = Field(..., ge=0.0)
    end_seconds: float = Field(..., ge=0.0)
    text: str
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    language: str | None = None


class TerminologyCorrection(BaseModel):
    """Targeted technical term fix applied without altering unrelated text."""

    original_term: str = Field(..., min_length=1)
    corrected_term: str = Field(..., min_length=1)
    occurrences_replaced: int = Field(default=0, ge=0)


class TranscriptionPrivacySummary(BaseModel):
    """Privacy scan findings on recognized speech without storing raw sensitive values."""

    scanned: bool = True
    has_sensitive_entities: bool = False
    detection_count: int = 0
    entity_types: list[str] = Field(default_factory=list)
    requires_user_review: bool = False
    masked_applied: bool = False
    warnings: list[str] = Field(default_factory=list)


class TranscriptionRecord(BaseModel):
    """Persistent ASR transcription preserving original text alongside manual corrections."""

    transcription_id: str
    job_id: str | None = None
    user_id: str | None = None
    document_id: str | None = None
    conversation_id: str | None = None
    audio_id: str | None = None
    original_text: str
    corrected_text: str | None = None
    effective_text: str
    is_corrected: bool = False
    correction_history: list[dict[str, Any]] = Field(default_factory=list)
    terminology_edits: list[TerminologyCorrection] = Field(default_factory=list)
    detected_language: str | None = None
    detected_language_probability: float | None = Field(default=None, ge=0.0, le=1.0)
    language_uncertain: bool = False
    requested_language: str | None = None
    transcription_language: str
    preferred_response_language: str | None = None
    segments: list[TranscriptionSegment] = Field(default_factory=list)
    stt_provider: str
    stt_mode: str = "transcribe"
    model_id: str
    primary_provider_attempted: str | None = None
    fallback_triggered: bool = False
    fallback_reason: str | None = None
    status: TranscriptionStatus = TranscriptionStatus.TRANSCRIBED
    privacy: TranscriptionPrivacySummary = Field(default_factory=TranscriptionPrivacySummary)
    warnings: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)


class VoiceInfo(BaseModel):
    """Available local TTS voice descriptor."""

    voice_id: str
    display_name: str
    language_code: str
    locale: str | None = None
    provider: str
    sample_rate: int | None = None
    installed: bool = True
    quality_note: str | None = None


class VoiceLanguageCapability(BaseModel):
    """Per-language STT & TTS capability entry backed by actual local engine inspection."""

    language_code: str
    language_name: str
    native_name: str
    script: str
    stt_support_status: str
    tts_support_status: str
    available_voices: list[VoiceInfo] = Field(default_factory=list)
    stt_provider: str
    tts_provider: str
    known_limitations: list[str] = Field(default_factory=list)


class VoiceProviderInfo(BaseModel):
    """Non-secret metadata and capability descriptor for an integrated speech provider."""

    provider_id: str
    display_name: str
    role: str
    model_id: str
    configured: bool
    supported_languages: list[str] = Field(default_factory=list)
    supported_modes: list[str] = Field(default_factory=list)
    quota: dict[str, Any] | None = None
    notes: list[str] = Field(default_factory=list)


class VoiceLanguagesResponse(BaseModel):
    """Registry of supported voice languages, engines, and hardware notes."""

    stt_provider: str
    stt_model: str
    stt_available: bool
    stt_model_cached: bool | None = None
    stt_chunk_seconds: int = 30
    stt_timeout_seconds: float = 120.0
    stt_allow_model_download: bool = False
    tts_provider: str
    tts_available: bool
    audio_retention_enabled: bool = True
    granite_configured: bool = False
    stt_providers: list[VoiceProviderInfo] = Field(default_factory=list)
    tts_providers: list[VoiceProviderInfo] = Field(default_factory=list)
    languages: list[VoiceLanguageCapability]
    local_hardware_note: str


class VoicesListResponse(BaseModel):
    """Available TTS voices response."""

    provider: str
    provider_available: bool
    voices: list[VoiceInfo]
    total: int
    quota: dict[str, Any] | None = None


class SpeechNormalizationResult(BaseModel):
    """Result of preparing technical/mathematical answer text for speech without altering display text."""

    original_text: str
    spoken_text: str
    language_code: str
    speech_segments: list[str] = Field(default_factory=list)
    applied_rules: list[str] = Field(default_factory=list)


class TranscribeRequest(BaseModel):
    """JSON request to transcribe a previously uploaded audio asset."""

    audio_id: str
    document_id: str | None = None
    conversation_id: str | None = None
    requested_language: str | None = None
    preferred_response_language: str | None = None
    confirm_before_submit: bool = True
    chunk_seconds: int | None = Field(default=None, ge=5, le=300)
    stt_provider: str | None = None
    stt_mode: str = "transcribe"
    allow_external_provider: bool = False


class CorrectTranscriptionRequest(BaseModel):
    """Edit transcription text or replace technical terminology while keeping original_text."""

    corrected_text: str | None = None
    terminology_replacements: dict[str, str] = Field(default_factory=dict)
    corrected_language: str | None = None
    apply_privacy_masking: bool = False
    edit_note: str | None = None


class ConfirmTranscriptionRequest(BaseModel):
    """Confirm (with optional inline edits) a transcription for Learning Assistant submission."""

    corrected_text: str | None = None
    terminology_replacements: dict[str, str] = Field(default_factory=dict)
    confirmed_language: str | None = None
    approve_sensitive_transmission: bool = False
    apply_privacy_masking: bool = False


class SubmitVoiceQuestionRequest(BaseModel):
    """Submit a confirmed transcription into the Phase 4 Learning Assistant + optional TTS."""

    document_id: str | None = None
    conversation_id: str | None = None
    action: VoiceAssistantAction = VoiceAssistantAction.ASK_QUESTION
    learning_mode: LearningMode | None = None
    preferred_response_language: str | None = None
    section_id: str | None = None
    page_number: int | None = Field(default=None, ge=1)
    compare_concept_b: str | None = None
    num_quiz_questions: int = Field(default=3, ge=1, le=10)
    subject: str = "general"
    top_k: int = Field(default=5, ge=1, le=15)
    include_external_resources: bool = False
    synthesize_audio: bool = True
    tts_provider: str | None = None
    voice_id: str | None = None
    speech_rate: float = Field(default=1.0, ge=0.5, le=2.0)
    tts_output_format: AudioFormat = AudioFormat.WAV
    approve_sensitive_transmission: bool = False
    allow_external_provider: bool = False


class SynthesizeSpeechRequest(BaseModel):
    """Generate spoken audio from an assistant message ID, custom text, or direct question answer."""

    text: str | None = None
    conversation_id: str | None = None
    message_id: str | None = None
    language: str = "en"
    tts_provider: str | None = None
    voice_id: str | None = None
    speech_rate: float = Field(default=1.0, ge=0.5, le=2.0)
    output_format: AudioFormat = AudioFormat.WAV
    normalize_academic_text: bool = True
    allow_external_provider: bool = False


class TranslateTranscriptionRequest(BaseModel):
    """Translate a confirmed (or inline-edited) voice transcript via the existing TranslationService."""

    target_language: str
    source_language: str | None = None
    corrected_text: str | None = None
    subject: str = "general"
    tone: str = "academic"
    use_glossary: bool = True
    provider: str | None = None
    approve_sensitive_transmission: bool = False
    apply_privacy_masking: bool = False


class TranslateTranscriptionResponse(BaseModel):
    """Translated transcript output keeping transcription and translation as distinct steps."""

    transcription: TranscriptionRecord
    source_language: str
    target_language: str
    original_text: str
    translated_text: str
    model_id: str
    provider: str | None = None
    fallback_triggered: bool = False
    fallback_reason: str | None = None
    needs_review: bool = False
    issues: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class SynthesizeSpeechResponse(BaseModel):
    """Generated spoken audio response referencing an ownership-scoped downloadable asset."""

    tts_status: TtsPlaybackStatus
    audio: AudioMetadata | None = None
    download_url: str | None = None
    language: str
    voice_id: str | None = None
    provider: str
    primary_provider_attempted: str | None = None
    fallback_triggered: bool = False
    fallback_reason: str | None = None
    normalized: SpeechNormalizationResult | None = None
    warnings: list[str] = Field(default_factory=list)


class VoiceInteractionResult(BaseModel):
    """Unified response for push-to-talk, confirm-before-submit, direct, or follow-up voice turns."""

    job_id: str
    job_status: JobStatus
    interaction_mode: VoiceInteractionMode
    requires_confirmation: bool = False
    transcription: TranscriptionRecord
    conversation_id: str | None = None
    document_id: str | None = None
    learning_mode: LearningMode | None = None
    assistant_message: ChatMessage | None = None
    assistant_response: AssistantAnswerResponse | None = None
    quiz: QuizSet | None = None
    citations: list[CitationItem] = Field(default_factory=list)
    tts: SynthesizeSpeechResponse | None = None
    warnings: list[str] = Field(default_factory=list)


class VoiceJobStatusResponse(BaseModel):
    """Voice job view backed directly by shared ProcessingJob persistence."""

    job_id: str
    document_id: str | None = None
    conversation_id: str | None = None
    user_id: str | None = None
    status: JobStatus
    current_stage: str
    progress_percent: int | None = None
    audio_asset_id: str | None = None
    transcription_id: str | None = None
    tts_audio_id: str | None = None
    stt_provider: str | None = None
    stt_model: str | None = None
    tts_provider: str | None = None
    tts_model: str | None = None
    error_message: str | None = None
    warnings: list[str] = Field(default_factory=list)
    created_at: datetime
    updated_at: datetime
    completed_at: datetime | None = None


class TranscriptionListResponse(BaseModel):
    """Paginated listing of voice transcriptions for the current user."""

    transcriptions: list[TranscriptionRecord] = Field(default_factory=list)
    total: int = 0


class AudioListResponse(BaseModel):
    """Paginated listing of stored voice audio assets for the current user."""

    audio_assets: list[AudioMetadata] = Field(default_factory=list)
    total: int = 0


class VoiceJobListResponse(BaseModel):
    """Paginated listing of voice pipeline jobs for the current user."""

    jobs: list[VoiceJobStatusResponse] = Field(default_factory=list)
    total: int = 0
