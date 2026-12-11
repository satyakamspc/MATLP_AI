"""FastAPI dependency injection providers for PostgreSQL, Auth/JWT/RBAC, Rate Limits, and Services."""

from collections.abc import Callable

from fastapi import Depends, Header, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from backend.core.config import Settings, get_settings
from backend.core.exceptions import AuthenticationError, AuthorizationError
from backend.core.interfaces import (
    EmbeddingProviderProtocol,
    ExternalKnowledgeProviderProtocol,
    OcrEngineProtocol,
    SpeechToTextProtocol,
    TextToSpeechProtocol,
    TranslationModelProtocol,
)
from backend.core.security_middleware import InMemoryRateLimiter
from backend.db.session import DatabaseManager, get_database_manager
from backend.integrations.embeddings.sentence_transformer import SentenceTransformerEmbeddingProvider
from backend.integrations.groq import GroqChatClient
from backend.integrations.ocr.tesseract_engine import TesseractOcrEngine
from backend.integrations.sarvam import SarvamTranslateClient
from backend.integrations.speech.stt.groq_provider import GroqSttProvider
from backend.integrations.speech.stt.sarvam_provider import SarvamSttProvider
from backend.integrations.speech.tts.elevenlabs_provider import ElevenLabsTtsProvider
from backend.integrations.speech.tts.sarvam_provider import SarvamTtsProvider
from backend.integrations.watsonx.client import WatsonxGraniteClient
from backend.integrations.watsonx.config import WatsonxConfig
from backend.orchestration.learning_pipeline import LearningPipeline
from backend.orchestration.ocr_pipeline import OcrPipeline
from backend.orchestration.pipeline import DocumentPipeline
from backend.orchestration.rag_pipeline import RagPipeline
from backend.orchestration.reconstruction_pipeline import ReconstructionPipeline
from backend.orchestration.translation_pipeline import TranslationPipeline
from backend.orchestration.voice_pipeline import VoicePipeline
from backend.schemas.auth import UserResponse, UserRole
from backend.services.ai import (
    AIProviderHealthManager,
    AIRequestOrchestrator,
    GroqLLMProvider,
    IBMGraniteLLMProvider,
)
from backend.services.auth.service import AuthService
from backend.services.document_processing.service import DocumentProcessingService
from backend.services.learning_assistant.external_knowledge import NullExternalKnowledgeProvider
from backend.services.learning_assistant.service import LearningAssistantService
from backend.services.ocr.service import OcrService
from backend.services.privacy.service import PrivacyService
from backend.services.rag.service import RagService
from backend.services.rag.vector_store import ChromaVectorStore
from backend.services.reconstruction.service import ReconstructionService
from backend.services.translation.glossary_service import GlossaryService
from backend.services.translation.providers import GraniteQuotaTracker
from backend.services.translation.service import TranslationService
from backend.services.voice.audio_storage import VoiceAudioStorage
from backend.services.voice.speech_to_text import SpeechToTextService
from backend.services.voice.text_to_speech import TextToSpeechService
from backend.services.voice.voice_job_service import VoiceJobService
from backend.services.voice.voice_service import VoiceService
from backend.storage.base import StorageBackend
from backend.storage.local import LocalFilesystemStorage

_bearer_scheme = HTTPBearer(auto_error=False)
_RATE_LIMITER = InMemoryRateLimiter()


def get_rate_limiter() -> InMemoryRateLimiter:
    """Return process-local sliding-window rate limiter."""
    return _RATE_LIMITER


def _make_rate_limit_dep(bucket_name: str, spec_attr: str) -> Callable[[Request, Settings], None]:
    def _dep(
        request: Request,
        settings: Settings = Depends(get_app_settings),
    ) -> None:
        if not settings.rate_limit_enabled:
            return
        client_ip = request.client.host if request.client else "unknown"
        spec = str(getattr(settings, spec_attr, settings.rate_limit_default))
        _RATE_LIMITER.check_and_record(f"{bucket_name}:{client_ip}", spec=spec)

    return _dep


def get_app_settings() -> Settings:
    """Provide application settings."""
    return get_settings()


rate_limit_auth_dep = _make_rate_limit_dep("auth", "rate_limit_auth")
rate_limit_upload_dep = _make_rate_limit_dep("upload", "rate_limit_upload")
rate_limit_ai_dep = _make_rate_limit_dep("ai", "rate_limit_ai")
rate_limit_voice_dep = _make_rate_limit_dep("voice", "rate_limit_voice")


def get_db_manager(settings: Settings = Depends(get_app_settings)) -> DatabaseManager:
    """Provide the shared pooled SQLAlchemy DatabaseManager."""
    return get_database_manager(settings)


def get_auth_service(
    settings: Settings = Depends(get_app_settings),
    db: DatabaseManager = Depends(get_db_manager),
) -> AuthService:
    """Provide AuthService for registration, login, Argon2id, and JWT validation."""
    return AuthService(settings=settings, db=db)


def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer_scheme),
    settings: Settings = Depends(get_app_settings),
    auth_service: AuthService = Depends(get_auth_service),
) -> UserResponse:
    """Strictly authenticate JWT Bearer access tokens (never accepts header spoofing)."""
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise AuthenticationError("Authentication required.", code="missing_bearer_token")
    return auth_service.authenticate_access_token(credentials.credentials)


def require_admin(current_user: UserResponse = Depends(get_current_user)) -> UserResponse:
    """Centralized RBAC guard requiring explicit admin role."""
    if current_user.role != UserRole.ADMIN:
        raise AuthorizationError("Administrator privileges required.")
    return current_user


def get_current_user_id(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer_scheme),
    x_user_id: str | None = Header(default=None, alias="X-User-Id"),
    settings: Settings = Depends(get_app_settings),
    auth_service: AuthService = Depends(get_auth_service),
) -> str | None:
    """Resolve authenticated user ID; requires JWT Bearer unless legacy test mode is explicitly enabled."""
    if credentials is not None and credentials.scheme.lower() == "bearer":
        return auth_service.authenticate_access_token(credentials.credentials).id

    if settings.require_authentication:
        raise AuthenticationError("Authentication required.", code="missing_bearer_token")

    if settings.allow_legacy_header_auth:
        cleaned = (x_user_id or "").strip()
        if cleaned:
            auth_service.ensure_legacy_test_user(cleaned)
            return cleaned
        return None

    raise AuthenticationError("Authentication required.", code="missing_bearer_token")


def get_is_admin(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer_scheme),
    settings: Settings = Depends(get_app_settings),
    auth_service: AuthService = Depends(get_auth_service),
) -> bool:
    """Return True if request carries a valid admin JWT."""
    if credentials is not None and credentials.scheme.lower() == "bearer":
        return auth_service.authenticate_access_token(credentials.credentials).role == UserRole.ADMIN
    return False


def get_storage_backend(settings: Settings = Depends(get_app_settings)) -> StorageBackend:
    """Provide the configured storage backend (local filesystem in development)."""
    return LocalFilesystemStorage(base_dir=settings.storage_root)


def get_document_service(
    settings: Settings = Depends(get_app_settings),
    storage: StorageBackend = Depends(get_storage_backend),
    db: DatabaseManager = Depends(get_db_manager),
) -> DocumentProcessingService:
    """Provide Module 1 DocumentProcessingService backed by PostgreSQL + StorageBackend."""
    return DocumentProcessingService(settings=settings, storage=storage, db=db)


def get_pipeline(
    document_service: DocumentProcessingService = Depends(get_document_service),
) -> DocumentPipeline:
    """Provide the orchestration pipeline."""
    return DocumentPipeline(document_service=document_service)


def get_ocr_engine(settings: Settings = Depends(get_app_settings)) -> OcrEngineProtocol:
    """Provide the replaceable OCR engine (Tesseract by default)."""
    return TesseractOcrEngine(tesseract_cmd=settings.tesseract_cmd)


def get_ocr_service(
    settings: Settings = Depends(get_app_settings),
    storage: StorageBackend = Depends(get_storage_backend),
    document_service: DocumentProcessingService = Depends(get_document_service),
    ocr_engine: OcrEngineProtocol = Depends(get_ocr_engine),
    db: DatabaseManager = Depends(get_db_manager),
) -> OcrService:
    """Provide Module 2 OcrService."""
    return OcrService(
        settings=settings,
        storage=storage,
        document_service=document_service,
        ocr_engine=ocr_engine,
        db=db,
    )


def get_ocr_pipeline(
    ocr_service: OcrService = Depends(get_ocr_service),
) -> OcrPipeline:
    """Provide Module 2 OCR orchestration pipeline."""
    return OcrPipeline(ocr_service=ocr_service)


def get_privacy_service(
    settings: Settings = Depends(get_app_settings),
    storage: StorageBackend = Depends(get_storage_backend),
    document_service: DocumentProcessingService = Depends(get_document_service),
    db: DatabaseManager = Depends(get_db_manager),
) -> PrivacyService:
    """Provide Module 3 PrivacyService."""
    return PrivacyService(
        settings=settings,
        storage=storage,
        document_service=document_service,
        db=db,
    )


def get_translation_model(
    settings: Settings = Depends(get_app_settings),
) -> TranslationModelProtocol:
    """Provide the primary IBM watsonx.ai Granite client."""
    return WatsonxGraniteClient(WatsonxConfig.from_settings(settings))


def get_groq_chat_client(
    settings: Settings = Depends(get_app_settings),
) -> GroqChatClient:
    """Provide the fallback Groq Chat Completions client for LLM tasks."""
    return GroqChatClient(settings)


def get_sarvam_translator(
    settings: Settings = Depends(get_app_settings),
) -> SarvamTranslateClient:
    """Provide the fallback Sarvam Text Translation API client (`sarvam-translate:v1`)."""
    return SarvamTranslateClient(settings)


def get_ai_health_manager(
    request: Request,
    settings: Settings = Depends(get_app_settings),
) -> AIProviderHealthManager:
    """Share centralized AI provider health and quota cooldown state per FastAPI app instance."""
    hm = getattr(request.app.state, "ai_health_manager", None)
    if hm is None:
        hm = AIProviderHealthManager(quota_cooldown_seconds=settings.watsonx_quota_cooldown_seconds)
        request.app.state.ai_health_manager = hm
    return hm


def get_ai_orchestrator(
    model_client: TranslationModelProtocol = Depends(get_translation_model),
    groq_chat_client: GroqChatClient = Depends(get_groq_chat_client),
    health_manager: AIProviderHealthManager = Depends(get_ai_health_manager),
) -> AIRequestOrchestrator:
    """Provide centralized AIRequestOrchestrator wrapping IBM Granite primary -> Groq fallback."""
    return AIRequestOrchestrator(
        granite_provider=IBMGraniteLLMProvider(model_client=model_client),
        groq_provider=GroqLLMProvider(client=groq_chat_client),
        health_manager=health_manager,
    )


def get_glossary_service(
    settings: Settings = Depends(get_app_settings),
    storage: StorageBackend = Depends(get_storage_backend),
    document_service: DocumentProcessingService = Depends(get_document_service),
    model_client: TranslationModelProtocol = Depends(get_translation_model),
    groq_chat_client: GroqChatClient = Depends(get_groq_chat_client),
    health_manager: AIProviderHealthManager = Depends(get_ai_health_manager),
    db: DatabaseManager = Depends(get_db_manager),
) -> GlossaryService:
    """Provide Academic GlossaryService with AI terminology extraction & Granite->Groq fallback."""
    return GlossaryService(
        storage=storage,
        settings=settings,
        db=db,
        document_service=document_service,
        model_client=model_client,
        groq_chat_client=groq_chat_client,
        health_manager=health_manager,
    )


def get_translation_quota_tracker(
    request: Request,
    settings: Settings = Depends(get_app_settings),
    health_manager: AIProviderHealthManager = Depends(get_ai_health_manager),
) -> GraniteQuotaTracker:
    """Share temporary IBM Granite quota cooldown state backed by AIProviderHealthManager."""
    tracker = getattr(request.app.state, "granite_quota_tracker", None)
    if tracker is None:
        tracker = GraniteQuotaTracker(
            cooldown_seconds=settings.watsonx_quota_cooldown_seconds,
            health_manager=health_manager,
        )
        request.app.state.granite_quota_tracker = tracker
    return tracker


def get_translation_service(
    settings: Settings = Depends(get_app_settings),
    storage: StorageBackend = Depends(get_storage_backend),
    document_service: DocumentProcessingService = Depends(get_document_service),
    privacy_service: PrivacyService = Depends(get_privacy_service),
    glossary_service: GlossaryService = Depends(get_glossary_service),
    model_client: TranslationModelProtocol = Depends(get_translation_model),
    sarvam_translator: SarvamTranslateClient = Depends(get_sarvam_translator),
    groq_chat_client: GroqChatClient = Depends(get_groq_chat_client),
    quota_tracker: GraniteQuotaTracker = Depends(get_translation_quota_tracker),
    health_manager: AIProviderHealthManager = Depends(get_ai_health_manager),
    db: DatabaseManager = Depends(get_db_manager),
) -> TranslationService:
    """Provide Module 4 TranslationService with IBM Granite primary and automatic Sarvam quota fallback."""
    return TranslationService(
        settings=settings,
        storage=storage,
        document_service=document_service,
        privacy_service=privacy_service,
        glossary_service=glossary_service,
        model_client=model_client,
        sarvam_translator=sarvam_translator,
        groq_chat_client=groq_chat_client,
        quota_tracker=quota_tracker,
        health_manager=health_manager,
        db=db,
    )


def get_translation_pipeline(
    translation_service: TranslationService = Depends(get_translation_service),
) -> TranslationPipeline:
    """Provide Module 4 TranslationPipeline."""
    return TranslationPipeline(translation_service=translation_service)


def get_embedding_provider(
    settings: Settings = Depends(get_app_settings),
) -> EmbeddingProviderProtocol:
    """Provide cached SentenceTransformer multilingual embedding provider."""
    return SentenceTransformerEmbeddingProvider(
        model_name=settings.embedding_model_name,
        # Railway's trial image export cannot reliably bundle the 470 MB model.
        # Allow the provider to fetch it once into HF_HOME on first use; its
        # in-process model cache handles subsequent requests.
        local_files_only=False,
    )


def get_vector_store(
    settings: Settings = Depends(get_app_settings),
) -> ChromaVectorStore:
    """Provide persistent local ChromaDB vector store."""
    return ChromaVectorStore(persist_dir=settings.chroma_persist_dir)


def get_rag_service(
    settings: Settings = Depends(get_app_settings),
    storage: StorageBackend = Depends(get_storage_backend),
    document_service: DocumentProcessingService = Depends(get_document_service),
    privacy_service: PrivacyService = Depends(get_privacy_service),
    glossary_service: GlossaryService = Depends(get_glossary_service),
    translation_service: TranslationService = Depends(get_translation_service),
    embedding_provider: EmbeddingProviderProtocol = Depends(get_embedding_provider),
    vector_store: ChromaVectorStore = Depends(get_vector_store),
    db: DatabaseManager = Depends(get_db_manager),
) -> RagService:
    """Provide Module 5 RagService."""
    return RagService(
        settings=settings,
        storage=storage,
        document_service=document_service,
        privacy_service=privacy_service,
        glossary_service=glossary_service,
        translation_service=translation_service,
        embedding_provider=embedding_provider,
        vector_store=vector_store,
        db=db,
    )


def get_rag_pipeline(
    rag_service: RagService = Depends(get_rag_service),
) -> RagPipeline:
    """Provide Module 5 RagPipeline."""
    return RagPipeline(rag_service=rag_service)


def get_external_knowledge_provider() -> ExternalKnowledgeProviderProtocol:
    """Provide replaceable external academic resource provider (disabled by default)."""
    return NullExternalKnowledgeProvider()


def get_learning_service(
    settings: Settings = Depends(get_app_settings),
    storage: StorageBackend = Depends(get_storage_backend),
    document_service: DocumentProcessingService = Depends(get_document_service),
    rag_service: RagService = Depends(get_rag_service),
    glossary_service: GlossaryService = Depends(get_glossary_service),
    model_client: TranslationModelProtocol = Depends(get_translation_model),
    groq_chat_client: GroqChatClient = Depends(get_groq_chat_client),
    quota_tracker: GraniteQuotaTracker = Depends(get_translation_quota_tracker),
    health_manager: AIProviderHealthManager = Depends(get_ai_health_manager),
    external_provider: ExternalKnowledgeProviderProtocol = Depends(get_external_knowledge_provider),
    db: DatabaseManager = Depends(get_db_manager),
) -> LearningAssistantService:
    """Provide Module 6 LearningAssistantService reusing the shared Granite model and Groq fallback."""
    return LearningAssistantService(
        settings=settings,
        storage=storage,
        document_service=document_service,
        rag_service=rag_service,
        glossary_service=glossary_service,
        model_client=model_client,
        groq_chat_client=groq_chat_client,
        quota_tracker=quota_tracker,
        health_manager=health_manager,
        external_provider=external_provider,
        db=db,
    )


def get_learning_pipeline(
    learning_service: LearningAssistantService = Depends(get_learning_service),
) -> LearningPipeline:
    """Provide Module 6 LearningPipeline."""
    return LearningPipeline(learning_service=learning_service)


def get_reconstruction_service(
    settings: Settings = Depends(get_app_settings),
    storage: StorageBackend = Depends(get_storage_backend),
    document_service: DocumentProcessingService = Depends(get_document_service),
    translation_service: TranslationService = Depends(get_translation_service),
    glossary_service: GlossaryService = Depends(get_glossary_service),
    db: DatabaseManager = Depends(get_db_manager),
) -> ReconstructionService:
    """Provide Module 7 ReconstructionService."""
    return ReconstructionService(
        settings=settings,
        storage=storage,
        document_service=document_service,
        translation_service=translation_service,
        glossary_service=glossary_service,
        db=db,
    )


def get_reconstruction_pipeline(
    reconstruction_service: ReconstructionService = Depends(get_reconstruction_service),
) -> ReconstructionPipeline:
    """Provide Module 7 ReconstructionPipeline."""
    return ReconstructionPipeline(reconstruction_service=reconstruction_service)


def get_stt_providers(settings: Settings = Depends(get_app_settings)) -> dict[str, SpeechToTextProtocol]:
    """Provide the two integrated STT providers: Sarvam AI (primary) and Groq (fallback)."""
    groq_key = settings.groq_api_key.get_secret_value().strip() if settings.groq_api_key else None
    sarvam_key = settings.sarvam_api_key.get_secret_value().strip() if settings.sarvam_api_key else None
    return {
        "sarvam": SarvamSttProvider(
            api_key=sarvam_key,
            model_id=settings.sarvam_stt_model,
            base_url=settings.sarvam_base_url,
            timeout_seconds=min(settings.stt_timeout_seconds, 60.0),
            max_retries=settings.speech_http_max_retries,
            fallback_provider_configured=bool(groq_key),
        ),
        "groq": GroqSttProvider(
            api_key=groq_key,
            model_id=settings.groq_stt_model,
            base_url=settings.groq_base_url,
            timeout_seconds=min(settings.stt_timeout_seconds, 60.0),
            max_retries=settings.speech_http_max_retries,
        ),
    }


def get_tts_providers(settings: Settings = Depends(get_app_settings)) -> dict[str, TextToSpeechProtocol]:
    """Provide the two integrated TTS providers: Sarvam Bulbul (primary) and ElevenLabs (fallback)."""
    sarvam_key = settings.sarvam_api_key.get_secret_value().strip() if settings.sarvam_api_key else None
    elevenlabs_key = settings.elevenlabs_api_key.get_secret_value().strip() if settings.elevenlabs_api_key else None
    return {
        "sarvam": SarvamTtsProvider(
            api_key=sarvam_key,
            model_id=settings.sarvam_tts_model,
            default_speaker=settings.sarvam_tts_default_speaker,
            base_url=settings.sarvam_base_url,
            max_retries=settings.speech_http_max_retries,
            fallback_provider_configured=bool(elevenlabs_key),
        ),
        "elevenlabs": ElevenLabsTtsProvider(
            api_key=elevenlabs_key,
            model_id=settings.elevenlabs_tts_model,
            default_voice_id=settings.elevenlabs_default_voice_id,
            base_url=settings.elevenlabs_base_url,
            max_retries=settings.speech_http_max_retries,
        ),
    }


def get_stt_provider(settings: Settings = Depends(get_app_settings)) -> SpeechToTextProtocol:
    """Provide the configured primary STT provider (`sarvam` default, or `groq`)."""
    providers = get_stt_providers(settings)
    pref = settings.stt_primary_provider.strip().lower()
    if pref not in providers and settings.stt_provider.strip().lower() in providers:
        pref = settings.stt_provider.strip().lower()
    return providers.get(pref) or providers["sarvam"]


def get_tts_provider(settings: Settings = Depends(get_app_settings)) -> TextToSpeechProtocol:
    """Provide the configured primary TTS provider (`sarvam` default, or `elevenlabs`)."""
    providers = get_tts_providers(settings)
    pref = settings.tts_primary_provider.strip().lower()
    if pref not in providers and settings.tts_provider.strip().lower() in providers:
        pref = settings.tts_provider.strip().lower()
    return providers.get(pref) or providers["sarvam"]


def get_voice_service(
    settings: Settings = Depends(get_app_settings),
    storage: StorageBackend = Depends(get_storage_backend),
    document_service: DocumentProcessingService = Depends(get_document_service),
    privacy_service: PrivacyService = Depends(get_privacy_service),
    translation_service: TranslationService = Depends(get_translation_service),
    learning_service: LearningAssistantService = Depends(get_learning_service),
    stt_provider: SpeechToTextProtocol = Depends(get_stt_provider),
    tts_provider: TextToSpeechProtocol = Depends(get_tts_provider),
    stt_providers: dict[str, SpeechToTextProtocol] = Depends(get_stt_providers),
    tts_providers: dict[str, TextToSpeechProtocol] = Depends(get_tts_providers),
    health_manager: AIProviderHealthManager = Depends(get_ai_health_manager),
    db: DatabaseManager = Depends(get_db_manager),
) -> VoiceService:
    """Provide Module 8 VoiceService integrating Sarvam, Groq, ElevenLabs, Privacy, Translation, and Learning."""
    audio_storage = VoiceAudioStorage(
        storage=storage,
        base_prefix=settings.audio_storage_path,
        settings=settings,
        db=db,
    )
    stt_name = str(getattr(stt_provider, "provider_name", "")).lower()
    tts_name = str(getattr(tts_provider, "provider_name", "")).lower()
    stt_map = {**stt_providers, stt_name: stt_provider} if stt_name in {"sarvam", "groq"} else None
    tts_map = {**tts_providers, tts_name: tts_provider} if tts_name in {"sarvam", "elevenlabs"} else None

    stt_service = SpeechToTextService(
        settings=settings,
        storage=storage,
        audio_storage=audio_storage,
        stt_provider=stt_provider,
        stt_providers=stt_map,
        privacy_service=privacy_service,
        health_manager=health_manager,
        db=db,
    )
    tts_service = TextToSpeechService(
        settings=settings,
        audio_storage=audio_storage,
        tts_provider=tts_provider,
        tts_providers=tts_map,
        health_manager=health_manager,
    )
    job_service = VoiceJobService(storage=storage, settings=settings, db=db)
    return VoiceService(
        settings=settings,
        storage=storage,
        document_service=document_service,
        learning_service=learning_service,
        audio_storage=audio_storage,
        stt_service=stt_service,
        tts_service=tts_service,
        job_service=job_service,
        translation_service=translation_service,
    )


def get_voice_pipeline(
    voice_service: VoiceService = Depends(get_voice_service),
) -> VoicePipeline:
    """Provide Module 8 VoicePipeline."""
    return VoicePipeline(voice_service=voice_service)
