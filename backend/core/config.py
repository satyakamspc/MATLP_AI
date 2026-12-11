"""Application configuration loaded cleanly from environment variables and `.env`."""

from functools import lru_cache
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from pydantic import AliasChoices, Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from backend.core.exceptions import DatabaseUnavailableError


def sanitize_database_url(url: str | None) -> str | None:
    """Return a credential-safe database URL with any password masked for logs/diagnostics."""
    if not url:
        return None
    try:
        parts = urlsplit(url)
        if not parts.netloc or "@" not in parts.netloc:
            return url
        userinfo, hostinfo = parts.netloc.rsplit("@", 1)
        if ":" in userinfo:
            user, _ = userinfo.split(":", 1)
            safe_userinfo = f"{user}:***"
        else:
            safe_userinfo = userinfo
        return urlunsplit((parts.scheme, f"{safe_userinfo}@{hostinfo}", parts.path, parts.query, parts.fragment))
    except Exception:
        return "<redacted-database-url>"


PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENV_FILE = PROJECT_ROOT / ".env"


class Settings(BaseSettings):
    """Central runtime configuration for the backend modular monolith."""

    model_config = SettingsConfigDict(
        env_file=ENV_FILE,
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    app_name: str = Field(default="MATLP_AI")
    app_env: str = Field(default="development")
    app_version: str = Field(default="0.1.0")
    log_level: str = Field(default="INFO")
    app_host: str = Field(
        default="127.0.0.1",
        validation_alias=AliasChoices("APP_HOST", "HOST", "MATLP_APP_HOST"),
    )
    app_port: int = Field(
        default=8000,
        ge=1,
        le=65535,
        validation_alias=AliasChoices("APP_PORT", "PORT", "MATLP_APP_PORT"),
    )

    storage_root: Path = Field(
        default=Path("./data"),
        validation_alias=AliasChoices("STORAGE_ROOT", "DOCUMENT_STORAGE_PATH", "MATLP_STORAGE_ROOT"),
    )
    max_upload_size_mb: int = Field(
        default=50,
        ge=1,
        le=500,
        validation_alias=AliasChoices("MAX_UPLOAD_SIZE_MB", "UPLOAD_MAX_SIZE_MB", "MATLP_MAX_UPLOAD_SIZE_MB"),
    )
    supported_formats: tuple[str, ...] = Field(default=("pdf", "docx", "pptx"))

    # Module 2 OCR defaults
    ocr_default_language: str = Field(default="eng")
    ocr_confidence_threshold: float = Field(default=65.0, ge=0.0, le=100.0)
    ocr_render_dpi: int = Field(default=250, ge=72, le=600)
    tesseract_cmd: str | None = Field(default=None)

    # Module 3 Privacy defaults
    spacy_model: str = Field(default="en_core_web_sm")
    privacy_default_min_confidence: float = Field(default=0.45, ge=0.0, le=1.0)

    # Module 4 IBM watsonx.ai / Granite defaults (never hardcode secrets)
    ibm_cloud_api_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("IBM_CLOUD_API_KEY", "WATSONX_API_KEY", "MATLP_IBM_CLOUD_API_KEY"),
    )
    watsonx_project_id: str | None = Field(
        default=None,
        validation_alias=AliasChoices("WATSONX_PROJECT_ID", "MATLP_WATSONX_PROJECT_ID"),
    )
    watsonx_url: str | None = Field(
        default=None,
        validation_alias=AliasChoices("WATSONX_URL", "MATLP_WATSONX_URL"),
    )
    watsonx_model_id: str | None = Field(
        default=None,
        validation_alias=AliasChoices("WATSONX_MODEL_ID", "MATLP_WATSONX_MODEL_ID"),
    )
    watsonx_timeout_seconds: float = Field(default=45.0, ge=1.0, le=300.0)
    watsonx_max_retries: int = Field(default=2, ge=0, le=5)
    watsonx_retry_backoff_seconds: float = Field(default=1.0, ge=0.1, le=30.0)
    translation_max_concurrency: int = Field(
        default=4,
        ge=1,
        le=8,
        validation_alias=AliasChoices("TRANSLATION_MAX_CONCURRENCY", "MATLP_TRANSLATION_MAX_CONCURRENCY"),
    )

    # Module 5 RAG & Embeddings defaults
    chroma_persist_dir: Path = Field(
        default=Path("./data/chroma"),
        validation_alias=AliasChoices("CHROMA_PERSIST_DIR", "CHROMA_PERSIST_DIRECTORY", "MATLP_CHROMA_PERSIST_DIR"),
    )
    embedding_model_name: str = Field(
        default="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        validation_alias=AliasChoices("EMBEDDING_MODEL_NAME", "EMBEDDING_MODEL", "MATLP_EMBEDDING_MODEL_NAME"),
    )
    rag_chunk_max_chars: int = Field(default=900, ge=200, le=4000)
    rag_chunk_overlap_chars: int = Field(default=150, ge=0, le=1000)
    rag_default_top_k: int = Field(default=5, ge=1, le=25)
    rag_min_relevance_score: float = Field(default=0.15, ge=0.0, le=1.0)

    # Module 6 Learning Assistant defaults
    learning_memory_window: int = Field(default=6, ge=2, le=30)
    learning_max_context_chars: int = Field(default=6000, ge=1000, le=30000)

    # Module 7 Document Reconstruction defaults
    custom_fonts_dir: Path = Field(default=Path("./data/fonts"))
    reconstruction_default_dpi: int = Field(default=120, ge=72, le=300)

    # Module 8 Multilingual Voice Processing defaults (local-first, no forced external upload)
    stt_provider: str = Field(
        default="faster_whisper",
        validation_alias=AliasChoices("MATLP_STT_PROVIDER", "STT_PROVIDER"),
    )
    stt_model: str = Field(
        default="base",
        validation_alias=AliasChoices("MATLP_STT_MODEL", "STT_MODEL"),
    )
    stt_compute_type: str = Field(
        default="int8",
        validation_alias=AliasChoices("MATLP_STT_COMPUTE_TYPE", "STT_COMPUTE_TYPE"),
    )
    stt_chunk_seconds: int = Field(
        default=30,
        ge=5,
        le=300,
        validation_alias=AliasChoices("MATLP_STT_CHUNK_SECONDS", "STT_CHUNK_SECONDS"),
    )
    stt_timeout_seconds: float = Field(
        default=120.0,
        ge=1.0,
        le=600.0,
        validation_alias=AliasChoices("MATLP_STT_TIMEOUT_SECONDS", "STT_TIMEOUT_SECONDS"),
    )
    stt_allow_model_download: bool = Field(
        default=False,
        validation_alias=AliasChoices("MATLP_STT_ALLOW_MODEL_DOWNLOAD", "STT_ALLOW_MODEL_DOWNLOAD"),
    )
    tts_provider: str = Field(
        default="macos_say",
        validation_alias=AliasChoices("MATLP_TTS_PROVIDER", "TTS_PROVIDER"),
    )
    tts_voice: str | None = Field(
        default=None,
        validation_alias=AliasChoices("MATLP_TTS_VOICE", "TTS_VOICE"),
    )
    tts_model_dir: Path = Field(
        default=Path("./data/models/tts"),
        validation_alias=AliasChoices("MATLP_TTS_MODEL_DIR", "TTS_MODEL_DIR"),
    )
    audio_max_size_mb: int = Field(
        default=25,
        ge=1,
        le=200,
        validation_alias=AliasChoices("MATLP_AUDIO_MAX_SIZE_MB", "AUDIO_MAX_SIZE_MB"),
    )
    audio_max_duration_seconds: int = Field(
        default=600,
        ge=5,
        le=3600,
        validation_alias=AliasChoices("MATLP_AUDIO_MAX_DURATION_SECONDS", "AUDIO_MAX_DURATION_SECONDS"),
    )
    audio_retention_enabled: bool = Field(
        default=True,
        validation_alias=AliasChoices("MATLP_AUDIO_RETENTION_ENABLED", "AUDIO_RETENTION_ENABLED"),
    )
    audio_storage_path: str = Field(
        default="voice/audio",
        validation_alias=AliasChoices("MATLP_AUDIO_STORAGE_PATH", "AUDIO_STORAGE_PATH"),
    )
    allow_external_speech_providers: bool = Field(
        default=False,
        validation_alias=AliasChoices(
            "MATLP_ALLOW_EXTERNAL_SPEECH_PROVIDERS",
            "ALLOW_EXTERNAL_SPEECH_PROVIDERS",
        ),
    )

    # Four Selected Voice API Providers (Sarvam AI, Groq, ElevenLabs)
    sarvam_api_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("SARVAM_API_KEY", "MATLP_SARVAM_API_KEY"),
    )
    groq_api_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("GROQ_API_KEY", "MATLP_GROQ_API_KEY"),
    )
    elevenlabs_api_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("ELEVENLABS_API_KEY", "MATLP_ELEVENLABS_API_KEY"),
    )
    stt_primary_provider: str = Field(
        default="sarvam",
        validation_alias=AliasChoices("MATLP_STT_PRIMARY_PROVIDER", "STT_PRIMARY_PROVIDER"),
    )
    stt_fallback_provider: str = Field(
        default="groq",
        validation_alias=AliasChoices("MATLP_STT_FALLBACK_PROVIDER", "STT_FALLBACK_PROVIDER"),
    )
    tts_primary_provider: str = Field(
        default="sarvam",
        validation_alias=AliasChoices("MATLP_TTS_PRIMARY_PROVIDER", "TTS_PRIMARY_PROVIDER"),
    )
    tts_fallback_provider: str = Field(
        default="elevenlabs",
        validation_alias=AliasChoices("MATLP_TTS_FALLBACK_PROVIDER", "TTS_FALLBACK_PROVIDER"),
    )
    sarvam_base_url: str = Field(
        default="https://api.sarvam.ai",
        validation_alias=AliasChoices("MATLP_SARVAM_BASE_URL", "SARVAM_BASE_URL"),
    )
    translation_provider: str = Field(
        default="granite",
        validation_alias=AliasChoices("MATLP_TRANSLATION_PROVIDER", "TRANSLATION_PROVIDER"),
    )
    watsonx_quota_cooldown_seconds: int = Field(
        default=21600,
        ge=10,
        le=86400,
        validation_alias=AliasChoices(
            "MATLP_WATSONX_QUOTA_COOLDOWN_SECONDS",
            "WATSONX_QUOTA_COOLDOWN_SECONDS",
        ),
    )
    sarvam_translate_model: str = Field(
        default="sarvam-translate:v1",
        validation_alias=AliasChoices("MATLP_SARVAM_TRANSLATE_MODEL", "SARVAM_TRANSLATE_MODEL"),
    )
    sarvam_translate_timeout_seconds: float = Field(
        default=30.0,
        ge=1.0,
        le=120.0,
        validation_alias=AliasChoices(
            "MATLP_SARVAM_TRANSLATE_TIMEOUT_SECONDS",
            "SARVAM_TRANSLATE_TIMEOUT_SECONDS",
        ),
    )
    sarvam_stt_model: str = Field(
        default="saaras:v4",
        validation_alias=AliasChoices("MATLP_SARVAM_STT_MODEL", "SARVAM_STT_MODEL"),
    )
    sarvam_tts_model: str = Field(
        default="bulbul:v4-flash",
        validation_alias=AliasChoices("MATLP_SARVAM_TTS_MODEL", "SARVAM_TTS_MODEL"),
    )
    sarvam_tts_default_speaker: str = Field(
        default="shubh_enhi_ads",
        validation_alias=AliasChoices("MATLP_SARVAM_TTS_DEFAULT_SPEAKER", "SARVAM_TTS_DEFAULT_SPEAKER"),
    )
    groq_base_url: str = Field(
        default="https://api.groq.com/openai/v1",
        validation_alias=AliasChoices("MATLP_GROQ_BASE_URL", "GROQ_BASE_URL"),
    )
    groq_stt_model: str = Field(
        default="whisper-large-v3",
        validation_alias=AliasChoices("MATLP_GROQ_STT_MODEL", "GROQ_STT_MODEL"),
    )
    groq_chat_model: str = Field(
        default="openai/gpt-oss-120b",
        validation_alias=AliasChoices("MATLP_GROQ_CHAT_MODEL", "GROQ_CHAT_MODEL"),
    )
    groq_chat_timeout_seconds: float = Field(
        default=30.0,
        ge=1.0,
        le=120.0,
        validation_alias=AliasChoices("MATLP_GROQ_CHAT_TIMEOUT_SECONDS", "GROQ_CHAT_TIMEOUT_SECONDS"),
    )
    quiz_provider: str = Field(
        default="granite",
        validation_alias=AliasChoices("MATLP_QUIZ_PROVIDER", "QUIZ_PROVIDER"),
    )
    quiz_http_max_retries: int = Field(
        default=1,
        ge=0,
        le=3,
        validation_alias=AliasChoices("MATLP_QUIZ_HTTP_MAX_RETRIES", "QUIZ_HTTP_MAX_RETRIES"),
    )
    elevenlabs_base_url: str = Field(
        default="https://api.elevenlabs.io/v1",
        validation_alias=AliasChoices("MATLP_ELEVENLABS_BASE_URL", "ELEVENLABS_BASE_URL"),
    )
    elevenlabs_tts_model: str = Field(
        default="eleven_v4",
        validation_alias=AliasChoices("MATLP_ELEVENLABS_TTS_MODEL", "ELEVENLABS_TTS_MODEL"),
    )
    elevenlabs_default_voice_id: str | None = Field(
        default=None,
        validation_alias=AliasChoices("MATLP_ELEVENLABS_DEFAULT_VOICE_ID", "ELEVENLABS_DEFAULT_VOICE_ID"),
    )
    speech_http_max_retries: int = Field(
        default=1,
        ge=0,
        le=3,
        validation_alias=AliasChoices("MATLP_SPEECH_HTTP_MAX_RETRIES", "SPEECH_HTTP_MAX_RETRIES"),
    )

    # Phase 7 PostgreSQL, Auth, Authorization & Security Hardening
    # Never hardcode database credentials in source defaults; load via DATABASE_URL in .env.
    database_url: str | None = Field(
        default=None,
        validation_alias=AliasChoices("DATABASE_URL", "MATLP_DATABASE_URL"),
    )
    db_pool_size: int = Field(default=5, ge=1, le=50)
    db_max_overflow: int = Field(default=10, ge=0, le=100)
    db_pool_timeout: float = Field(default=30.0, ge=1.0, le=120.0)
    db_connect_timeout: int = Field(default=5, ge=1, le=60)
    db_echo: bool = Field(default=False)

    jwt_secret_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("JWT_SECRET_KEY", "MATLP_JWT_SECRET_KEY"),
    )
    jwt_algorithm: str = Field(
        default="HS256",
        validation_alias=AliasChoices("JWT_ALGORITHM", "MATLP_JWT_ALGORITHM"),
    )
    jwt_access_token_expire_minutes: int = Field(
        default=15,
        ge=1,
        le=1440,
        validation_alias=AliasChoices(
            "JWT_ACCESS_TOKEN_EXPIRE_MINUTES",
            "ACCESS_TOKEN_EXPIRE_MINUTES",
            "MATLP_JWT_ACCESS_TOKEN_EXPIRE_MINUTES",
        ),
    )
    jwt_refresh_token_expire_days: int = Field(
        default=7,
        ge=1,
        le=90,
        validation_alias=AliasChoices(
            "JWT_REFRESH_TOKEN_EXPIRE_DAYS",
            "REFRESH_TOKEN_EXPIRE_DAYS",
            "MATLP_JWT_REFRESH_TOKEN_EXPIRE_DAYS",
        ),
    )
    jwt_issuer: str = Field(default="matlp-ai")
    jwt_audience: str = Field(default="matlp-ai-api")
    password_hash_scheme: str = Field(default="argon2id")

    require_authentication: bool = Field(default=True)
    allow_legacy_header_auth: bool = Field(default=False)
    hide_inaccessible_as_404: bool = Field(default=True)
    refresh_cookie_name: str = Field(default="matlp_refresh_token")
    refresh_cookie_secure: bool = Field(default=False)
    refresh_cookie_samesite: str = Field(default="lax")

    cors_allowed_origins: list[str] = Field(
        default_factory=lambda: [
            "http://localhost:3000",
            "http://127.0.0.1:3000",
            "http://localhost:5173",
            "http://127.0.0.1:5173",
        ]
    )
    rate_limit_enabled: bool = Field(default=True)
    rate_limit_default: str = Field(default="120/minute")
    rate_limit_auth: str = Field(default="10/minute")
    rate_limit_upload: str = Field(default="20/minute")
    rate_limit_ai: str = Field(default="30/minute")
    rate_limit_voice: str = Field(default="25/minute")
    expose_debug_errors: bool = Field(default=False)

    @model_validator(mode="after")
    def _validate_security_invariants(self) -> "Settings":
        if "*" in self.cors_allowed_origins:
            raise ValueError(
                "Wildcard '*' is not allowed in cors_allowed_origins when credentials are enabled."
            )
        if self.app_env.strip().lower() == "production":
            if self.allow_legacy_header_auth:
                raise ValueError("allow_legacy_header_auth cannot be enabled in production.")
            if not self.require_authentication:
                raise ValueError("require_authentication cannot be disabled in production.")
            if not self.database_url or not self.database_url.strip():
                raise ValueError("Production requires DATABASE_URL to be configured.")
            secret = self.jwt_secret_key.get_secret_value().strip() if self.jwt_secret_key else ""
            if len(secret) < 32 or "changeme" in secret.lower() or "replace-with" in secret.lower():
                raise ValueError("Production requires JWT_SECRET_KEY with at least 32 non-placeholder characters.")
        return self

    def __repr_args__(self) -> list[tuple[str | None, Any]]:
        """Mask sensitive database credentials in repr/str output."""
        args: list[tuple[str | None, Any]] = []
        for name, value in super().__repr_args__():
            if name == "database_url":
                args.append((name, sanitize_database_url(value)))
            else:
                args.append((name, value))
        return args

    def require_database_url(self) -> str:
        """Return configured database URL or raise a clear configuration error."""
        raw = (self.database_url or "").strip()
        if not raw:
            if ENV_FILE.exists() and ENV_FILE.stat().st_size == 0:
                detail = f"({ENV_FILE} exists but is empty: 0 bytes)"
            elif not ENV_FILE.exists():
                detail = f"({ENV_FILE} was not found)"
            else:
                detail = f"(not set in {ENV_FILE} or OS environment)"
            raise DatabaseUnavailableError(
                f"DATABASE_URL is not configured {detail}. Set DATABASE_URL in {ENV_FILE} or environment variables."
            )
        return raw

    def masked_summary(self) -> dict[str, Any]:
        """Return safe non-secret diagnostic configuration metadata for inspection/logging."""
        return {
            "app_name": self.app_name,
            "app_env": self.app_env,
            "storage_root": str(self.storage_root),
            "chroma_persist_dir": str(self.chroma_persist_dir),
            "database_configured": bool((self.database_url or "").strip()),
            "database_url_masked": sanitize_database_url(self.database_url),
            "jwt_configured": bool(self.jwt_secret_key and self.jwt_secret_key.get_secret_value().strip()),
            "watsonx_configured": bool(
                self.ibm_cloud_api_key
                and self.ibm_cloud_api_key.get_secret_value().strip()
                and (self.watsonx_project_id or "").strip()
                and (self.watsonx_url or "").strip()
                and (self.watsonx_model_id or "").strip()
            ),
            "stt_provider": self.stt_primary_provider,
            "stt_fallback_provider": self.stt_fallback_provider,
            "tts_provider": self.tts_primary_provider,
            "tts_fallback_provider": self.tts_fallback_provider,
            "translation_provider": self.translation_provider,
            "quiz_provider": self.quiz_provider,
            "groq_chat_model": self.groq_chat_model,
            "sarvam_translate_model": self.sarvam_translate_model,
            "sarvam_configured": bool(self.sarvam_api_key and self.sarvam_api_key.get_secret_value().strip()),
            "groq_configured": bool(self.groq_api_key and self.groq_api_key.get_secret_value().strip()),
            "elevenlabs_configured": bool(self.elevenlabs_api_key and self.elevenlabs_api_key.get_secret_value().strip()),
            "cors_allowed_origins": list(self.cors_allowed_origins),
        }

    @property
    def audio_max_size_bytes(self) -> int:
        """Return the voice audio upload size limit in bytes."""
        return self.audio_max_size_mb * 1024 * 1024

    @property
    def max_upload_size_bytes(self) -> int:
        """Return the upload size limit in bytes."""
        return self.max_upload_size_mb * 1024 * 1024


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached centralized Settings instance."""
    return Settings()


def clear_settings_cache() -> None:
    """Clear the cached Settings instance (useful when environment overrides change in tests)."""
    get_settings.cache_clear()
