# Centralized Environment Configuration & Secrets Management Report

## 1. Executive Summary

All environment-specific configuration, service connection strings, model identifiers, storage paths, and authentication/LLM credentials across **MATLP_AI** are centralized through Pydantic Settings (`backend/core/config.py`) reading from a root `.env` file (with runtime environment variable precedence) and Vite public variables (`VITE_*`) on the frontend.

No database passwords, API keys, or signing secrets remain hardcoded in source files or `backend/alembic.ini`.

---

## 2. Audit Findings & Remediations

| Area | Finding Prior to Hardening | Remediation Implemented |
| :--- | :--- | :--- |
| `backend/core/config.py` | `database_url` carried a hardcoded default (`postgresql+psycopg://matlp_ai:matlp_ai@localhost:5432/matlp_ai`); `app_host` / `app_port` were implicit; `repr(settings)` could display unmasked DB passwords; production validator did not explicitly reject missing `DATABASE_URL` or placeholder JWT secrets. | Removed hardcoded database credentials (`database_url` defaults to `None`); added `require_database_url()`, `sanitize_database_url()`, `__repr_args__` credential masking, `masked_summary()`, `clear_settings_cache()`, `app_host`/`app_port`, canonical `AliasChoices`, and production validation rejecting missing `DATABASE_URL` and placeholder `JWT_SECRET_KEY` values. |
| `backend/core/logging.py` | `StructuredFormatter` logged messages/extras without automated secret scrubbing. | Added `redact_secrets()` masking URL userinfo passwords (`scheme://user:***@host`), `Bearer` tokens, and inline secret key/value pairs in messages, extra fields, and tracebacks. |
| `backend/db/session.py` | `DatabaseManager` read `settings.database_url` directly without checking for missing configuration. | Updated `DatabaseManager.__init__`, `_build_engine`, and `get_database_manager` to call `settings.require_database_url()`, raising `DatabaseUnavailableError` with an actionable `.env` message when unset. |
| `backend/alembic/env.py` & `backend/alembic.ini` | `backend/alembic.ini` contained placeholder `sqlalchemy.url = driver://user:pass@localhost/dbname` and `backend/alembic/env.py` passed raw INI config to `engine_from_config()` with `target_metadata = None`. | Removed placeholder `sqlalchemy.url` from `backend/alembic.ini`, set `prepend_sys_path = %(here)s/..`, configured `target_metadata = Base.metadata` with `backend.models` imported, and updated `_resolve_url()` to call `clear_settings_cache()` + `get_settings().require_database_url()` (ignoring static/stale INI values while honoring explicit programmatic test overrides) in both offline and online migration modes. |
| `frontend/vite.config.ts` & `frontend/` | Vite dev server port (`5173`) and backend proxy target (`http://127.0.0.1:8000`) were fixed literals; no `frontend/.env.example` or `vite-env.d.ts` existed. | Updated `frontend/vite.config.ts` to read `VITE_DEV_PORT` and `VITE_DEV_PROXY_TARGET` via `loadEnv`; added `frontend/src/vite-env.d.ts` and `frontend/.env.example`. Verified `frontend/src/` references only `VITE_API_BASE_URL` and contains zero backend secrets. |
| `.gitignore` & `.env.example` | `.gitignore` covered only `.env` and `.env.local`; `.env.example` shipped `matlp_ai:matlp_ai` DB credentials and omitted `APP_HOST`, `APP_PORT`, `DB_ECHO`, security flags, and `VITE_*` variables. | Expanded `.gitignore` to ignore `.env`, `.env.*`, `frontend/.env`, `frontend/.env.*`, `*.pem`, `*.key`, `*.crt`, `*.p12`, `*.secrets`, `*.db`, `*.sqlite*`, while keeping `!.env.example` and `!frontend/.env.example`. Updated `.env.example` with non-secret placeholders covering all backend modules and Vite frontend settings. |

---

## 3. Centralized Configuration Inventory

### Backend (`backend/core/config.py`)

Loaded once per process via `get_settings()` (or explicitly uncached via `Settings(_env_file=...)` / `clear_settings_cache()`):

- **Application & Server**: `APP_NAME`, `APP_ENV`, `APP_VERSION`, `LOG_LEVEL`, `APP_HOST`/`HOST`, `APP_PORT`/`PORT`
- **PostgreSQL & Pool**: `DATABASE_URL` (`MATLP_DATABASE_URL`), `DB_POOL_SIZE`, `DB_MAX_OVERFLOW`, `DB_POOL_TIMEOUT`, `DB_CONNECT_TIMEOUT`, `DB_ECHO`
- **JWT & Security**: `JWT_SECRET_KEY` (`MATLP_JWT_SECRET_KEY`, `SecretStr`), `JWT_ALGORITHM`, `JWT_ACCESS_TOKEN_EXPIRE_MINUTES` (`ACCESS_TOKEN_EXPIRE_MINUTES`), `JWT_REFRESH_TOKEN_EXPIRE_DAYS` (`REFRESH_TOKEN_EXPIRE_DAYS`), `JWT_ISSUER`, `JWT_AUDIENCE`, `PASSWORD_HASH_SCHEME`, `REQUIRE_AUTHENTICATION`, `ALLOW_LEGACY_HEADER_AUTH`, `HIDE_INACCESSIBLE_AS_404`, `REFRESH_COOKIE_NAME`, `REFRESH_COOKIE_SECURE`, `REFRESH_COOKIE_SAMESITE`, `CORS_ALLOWED_ORIGINS`, `RATE_LIMIT_*`, `EXPOSE_DEBUG_ERRORS`
- **Storage & Uploads**: `STORAGE_ROOT` (`DOCUMENT_STORAGE_PATH`), `MAX_UPLOAD_SIZE_MB` (`UPLOAD_MAX_SIZE_MB`)
- **OCR (Module 2)**: `OCR_DEFAULT_LANGUAGE`, `OCR_CONFIDENCE_THRESHOLD`, `OCR_RENDER_DPI`, `TESSERACT_CMD`
- **Privacy (Module 3)**: `SPACY_MODEL`, `PRIVACY_DEFAULT_MIN_CONFIDENCE`
- **IBM watsonx.ai Granite (Modules 4 & 6)**: `IBM_CLOUD_API_KEY` (`WATSONX_API_KEY`, `SecretStr`), `WATSONX_PROJECT_ID`, `WATSONX_URL`, `WATSONX_MODEL_ID`, `WATSONX_TIMEOUT_SECONDS`, `WATSONX_MAX_RETRIES`, `WATSONX_RETRY_BACKOFF_SECONDS`
- **RAG & Learning (Modules 5 & 6)**: `CHROMA_PERSIST_DIR` (`CHROMA_PERSIST_DIRECTORY`), `EMBEDDING_MODEL_NAME` (`EMBEDDING_MODEL`), `RAG_CHUNK_MAX_CHARS`, `RAG_CHUNK_OVERLAP_CHARS`, `RAG_DEFAULT_TOP_K`, `RAG_MIN_RELEVANCE_SCORE`, `LEARNING_MEMORY_WINDOW`, `LEARNING_MAX_CONTEXT_CHARS`
- **Document Reconstruction (Module 7)**: `CUSTOM_FONTS_DIR`, `RECONSTRUCTION_DEFAULT_DPI`
- **Voice Processing (Module 8)**: `MATLP_STT_*` / `STT_*`, `MATLP_TTS_*` / `TTS_*`, `MATLP_AUDIO_*` / `AUDIO_*`, `MATLP_ALLOW_EXTERNAL_SPEECH_PROVIDERS`

### Frontend (`frontend/`)

- `VITE_API_BASE_URL` (read by `frontend/src/api/client.ts`)
- `VITE_DEV_PORT`, `VITE_DEV_PROXY_TARGET` (read by Vite dev server in `frontend/vite.config.ts`)

---

## 4. Verification Results

Executed after final configuration edits:

1. **Backend Test Suite (`.venv/bin/pytest -v`)**:
   - **Result**: **79 passed, 5 warnings in 18.89s** (0 failures, 0 skipped).
   - Includes `tests/unit/test_environment_config.py` (7 tests) verifying `.env` loading, alias resolution, environment variable overrides, missing mandatory variable errors, FastAPI/Alembic `DATABASE_URL` unification, ignoring stale `alembic.ini` URLs, secret redaction in `repr`/`masked_summary`/`StructuredFormatter` logs, frontend zero-secret guarantees, `.gitignore` rules, and isolated test configuration.
2. **Frontend TypeScript Check, Bundle & Unit Suite (`cd frontend && npm run build && npm test`)**:
   - `tsc -b && vite build`: passed (`dist/` built in `1.22s`).
   - `vitest run`: **Test Files 2 passed (2), Tests 8 passed (8)**.
3. **Live Alembic Environment Check (`.venv/bin/alembic current`)**:
   - With no `.env` file present in this workspace, Alembic exited cleanly with:
     `DatabaseUnavailableError: DATABASE_URL is not configured. Copy .env.example to .env and set DATABASE_URL.`
   - Note: Live PostgreSQL connectivity was **not** established in this workspace because no `.env` file containing local PostgreSQL credentials has been created yet (existing `.env` files were never created or overwritten). Once `.env` is configured from `.env.example`, run `alembic current` and `alembic upgrade head` against your local PostgreSQL instance.
