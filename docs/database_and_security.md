# PostgreSQL Persistence, Migrations, Authentication & Security Guide (Phase 7)

## Architecture Summary

MATLP_AI uses a unified three-tier local persistence design:
1. **PostgreSQL 18 + SQLAlchemy 2.x + Alembic**: Structured relational persistence across all 23 tables (`users`, `refresh_tokens`, `documents`, `document_pages`, `document_sections`, `document_blocks`, `document_assets`, `processing_jobs`, `ocr_corrections`, `privacy_reports`, `privacy_detections`, `privacy_sanitizations`, `glossary_entries`, `translation_records`, `rag_indexes`, `rag_chunk_refs`, `conversations`, `conversation_messages`, `quizzes`, `quiz_attempts`, `export_jobs`, `audio_assets`, `voice_transcriptions`).
2. **Local Filesystem (`StorageBackend`)**: Stores binary originals, extracted PNGs, preprocessed OCR images, generated PDF/DOCX/PPTX exports, and WAV/audio assets under opaque internal keys referenced strictly by database records.
3. **ChromaDB (`CHROMA_PERSIST_DIR`)**: Retains vector embeddings constrained by PostgreSQL ownership verification and `owner_scope` + `document_id` metadata filters.

*Cross-store consistency*: Database writes use ACID transactions (`DatabaseManager.session_scope()`). Orphaned uploaded files are deleted if database persistence fails; document deletion cleans ChromaDB vectors, PostgreSQL rows, and filesystem artifacts cleanly without pretending multi-store transactions are atomic. Missing export files mark the DB job row `failed` rather than returning bogus files.

## Local PostgreSQL Setup & Migrations

1. **Ensure PostgreSQL is running locally**:
   ```bash
   # On macOS (PostgreSQL 18 installed under /Library/PostgreSQL/18/bin):
   /Library/PostgreSQL/18/bin/pg_isready -h localhost -p 5432
   ```
   Or create a project-local cluster:
   ```bash
   /Library/PostgreSQL/18/bin/initdb -D ./data/pgdata -U matlp_ai --auth=scram-sha-256 --pwfile=<(echo matlp_ai)
   /Library/PostgreSQL/18/bin/pg_ctl -D ./data/pgdata -l ./data/pg.log -o "-p 5432" start
   /Library/PostgreSQL/18/bin/createdb -h localhost -p 5432 -U matlp_ai matlp_ai
   ```
2. **Configure `.env`** (never commit `.env` to git):
   ```bash
   cp .env.example .env
   python -c "import secrets; print('JWT_SECRET_KEY=' + secrets.token_urlsafe(48))" >> .env
   ```
3. **Apply Alembic migrations** (never use `Base.metadata.create_all()` in production):
   ```bash
   source .venv/bin/activate
   alembic upgrade head
   alembic check
   ```
4. **Create first Administrator explicitly** (public registration only creates `role="user"`):
   ```bash
   python -m backend.db.bootstrap create-admin --email admin@university.edu --full-name "Course Admin"
   ```
5. **Legacy unowned JSON backfill (optional safe upgrade)**:
   Unowned JSON files from pre-Phase 7 local directories (`owner_id=None`) are **quarantined** by default (`documents_quarantined`) and never exposed to other users:
   ```bash
   python -m backend.db.bootstrap backfill-legacy --assign-unowned-to-email admin@university.edu
   ```
6. **Start the FastAPI backend**:
   ```bash
   uvicorn backend.main:app --reload
   ```

## Authentication, Authorization & Frontend Token Contract (Phase 8 Readiness)

- `POST /api/v1/auth/register` -> Creates user (`role="user"` enforced, extra `role` rejected with 422; Argon2id hashed password).
- `POST /api/v1/auth/login` -> Returns short-lived Bearer JWT (`access_token`, 15 min default) + sets HttpOnly `SameSite=Lax` cookie (`matlp_refresh_token`, 7 days default) and returns `refresh_token`. Never reveals whether an email exists on failure.
- `POST /api/v1/auth/refresh` -> Rotates refresh token cleanly; **reusing a revoked token revokes its entire token family (`refresh_token_reused`)**.
- `POST /api/v1/auth/logout`, `GET /api/v1/auth/me`, `POST /api/v1/auth/change-password`, `GET/DELETE /api/v1/auth/sessions`
- `GET /api/v1/admin/users` -> Explicit `role="admin"` RBAC required (`403` for normal users).
- **Resource isolation**: All resource routes enforce JWT authentication (`require_authentication=True`) and return consistent `404` responses (`hide_inaccessible_as_404=True`) when User B queries User A's resource IDs.
- **Browser Guidance**: Store short-lived `access_token` in memory (never store long-lived refresh tokens in `localStorage`; rely on HttpOnly refresh cookies with matching `CORS_ALLOWED_ORIGINS`).

## Security Controls

- **Argon2id Password Hashing**: Unique salts, `time_cost=2`, `memory_cost=65536`, transparent rehash support.
- **Rate Limiting**: Process-local sliding-window limiter (`InMemoryRateLimiter`) across auth (`10/minute`), uploads (`20/minute`), AI endpoints (`30/minute`), and voice (`25/minute`). *Note: in-memory limiter is per-process and not distributed across multi-worker deployments.*
- **CORS & Security Headers**: Explicit allowed origins (wildcards rejected with credentials), `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, `Cache-Control: no-store`.
- **Safe Errors & Identifiers**: Malformed/traversal IDs fail with `422 invalid_identifier`; unhandled exceptions return `500 internal_error` without stack traces, DB credentials, or disk paths.

## Backup & Restore Strategy

Backup order (**do not overwrite active user data blindly during restore**):
1. **PostgreSQL dump**:
   ```bash
   pg_dump --format=custom --no-owner --file=backup_matlp_$(date +%F).dump "$DATABASE_URL"
   ```
2. **Local storage & ChromaDB snapshot**:
   ```bash
   tar -czf backup_storage_$(date +%F).tar.gz ./data/documents ./data/exports ./data/voice ./data/chroma
   ```
3. **Recovery order**: Restore PostgreSQL into an isolated/target DB first (`pg_restore --clean --if-exists --dbname="$TARGET_DATABASE_URL" backup_matlp_YYYY-MM-DD.dump`), extract `./data/...`, verify `alembic current` and `GET /health`, then validate sample document + vector counts before switching traffic.
