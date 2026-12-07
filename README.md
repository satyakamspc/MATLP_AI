# MATLP_AI — Multilingual Course Content Translator Agent

AI-powered academic document processing, translation, retrieval-augmented learning, voice interaction, and document reconstruction platform (Modular Monolith + React SPA).

## Implementation Status

- **Module 1 (Document Processing)**: Implemented (PDF with tables/equations, DOCX, and PPTX extraction, reading-order resolution, relationship linking, validation).
- **Module 2 (OCR & Extraction Validation)**: Implemented (OpenCV preprocessing, selective OCR, Tesseract adapter, duplicate/uncertainty detection, review & correction workflow). Live OCR requires `tesseract` installed locally (`brew install tesseract`).
- **Module 3 (Privacy Detection)**: Implemented (Presidio Analyzer + spaCy `en_core_web_sm` + custom regexes, review workflow, masking/pseudonymization/redaction, sanitization history).
- **Academic Glossary & Module 4 (Translation Engine)**: Implemented (Glossary CRUD/import/export, language capability registry, context/math/prompt builders, response validator, user-isolated cache, explicit approve/reject review, IBM watsonx.ai Granite client). Live translation requires IBM Cloud credentials in `.env`.
- **Module 5 (Multilingual RAG)**: Implemented (structure-aware chunking, cached SentenceTransformers multilingual embeddings, persistent ChromaDB store, hybrid semantic + lexical retrieval, lifecycle & re-index diagnostics).
- **Module 6 (Learning Assistant)**: Implemented (all 8 pedagogical modes: `explain`, `simplify`, `worked_example`, `analogy`, `prerequisites`, `compare`, `quiz`, `chapter_summary`; document-scoped conversation memory, quiz generation/listing/grading, verified block citations, shared Granite client).
- **Module 7 (Document Reconstruction)**: Implemented (format-independent IR, PDF/DOCX/PPTX export in `layout_preserving` & `clean_academic` modes, Indic/Unicode `FontRegistry`, overflow handling, independent export validation, background jobs, and secure downloads). See [docs/reconstruction.md](docs/reconstruction.md).
- **Module 8 (Voice Processing)**: Implemented (local-first STT via `FasterWhisperSttProvider`, binary audio validation, transcription editing & confirmation, Learning Assistant integration, academic speech normalization, local TTS via `MacOsSayTtsProvider`/`PiperTtsProvider`, retention controls, and `ProcessingJob` tracking). See [docs/voice.md](docs/voice.md).
- **Phase 7 (Persistence, Auth, RBAC & Security)**: Implemented (PostgreSQL + SQLAlchemy 2.x + Alembic migrations across 23 tables, Argon2id, JWT access + rotating `HttpOnly` refresh tokens, strict cross-user isolation, rate limiting, CORS & security headers, backup/restore). See [docs/database_and_security.md](docs/database_and_security.md).
- **Phase 8–9 (Frontend & Full-System Integration)**: Implemented (React 19 + JavaScript/JSX + Vite + Tailwind CSS + Recharts + Axios in `frontend/` with obsidian-cobalt reference UI, in-memory JWT storage, clickable citation navigation, full backend/frontend integration & end-to-end tests). See [docs/phase-9-audit.md](docs/phase-9-audit.md) and [docs/phase-9-report.md](docs/phase-9-report.md).

---

## Local Setup Instructions (macOS / 16 GB Apple Silicon or Intel)

### 1. Prerequisites
- **Python 3.12 or 3.13** (`uv` recommended)
- **Node.js 20+ and npm** (verified on Node `v24.15.0` / npm `11.12.1`)
- **PostgreSQL 16+** (`brew install postgresql@18`)
- Optional for live OCR: `brew install tesseract tesseract-lang`

### 2. Install Backend & Frontend Dependencies
```bash
# Backend virtualenv + editable install
uv venv --python 3.13 .venv
source .venv/bin/activate
uv pip install -e ".[dev]"

# Verify/install spaCy English model for Module 3 Presidio NER
python -m spacy download en_core_web_sm

# Frontend dependencies
cd frontend
npm install
cd ..
```

### 3. Configure Environment Variables

All backend and Alembic settings are centralized in [`backend/core/config.py`](backend/core/config.py) via Pydantic Settings (`get_settings()`) reading from the repository root `.env` file (with runtime environment variable overrides). Frontend public settings use Vite `VITE_*` variables (`frontend/.env.example`) and never include backend secrets.

```bash
cp .env.example .env
# Optional (only needed when deploying frontend separately from the Vite dev proxy):
# cp frontend/.env.example frontend/.env
```
Generate a strong local JWT secret and set `JWT_SECRET_KEY` in `.env`:
```bash
python -c "import secrets; print('JWT_SECRET_KEY=' + secrets.token_urlsafe(48))"
```
- **Required**: Update `DATABASE_URL` in `.env` with your local PostgreSQL username, password, host, port, and database name (no database credentials are hardcoded in source code or `backend/alembic.ini`).
- Leave `IBM_CLOUD_API_KEY`, `WATSONX_PROJECT_ID`, `WATSONX_URL`, and `WATSONX_MODEL_ID` unset unless using live IBM watsonx.ai inference.
- Keep `MATLP_STT_ALLOW_MODEL_DOWNLOAD=false` unless you explicitly want FasterWhisper to download speech models on first transcription.
- See [docs/environment-configuration-report.md](docs/environment-configuration-report.md) for the complete environment variable reference and secrets hygiene rules.

### 4. Start PostgreSQL & Run Migrations
```bash
brew services start postgresql@18
createuser -P matlp_ai   # enter password matlp_ai (or update DATABASE_URL in .env)
createdb -O matlp_ai matlp_ai

source .venv/bin/activate
alembic -c backend/alembic.ini upgrade head
python -m backend.db.bootstrap create-admin --email admin@example.com
```

### 5. Start the Application
Run in two terminals from the repository root:
```bash
# Terminal 1 — FastAPI Backend (http://127.0.0.1:8000)
source .venv/bin/activate
uvicorn backend.main:app --reload --port 8000

# Terminal 2 — Vite React Frontend (http://localhost:5173)
cd frontend
npm run dev
```
Open **http://localhost:5173** in your browser. Vite automatically proxies `/api/*` and `/health` to `http://127.0.0.1:8000`.

### 6. Run Tests & Production Build Check
```bash
# Full Backend Suite (unit + integration + E2E workflows)
.venv/bin/pytest -v

# Frontend production bundle & Vitest suite
cd frontend
npm run build
npm test
```

### 7. Stop the Application
- Stop Vite and Uvicorn with `Ctrl+C` in each terminal.
- Optionally stop PostgreSQL: `brew services stop postgresql@18`.

---

## Troubleshooting

| Symptom | Likely Cause | Resolution |
| :--- | :--- | :--- |
| `DATABASE_URL is not configured` or `password authentication failed` | Missing `.env` / `DATABASE_URL` or PostgreSQL role/password mismatch | Copy `.env.example` to `.env`, set `DATABASE_URL` to a valid local PostgreSQL role/database, and ensure PostgreSQL is running |
| `JWT_SECRET_KEY` configuration error on `/auth/register` or `/login` | Missing `JWT_SECRET_KEY` in `.env` | Generate a >=32-char secret via `secrets.token_urlsafe(48)` and add to `.env` |
| `watsonx_not_configured` error during translation/AI chat | IBM watsonx.ai credentials are unset | Expected honest failure without credentials; set `IBM_CLOUD_API_KEY`, `WATSONX_PROJECT_ID`, `WATSONX_URL`, `WATSONX_MODEL_ID` in `.env` for live Granite inference |
| `ENGINE_UNAVAILABLE` on scanned PDF OCR | `tesseract` binary or language pack missing | Install via `brew install tesseract tesseract-lang` |
| Missing Indic glyph warnings in PDF export | Local system lacks TTF/TTC font for a regional script | Place `.ttf`/`.ttc` fonts (e.g. Noto Sans Devanagari/Odia/Tamil) inside `CUSTOM_FONTS_DIR` (`./data/fonts`) |

---

## API Overview (`/api/v1`)

- **Health**: `GET /health`
- **Auth & Admin**: `POST /auth/register`, `POST /auth/login`, `POST /auth/refresh`, `POST /auth/logout`, `GET /auth/me`, `PATCH /auth/me`, `POST /auth/change-password`, `GET /auth/sessions`, `DELETE /auth/sessions/{session_id}`, `GET /admin/users`
- **Documents**: `POST /documents/upload`, `GET /documents`, `GET /documents/{document_id}`, `GET /documents/{document_id}/pages/{page_number}`, `GET /documents/{document_id}/assets/{asset_id}`, `GET /documents/{document_id}/job`, `DELETE /documents/{document_id}`
- **OCR**: `POST /ocr/documents/{document_id}/run`, `GET /ocr/documents/{document_id}/review`, `PATCH /ocr/documents/{document_id}/blocks/{block_id}`
- **Privacy**: `POST /privacy/documents/{document_id}/scan`, `GET /privacy/documents/{document_id}/report`, `GET /privacy/documents/{document_id}/detections`, `POST /privacy/documents/{document_id}/review`, `PUT /privacy/documents/{document_id}/rules`, `POST /privacy/documents/{document_id}/sanitize`, `GET /privacy/documents/{document_id}/sanitizations`
- **Glossary**: `POST /glossary`, `GET /glossary`, `POST /glossary/import`, `GET /glossary/export`, `GET /glossary/{glossary_entry_id}`, `PATCH /glossary/{glossary_entry_id}`, `DELETE /glossary/{glossary_entry_id}`
- **Translation**: `GET /translation/languages`, `GET /translation/languages/{language_code}`, `GET /translation/recent`, `POST /translation/documents/{document_id}/blocks/{block_id}`, `POST /translation/documents/{document_id}/sections/{section_id}`, `POST /translation/documents/{document_id}`, `GET /translation/documents/{document_id}`, `GET /translation/documents/{document_id}/jobs/{job_id}`, `GET /translation/documents/{document_id}/history`, `PATCH /translation/documents/{document_id}/blocks/{block_id}`, `POST /translation/documents/{document_id}/blocks/{block_id}/review`
- **RAG**: `POST /rag/documents/{document_id}/index`, `POST /rag/documents/{document_id}/reindex`, `GET /rag/documents/{document_id}/status`, `GET /rag/documents/{document_id}/diagnostics`, `GET /rag/documents/{document_id}/chunks`, `DELETE /rag/documents/{document_id}`, `POST /rag/search`
- **Learning Assistant**: `POST /learning/conversations`, `GET /learning/conversations`, `GET/DELETE /learning/conversations/{conversation_id}`, `POST/GET /learning/conversations/{conversation_id}/messages`, `GET /learning/conversations/{conversation_id}/citations`, `POST /learning/documents/{document_id}/{explain,summarize,compare,quiz}`, `GET /learning/documents/{document_id}/quizzes`, `GET /learning/documents/{document_id}/quiz/{quiz_id}`, `POST /learning/documents/{document_id}/quiz/{quiz_id}/submit`, `GET /learning/documents/{document_id}/quiz/{quiz_id}/attempts`
- **Reconstruction & Exports**: `GET /reconstruction/formats`, `POST /reconstruction/documents/{document_id}/export`, `GET /reconstruction/exports`, `GET /reconstruction/jobs/{job_id}`, `GET /reconstruction/jobs/{job_id}/report`, `GET /reconstruction/jobs/{job_id}/download`, `POST /reconstruction/jobs/{job_id}/cancel`, `DELETE /reconstruction/jobs/{job_id}`
- **Voice**: `GET /voice/languages`, `GET /voice/voices`, `POST /voice/audio/upload`, `POST /voice/transcribe`, `POST /voice/interact`, `GET /voice/transcriptions`, `GET/PATCH/DELETE /voice/transcriptions/{transcription_id}`, `POST /voice/transcriptions/{transcription_id}/{confirm,submit}`, `POST /voice/tts/synthesize`, `GET /voice/audio`, `GET/DELETE /voice/audio/{audio_id}`, `GET /voice/audio/{audio_id}/download`, `GET /voice/jobs`, `GET /voice/jobs/{job_id}`, `POST /voice/jobs/{job_id}/cancel`
