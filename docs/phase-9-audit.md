# Phase 9 System Audit (`docs/phase-9-audit.md`)

**Date:** 2026-12-06  
**Scope:** End-to-end repository audit across Phases 1–8 (`backend/`, `frontend/`, `backend/migrations/`, `.env.example`, `README.md`, `docs/`).

---

## 1. Implemented Modules & Verified Baseline

| Module | Status | Backing Implementation | Verification Baseline |
| :--- | :--- | :--- | :--- |
| **Module 1: Document Processing** | Implemented | `PdfExtractor` (`pymupdf` + `pdfplumber`), `DocxExtractor`, `PptxExtractor`, `ReadingOrderResolver`, `BlockClassifierAndLinker`, `ExtractionValidator`, `FileValidator` | Unit & integration suites pass |
| **Module 2: OCR & Validation** | Implemented (adapter) | `OcrPreprocessor` (OpenCV), `OcrTargetDetector`, `TesseractOcrEngine` (`pytesseract`), `OcrQualityAndDuplicateValidator`, `OcrService` | Graceful `ENGINE_UNAVAILABLE` verified (`tesseract` CLI not installed on this Mac) |
| **Module 3: Privacy Detection** | Implemented | `PrivacyDetectionEngine` (Presidio + spaCy `en_core_web_sm` + custom regex), `PrivacyMasker`, `PrivacyService` | `en_core_web_sm` installed locally; tests pass |
| **Glossary & Module 4: Translation** | Implemented (external Granite gated) | `GlossaryService`, `LanguageCapabilityRegistry`, `ProtectedSpanManager`, `TranslationPromptBuilder`, `TranslationValidator`, `TranslationCache`, `WatsonxGraniteClient` | Mocked Granite tests pass; live inference explicitly errors `watsonx_not_configured` without IBM creds |
| **Module 5: Multilingual RAG** | Implemented | `StructureAwareChunker`, `FastEmbedEmbeddingProvider`, `ChromaVectorStore`, `HybridRetriever`, `RagService` | Quantized ONNX MiniLM model is cached at build time; BM25 remains available alongside vectors |
| **Module 6: Learning Assistant** | Implemented (external Granite gated) | 8 `LearningMode`s, `LearningContextBuilder`, `ConversationMemoryManager`, `CitationVerifier`, grounded `QuizSet`/`QuizAttempt` persistence | Mocked Granite tests pass |
| **Module 7: Reconstruction & Export** | Implemented | `ReconstructionModelBuilder`, `FontRegistry`, `PdfReconstructor`, `DocxReconstructor`, `PptxReconstructor`, `ExportValidator` | PDF/DOCX/PPTX export + Unicode/Indic font & overflow validation tests pass |
| **Module 8: Multilingual Voice** | Implemented (local-first adapters) | `AudioValidator`, `FasterWhisperSttProvider`, `SpeechToTextService`, `AcademicSpeechNormalizer`, `MacOsSayTtsProvider`/`PiperTtsProvider`, `VoiceJobService` | Mocked STT/TTS tests pass |
| **Phase 7: Persistence & Security** | Implemented | SQLAlchemy 2.x (23 tables), Alembic `0001_initial_schema.py`, Argon2id, JWT access + rotating `HttpOnly` refresh cookies, RBAC, CORS, security headers, process-local rate limiter | All auth/RBAC/isolation tests pass |
| **Phase 8: React Frontend & API Polish** | Implemented (with gaps listed below) | Vite + React 19 + TypeScript + Tailwind CSS v4 + Recharts + Axios + React Router | `tsc -b && vite build` passes; 7 Vitest suites pass |

**Test Baseline at Audit Start:**
- Backend: `70 passed, 5 warnings in 16.88s` (`.venv/bin/pytest -v`).
- Frontend: `2 passed (2)` test files, `7 passed (7)` tests (`vitest run`) + clean `tsc -b && vite build`.

---

## 2. Backend / Frontend Integration Gaps Discovered

1. **CRITICAL — `LearningMode` Enum Mismatch (`frontend/src/types/api.ts`, `AssistantPage.tsx` vs `backend/schemas/learning.py`)**:
   - Backend defines: `"explain"`, `"simplify"`, `"worked_example"`, `"analogy"`, `"prerequisites"`, `"compare"`, `"quiz"`, `"chapter_summary"`.
   - Frontend defined non-existent values `"summarize"`, `"prerequisite_check"`, `"real_world_example"`, `"translate_and_explain"`, which would trigger `422 Unprocessable Content` on `/api/v1/learning/*`.
2. **CRITICAL — `CitationItem` Schema Mismatch & Missing Citation-to-Document Navigation**:
   - Backend `CitationItem` emits `section_heading` and `source_reference`, whereas frontend `types/api.ts` typed `section_id`/`section_title`/`relevance_score`.
   - Citations in `AssistantPage.tsx` and `QuizzesPage.tsx` were non-interactive pills; `DocumentsPage.tsx` did not honor `?page=<n>&block=<block_id>` query parameters to jump to and highlight cited source blocks.
3. **HIGH — Missing Asset Previews in `DocumentsPage.tsx`**:
   - Blocks carrying `asset_id` (extracted images and equation region snapshots) displayed placeholder text instead of fetching authenticated asset bytes via `GET /api/v1/documents/{document_id}/assets/{asset_id}`.
4. **HIGH — Incomplete Language & Job Controls in `TranslationsPage.tsx`**:
   - Source language selector was missing (hardcoded `"auto"`), single-block & section translation triggers were not exposed, background translation (`run_in_background=true`) UI toggle was absent, and `LanguageCapability.known_limitations` were not surfaced to users.
5. **MEDIUM — Capability/Limitation Visibility in `ExportsPage.tsx` & `VoicePage.tsx`**:
   - `ExportsPage.tsx` did not load `GET /api/v1/reconstruction/formats` to display locally available Indian script fonts and font warnings before export.
   - `VoicePage.tsx` did not surface `stt_available`, `tts_available`, or per-language `stt_supported`/`tts_supported`/`limitations` notices honestly from `/api/v1/voice/languages`.
6. **MEDIUM — Cross-Store File Cleanup on Document Deletion (`backend/api/routes/documents.py`)**:
   - Deleting a document cascades `ExportJobModel` rows in DB and deletes `documents/{document_id}` files + ChromaDB chunks, **but orphaned export artifact files under `exports/{job_id}` on `StorageBackend` remained on disk**.
7. **MEDIUM — Inconsistent `validate_identifier()` Coverage Across API Routes**:
   - Path IDs were validated via `validate_identifier()` in `documents.py` and `ocr.py`, but not in `privacy.py`, `translation.py`, `glossary.py`, `rag.py`, `learning.py`, `reconstruction.py`, `voice.py`, or `auth.py`.

---

## 3. Incomplete Modules / Environmental Dependencies

- **OCR (`tesseract`)**: Binary is not installed on the current host (`which tesseract` returns not found). OCR gracefully degrades with `ENGINE_UNAVAILABLE` rather than returning fabricated output.
- **IBM watsonx.ai / Granite**: `IBM_CLOUD_API_KEY`, `WATSONX_PROJECT_ID`, `WATSONX_URL`, and `WATSONX_MODEL_ID` are unset in the workspace; all translation and AI assistant inference requires valid IBM Cloud credentials and explicitly returns `watsonx_not_configured` when absent.
- **Database & Local `.env`**:
  - No `.env` file exists in the repository root yet; `.env.example` provides defaults (`DATABASE_URL` pointing to `matlp_ai:matlp_ai@localhost:5432/matlp_ai`, `JWT_SECRET_KEY` commented out).
  - Running backend without `JWT_SECRET_KEY` causes `/api/v1/auth/register` or `/login` to fail with `ExternalModelConfigurationError` until configured.
  - `.env.example` `CORS_ALLOWED_ORIGINS` omitted `http://127.0.0.1:3000` and `http://127.0.0.1:5173`.
- **STT / Local Voice Models**: `MATLP_STT_ALLOW_MODEL_DOWNLOAD=false` by default (preventing silent large downloads); FasterWhisper & Piper require local models unless running on macOS with `macos_say` TTS.

---

## 4. Database, Security, Performance & Documentation Audit

- **Database & Migrations**: `backend/migrations/versions/0001_initial_schema.py` defines all 23 relational tables cleanly. No new schema changes are required for Phase 9 integration fixes.
- **Security & Logging**:
  - Passwords hashed with Argon2id (`time_cost=2`, `memory_cost=65536`, `parallelism=2`).
  - JWT access tokens kept in React memory only (never `localStorage`/`sessionStorage`); rotating refresh tokens persisted as SHA-256 hashes and delivered via `HttpOnly`, `SameSite=lax` cookies.
  - Resource ownership checks (`assert_resource_access` + `hide_inaccessible_as_404=True`) isolate documents, pages, assets, privacy reports, translations, RAG chunks, conversations, quizzes, exports, voice records, and audio assets per user.
  - Logging audit across `backend/` confirmed zero passwords, API keys, JWTs, or unmasked PII are logged.
- **Documentation Staleness**:
  - `README.md` still states `"Frontend React UI: Planned for Phase 8"` and omits frontend setup/dev/test commands and Phase 8/9 API additions.
  - `docs/architecture.md` omits Phase 8 frontend architecture notes and lists only Modules 1–8 + Phase 7.

---

## 5. Remediation Plan for Phase 9

1. Fix **Backend** orphan export artifact cleanup during `delete_document` and apply `validate_identifier()` consistently across all resource IDs in route handlers.
2. Fix **Frontend** contract mismatches (`LearningMode`, `CitationItem`), add citation deep-linking to `DocumentsPage`, add authenticated image/equation previews, enhance `TranslationsPage` (source lang, block/section/background job progress, language limitations), enhance `ExportsPage` (`formats` + script font availability), enhance `VoicePage` (provider/language capability banner + stop/replay), and add `"Revoke all other sessions"` in `SettingsPage`.
3. Expand **Backend + Frontend Automated E2E Tests** covering Workflows A–E, multi-user isolation, failure recovery, and unconfigured/unavailable dependency error visibility.
4. Update **`.env.example`**, **`README.md`**, **`docs/architecture.md`**, and publish **`docs/phase-9-report.md`**.
