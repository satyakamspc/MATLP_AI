# Architecture Decisions — Modules 1 & 2

## Overview
`MATLP_AI` is structured as a modular monolith with FastAPI at the API boundary, a Python orchestration layer (`backend/orchestration/`), isolated domain services (`backend/services/`), external/local tool adapters (`backend/integrations/`), shared Pydantic contracts (`backend/schemas/`), and a swappable storage port (`backend/storage/`).

## Key Decisions (Module 1 & Phase 2 Extensions)

1. **Unified Heterogeneous Page Model (`Page.blocks`)**
   - Every page/slide stores an ordered `blocks: list[Block]` containing text (`heading`, `paragraph`, `list_item`, `caption`, `table`, `equation`, `speaker_notes`, `header`, `footer`) and visual (`image`) blocks in a single sequence rather than disconnected lists.
   - Each `Block` carries `block_id`, `document_id`, `page_id`, `page_number`, `bounding_box`, `physical_position`, `reading_order`, `global_reading_order`, `section_id`, `relationships`, `source_metadata`, and optional `ocr_metadata`.

2. **Multi-Format Ingestion (PDF, DOCX, PPTX)**
   - **PDF (`PdfExtractor`)**: Uses `pymupdf` for text/fonts/coordinates/images and `pdfplumber` for structured table detection (skipping overlapping raw text blocks to avoid duplicating table cells). Equation blocks preserve verbatim text without fabricating LaTeX and render 200-DPI PNG region snapshots (`AssetType.EQUATION_REGION`) linked via `asset_id`.
   - **DOCX (`DocxExtractor`)**: Uses `python-docx` walking `body` XML in reading order to extract headings, lists, paragraphs, OMML equations, embedded images, captions, and tables.
   - **PPTX (`PptxExtractor`)**: Uses `python-pptx` treating each slide as a `Page` with exact shape coordinates, slide titles, bullet lists, tables, images, group shapes, and `BlockType.SPEAKER_NOTES` linked via `RelationshipType.EXPLAINS`.

3. **Physical vs. Logical Ordering & Relationships**
   - Raw extractor order is preserved in `physical_position.raw_index`; recursive two-column gutter detection orders multi-column pages while keeping `SPEAKER_NOTES` and `FOOTER` blocks at the end.
   - `CAPTION` blocks pair with `IMAGE` or `TABLE` blocks (`CAPTION_FOR` / `DESCRIBED_BY`), and `EQUATION` blocks link to adjacent explanatory paragraphs.

4. **Module 2 — Selective OCR & Extraction Validation**
   - `OcrTargetDetector` runs OCR only on flagged/scanned/low-text pages or text-bearing image regions, skipping reliable digital pages.
   - `OcrPreprocessor` (OpenCV) applies configurable grayscale, resolution upscaling, denoising, CLAHE contrast enhancement, deskewing, and adaptive thresholding while preserving original assets.
   - `TesseractOcrEngine` implements `OcrEngineProtocol` via `pytesseract` and fails explicitly with `ENGINE_UNAVAILABLE` if the `tesseract` binary or language pack is missing.
   - `OcrQualityAndDuplicateValidator` flags low-confidence blocks and digital-text duplicates, and `OcrService` supports user review & corrections preserving `original_content`.

5. **Module 3 — Privacy Detection & Sanitization**
   - `PrivacyDetectionEngine` combines Microsoft Presidio Analyzer, spaCy NER (`en_core_web_sm`), and custom regex recognizers (`EMAIL_ADDRESS`, `PHONE_NUMBER`, `GOVERNMENT_ID`, `DATE_OF_BIRTH`, `PHYSICAL_ADDRESS`, `FINANCIAL_IDENTIFIER`, plus user-defined `CustomRegexRule`s). Missing spaCy models or Presidio dependencies are reported explicitly in `PrivacyReport.warnings`.
   - `PrivacyMasker` supports `[PLACEHOLDER]`, deterministic document-scoped `[PSEUDONYM_N]`, `[REDACTED]`, and `RETAIN` using reverse-offset replacement so overlapping or multi-entity blocks never corrupt character indices.
   - Original documents are never modified; raw sensitive values are excluded from detection audit metadata (`value_preview` + salted `value_hash`).

6. **Academic Glossary & Module 4 — Granite Translation Engine**
   - `GlossaryService` provides user-isolated, subject-aware terminology management with conflict policies (`error`, `overwrite`, `skip`), bulk import/export, and version digests that automatically mark dependent translations stale on edits.
   - `WatsonxGraniteClient` implements `TranslationModelProtocol` via `ibm-watsonx-ai` with IAM credentials from environment variables (`IBM_CLOUD_API_KEY`, `WATSONX_PROJECT_ID`, `WATSONX_URL`, `WATSONX_MODEL_ID`), retry backoff, error classification, and explicit `watsonx_not_configured` errors when unconfigured.
   - `TranslationService` & `TranslationPipeline` run Privacy Sanitization → `AcademicContextBuilder` → `GlossaryService` → `ProtectedSpanManager` (math/chemistry/units/code/citations) → `TranslationPromptBuilder` (`academic-tx-v1.0.0`) → Granite → `TranslationValidator` → user-isolated `TranslationCache` → history & correction storage.

7. **Module 5 — Multilingual RAG (`backend/services/rag/`)**
   - `StructureAwareChunker` builds chunks along heading/section, definition, equation+explanation, and Markdown table-row boundaries while preserving `source_block_id`, `page_number`, `section_path`, `bounding_box`, `content_language`, `translation_id`, and `provenance` (`original`, `ocr_raw`, `ocr_corrected`, `translated`, `glossary`).
   - `FastEmbedEmbeddingProvider` caches quantized ONNX inference for `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (384-d) in process memory and is swappable via `EMBEDDING_MODEL_NAME` and `EmbeddingProviderProtocol`. The runtime and the model are CPU-friendly for small containers. Known limitation: Odia (`or`) and Assamese (`as`) are outside MiniLM's primary pretraining languages; hybrid BM25 lexical matching + translated pivot chunks mitigate coverage gaps.
   - `ChromaVectorStore` persists vectors in ChromaDB (`CHROMA_PERSIST_DIR`), replacing all chunks for `(document_id, owner_scope)` on re-index so stale chunks never leak, and `RagService` computes a content fingerprint to flag `needs_reindex` after OCR corrections or translation updates.

8. **Module 6 — Document-Aware Learning Assistant (`backend/services/learning_assistant/`)**
   - Reuses the shared `WatsonxGraniteClient` (`get_translation_model`) without duplicating LLM integration code.
   - Supports 8 pedagogical modes (`explain`, `simplify`, `worked_example`, `analogy`, `prerequisites`, `compare`, `quiz`, `chapter_summary`), bounded `LearningContextBuilder`, `ConversationMemoryManager` (sliding recent window + older-turn summary without displacing source evidence), replaceable `ExternalKnowledgeProviderProtocol`, and strict `CitationVerifier` that drops unverifiable chunk references and never invents page/block citations.

9. **Module 7 — Document Reconstruction & Export (`backend/services/reconstruction/`)**
   - `ReconstructionModelBuilder` builds a format-independent `ReconstructedDocumentModel` resolving approved translations (`COMPLETED`, non-stale) vs unresolved/failed blocks under four explicit policies (`approved_only`, `approved_with_original_fallback`, `original_only`, `bilingual`).
   - `FontRegistry` discovers macOS/Linux/custom local TTF/TTC fonts for Latin and Indian scripts (`devanagari`, `odia`, `bengali`, `gujarati`, `tamil`, `telugu`, `kannada`, `malayalam`, `gurmukhi`) and inspects glyph coverage via PyMuPDF before rendering.
   - `PdfReconstructor` (PyMuPDF), `DocxReconstructor` (`python-docx`), and `PptxReconstructor` (`python-pptx`) support `layout_preserving` and `clean_academic` modes with overflow reflow/continuation pages rather than silent clipping.
   - `ExportValidator` independently re-opens each exported artifact to verify pages/slides, text representation, tables, images, bounds, and optional PDF visual regression diagnostics, cleaning up partial artifacts if validation or export fails.

10. **Module 8 — Multilingual Voice Processing (`backend/services/voice/`, `backend/integrations/speech/`)**
   - Reuses `LearningAssistantService` (Module 6), `PrivacyDetectionEngine` (Module 3), `LanguageCapabilityRegistry` (Module 4), and `ProcessingJob` / `JobStatus` (Module 1) rather than creating a separate voice chatbot, RAG index, or job model.
   - `AudioValidator` inspects binary headers (`RIFF/WAVE`, `ID3`/MPEG frames, `fLaC`, `ftyp` M4A, EBML WebM), duration, channels, sample rate, and file size without trusting file extensions.
   - `FasterWhisperSttProvider` provides lazy, cached CPU `int8` transcription (`base` default) without silent large downloads; `SpeechToTextService` handles long-WAV chunking, privacy scanning, and non-destructive user terminology corrections.
   - `AcademicSpeechNormalizer` converts equations, superscripts, subscripts, units, chemical formulae, Greek symbols, and URLs/citations into spoken prose without altering displayed answer text, feeding replaceable TTS adapters (`MacOsSayTtsProvider`, `PiperTtsProvider`) that strictly refuse unsupported languages instead of silently substituting voices. See [docs/voice.md](docs/voice.md).

11. **Phase 7 — PostgreSQL Persistence, Auth, Authorization & Security Hardening ([docs/database_and_security.md](docs/database_and_security.md))**
   - Replaces flat metadata JSON files across all modules with 23 normalized SQLAlchemy 2.x tables managed via Alembic (`backend/alembic/`) while retaining binary files in `StorageBackend` and vectors in `ChromaVectorStore`.
   - Implements Argon2id password hashing, short-lived JWT access tokens (`PyJWT`), rotating refresh tokens with reuse-family revocation, explicit local admin bootstrap (`backend/db/bootstrap.py`), strict `user`/`admin` RBAC, resource hiding (`404` on unauthorized ID probes), strict CORS, API security headers, and process-local rate limiting.

12. **Phase 8 & Phase 9 — Frontend Application & Cross-Store System Hardening (`frontend/`)**
    - Implements a modular React 19 + JavaScript/JSX + Vite + Tailwind CSS SPA (`frontend/src/`) with Axios single-flight `401` refresh interception, memory-only JWT access tokens, `HttpOnly` refresh cookie bootstrap, `sessionRevision` cross-user cache isolation, `Recharts` telemetry, accessible native `<dialog>` modals, and deep citation navigation (`/documents/:id?page=X&block=Y`).
    - Phase 9 validation ensures identifier sanitization (`validate_identifier`) across API resource routes, synchronous cleanup of orphaned `exports/{job_id}` artifacts on document deletion, and `clean_academic` export page-count validation parity.

13. **Centralized Environment Configuration & Secrets Management ([docs/environment-configuration-report.md](environment-configuration-report.md))**
    - `backend/core/config.py` defines a single Pydantic `Settings` class (`get_settings()`) reading from `<repo_root>/.env` + OS environment variables (independently of cwd) with `AliasChoices` compatibility, `SecretStr` wrapping for API/JWT secrets, masked `repr`/`masked_summary()`, and production invariant validation requiring non-empty `DATABASE_URL` and strong `JWT_SECRET_KEY`.
    - `backend/alembic.ini` stores no database credentials; `backend/alembic/env.py` resolves `DATABASE_URL` directly from `get_settings().require_database_url()` (ignoring any static/stale INI `sqlalchemy.url` while preserving programmatic isolated test URLs).
    - `backend/core/logging.py` automatically redacts URL userinfo passwords, `Bearer` tokens, and inline secret patterns in JSON logs.
    - `frontend/` exposes only non-secret `VITE_*` variables (`VITE_API_BASE_URL`, `VITE_DEV_PORT`, `VITE_DEV_PROXY_TARGET`).
