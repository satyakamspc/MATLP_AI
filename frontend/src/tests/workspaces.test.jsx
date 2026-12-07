import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { AppRoutes } from "../App";
import * as clientModule from "../api/client";
import { authService, documentService, exportService, glossaryService, learningService, ocrService, privacyService, ragService, translationService, voiceService, } from "../api/services";
import { AuthProvider } from "../contexts/AuthContext";
import { ToastProvider } from "../contexts/ToastContext";
const MOCK_USER = {
    id: "usr_alice",
    email: "alice@example.com",
    username: "alice",
    full_name: "Alice Rao",
    role: "user",
    is_active: true,
    is_verified: true,
    preferences: { target_language: "hi", tts_speed: 1.0, audio_retention: true },
    created_at: "2026-01-01T00:00:00Z",
    last_login_at: null,
};
const MOCK_DOC_SUMMARY = {
    document_id: "doc_1",
    filename: "transformers.pdf",
    file_format: "pdf",
    page_count: 2,
    file_size_bytes: 2048,
    created_at: "2026-01-01T00:00:00Z",
    processing_status: "completed",
    title: "Transformers Architecture",
    total_blocks: 2,
    total_assets: 0,
    pages_needing_ocr: [],
};
function renderAuthenticatedRoute(route) {
    return render(<ToastProvider>
      <AuthProvider>
        <MemoryRouter initialEntries={[route]}>
          <AppRoutes />
        </MemoryRouter>
      </AuthProvider>
    </ToastProvider>);
}
describe("MATLP_AI Phase 8 Workspaces", () => {
    beforeEach(() => {
        vi.restoreAllMocks();
        vi.spyOn(clientModule, "refreshAccessToken").mockResolvedValue({
            access_token: "token-alice",
            refresh_token: "cookie",
            token_type: "bearer",
            expires_in_seconds: 900,
            user: MOCK_USER,
        });
        vi.spyOn(documentService, "list").mockResolvedValue({
            documents: [MOCK_DOC_SUMMARY],
            total: 1,
        });
        vi.spyOn(documentService, "get").mockResolvedValue({
            document_id: "doc_1",
            owner_id: "usr_alice",
            filename: "transformers.pdf",
            content_type: "application/pdf",
            file_format: "pdf",
            file_size_bytes: 2048,
            sha256: "abc",
            page_count: 2,
            title: "Transformers Architecture",
            author: "Vaswani",
            created_at: "2026-01-01T00:00:00Z",
            processing_status: "completed",
            assets: [],
            sections: [
                {
                    section_id: "sec_1",
                    document_id: "doc_1",
                    title: "1. Introduction",
                    level: 1,
                    parent_section_id: null,
                    start_page: 1,
                    end_page: 1,
                    block_ids: ["blk_1"],
                },
            ],
            validation_report: null,
            pages: [
                {
                    page_id: "p1",
                    document_id: "doc_1",
                    page_number: 1,
                    width: 600,
                    height: 800,
                    needs_ocr: false,
                    ocr_status: "completed",
                    blocks: [
                        {
                            block_id: "blk_1",
                            document_id: "doc_1",
                            page_id: "p1",
                            page_number: 1,
                            block_type: "paragraph",
                            content: "Self attention layer",
                            asset_id: null,
                            bounding_box: { x0: 0, y0: 0, x1: 100, y1: 50 },
                            reading_order: 0,
                            global_reading_order: 0,
                            section_id: "sec_1",
                            source_metadata: {},
                            ocr_metadata: null,
                        },
                    ],
                },
            ],
        });
        vi.spyOn(exportService, "formats").mockResolvedValue({
            formats: ["pdf", "docx", "pptx"],
            modes: ["layout_preserving", "clean_academic"],
            translation_policies: ["approved_with_original_fallback", "bilingual"],
            available_script_fonts: { devanagari: { available: true } },
        });
        vi.spyOn(translationService, "languages").mockResolvedValue({
            total: 2,
            languages: [
                {
                    code: "en",
                    name: "English",
                    native_name: "English",
                    script: "Latin",
                    model_support_status: "supported",
                    ocr_support_status: "supported",
                    translation_evaluation_status: "verified",
                    known_limitations: [],
                },
                {
                    code: "hi",
                    name: "Hindi",
                    native_name: "हिन्दी",
                    script: "Devanagari",
                    model_support_status: "requires_evaluation",
                    ocr_support_status: "tesseract_pack_hin",
                    translation_evaluation_status: "pending_live_evaluation",
                    known_limitations: ["Verify Granite model multilingual quality."],
                },
            ],
        });
    });
    it("renders Dashboard with document stats and recent translations", async () => {
        vi.spyOn(learningService, "listConversations").mockResolvedValue({ conversations: [], total: 0 });
        vi.spyOn(exportService, "list").mockResolvedValue({ exports: [], total: 0 });
        vi.spyOn(translationService, "recent").mockResolvedValue({
            total: 1,
            translations: [
                {
                    translation_id: "tx_1",
                    document_id: "doc_1",
                    block_id: "blk_1",
                    page_number: 1,
                    source_language: "en",
                    target_language: "hi",
                    subject: "cs",
                    sanitized_source_text: "Attention mechanism",
                    translated_content: "ध्यान तंत्र",
                    model_id: "granite",
                    translation_status: "completed",
                    validation_report: null,
                    cache_hit: false,
                    stale: false,
                    stale_reason: null,
                    error_message: null,
                    created_at: "2026-01-01T00:00:00Z",
                    updated_at: "2026-01-01T00:00:00Z",
                },
            ],
        });
        vi.spyOn(glossaryService, "list").mockResolvedValue({
            entries: [],
            total: 3,
            glossary_version: "3",
        });
        renderAuthenticatedRoute("/");
        expect(await screen.findByText(/Academic Control Center/i)).toBeInTheDocument();
        expect(screen.getByText("Transformers Architecture")).toBeInTheDocument();
        expect(screen.getByText("ध्यान तंत्र")).toBeInTheDocument();
        expect(screen.getByText("Percentage of all uploaded documents by file format.")).toBeInTheDocument();
        expect(screen.getByText("% of Total Files")).toBeInTheDocument();
        expect(screen.getByText("Total documents: 1")).toBeInTheDocument();
        expect(screen.getByText("PDF")).toBeInTheDocument();
        expect(screen.getByText("DOCX")).toBeInTheDocument();
        expect(screen.getByText("PPTX")).toBeInTheDocument();
        expect(screen.getByText("1 file")).toBeInTheDocument();
        const shell = screen.getByTestId("dashboard-viewport-shell");
        expect(shell).toHaveClass("lg:h-[calc(100dvh-114px)]", "lg:min-h-0");
        expect(screen.getByTestId("dashboard-recent-documents-scroll")).toHaveClass("matlp-scroll", "min-h-0", "overflow-y-auto");
        expect(screen.getByTestId("dashboard-recent-translations-scroll")).toHaveClass("matlp-scroll", "min-h-0", "overflow-y-auto");
        expect(screen.getByTestId("dashboard-formats-scroll")).toHaveClass("matlp-scroll", "min-h-0", "overflow-y-auto");
    });
    it("renders all 20 recent translation entries inside the scrollable container without truncating", async () => {
        const manyTranslations = Array.from({ length: 20 }, (_, i) => ({
            translation_id: `tx_${i + 1}`,
            document_id: "doc_1",
            block_id: `blk_${i + 1}`,
            page_number: i + 1,
            source_language: "en",
            target_language: "hi",
            subject: "cs",
            sanitized_source_text: `Source ${i + 1}`,
            translated_content: `Translated item #${i + 1}`,
            model_id: "granite",
            translation_status: "completed",
            validation_report: null,
            cache_hit: false,
            stale: false,
            stale_reason: null,
            error_message: null,
            created_at: "2026-01-01T00:00:00Z",
            updated_at: "2026-01-01T00:00:00Z",
        }));
        vi.spyOn(learningService, "listConversations").mockResolvedValue({ conversations: [], total: 0 });
        vi.spyOn(exportService, "list").mockResolvedValue({ exports: [], total: 0 });
        vi.spyOn(translationService, "recent").mockResolvedValue({
            total: 20,
            translations: manyTranslations,
        });
        vi.spyOn(glossaryService, "list").mockResolvedValue({ entries: [], total: 0, glossary_version: "1" });
        renderAuthenticatedRoute("/");
        const txScroll = await screen.findByTestId("dashboard-recent-translations-scroll");
        expect(txScroll).toHaveClass("min-h-0", "flex-1", "overflow-y-auto");
        expect(screen.getByText("Translated item #1")).toBeInTheDocument();
        expect(screen.getByText("Translated item #20")).toBeInTheDocument();
    });
    it("shows 0% distribution across supported formats when zero documents exist", async () => {
        vi.spyOn(documentService, "list").mockResolvedValue({ documents: [], total: 0 });
        vi.spyOn(learningService, "listConversations").mockResolvedValue({ conversations: [], total: 0 });
        vi.spyOn(exportService, "list").mockResolvedValue({ exports: [], total: 0 });
        vi.spyOn(translationService, "recent").mockResolvedValue({ translations: [], total: 0 });
        vi.spyOn(glossaryService, "list").mockResolvedValue({ entries: [], total: 0, glossary_version: "1" });
        renderAuthenticatedRoute("/");
        expect(await screen.findByText("Total documents: 0")).toBeInTheDocument();
        expect(screen.getByText(/No documents uploaded yet\. Upload a PDF, DOCX, or PPTX/i)).toBeInTheDocument();
        expect(screen.queryByText("100%")).not.toBeInTheDocument();
    });
    it("loads Documents Workspace and saves an OCR correction", async () => {
        vi.spyOn(documentService, "get").mockResolvedValue({
            document_id: "doc_1",
            owner_id: "usr_alice",
            filename: "transformers.pdf",
            content_type: "application/pdf",
            file_format: "pdf",
            file_size_bytes: 2048,
            sha256: "abc",
            page_count: 1,
            title: "Transformers Architecture",
            author: "Vaswani",
            created_at: "2026-01-01T00:00:00Z",
            processing_status: "completed",
            assets: [],
            sections: [],
            validation_report: null,
            pages: [
                {
                    page_id: "p1",
                    document_id: "doc_1",
                    page_number: 1,
                    width: 600,
                    height: 800,
                    needs_ocr: false,
                    ocr_status: "completed",
                    blocks: [
                        {
                            block_id: "blk_ocr_1",
                            document_id: "doc_1",
                            page_id: "p1",
                            page_number: 1,
                            block_type: "paragraph",
                            content: "Attentlon text",
                            asset_id: null,
                            bounding_box: { x0: 0, y0: 0, x1: 100, y1: 50 },
                            reading_order: 0,
                            global_reading_order: 0,
                            section_id: null,
                            source_metadata: {},
                            ocr_metadata: null,
                        },
                    ],
                },
            ],
        });
        vi.spyOn(ocrService, "reviewQueue").mockResolvedValue({
            document_id: "doc_1",
            total_ocr_blocks: 1,
            uncertain_count: 1,
            items: [
                {
                    block_id: "blk_ocr_1",
                    page_number: 1,
                    content: "Attentlon text",
                    original_content: "Attentlon text",
                    confidence: 61.5,
                    uncertain: true,
                    uncertainty_reasons: ["low_confidence"],
                    duplicate_of_block_id: null,
                    review_status: "pending_review",
                },
            ],
        });
        const correctSpy = vi.spyOn(ocrService, "correctBlock").mockResolvedValue({
            document_id: "doc_1",
            block_id: "blk_ocr_1",
            page_number: 1,
            content: "Attention text",
            original_content: "Attentlon text",
            review_status: "corrected",
        });
        renderAuthenticatedRoute("/documents/doc_1");
        expect(await screen.findByText(/Structured Block Reader/i)).toBeInTheDocument();
        const user = userEvent.setup();
        const textarea = screen.getByLabelText(/OCR text for block blk_ocr_1/i);
        await user.clear(textarea);
        await user.type(textarea, "Attention text");
        await user.click(screen.getByRole("button", { name: /Save Correction/i }));
        await waitFor(() => {
            expect(correctSpy).toHaveBeenCalledWith("doc_1", "blk_ocr_1", expect.objectContaining({ corrected_content: "Attention text", review_status: "corrected" }));
        });
    });
    it("handles Privacy scan, decision, and sanitization preview", async () => {
        const baseReport = {
            report_id: "rep_1",
            document_id: "doc_1",
            nlp_engine: "presidio",
            spacy_model: "en_core_web_sm",
            spacy_model_available: true,
            presidio_available: true,
            warnings: [],
            total_blocks_scanned: 2,
            total_detections: 1,
            counts_by_entity_type: { EMAIL_ADDRESS: 1 },
            counts_by_review_status: { pending: 1 },
            masking_rules: {},
            custom_rules: [],
            detections: [
                {
                    detection_id: "det_1",
                    document_id: "doc_1",
                    block_id: "blk_1",
                    page_number: 1,
                    entity_type: "EMAIL_ADDRESS",
                    start_offset: 0,
                    end_offset: 12,
                    value_preview: "p***@edu",
                    value_hash: "hash",
                    recognizer: "EmailRecognizer",
                    confidence_score: 0.99,
                    context_flag: null,
                    review_status: "pending",
                    reviewed_by: null,
                    reviewed_at: null,
                    review_note: null,
                },
            ],
        };
        vi.spyOn(privacyService, "report").mockResolvedValue(baseReport);
        const reviewSpy = vi.spyOn(privacyService, "review").mockResolvedValue({
            ...baseReport,
            detections: [{ ...baseReport.detections[0], review_status: "approved" }],
        });
        vi.spyOn(privacyService, "sanitize").mockResolvedValue({
            record: {
                sanitization_id: "san_1",
                document_id: "doc_1",
                strategy_summary: { EMAIL_ADDRESS: "placeholder" },
                total_masked_spans: 1,
                pseudonym_count: 0,
                sanitized_blocks: { blk_1: "Contact [EMAIL_ADDRESS_1]" },
                disclaimer: "Masking applied before AI inference.",
                created_at: "2026-01-01T00:00:00Z",
            },
            blocks: [
                {
                    block_id: "blk_1",
                    page_number: 1,
                    original_content: "Contact prof@edu",
                    sanitized_content: "Contact [EMAIL_ADDRESS_1]",
                    masked_count: 1,
                },
            ],
        });
        renderAuthenticatedRoute("/privacy");
        expect(await screen.findByText("p***@edu")).toBeInTheDocument();
        const user = userEvent.setup();
        await user.click(screen.getByRole("button", { name: /Approve masking for EMAIL_ADDRESS/i }));
        await waitFor(() => expect(reviewSpy).toHaveBeenCalled());
        await user.click(screen.getByRole("button", { name: /Generate Sanitized View/i }));
        expect(await screen.findByText(/Contact \[EMAIL_ADDRESS_1\]/i)).toBeInTheDocument();
    });
    it("handles Translation review, Glossary CRUD, Assistant citations, Quiz, Export, and Settings", async () => {
        vi.spyOn(translationService, "getDocumentTranslations").mockResolvedValue({
            document_id: "doc_1",
            target_language: "hi",
            total: 1,
            stale_count: 0,
            translations: [
                {
                    translation_id: "tx_1",
                    document_id: "doc_1",
                    block_id: "blk_1",
                    page_number: 1,
                    source_language: "en",
                    target_language: "hi",
                    subject: "cs",
                    sanitized_source_text: "Self attention layer",
                    translated_content: "स्व-ध्यान परत",
                    model_id: "granite",
                    translation_status: "needs_review",
                    validation_report: null,
                    cache_hit: false,
                    stale: false,
                    stale_reason: null,
                    error_message: null,
                    created_at: "2026-01-01T00:00:00Z",
                    updated_at: "2026-01-01T00:00:00Z",
                },
            ],
        });
        const txReviewSpy = vi.spyOn(translationService, "reviewBlock").mockResolvedValue({
            translation_id: "tx_2",
            document_id: "doc_1",
            block_id: "blk_1",
            page_number: 1,
            source_language: "en",
            target_language: "hi",
            subject: "cs",
            sanitized_source_text: "Self attention layer",
            translated_content: "स्व-ध्यान परत",
            model_id: "granite",
            translation_status: "completed",
            validation_report: null,
            cache_hit: false,
            stale: false,
            stale_reason: null,
            error_message: null,
            created_at: "2026-01-01T00:00:00Z",
            updated_at: "2026-01-01T00:00:00Z",
        });
        renderAuthenticatedRoute("/translations");
        expect(await screen.findByText("स्व-ध्यान परत")).toBeInTheDocument();
        const user = userEvent.setup();
        await user.click(screen.getByRole("button", { name: /^Approve$/i }));
        await waitFor(() => {
            expect(txReviewSpy).toHaveBeenCalledWith("doc_1", "blk_1", {
                target_language: "hi",
                action: "approve",
            });
        });
        // Navigate to Learning AI via sidebar & send message with citation rendering
        vi.spyOn(learningService, "listConversations").mockResolvedValue({ conversations: [], total: 0 });
        vi.spyOn(ragService, "status").mockResolvedValue({
            document_id: "doc_1",
            status: "completed",
            chunk_count: 4,
            glossary_chunk_count: 1,
            embedding_model: "bge-m3",
            languages_indexed: ["en"],
            error_message: null,
            last_indexed_at: "2026-01-01T00:00:00Z",
        });
        vi.spyOn(learningService, "createConversation").mockResolvedValue({
            conversation_id: "conv_1",
            document_id: "doc_1",
            document_ids: ["doc_1"],
            title: "Attention",
            learning_mode: "explain",
            preferred_answer_language: "en",
            messages: [],
            created_at: "2026-01-01T00:00:00Z",
            updated_at: "2026-01-01T00:00:00Z",
        });
        const assistantMsg = {
            message_id: "msg_2",
            conversation_id: "conv_1",
            role: "assistant",
            content: "Attention weighs query-key similarity.",
            learning_mode: "explain",
            question_language: "en",
            answer_language: "en",
            citations: [
                {
                    citation_id: "cit_1",
                    document_id: "doc_1",
                    block_id: "blk_1",
                    page_number: 1,
                    section_heading: "Methods",
                    excerpt: "Attention weighs query-key similarity",
                    content_language: "en",
                    provenance: "original",
                },
            ],
            document_grounded_claims: [],
            general_context_notes: [],
            insufficient_evidence: false,
            limitations: [],
            model_id: "granite",
            created_at: "2026-01-01T00:00:00Z",
        };
        vi.spyOn(learningService, "sendMessage").mockResolvedValue(assistantMsg);
        vi.spyOn(learningService, "getConversation").mockResolvedValue({
            conversation_id: "conv_1",
            document_id: "doc_1",
            document_ids: ["doc_1"],
            title: "Attention",
            learning_mode: "explain",
            preferred_answer_language: "en",
            messages: [assistantMsg],
            created_at: "2026-01-01T00:00:00Z",
            updated_at: "2026-01-01T00:00:00Z",
        });
        await user.click(screen.getByRole("button", { name: /open navigation menu/i }));
        await user.click(screen.getByRole("link", { name: "Learning AI" }));
        expect(await screen.findByText(/Ask anything about your course document/i)).toBeInTheDocument();
        await user.type(screen.getByLabelText(/Ask a question about the document/i), "Explain attention");
        await user.click(screen.getByRole("button", { name: /Send message/i }));
        expect(await screen.findByText("Attention weighs query-key similarity.")).toBeInTheDocument();
        const citationLink = screen.getByRole("link", { name: /Page 1 · blk_1 \(Methods\)/i });
        expect(citationLink).toHaveAttribute("href", "/documents/doc_1?page=1&block=blk_1");
        // Navigate to Settings and save preferences
        vi.spyOn(authService, "listSessions").mockResolvedValue({ sessions: [], total: 0 });
        vi.spyOn(voiceService, "listAudio").mockResolvedValue({ audio_assets: [], total: 0 });
        const updateMeSpy = vi.spyOn(authService, "updateMe").mockResolvedValue({
            ...MOCK_USER,
            full_name: "Alice Professor",
        });
        await user.click(screen.getByRole("button", { name: /open navigation menu/i }));
        await user.click(screen.getByRole("link", { name: "Settings" }));
        const nameInput = await screen.findByLabelText(/Full Name/i);
        await user.clear(nameInput);
        await user.type(nameInput, "Alice Professor");
        await user.click(screen.getByRole("button", { name: /Save Preferences/i }));
        await waitFor(() => {
            expect(updateMeSpy).toHaveBeenCalledWith(expect.objectContaining({ full_name: "Alice Professor" }));
        });
    });
    it("handles Glossary CRUD, Quizzes, and Exports Center", async () => {
        const user = userEvent.setup();
        // 1. Glossary CRUD
        vi.spyOn(glossaryService, "list").mockResolvedValue({
            glossary_version: "1",
            total: 1,
            entries: [
                {
                    glossary_entry_id: "gl_1",
                    term: "Gradient Descent",
                    source_language: "en",
                    target_language: "hi",
                    translated_term: "प्रवणता अवरोहण",
                    subject: "ml",
                    definition: "Optimization algorithm",
                    example: null,
                    preferred_translation: "प्रवणता अवरोहण",
                    alternatives: [],
                    version: 1,
                    created_at: "2026-01-01T00:00:00Z",
                    updated_at: "2026-01-01T00:00:00Z",
                },
            ],
        });
        const createGlossarySpy = vi.spyOn(glossaryService, "create").mockResolvedValue({
            glossary_entry_id: "gl_2",
            term: "Transformer",
            source_language: "en",
            target_language: "hi",
            translated_term: "ट्रांसफ़ॉर्मर",
            subject: "cs",
            definition: null,
            example: null,
            preferred_translation: "ट्रांसफ़ॉर्मर",
            alternatives: [],
            version: 2,
            created_at: "2026-01-01T00:00:00Z",
            updated_at: "2026-01-01T00:00:00Z",
        });
        renderAuthenticatedRoute("/glossary");
        expect(await screen.findByText("Gradient Descent")).toBeInTheDocument();
        await user.click(screen.getByRole("button", { name: /Add Term/i }));
        await user.type(screen.getByLabelText(/Source Term/i), "Transformer");
        await user.type(screen.getByLabelText(/Preferred Translation/i), "ट्रांसफ़ॉर्मर");
        await user.click(screen.getByRole("button", { name: /Save Term/i }));
        await waitFor(() => expect(createGlossarySpy).toHaveBeenCalled());
        // 2. Quizzes workflow
        vi.spyOn(learningService, "listQuizzes").mockResolvedValue({
            total: 1,
            quizzes: [
                {
                    quiz_id: "quiz_1",
                    document_id: "doc_1",
                    section_id: null,
                    answer_language: "en",
                    created_at: "2026-01-01T00:00:00Z",
                    questions: [
                        {
                            question_id: "q_1",
                            question_type: "mcq",
                            prompt: "Which component computes similarity scores?",
                            options: ["Self-attention", "BatchNorm"],
                            correct_answer: "Self-attention",
                            explanation: "Scaled dot-product attention computes query-key scores.",
                            citations: [],
                        },
                    ],
                },
            ],
        });
        vi.spyOn(learningService, "listQuizAttempts").mockResolvedValue([]);
        vi.spyOn(learningService, "submitQuiz").mockResolvedValue({
            attempt_id: "att_1",
            quiz_id: "quiz_1",
            document_id: "doc_1",
            score: 1,
            total: 1,
            percentage: 100,
            submitted_at: "2026-01-01T00:00:00Z",
            feedback: [
                {
                    question_id: "q_1",
                    submitted_answer: "Self-attention",
                    correct_answer: "Self-attention",
                    is_correct: true,
                    explanation: "Scaled dot-product attention computes query-key scores.",
                    citations: [],
                },
            ],
        });
        await user.click(screen.getByRole("button", { name: /open navigation menu/i }));
        await user.click(screen.getByRole("link", { name: "Quizzes" }));
        expect(await screen.findByText(/Which component computes similarity scores/i)).toBeInTheDocument();
        await user.click(screen.getByLabelText("Self-attention"));
        await user.click(screen.getByRole("button", { name: /Submit Quiz Answers/i }));
        expect(await screen.findByText(/Score: 1\/1 \(100%\)/i)).toBeInTheDocument();
        // 3. Exports Center build
        vi.spyOn(exportService, "list").mockResolvedValue({ exports: [], total: 0 });
        const createExportSpy = vi.spyOn(exportService, "create").mockResolvedValue({
            job_id: "exp_1",
            document_id: "doc_1",
            output_format: "pdf",
            mode: "layout_preserving",
            translation_policy: "approved_with_original_fallback",
            target_language: "hi",
            status: "completed",
            progress_percent: 100,
            download_filename: "transformers_hi.pdf",
            mime_type: "application/pdf",
            file_size_bytes: 4096,
            validation_report: null,
            error_message: null,
            created_at: "2026-01-01T00:00:00Z",
            completed_at: "2026-01-01T00:00:01Z",
        });
        await user.click(screen.getByRole("button", { name: /open navigation menu/i }));
        await user.click(screen.getByRole("link", { name: "Export Center" }));
        expect(await screen.findByText(/Configure Export/i)).toBeInTheDocument();
        expect(await screen.findByText(/Discovered scripts: devanagari/i)).toBeInTheDocument();
        await user.click(screen.getByRole("button", { name: /Build Export Artifact/i }));
        await waitFor(() => expect(createExportSpy).toHaveBeenCalled());
        expect(await screen.findByText("transformers_hi.pdf")).toBeInTheDocument();
    });
    it("highlights cited source block when navigated via citation query params and surfaces API error banners", async () => {
        vi.spyOn(ocrService, "reviewQueue").mockResolvedValue({
            document_id: "doc_1",
            total_ocr_blocks: 0,
            uncertain_count: 0,
            items: [],
        });
        renderAuthenticatedRoute("/documents/doc_1?page=1&block=blk_1");
        expect(await screen.findByText("Cited Source")).toBeInTheDocument();
        expect(screen.getByText("Self attention layer")).toBeInTheDocument();
        // Error banner visibility on failed translation request
        vi.spyOn(translationService, "getDocumentTranslations").mockResolvedValue({
            document_id: "doc_1",
            target_language: "hi",
            total: 0,
            stale_count: 0,
            translations: [],
        });
        vi.spyOn(translationService, "translateDocument").mockRejectedValue(new clientModule.ApiClientError("IBM watsonx.ai credentials are not configured.", {
            status: 503,
            code: "watsonx_not_configured",
        }));
        const user = userEvent.setup();
        await user.click(screen.getByRole("button", { name: /open navigation menu/i }));
        await user.click(screen.getByRole("link", { name: "Translations" }));
        expect(await screen.findByText(/verify Granite model multilingual quality/i)).toBeInTheDocument();
        await user.click(screen.getByRole("button", { name: /Translate Document/i }));
        const errMatches = await screen.findAllByText(/IBM watsonx\.ai credentials are not configured\./i);
        expect(errMatches.length).toBeGreaterThanOrEqual(1);
    });
});
