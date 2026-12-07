import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { documentService, exportService, learningService, ragService, translationService } from "../api/services";
import { AuthProvider } from "../contexts/AuthContext";
import { ToastProvider } from "../contexts/ToastContext";
import { ExportsPage } from "../pages/ExportsPage";
import { QuizzesPage } from "../pages/QuizzesPage";
import { TranslationsPage } from "../pages/TranslationsPage";

function renderWithAuth(ui, initialEntry = "/translations") {
    return render(
        <AuthProvider>
            <ToastProvider>
                <MemoryRouter initialEntries={[initialEntry]}>
                    <Routes>
                        <Route path="/translations" element={ui}/>
                        <Route path="/exports" element={ui}/>
                        <Route path="/quizzes" element={ui}/>
                    </Routes>
                </MemoryRouter>
            </ToastProvider>
        </AuthProvider>,
    );
}

describe("Provider Attribution & PDF Preview Transparency", () => {
    beforeEach(() => {
        vi.restoreAllMocks();
        vi.spyOn(translationService, "languages").mockResolvedValue({
            languages: [
                { code: "en", name: "English", native_name: "English", script: "Latin", model_support_status: "configured", ocr_support_status: "tesseract_pack_eng", translation_evaluation_status: "verified", known_limitations: [] },
                { code: "or", name: "Odia", native_name: "ଓଡ଼ିଆ", script: "Odia", model_support_status: "configured", ocr_support_status: "tesseract_pack_ori", translation_evaluation_status: "verified", known_limitations: [] },
            ],
            total: 2,
        });
        vi.spyOn(translationService, "providerStatus").mockResolvedValue({
            primary_provider: "granite",
            fallback_provider: "sarvam",
            configured_default: "granite",
            active_provider: "granite",
            granite_model_id: "ibm/granite-4-h-small",
            sarvam_model_id: "sarvam-translate:v1",
            granite_configured: true,
            sarvam_configured: true,
            granite_quota_exhausted: false,
            cooldown_remaining_seconds: 0,
            last_quota_reason: null,
        });
    });

    it("shows IBM Granite attribution by default and switches transparently to Sarvam notification on quota exhaustion", async () => {
        vi.spyOn(documentService, "list").mockResolvedValue({
            documents: [{ document_id: "doc_1", filename: "physics.pdf", title: "Physics Notes", total_blocks: 1 }],
            total: 1,
        });
        vi.spyOn(documentService, "get").mockResolvedValue({ document_id: "doc_1", sections: [] });
        vi.spyOn(translationService, "getDocumentTranslations")
            .mockResolvedValueOnce({
                document_id: "doc_1",
                target_language: "or",
                provider: "granite",
                model_id: "ibm/granite-4-h-small",
                fallback_triggered: false,
                total: 1,
                total_pages: 1,
                stale_count: 0,
                translations: [],
                page_groups: [
                    {
                        page_number: 1,
                        target_language: "or",
                        source_language: "en",
                        block_count: 1,
                        completed_blocks: 1,
                        needs_review_blocks: 0,
                        failed_blocks: 0,
                        stale_count: 0,
                        combined_source_text: "Energy is conserved.",
                        combined_translated_text: "ଶକ୍ତି ସଂରକ୍ଷିତ ହୁଏ।",
                        status: "completed",
                        provider: "granite",
                        model_id: "ibm/granite-4-h-small",
                        fallback_triggered: false,
                        created_at: "2026-12-07T10:00:00Z",
                        updated_at: "2026-12-07T10:00:00Z",
                        blocks: [
                            {
                                translation_id: "tx_1",
                                block_id: "blk_1",
                                page_number: 1,
                                source_language: "en",
                                target_language: "or",
                                sanitized_source_text: "Energy is conserved.",
                                translated_content: "ଶକ୍ତି ସଂରକ୍ଷିତ ହୁଏ।",
                                model_id: "ibm/granite-4-h-small",
                                provider: "granite",
                                fallback_triggered: false,
                                translation_status: "completed",
                                created_at: "2026-12-07T10:00:00Z",
                                updated_at: "2026-12-07T10:00:00Z",
                            },
                        ],
                    },
                ],
            })
            .mockResolvedValueOnce({
                document_id: "doc_1",
                target_language: "or",
                provider: "sarvam",
                model_id: "sarvam-translate:v1",
                fallback_triggered: true,
                fallback_reason: "IBM quota exhausted. Automatically switched to Sarvam AI.",
                total: 1,
                total_pages: 1,
                stale_count: 0,
                translations: [],
                page_groups: [
                    {
                        page_number: 1,
                        target_language: "or",
                        source_language: "en",
                        block_count: 1,
                        completed_blocks: 1,
                        needs_review_blocks: 0,
                        failed_blocks: 0,
                        stale_count: 0,
                        combined_source_text: "Energy is conserved.",
                        combined_translated_text: "ଶକ୍ତି ସଂରକ୍ଷିତ ହୁଏ।",
                        status: "completed",
                        provider: "sarvam",
                        model_id: "sarvam-translate:v1",
                        fallback_triggered: true,
                        fallback_reason: "IBM quota exhausted. Automatically switched to Sarvam AI.",
                        created_at: "2026-12-07T10:01:00Z",
                        updated_at: "2026-12-07T10:01:00Z",
                        blocks: [
                            {
                                translation_id: "tx_2",
                                block_id: "blk_1",
                                page_number: 1,
                                source_language: "en",
                                target_language: "or",
                                sanitized_source_text: "Energy is conserved.",
                                translated_content: "ଶକ୍ତି ସଂରକ୍ଷିତ ହୁଏ।",
                                model_id: "sarvam-translate:v1",
                                provider: "sarvam",
                                fallback_triggered: true,
                                fallback_reason: "IBM quota exhausted. Automatically switched to Sarvam AI.",
                                translation_status: "completed",
                                created_at: "2026-12-07T10:01:00Z",
                                updated_at: "2026-12-07T10:01:00Z",
                            },
                        ],
                    },
                ],
            });

        vi.spyOn(translationService, "translateDocument").mockResolvedValue({
            job_id: "job_1",
            document_id: "doc_1",
            target_language: "or",
            source_language: "en",
            status: "completed",
            provider: "sarvam",
            model_id: "sarvam-translate:v1",
            fallback_triggered: true,
            fallback_reason: "IBM quota exhausted. Automatically switched to Sarvam AI.",
            total_blocks: 1,
            completed_blocks: 1,
            needs_review_blocks: 0,
            failed_blocks: 0,
            cache_hits: 0,
            total_pages: 1,
            translations: [],
            page_groups: [],
        });

        renderWithAuth(<TranslationsPage/>, "/translations");
        await waitFor(() => expect(screen.getByTestId("page-provider-badge-1")).toHaveTextContent("Translated using IBM Granite"));

        fireEvent.click(screen.getByRole("button", { name: /Translate Document/i }));
        await waitFor(() => expect(screen.getByTestId("translation-fallback-banner")).toHaveTextContent("IBM quota exhausted. Automatically switched to Sarvam AI."));
        expect(screen.getByTestId("page-provider-badge-1")).toHaveTextContent("Translated using Sarvam AI");
    });

    it("supports inline PDF preview in ExportsPage", async () => {
        vi.spyOn(documentService, "list").mockResolvedValue({
            documents: [{ document_id: "doc_1", filename: "physics.pdf", title: "Physics Notes" }],
            total: 1,
        });
        vi.spyOn(exportService, "formats").mockResolvedValue({ available_script_fonts: { odia: { available: true } } });
        vi.spyOn(exportService, "list").mockResolvedValue({
            exports: [
                {
                    job_id: "exp_1",
                    download_filename: "physics_or_reconstructed.pdf",
                    output_format: "pdf",
                    mode: "layout_preserving",
                    translation_policy: "approved_with_original_fallback",
                    status: "completed",
                    file_size_bytes: 12000,
                },
            ],
            total: 1,
        });
        const downloadSpy = vi.spyOn(exportService, "download").mockResolvedValue(new Blob(["%PDF-1.4"], { type: "application/pdf" }));
        globalThis.URL.createObjectURL = vi.fn(() => "blob:mock-pdf-preview");
        globalThis.URL.revokeObjectURL = vi.fn();

        renderWithAuth(<ExportsPage/>, "/exports?doc=doc_1&lang=or");
        await waitFor(() => expect(screen.getByRole("button", { name: /Preview/i })).toBeInTheDocument());

        fireEvent.click(screen.getByRole("button", { name: /Preview/i }));
        await waitFor(() => expect(downloadSpy).toHaveBeenCalledWith("exp_1", true));
        expect(screen.getByTitle("Preview physics_or_reconstructed.pdf")).toBeInTheDocument();
    });

    it("shows Quiz generated using IBM Granite, switches transparently to Groq fallback notice, and preserves grading", async () => {
        vi.spyOn(documentService, "list").mockResolvedValue({
            documents: [{ document_id: "doc_q1", filename: "attention.pdf", title: "Attention Notes" }],
            total: 1,
        });
        vi.spyOn(learningService, "quizProviderStatus").mockResolvedValue({
            primary_provider: "granite",
            fallback_provider: "groq",
            active_provider: "granite",
            granite_quota_exhausted: false,
        });
        vi.spyOn(ragService, "index").mockResolvedValue({ status: "indexed" });

        const graniteQuiz = {
            quiz_id: "quiz_g1",
            document_id: "doc_q1",
            answer_language: "en",
            provider: "granite",
            model_id: "ibm/granite-4-h-small",
            fallback_triggered: false,
            questions: [
                {
                    question_id: "q_1",
                    question_type: "mcq",
                    difficulty: "easy",
                    prompt: "What scales dot products?",
                    question_text: "What scales dot products?",
                    options: ["A) sqrt(d_k)", "B) d_model"],
                    correct_answer: "A) sqrt(d_k)",
                    explanation: "Page 1 states scaled dot-product attention divides by sqrt(d_k).",
                    source_page: 1,
                    citations: [],
                },
            ],
            created_at: "2026-12-07T10:00:00Z",
        };
        const groqFallbackQuiz = {
            quiz_id: "quiz_groq2",
            document_id: "doc_q1",
            answer_language: "en",
            provider: "groq",
            model_id: "openai/gpt-oss-120b",
            fallback_triggered: true,
            fallback_reason: "IBM quota exhausted. Automatically switched to Groq.",
            questions: [
                {
                    question_id: "q_1",
                    question_type: "true_false",
                    difficulty: "medium",
                    prompt: "Sinusoidal positional encodings do not use recurrence.",
                    question_text: "Sinusoidal positional encodings do not use recurrence.",
                    options: ["True", "False"],
                    correct_answer: "True",
                    explanation: "Page 2 states positional encodings avoid recurrence.",
                    source_page: 2,
                    citations: [],
                },
            ],
            created_at: "2026-12-07T10:05:00Z",
        };

        vi.spyOn(learningService, "listQuizzes")
            .mockResolvedValueOnce({ quizzes: [graniteQuiz], total: 1 })
            .mockResolvedValueOnce({ quizzes: [groqFallbackQuiz, graniteQuiz], total: 2 });
        vi.spyOn(learningService, "listQuizAttempts").mockResolvedValue([]);
        vi.spyOn(learningService, "generateQuiz").mockResolvedValueOnce(groqFallbackQuiz);
        vi.spyOn(learningService, "submitQuiz").mockResolvedValue({
            attempt_id: "att_1",
            quiz_id: "quiz_groq2",
            score: 1,
            total: 1,
            percentage: 100,
            feedback: [
                {
                    question_id: "q_1",
                    submitted_answer: "True",
                    correct_answer: "True",
                    is_correct: true,
                    explanation: "Page 2 states positional encodings avoid recurrence.",
                    citations: [],
                },
            ],
        });

        renderWithAuth(<QuizzesPage/>, "/quizzes");
        await waitFor(() => expect(screen.getByTestId("quiz-provider-badge")).toHaveTextContent("Quiz generated using IBM Granite"));

        fireEvent.click(screen.getByRole("button", { name: /Generate Quiz/i }));
        await waitFor(() => expect(screen.getByTestId("quiz-fallback-banner")).toHaveTextContent("IBM quota exhausted. Automatically switched to Groq."));
        expect(screen.getByTestId("quiz-provider-badge")).toHaveTextContent("Quiz generated using Groq");

        fireEvent.click(screen.getByLabelText("True"));
        fireEvent.click(screen.getByRole("button", { name: /Submit Quiz Answers/i }));
        await waitFor(() => expect(screen.getByText(/Score: 1\/1 \(100%\)/i)).toBeInTheDocument());
    });

    it("reports clear failure on QuizzesPage when both IBM Granite and Groq fail", async () => {
        vi.spyOn(documentService, "list").mockResolvedValue({
            documents: [{ document_id: "doc_q1", filename: "attention.pdf", title: "Attention Notes" }],
            total: 1,
        });
        vi.spyOn(learningService, "quizProviderStatus").mockResolvedValue({
            primary_provider: "granite",
            fallback_provider: "groq",
            active_provider: "granite",
            granite_quota_exhausted: false,
        });
        vi.spyOn(learningService, "listQuizzes").mockResolvedValue({ quizzes: [], total: 0 });
        vi.spyOn(learningService, "listQuizAttempts").mockResolvedValue([]);
        vi.spyOn(ragService, "index").mockResolvedValue({ status: "indexed" });
        vi.spyOn(learningService, "generateQuiz").mockRejectedValueOnce(
            new Error("IBM Granite quota exhausted and Groq quiz fallback failed: Groq overloaded")
        );

        renderWithAuth(<QuizzesPage/>, "/quizzes");
        await waitFor(() => expect(screen.getByRole("button", { name: /Generate Quiz/i })).toBeEnabled());

        fireEvent.click(screen.getByRole("button", { name: /Generate Quiz/i }));
        await waitFor(() => expect(
            screen.getAllByText(/IBM Granite quota exhausted and Groq quiz fallback failed: Groq overloaded/i).length
        ).toBeGreaterThanOrEqual(1));
        expect(screen.queryByTestId("quiz-provider-badge")).not.toBeInTheDocument();
        expect(screen.queryByRole("button", { name: /Submit Quiz Answers/i })).not.toBeInTheDocument();
    });
});
