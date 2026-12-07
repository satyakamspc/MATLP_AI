import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { documentService, glossaryService, learningService, ragService, translationService } from "../api/services";
import { AuthProvider } from "../contexts/AuthContext";
import { ToastProvider, useToast } from "../contexts/ToastContext";
import { AssistantPage } from "../pages/AssistantPage";
import { GlossaryPage } from "../pages/GlossaryPage";

function renderWithProviders(ui, route = "/assistant") {
    return render(
        <AuthProvider>
            <ToastProvider>
                <MemoryRouter initialEntries={[route]}>
                    <Routes>
                        <Route path="/assistant" element={ui}/>
                        <Route path="/glossary" element={ui}/>
                    </Routes>
                </MemoryRouter>
            </ToastProvider>
        </AuthProvider>,
    );
}

describe("Website-Wide Centralized Fallback & Overlay Alert System", () => {
    beforeEach(() => {
        vi.restoreAllMocks();
        vi.spyOn(translationService, "languages").mockResolvedValue({
            languages: [
                { code: "en", name: "English", native_name: "English", script: "Latin", model_support_status: "configured", ocr_support_status: "eng", translation_evaluation_status: "verified", known_limitations: [] },
                { code: "hi", name: "Hindi", native_name: "हिन्दी", script: "Devanagari", model_support_status: "configured", ocr_support_status: "hin", translation_evaluation_status: "verified", known_limitations: [] },
            ],
            total: 2,
        });
    });

    it("renders floating overlay alerts with deduplication and never reserves page layout space", () => {
        vi.useFakeTimers();
        try {
            function AlertHarness() {
                const { notify } = useToast();
                return (
                    <div>
                        <button
                            type="button"
                            onClick={() =>
                                notify("IBM Granite quota exhausted. Switching to Groq.", {
                                    description: "Chunk 1 switched cleanly.",
                                    tone: "warning",
                                    dedupKey: "tx-fallback",
                                })
                            }
                        >
                            Warn 1
                        </button>
                        <button
                            type="button"
                            onClick={() =>
                                notify("IBM Granite quota exhausted. Switching to Groq.", {
                                    description: "Chunk 2 updated in place.",
                                    tone: "warning",
                                    dedupKey: "tx-fallback",
                                })
                            }
                        >
                            Warn 2
                        </button>
                        <button
                            type="button"
                            onClick={() => notify("Quiz ready", { tone: "success", durationMs: 3000 })}
                        >
                            Success
                        </button>
                    </div>
                );
            }

            render(
                <ToastProvider>
                    <AlertHarness/>
                </ToastProvider>,
            );

            const overlay = screen.getByTestId("global-alert-overlay");
            expect(overlay.className).toContain("fixed");
            expect(overlay.children).toHaveLength(0);

            fireEvent.click(screen.getByRole("button", { name: "Warn 1" }));
            fireEvent.click(screen.getByRole("button", { name: "Warn 2" }));
            // Deduplicated by dedupKey -> single warning card instead of stacked duplicates
            expect(screen.getAllByRole("alert")).toHaveLength(1);
            expect(screen.getByText("Chunk 2 updated in place.")).toBeInTheDocument();

            // Non-critical success alert auto-dismisses while persistent warning stays until closed
            fireEvent.click(screen.getByRole("button", { name: "Success" }));
            expect(screen.getByText("Quiz ready")).toBeInTheDocument();
            act(() => {
                vi.advanceTimersByTime(3500);
            });
            expect(screen.queryByText("Quiz ready")).not.toBeInTheDocument();
            expect(screen.getAllByRole("alert")).toHaveLength(1);
        }
        finally {
            vi.useRealTimers();
        }
    });

    it("displays AssistantPage Q&A and Summary provider attribution and switches seamlessly to Groq fallback alerts", async () => {
        vi.spyOn(documentService, "list").mockResolvedValue({
            documents: [{ document_id: "doc_1", filename: "thermo.pdf", title: "Thermodynamics" }],
            total: 1,
        });
        vi.spyOn(ragService, "status").mockResolvedValue({ status: "completed", chunk_count: 4 });
        vi.spyOn(learningService, "listConversations").mockResolvedValue({
            conversations: [{ conversation_id: "conv_1", document_id: "doc_1", title: "Thermo", learning_mode: "explain", preferred_answer_language: "en" }],
            total: 1,
        });
        vi.spyOn(learningService, "getConversation")
            .mockResolvedValueOnce({
                conversation_id: "conv_1",
                document_id: "doc_1",
                messages: [
                    {
                        message_id: "m_granite",
                        conversation_id: "conv_1",
                        role: "assistant",
                        content: "Primary entropy explanation.",
                        learning_mode: "explain",
                        answer_language: "en",
                        citations: [],
                        provider: "granite",
                        model_id: "ibm/granite-4-h-small",
                        fallback_triggered: false,
                    },
                ],
            })
            .mockResolvedValueOnce({
                conversation_id: "conv_1",
                document_id: "doc_1",
                messages: [
                    {
                        message_id: "m_granite",
                        conversation_id: "conv_1",
                        role: "assistant",
                        content: "Primary entropy explanation.",
                        learning_mode: "explain",
                        answer_language: "en",
                        citations: [],
                        provider: "granite",
                        model_id: "ibm/granite-4-h-small",
                        fallback_triggered: false,
                    },
                    {
                        message_id: "m_groq",
                        conversation_id: "conv_1",
                        role: "assistant",
                        content: "Helmholtz F = U - TS via Groq.",
                        learning_mode: "explain",
                        answer_language: "en",
                        citations: [],
                        provider: "groq",
                        model_id: "openai/gpt-oss-120b",
                        fallback_triggered: true,
                    },
                ],
            });
        vi.spyOn(learningService, "sendMessage").mockResolvedValueOnce({
            message_id: "m_groq",
            provider: "groq",
            model_id: "openai/gpt-oss-120b",
            fallback_triggered: true,
        });
        vi.spyOn(learningService, "summarize").mockResolvedValueOnce({
            document_id: "doc_1",
            learning_mode: "chapter_summary",
            question_language: "en",
            answer_language: "en",
            answer: "Summary via Groq.",
            citations: [],
            provider: "groq",
            model_id: "openai/gpt-oss-120b",
            fallback_triggered: true,
        });

        renderWithProviders(<AssistantPage/>, "/assistant");
        await waitFor(() => expect(screen.getByTestId("assistant-provider-badge-m_granite")).toHaveTextContent("Generated using IBM Granite"));

        const textarea = screen.getByLabelText(/Ask a question about the document/i);
        fireEvent.change(textarea, { target: { value: "Explain Helmholtz free energy" } });
        fireEvent.click(screen.getByRole("button", { name: "Send message" }));

        await waitFor(() => expect(screen.getByTestId("assistant-provider-badge-m_groq")).toHaveTextContent("Generated using Groq"));
        expect(screen.getByText(/IBM Granite quota exhausted\. Switching to Groq\./i)).toBeInTheDocument();

        fireEvent.click(screen.getByRole("button", { name: /Summarize Doc/i }));
        await waitFor(() => expect(screen.getByTestId("assistant-utility-provider-badge")).toHaveTextContent("Generated using Groq"));
    });

    it("supports AI glossary generation via Groq fallback on GlossaryPage with overlay alerts", async () => {
        vi.spyOn(documentService, "list").mockResolvedValue({
            documents: [{ document_id: "doc_1", filename: "thermo.pdf", title: "Thermodynamics" }],
            total: 1,
        });
        vi.spyOn(glossaryService, "list")
            .mockResolvedValueOnce({ entries: [], total: 0, glossary_version: "v0" })
            .mockResolvedValueOnce({
                entries: [
                    {
                        glossary_entry_id: "glo_1",
                        term: "Entropy",
                        source_language: "en",
                        target_language: "hi",
                        translated_term: "एन्ट्रॉपी",
                        subject: "thermodynamics",
                        definition: "Disorder measure.",
                    },
                ],
                total: 1,
                glossary_version: "v1",
            });
        vi.spyOn(glossaryService, "generateFromDocument").mockResolvedValueOnce({
            document_id: "doc_1",
            subject_identified: "thermodynamics",
            saved_count: 1,
            provider: "groq",
            model_id: "openai/gpt-oss-120b",
            fallback_triggered: true,
            entries: [],
        });

        renderWithProviders(<GlossaryPage/>, "/glossary");
        await waitFor(() => expect(screen.getByRole("button", { name: /AI Generate Terms/i })).toBeEnabled());

        fireEvent.click(screen.getByRole("button", { name: /AI Generate Terms/i }));
        fireEvent.click(screen.getByRole("button", { name: /Extract & Save Terms/i }));

        await waitFor(() => expect(screen.getByText("Entropy")).toBeInTheDocument());
        expect(screen.getByText(/IBM Granite quota exhausted\. Switching to Groq\./i)).toBeInTheDocument();
    });
});
