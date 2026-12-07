import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { AppRoutes } from "../App";
import * as clientModule from "../api/client";
import { documentService, learningService, ocrService, ragService, translationService, } from "../api/services";
import { ErrorBanner, WarningBanner } from "../components/FeedbackPrimitives";
import { FilenameText } from "../components/FilenameText";
import { AuthProvider } from "../contexts/AuthContext";
import { ToastProvider, useToast } from "../contexts/ToastContext";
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
const LONG_UNBROKEN_FILENAME = "supercalifragilistic_unbroken_course_lecture_notes_final_version_2026.tar.gz.pdf";
function makeTranslationRecord(overrides) {
    return {
        translation_id: "tx_1",
        document_id: "doc_1",
        block_id: "blk_1",
        page_number: 1,
        source_language: "en",
        target_language: "hi",
        subject: "cs",
        sanitized_source_text: "Source block text",
        translated_content: "अनुवादित पाठ",
        model_id: "ibm/granite-4-h-small",
        translation_status: "completed",
        validation_report: null,
        cache_hit: false,
        stale: false,
        stale_reason: null,
        error_message: null,
        created_at: "2026-03-01T10:00:00Z",
        updated_at: "2026-03-01T10:00:00Z",
        ...overrides,
    };
}
function renderAuthenticatedRoute(route) {
    return render(<ToastProvider>
      <AuthProvider>
        <MemoryRouter initialEntries={[route]}>
          <AppRoutes />
        </MemoryRouter>
      </AuthProvider>
    </ToastProvider>);
}
describe("UI Improvements: Scrolling, Translation Delete/Sort & Filename Overflow", () => {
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
            documents: [
                {
                    document_id: "doc_1",
                    filename: LONG_UNBROKEN_FILENAME,
                    file_format: "pdf",
                    page_count: 1,
                    file_size_bytes: 2048,
                    created_at: "2026-01-01T00:00:00Z",
                    processing_status: "completed",
                    title: LONG_UNBROKEN_FILENAME,
                    total_blocks: 2,
                    total_assets: 0,
                    pages_needing_ocr: [],
                },
            ],
            total: 1,
        });
        vi.spyOn(documentService, "get").mockResolvedValue({
            document_id: "doc_1",
            owner_id: "usr_alice",
            filename: LONG_UNBROKEN_FILENAME,
            content_type: "application/pdf",
            file_format: "pdf",
            file_size_bytes: 2048,
            sha256: "abc",
            page_count: 1,
            title: LONG_UNBROKEN_FILENAME,
            author: "Prof. Rao",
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
                            block_id: "blk_1",
                            document_id: "doc_1",
                            page_id: "p1",
                            page_number: 1,
                            block_type: "paragraph",
                            content: "Extracted block content",
                            asset_id: null,
                            bounding_box: { x0: 0, y0: 0, x1: 100, y1: 40 },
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
                    model_support_status: "supported",
                    ocr_support_status: "tesseract_pack_hin",
                    translation_evaluation_status: "verified",
                    known_limitations: [],
                },
            ],
        });
    });
    it("renders FilenameText with ellipsis truncation, wrapping mode, and full title tooltip", () => {
        render(<div>
        <FilenameText filename={LONG_UNBROKEN_FILENAME} mode="truncate" copyable/>
        <FilenameText filename={LONG_UNBROKEN_FILENAME} mode="wrap"/>
      </div>);
        const nodes = screen.getAllByTitle(LONG_UNBROKEN_FILENAME);
        expect(nodes).toHaveLength(2);
        expect(nodes[0]).toHaveClass("truncate", "overflow-hidden", "text-ellipsis", "whitespace-nowrap");
        expect(nodes[1]).toHaveClass("break-words", "[overflow-wrap:anywhere]");
        expect(screen.getByRole("button", { name: `Copy filename ${LONG_UNBROKEN_FILENAME}` })).toBeInTheDocument();
    });
    it("applies independent scroll containers on DocumentsPage and safely truncates long filenames", async () => {
        vi.spyOn(ocrService, "reviewQueue").mockResolvedValue({
            document_id: "doc_1",
            total_ocr_blocks: 0,
            uncertain_count: 0,
            items: [],
        });
        renderAuthenticatedRoute("/documents/doc_1");
        const docsScroll = await screen.findByTestId("documents-list-scroll");
        expect(docsScroll).toHaveClass("overflow-y-auto", "matlp-scroll");
        const blocksScroll = await screen.findByTestId("document-blocks-scroll");
        expect(blocksScroll).toHaveClass("overflow-y-auto", "matlp-scroll");
        const filenameElements = screen.getAllByTitle(LONG_UNBROKEN_FILENAME);
        expect(filenameElements.length).toBeGreaterThanOrEqual(2);
        expect(screen.getByRole("button", { name: `Delete ${LONG_UNBROKEN_FILENAME}` })).toBeInTheDocument();
    });
    it("applies independent scroll container on AssistantPage chat stream", async () => {
        vi.spyOn(learningService, "listConversations").mockResolvedValue({
            conversations: [],
            total: 0,
        });
        vi.spyOn(ragService, "status").mockResolvedValue({
            document_id: "doc_1",
            status: "completed",
            chunk_count: 3,
            glossary_chunk_count: 0,
            embedding_model: "test",
            languages_indexed: ["en"],
            error_message: null,
            last_indexed_at: "2026-03-01T10:00:00Z",
        });
        renderAuthenticatedRoute("/assistant");
        const msgScroll = await screen.findByTestId("assistant-messages-scroll");
        expect(msgScroll).toHaveClass("overflow-y-auto", "matlp-scroll", "flex-1", "min-h-0");
    });
    it("renders exactly one scrollable box per page in reading order, supports sort/copy, and confirms page delete", async () => {
        const page1Blocks = [
            makeTranslationRecord({
                translation_id: "tx_p1_b1",
                block_id: "blk_p1_1",
                page_number: 1,
                sanitized_source_text: "1. Introduction",
                translated_content: "1. परिचय",
                created_at: "2026-03-01T08:00:00Z",
            }),
            makeTranslationRecord({
                translation_id: "tx_p1_b2",
                block_id: "blk_p1_2",
                page_number: 1,
                sanitized_source_text: "First paragraph on page one.",
                translated_content: "पृष्ठ एक का पहला अनुच्छेद।",
                created_at: "2026-03-01T08:01:00Z",
            }),
            makeTranslationRecord({
                translation_id: "tx_p1_b3",
                block_id: "blk_p1_3",
                page_number: 1,
                sanitized_source_text: "- Bullet item one",
                translated_content: "- बिंदु एक",
                created_at: "2026-03-01T08:02:00Z",
            }),
        ];
        const page2Block = makeTranslationRecord({
            translation_id: "tx_p2_b1",
            block_id: "blk_p2_1",
            page_number: 2,
            sanitized_source_text: "2. Second Page Topic",
            translated_content: "2. दूसरे पृष्ठ का विषय",
            created_at: "2026-03-02T12:00:00Z",
        });
        const pageGroups = [
            {
                page_number: 1,
                target_language: "hi",
                source_language: "en",
                block_count: 3,
                completed_blocks: 3,
                needs_review_blocks: 0,
                failed_blocks: 0,
                stale_count: 0,
                combined_source_text: "1. Introduction\n\nFirst paragraph on page one.\n\n- Bullet item one",
                combined_translated_text: "1. परिचय\n\nपृष्ठ एक का पहला अनुच्छेद।\n\n- बिंदु एक",
                status: "completed",
                created_at: "2026-03-01T08:02:00Z",
                updated_at: "2026-03-01T08:02:00Z",
                blocks: page1Blocks,
            },
            {
                page_number: 2,
                target_language: "hi",
                source_language: "en",
                block_count: 1,
                completed_blocks: 1,
                needs_review_blocks: 0,
                failed_blocks: 0,
                stale_count: 0,
                combined_source_text: "2. Second Page Topic",
                combined_translated_text: "2. दूसरे पृष्ठ का विषय",
                status: "completed",
                created_at: "2026-03-02T12:00:00Z",
                updated_at: "2026-03-02T12:00:00Z",
                blocks: [page2Block],
            },
        ];
        const getTxSpy = vi
            .spyOn(translationService, "getDocumentTranslations")
            .mockResolvedValue({
            document_id: "doc_1",
            target_language: "hi",
            total: 4,
            total_pages: 2,
            stale_count: 0,
            translations: [...page1Blocks, page2Block],
            page_groups: pageGroups,
        });
        let triggerDeleteResolve;
        const deletePageSpy = vi.spyOn(translationService, "deletePage").mockImplementation(() => new Promise((resolve) => {
            triggerDeleteResolve = () => resolve({
                document_id: "doc_1",
                page_number: 2,
                target_language: "hi",
                deleted_count: 1,
                deleted_translation_ids: ["tx_p2_b1"],
            });
        }));
        const user = userEvent.setup();
        const writeTextSpy = vi.fn().mockResolvedValue(undefined);
        Object.defineProperty(navigator, "clipboard", {
            value: { writeText: writeTextSpy },
            configurable: true,
        });
        renderAuthenticatedRoute("/documents/doc_1/translations");
        const scrollContainer = await screen.findByTestId("translation-records-scroll");
        expect(scrollContainer).toHaveClass("overflow-y-auto", "matlp-scroll");
        expect(getTxSpy).toHaveBeenCalledWith("doc_1", "hi", "newest");
        // Strictly ONE box per page (3 blocks on Page 1 combined inside Page 1 box, 1 box for Page 2)
        const p1Box = await screen.findByTestId("page-translation-box-1");
        const p2Box = await screen.findByTestId("page-translation-box-2");
        expect(screen.queryByTestId("page-translation-box-3")).not.toBeInTheDocument();
        const p1Content = screen.getByTestId("page-translation-content-1");
        const p2Content = screen.getByTestId("page-translation-content-2");
        expect(p1Content).toHaveClass("overflow-y-auto", "matlp-scroll");
        expect(p1Content.textContent).toContain("1. परिचय");
        expect(p1Content.textContent).toContain("पृष्ठ एक का पहला अनुच्छेद।");
        expect(p1Content.textContent).toContain("- बिंदु एक");
        expect(p1Content.textContent).not.toContain("दूसरे पृष्ठ का विषय");
        expect(p2Content.textContent).toContain("2. दूसरे पृष्ठ का विषय");
        expect(p2Content.textContent).not.toContain("पृष्ठ एक का पहला अनुच्छेद।");
        // Default page order keeps Page 1 before Page 2
        const articles = scrollContainer.querySelectorAll("article");
        expect(articles).toHaveLength(2);
        expect(articles[0]).toBe(p1Box);
        expect(articles[1]).toBe(p2Box);
        // Copy complete combined text for Page 1
        await user.click(screen.getByRole("button", { name: "Copy translation for Page 1" }));
        expect(writeTextSpy).toHaveBeenCalledWith("1. परिचय\n\nपृष्ठ एक का पहला अनुच्छेद।\n\n- बिंदु एक");
        // Switch sorting to Newest first -> Page 2 (Mar 2) moves above Page 1 (Mar 1)
        const sortSelect = screen.getByLabelText("Sort translated pages");
        await user.selectOptions(sortSelect, "newest");
        const newestOrder = scrollContainer.querySelectorAll("article");
        expect(newestOrder[0]).toBe(p2Box);
        expect(newestOrder[1]).toBe(p1Box);
        // Switch sorting to Oldest first -> triggers backend query with sort=oldest
        await user.selectOptions(sortSelect, "oldest");
        await waitFor(() => expect(getTxSpy).toHaveBeenCalledWith("doc_1", "hi", "oldest"));
        // Click Delete on Page 2, cancel first
        await user.click(screen.getByRole("button", { name: "Delete translation for Page 2" }));
        const dialog = await screen.findByRole("dialog");
        expect(within(dialog).getByText("Delete Page 2 Translation?")).toBeInTheDocument();
        await user.click(within(dialog).getByRole("button", { name: "Cancel" }));
        expect(deletePageSpy).not.toHaveBeenCalled();
        // Confirm deletion on Page 2 (button disabled while pending)
        await user.click(screen.getByRole("button", { name: "Delete translation for Page 2" }));
        const confirmDialog = await screen.findByRole("dialog");
        await user.click(within(confirmDialog).getByRole("button", { name: "Confirm Delete" }));
        await waitFor(() => expect(deletePageSpy).toHaveBeenCalledWith("doc_1", 2, "hi"));
        expect(within(confirmDialog).getByRole("button", { name: "Deleting..." })).toBeDisabled();
        triggerDeleteResolve();
        await waitFor(() => {
            expect(screen.queryByTestId("page-translation-box-2")).not.toBeInTheDocument();
        });
        expect(screen.getByTestId("page-translation-box-1")).toBeInTheDocument();
    });
    it("preserves page state and displays an error when page deletion fails", async () => {
        const rec = makeTranslationRecord({
            translation_id: "tx_keep",
            block_id: "blk_1",
            page_number: 1,
            translated_content: "सुरक्षित अनुवाद",
        });
        vi.spyOn(translationService, "getDocumentTranslations").mockResolvedValue({
            document_id: "doc_1",
            target_language: "hi",
            total: 1,
            total_pages: 1,
            stale_count: 0,
            translations: [rec],
        });
        vi.spyOn(translationService, "deletePage").mockRejectedValue(new clientModule.ApiClientError("Deletion failed on server.", {
            status: 500,
            code: "internal_error",
        }));
        renderAuthenticatedRoute("/documents/doc_1/translations");
        await screen.findByText("सुरक्षित अनुवाद");
        const user = userEvent.setup();
        await user.click(screen.getByRole("button", { name: "Delete translation for Page 1" }));
        const confirmDialog = await screen.findByRole("dialog");
        await user.click(within(confirmDialog).getByRole("button", { name: "Confirm Delete" }));
        expect((await screen.findAllByText(/Deletion failed on server\./i)).length).toBeGreaterThanOrEqual(1);
        expect(screen.getByText("सुरक्षित अनुवाद")).toBeInTheDocument();
    });
    it("defaults translation privacy control to preserve originals and supports restoring anonymized outputs", async () => {
        const anonRec = makeTranslationRecord({
            translation_id: "tx_anon",
            block_id: "blk_1",
            page_number: 1,
            privacy_mode: "anonymize",
            sanitization_id: "san_1",
            sanitized_source_text: "Contact [EMAIL_ADDRESS] and Dr. Ananya Sharma.",
            translated_content: "संपर्क करें [EMAIL_ADDRESS] और Dr. Ananya Sharma।",
        });
        vi.spyOn(translationService, "getDocumentTranslations").mockResolvedValue({
            document_id: "doc_1",
            target_language: "hi",
            total: 1,
            total_pages: 1,
            stale_count: 0,
            translations: [anonRec],
        });
        const translateSpy = vi.spyOn(translationService, "translateDocument").mockResolvedValue({
            job_id: "job_1",
            document_id: "doc_1",
            target_language: "hi",
            source_language: "auto",
            status: "completed",
            total_blocks: 1,
            completed_blocks: 1,
            needs_review_blocks: 0,
            failed_blocks: 0,
            cache_hits: 0,
            translations: [anonRec],
        });
        const restoreSpy = vi.spyOn(translationService, "restoreDocumentValues").mockResolvedValue({
            document_id: "doc_1",
            sanitization_id: "san_1",
            restored_blocks_count: 1,
            restored_placeholders_count: 1,
            translations: [
                {
                    ...anonRec,
                    privacy_mode: "anonymize_restored",
                    translated_content: "संपर्क करें ananya@iitbbs.ac.in और Dr. Ananya Sharma।",
                },
            ],
            page_groups: [
                {
                    page_number: 1,
                    target_language: "hi",
                    source_language: "en",
                    block_count: 1,
                    completed_blocks: 1,
                    needs_review_blocks: 0,
                    failed_blocks: 0,
                    stale_count: 0,
                    combined_source_text: "Contact ananya@iitbbs.ac.in and Dr. Ananya Sharma.",
                    combined_translated_text: "संपर्क करें ananya@iitbbs.ac.in और Dr. Ananya Sharma।",
                    status: "completed",
                    created_at: "2026-03-01T10:00:00Z",
                    updated_at: "2026-03-01T10:05:00Z",
                    blocks: [],
                },
            ],
        });
        renderAuthenticatedRoute("/documents/doc_1/translations");
        const privacySelect = (await screen.findByLabelText("Privacy handling mode"));
        expect(privacySelect.value).toBe("preserve");
        const user = userEvent.setup();
        await user.click(screen.getByRole("button", { name: /Translate Document/i }));
        await waitFor(() => expect(translateSpy).toHaveBeenCalledWith("doc_1", expect.objectContaining({
            preferences: expect.objectContaining({
                privacy_mode: "preserve",
                apply_privacy_masking: false,
            }),
        })));
        // Switch to Anonymize selected entities and translate
        await user.selectOptions(privacySelect, "anonymize");
        await user.click(screen.getByRole("button", { name: /Translate Document/i }));
        await waitFor(() => expect(translateSpy).toHaveBeenLastCalledWith("doc_1", expect.objectContaining({
            preferences: expect.objectContaining({
                privacy_mode: "anonymize",
                apply_privacy_masking: true,
                restore_anonymized_values: false,
            }),
        })));
        // Restore original names & identifiers via button on anonymized page card
        await user.click(screen.getByRole("button", { name: /Restore Originals/i }));
        await waitFor(() => expect(restoreSpy).toHaveBeenCalledWith("doc_1", "hi"));
        expect(await screen.findByText(/ananya@iitbbs\.ac\.in और Dr\. Ananya Sharma/i)).toBeInTheDocument();
    });
    it("dismisses individual warnings independently via × and re-shows when regenerated by a new event", async () => {
        const user = userEvent.setup();
        const { rerender } = render(<div>
        <WarningBanner title="First warning" message="OCR confidence is low on page 2." resetKey="ev-1" dismissLabel="Dismiss first warning"/>
        <WarningBanner title="Second warning" message="Missing glyph fallback used." resetKey="ev-b" dismissLabel="Dismiss second warning"/>
        <ErrorBanner title="Upload failed" message="Unsupported MIME type"/>
      </div>);
        expect(screen.getByText("OCR confidence is low on page 2.")).toBeInTheDocument();
        expect(screen.getByText("Missing glyph fallback used.")).toBeInTheDocument();
        expect(screen.getByText("Unsupported MIME type")).toBeInTheDocument();
        // Dismissing one warning keeps the other warning and error banner intact
        await user.click(screen.getByRole("button", { name: "Dismiss first warning" }));
        expect(screen.queryByText("OCR confidence is low on page 2.")).not.toBeInTheDocument();
        expect(screen.getByText("Missing glyph fallback used.")).toBeInTheDocument();
        expect(screen.getByText("Unsupported MIME type")).toBeInTheDocument();
        // A new event (new resetKey) regenerates the warning and makes it visible again
        rerender(<div>
        <WarningBanner title="First warning" message="OCR confidence is low on page 2." resetKey="ev-2" dismissLabel="Dismiss first warning"/>
        <WarningBanner title="Second warning" message="Missing glyph fallback used." resetKey="ev-b" dismissLabel="Dismiss second warning"/>
        <ErrorBanner title="Upload failed" message="Unsupported MIME type"/>
      </div>);
        expect(screen.getByText("OCR confidence is low on page 2.")).toBeInTheDocument();
        // Dismiss error banner manually via accessible close button
        await user.click(screen.getByRole("button", { name: "Dismiss error" }));
        expect(screen.queryByText("Unsupported MIME type")).not.toBeInTheDocument();
    });
    it("never auto-hides critical error or warning toasts and dismisses individually", () => {
        vi.useFakeTimers();
        try {
            function ToastHarness() {
                const { notify } = useToast();
                return (<div>
            <button type="button" onClick={() => notify("Critical API Error", {
                        description: "Database connection refused.",
                        tone: "error",
                    })}>
              Trigger Error
            </button>
            <button type="button" onClick={() => notify("OCR Quality Warning", {
                        description: "Low scan DPI detected.",
                        tone: "warning",
                    })}>
              Trigger Warning
            </button>
          </div>);
            }
            render(<ToastProvider>
          <ToastHarness />
        </ToastProvider>);
            fireEvent.click(screen.getByRole("button", { name: "Trigger Error" }));
            fireEvent.click(screen.getByRole("button", { name: "Trigger Warning" }));
            act(() => {
                vi.advanceTimersByTime(10000);
            });
            // Neither critical error nor warning should auto-hide before user reads them
            expect(screen.getByText("Critical API Error")).toBeInTheDocument();
            expect(screen.getByText("OCR Quality Warning")).toBeInTheDocument();
            // Dismiss only the warning toast -> error toast remains visible
            fireEvent.click(screen.getByRole("button", { name: "Dismiss warning: OCR Quality Warning" }));
            expect(screen.queryByText("OCR Quality Warning")).not.toBeInTheDocument();
            expect(screen.getByText("Critical API Error")).toBeInTheDocument();
        }
        finally {
            vi.useRealTimers();
        }
    });
    it("allows dismissing stale and language limitation warnings on TranslationsPage independently", async () => {
        vi.spyOn(translationService, "getDocumentTranslations").mockResolvedValue({
            document_id: "doc_1",
            target_language: "hi",
            total: 1,
            total_pages: 1,
            stale_count: 2,
            translations: [
                makeTranslationRecord({
                    translation_id: "tx_stale_1",
                    stale: true,
                }),
            ],
        });
        vi.spyOn(translationService, "languages").mockResolvedValue({
            total: 1,
            languages: [
                {
                    code: "hi",
                    name: "Hindi",
                    native_name: "हिन्दी",
                    script: "Devanagari",
                    model_support_status: "requires_evaluation",
                    ocr_support_status: "tesseract_pack_hin",
                    translation_evaluation_status: "pending_live_evaluation",
                    known_limitations: ["Verify mathematical terminology in Hindi."],
                },
            ],
        });
        renderAuthenticatedRoute("/documents/doc_1/translations");
        expect(await screen.findByText(/Verify mathematical terminology in Hindi\./i)).toBeInTheDocument();
        expect(screen.getByText(/2 block\(s\)/i)).toBeInTheDocument();
        const dismissButtons = screen.getAllByRole("button", { name: "Dismiss warning" });
        expect(dismissButtons).toHaveLength(2);
        const user = userEvent.setup();
        // Dismiss the stale warning (second banner), keeping language notice intact
        await user.click(dismissButtons[1]);
        expect(screen.queryByText(/2 block\(s\)/i)).not.toBeInTheDocument();
        expect(screen.getByText(/Verify mathematical terminology in Hindi\./i)).toBeInTheDocument();
    });
});
