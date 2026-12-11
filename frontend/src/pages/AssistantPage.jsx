import React, { useCallback, useEffect, useMemo, useState } from "react";
import { Link } from "react-router-dom";
import { BookOpen, Database, ExternalLink, Plus, Search, Send, Settings, Sparkles, Trash2, Upload, } from "lucide-react";
import { normalizeApiError } from "../api/client";
import { documentService, learningService, ragService, translationService } from "../api/services";
import { EmptyState, LoadingState } from "../components/FeedbackPrimitives";
import { LearningVoiceInput } from "../components/LearningVoiceInput";
import { DocumentUploadDialog } from "../components/DocumentUploadDialog";
import { AssistantMarkdown } from "../components/AssistantMarkdown";
import { useAuth } from "../contexts/AuthContext";
import { useToast } from "../contexts/ToastContext";
import { formatAssistantProviderLabel } from "../utils/translationProvider";
const LEARNING_MODES = [
    { value: "explain", label: "Explain" },
    { value: "simplify", label: "Simplify" },
    { value: "worked_example", label: "Worked Example" },
    { value: "analogy", label: "Analogy" },
    { value: "prerequisites", label: "Prerequisites" },
    { value: "compare", label: "Compare" },
    { value: "chapter_summary", label: "Chapter Summary" },
    { value: "quiz", label: "Quiz Prompt" },
];
export function AssistantPage() {
    const { user, sessionRevision } = useAuth();
    const { notify, dismissByKey } = useToast();
    const defaultLang = typeof user?.preferences?.target_language === "string"
        ? user.preferences.target_language
        : "en";
    const [loading, setLoading] = useState(true);
    const [docs, setDocs] = useState([]);
    const [languages, setLanguages] = useState([]);
    const [conversations, setConversations] = useState([]);
    const [selectedDocId, setSelectedDocId] = useState("");
    const [activeConv, setActiveConv] = useState(null);
    const [indexStatus, setIndexStatus] = useState(null);
    const [convSearch, setConvSearch] = useState("");
    const [mode, setMode] = useState("explain");
    const [answerLang, setAnswerLang] = useState(defaultLang);
    const [prompt, setPrompt] = useState("");
    const [sending, setSending] = useState(false);
    const [indexing, setIndexing] = useState(false);
    const [utilityResult, setUtilityResult] = useState(null);
    const [compareB, setCompareB] = useState("");
    const [uploadOpen, setUploadOpen] = useState(false);
    const loadInitial = useCallback(async () => {
        setLoading(true);
        dismissByKey("assistant-load-error");
        try {
            const [docsRes, convRes, langsRes] = await Promise.all([
                documentService.list(50, 0),
                learningService.listConversations(),
                translationService.languages(),
            ]);
            setDocs(docsRes.documents);
            setConversations(convRes.conversations);
            setLanguages(langsRes.languages);
            const initialDocId = docsRes.documents[0]?.document_id ?? "";
            setSelectedDocId((prev) => prev || initialDocId);
            if (convRes.conversations.length > 0) {
                const first = await learningService.getConversation(convRes.conversations[0].conversation_id);
                setActiveConv(first);
                setSelectedDocId(first.document_id);
            }
        }
        catch (err) {
            notify("Failed to load Learning AI workspace", {
                description: normalizeApiError(err).message,
                tone: "error",
                dedupKey: "assistant-load-error",
                action: { label: "Retry", onClick: () => void loadInitial() },
            });
        }
        finally {
            setLoading(false);
        }
    }, [dismissByKey, notify]);
    useEffect(() => {
        void loadInitial();
    }, [loadInitial, sessionRevision]);
    useEffect(() => {
        let active = true;
        if (!selectedDocId) {
            setIndexStatus(null);
            return () => { active = false; };
        }
        setIndexStatus(null);
        ragService
            .status(selectedDocId)
            .then((status) => { if (active) setIndexStatus(status); })
            .catch(() => { if (active) setIndexStatus(null); });
        return () => { active = false; };
    }, [selectedDocId]);
    const filteredConversations = useMemo(() => {
        const q = convSearch.trim().toLowerCase();
        if (!q)
            return conversations;
        return conversations.filter((c) => c.title.toLowerCase().includes(q));
    }, [conversations, convSearch]);
    const handleIndexDoc = async () => {
        if (!selectedDocId)
            return;
        setIndexing(true);
        try {
            const res = await ragService.index(selectedDocId, "en");
            setIndexStatus(res.record);
            notify("Document indexed for RAG", {
                description: `${res.chunks_created} semantic chunks ready.`,
                tone: "success",
            });
        }
        catch (err) {
            notify("Indexing failed", { description: normalizeApiError(err).message, tone: "error" });
        }
        finally {
            setIndexing(false);
        }
    };
    const handleNewChat = async () => {
        if (!selectedDocId)
            return;
        try {
            const docTitle = docs.find((d) => d.document_id === selectedDocId)?.title || "Study Session";
            const created = await learningService.createConversation({
                document_id: selectedDocId,
                title: `${docTitle.slice(0, 32)} (${answerLang.toUpperCase()})`,
                learning_mode: mode,
                preferred_answer_language: answerLang,
            });
            setActiveConv(created);
            setUtilityResult(null);
            const refreshed = await learningService.listConversations();
            setConversations(refreshed.conversations);
        }
        catch (err) {
            notify("Could not start conversation", {
                description: normalizeApiError(err).message,
                tone: "error",
            });
        }
    };
    const handleSelectConversation = async (convId) => {
        try {
            const conv = await learningService.getConversation(convId);
            setActiveConv(conv);
            setSelectedDocId(conv.document_id);
            setUtilityResult(null);
        }
        catch (err) {
            notify("Could not load conversation", {
                description: normalizeApiError(err).message,
                tone: "error",
            });
        }
    };
    const handleVoiceAnswered = async (result) => {
        const convId = result?.conversation_id || result?.assistant_message?.conversation_id;
        if (convId) {
            const conv = await learningService.getConversation(convId);
            setActiveConv(conv);
            setSelectedDocId(conv.document_id);
        }
        const refreshed = await learningService.listConversations();
        setConversations(refreshed.conversations);
        setUtilityResult(null);
    };
    const handleDeleteConversation = async (convId) => {
        try {
            await learningService.deleteConversation(convId);
            if (activeConv?.conversation_id === convId)
                setActiveConv(null);
            const refreshed = await learningService.listConversations();
            setConversations(refreshed.conversations);
            notify("Conversation deleted", { tone: "success" });
        }
        catch (err) {
            notify("Delete failed", { description: normalizeApiError(err).message, tone: "error" });
        }
    };
    const handleSummarizeQuick = async () => {
        if (!selectedDocId)
            return;
        setSending(true);
        dismissByKey("assistant-error");
        try {
            const sum = await learningService.summarize(selectedDocId, { answer_language: answerLang });
            setUtilityResult(sum);
            if (sum?.fallback_triggered) {
                notify("IBM Granite quota exhausted. Switching to Groq.", {
                    description: `Summary generated using Groq (${sum.model_id}).`,
                    tone: "warning",
                    dedupKey: "assistant-groq-fallback",
                });
            }
        }
        catch (err) {
            const apiErr = normalizeApiError(err);
            notify("Summary failed", { description: apiErr.message, tone: "error", dedupKey: "assistant-error" });
        }
        finally {
            setSending(false);
        }
    };
    const handleSend = async (e) => {
        e?.preventDefault();
        if (sending)
            return;
        const trimmed = prompt.trim();
        if (!trimmed || !selectedDocId)
            return;
        setSending(true);
        dismissByKey("assistant-error");
        try {
            if (!indexStatus || indexStatus.status !== "completed") {
                setIndexing(true);
                try {
                    const indexed = await ragService.index(selectedDocId, "en");
                    setIndexStatus(indexed.record);
                }
                finally {
                    setIndexing(false);
                }
            }
            if (mode === "chapter_summary") {
                const sum = await learningService.summarize(selectedDocId, { answer_language: answerLang });
                setUtilityResult(sum);
                setPrompt("");
                if (sum?.fallback_triggered) {
                    notify("IBM Granite quota exhausted. Switching to Groq.", {
                        description: `Summary generated using Groq (${sum.model_id}).`,
                        tone: "warning",
                        dedupKey: "assistant-groq-fallback",
                    });
                }
                return;
            }
            if (mode === "compare" && compareB.trim()) {
                const cmp = await learningService.compare(selectedDocId, {
                    concept_a: trimmed,
                    concept_b: compareB.trim(),
                    answer_language: answerLang,
                });
                setUtilityResult(cmp);
                setPrompt("");
                if (cmp?.fallback_triggered) {
                    notify("IBM Granite quota exhausted. Switching to Groq.", {
                        description: `Comparison generated using Groq (${cmp.model_id}).`,
                        tone: "warning",
                        dedupKey: "assistant-groq-fallback",
                    });
                }
                return;
            }
            let targetConv = activeConv;
            if (!targetConv || targetConv.document_id !== selectedDocId) {
                targetConv = await learningService.createConversation({
                    document_id: selectedDocId,
                    title: trimmed.slice(0, 42),
                    learning_mode: mode,
                    preferred_answer_language: answerLang,
                });
                setConversations((current) => [{
                    conversation_id: targetConv.conversation_id,
                    document_id: targetConv.document_id,
                    title: targetConv.title,
                    learning_mode: targetConv.learning_mode,
                    preferred_answer_language: targetConv.preferred_answer_language,
                    message_count: 0,
                    created_at: targetConv.created_at,
                    updated_at: targetConv.updated_at,
                }, ...current]);
            }
            const sentMsg = await learningService.sendMessage(targetConv.conversation_id, {
                question: trimmed,
                learning_mode: mode,
                answer_language: answerLang,
            });
            const createdAt = sentMsg.created_at ?? new Date().toISOString();
            const userMessage = {
                message_id: `local-${sentMsg.message_id}`,
                conversation_id: targetConv.conversation_id,
                role: "user",
                content: trimmed,
                learning_mode: sentMsg.learning_mode ?? mode,
                question_language: sentMsg.question_language ?? "en",
                answer_language: sentMsg.answer_language ?? answerLang,
                created_at: createdAt,
            };
            const updated = {
                ...targetConv,
                learning_mode: mode,
                preferred_answer_language: answerLang,
                messages: [...(targetConv.messages ?? []), userMessage, sentMsg],
                updated_at: createdAt,
            };
            setActiveConv(updated);
            setConversations((current) => current.map((conversation) => conversation.conversation_id === updated.conversation_id
                ? { ...conversation, message_count: (conversation.message_count ?? 0) + 2, updated_at: createdAt }
                : conversation));
            setPrompt("");
            setUtilityResult(null);
            if (sentMsg?.fallback_triggered) {
                notify("IBM Granite quota exhausted. Switching to Groq.", {
                    description: `Answer generated using Groq (${sentMsg.model_id}).`,
                    tone: "warning",
                    dedupKey: "assistant-groq-fallback",
                });
            }
        }
        catch (err) {
            const apiErr = normalizeApiError(err);
            notify("Assistant response issue", { description: apiErr.message, tone: "error", dedupKey: "assistant-error" });
        }
        finally {
            setSending(false);
        }
    };
    if (loading)
        return <LoadingState label="Loading Learning AI workspace..."/>;
    if (docs.length === 0) {
        return (<EmptyState icon={<Sparkles className="h-6 w-6" aria-hidden="true"/>} title="Upload a course document to start studying" description="The Learning Assistant grounds answers in your uploaded textbooks, slides, and notes with verified page and block citations." action={<Link to="/documents" className="cobalt-cta min-h-10 inline-flex items-center gap-2 rounded-md px-5 text-sm font-semibold">
            Go to Documents
          </Link>}/>);
    }
    return (<div className="grid gap-4 lg:grid-cols-12">
      {/* Secondary Chat History Sidebar */}
      <aside className="obsidian-card flex flex-col justify-between p-4 lg:col-span-3">
        <div className="space-y-3">
          <div className="flex items-center justify-between">
            <span className="text-sm font-bold text-[var(--text-primary)]">
              MATLP <span className="text-[var(--accent-primary)]">AI</span>
            </span>
            <span className="rounded-md bg-[var(--bg-card-elevated)] px-2 py-0.5 text-[10px] font-semibold text-[var(--text-secondary)]">
              RAG + Granite
            </span>
          </div>

          <button type="button" onClick={handleNewChat} disabled={!selectedDocId} className="cobalt-cta min-h-10 w-full inline-flex items-center justify-center gap-1.5 rounded-md px-3 text-xs font-semibold">
            <Plus className="h-4 w-4" aria-hidden="true"/>
            <span>New chat</span>
          </button>

          <div className="relative">
            <Search className="pointer-events-none absolute left-3 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-[var(--text-muted)]" aria-hidden="true"/>
            <label htmlFor="conv-search" className="visually-hidden">
              Filter conversations
            </label>
            <input id="conv-search" type="search" value={convSearch} onChange={(e) => setConvSearch(e.target.value)} placeholder="Search chats..." className="min-h-9 w-full rounded-md border border-[var(--border-subtle)] bg-[var(--bg-input)] pl-8 pr-3 text-xs text-[var(--text-primary)]"/>
          </div>

          <div className="space-y-1 pt-2">
            <p className="px-1 text-[11px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">
              Study Threads
            </p>
            {filteredConversations.length === 0 ? (<p className="px-1 py-2 text-xs text-[var(--text-muted)]">No conversations yet.</p>) : (<ul className="matlp-scroll max-h-56 space-y-1 overflow-y-auto pr-1 lg:max-h-80">
                {filteredConversations.map((c) => {
                const isActive = c.conversation_id === activeConv?.conversation_id;
                return (<li key={c.conversation_id} className={`group flex items-center justify-between rounded-md px-2.5 py-2 text-xs transition ${isActive
                        ? "obsidian-card-active text-[var(--text-primary)]"
                        : "text-[var(--text-secondary)] hover:bg-[var(--bg-card-elevated)]"}`}>
                      <button type="button" onClick={() => handleSelectConversation(c.conversation_id)} className="flex min-w-0 flex-1 items-center gap-2 text-left">
                        <BookOpen className="h-3.5 w-3.5 shrink-0" aria-hidden="true"/>
                        <span className="truncate font-medium">{c.title}</span>
                      </button>
                      <button type="button" onClick={() => handleDeleteConversation(c.conversation_id)} aria-label={`Delete conversation ${c.title}`} className="ml-1 rounded p-1 text-[var(--text-muted)] hover:text-[var(--status-danger)]">
                        <Trash2 className="h-3.5 w-3.5" aria-hidden="true"/>
                      </button>
                    </li>);
            })}
              </ul>)}
          </div>
        </div>

        <Link to="/settings" className="mt-4 inline-flex min-h-9 items-center gap-2 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-card-elevated)] px-3 text-xs font-semibold text-[var(--text-secondary)] hover:text-[var(--text-primary)]">
          <Settings className="h-3.5 w-3.5" aria-hidden="true"/>
          <span>Assistant Settings</span>
        </Link>
      </aside>

      {/* Main Chat Pane */}
      <section className="obsidian-card flex min-h-[62dvh] min-w-0 flex-col justify-between p-4 sm:p-5 lg:col-span-9 lg:h-[calc(100dvh-10rem)] lg:max-h-[820px]">
        <div className="flex min-w-0 flex-wrap items-center justify-between gap-3 border-b border-[var(--border-subtle)] pb-4">
          <div className="flex min-w-0 flex-wrap items-center gap-2">
            <label htmlFor="rag-doc-select" className="visually-hidden">
              Active document
            </label>
            <div className="flex min-w-0 items-center gap-2">
              <select id="rag-doc-select" value={selectedDocId} onChange={(e) => setSelectedDocId(e.target.value)} className="min-h-9 min-w-0 max-w-full rounded-md border border-[var(--border-subtle)] bg-[var(--bg-input)] px-3 text-xs font-medium text-[var(--text-primary)] sm:max-w-xs">
                {docs.map((d) => (<option key={d.document_id} value={d.document_id}>
                    {d.title || d.filename}
                  </option>))}
              </select>
              <button type="button" onClick={() => setUploadOpen(true)} className="inline-flex min-h-9 shrink-0 items-center gap-1.5 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-card-elevated)] px-2.5 text-xs font-semibold text-[var(--text-primary)] hover:border-[var(--border-accent)]" aria-label="Upload a PDF">
                <Upload className="h-3.5 w-3.5" aria-hidden="true"/><span>Upload PDF</span>
              </button>
            </div>

            <span className="rounded-md border border-[var(--border-subtle)] bg-[var(--bg-card-elevated)] px-2.5 py-1 text-[11px] text-[var(--text-secondary)]">
              Index:{" "}
              <strong className="text-[var(--text-primary)]">
                {indexStatus?.status === "completed"
            ? `${indexStatus.chunk_count} chunks`
            : indexStatus?.status || "not indexed"}
              </strong>
            </span>
          </div>

          <div className="flex items-center gap-2">
            <button type="button" onClick={handleSummarizeQuick} disabled={sending || !selectedDocId} className="min-h-9 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-card-elevated)] px-3 text-xs font-semibold text-[var(--text-primary)] hover:border-[var(--border-accent)] disabled:opacity-60">
              Summarize Doc
            </button>
            <button type="button" onClick={handleIndexDoc} disabled={indexing || !selectedDocId} className="min-h-9 inline-flex items-center gap-1.5 rounded-md border border-[var(--border-accent)] bg-[var(--bg-card-elevated)] px-3 text-xs font-semibold text-[var(--text-primary)] hover:border-[var(--accent-primary)] disabled:opacity-60">
              <Database className="h-3.5 w-3.5 text-[var(--accent-primary)]" aria-hidden="true"/>
              <span>{indexing ? "Indexing..." : "Index / Refresh RAG"}</span>
            </button>
          </div>
        </div>

        {/* Messages Stream */}
        <div data-testid="assistant-messages-scroll" className="matlp-scroll my-4 min-h-0 flex-1 space-y-4 overflow-y-auto pr-1">
          {!activeConv?.messages.length && !utilityResult ? (<div className="flex h-full min-h-56 flex-col items-center justify-center text-center">
              <div className="cobalt-cta flex h-12 w-12 items-center justify-center rounded-md">
                <Sparkles className="h-6 w-6 text-[var(--cta-text)]" aria-hidden="true"/>
              </div>
              <h2 className="font-display mt-4 text-lg font-bold text-[var(--text-primary)]">
                Ask anything about your course document
              </h2>
              <p className="mt-1 max-w-md text-xs text-[var(--text-secondary)]">
                Choose a learning mode (Explain, Simplify, Worked Example, Analogy, Prerequisites,
                Compare, or Chapter Summary) and inspect clickable citations back to source blocks.
              </p>
            </div>) : null}

          {activeConv?.messages.map((msg) => msg.role === "user" ? (<div key={msg.message_id} className="flex justify-end">
                <div className="max-w-xl rounded-md border border-[var(--border-subtle)] bg-[var(--bg-card-elevated)] px-4 py-3 text-sm text-[var(--text-primary)]">
                  {msg.content}
                </div>
              </div>) : (<article key={msg.message_id} className="rounded-md border border-[var(--border-subtle)] bg-[var(--bg-input)] p-4 space-y-3">
                <div className="flex flex-wrap items-center gap-2">
                  <div className="cobalt-cta flex h-6 w-6 items-center justify-center rounded-md">
                    <Sparkles className="h-3.5 w-3.5 text-[var(--cta-text)]" aria-hidden="true"/>
                  </div>
                  <span className="text-xs font-semibold text-[var(--text-primary)]">
                    MATLP AI · {msg.learning_mode.replaceAll("_", " ")}
                  </span>
                  {formatAssistantProviderLabel(msg) ? (<span data-testid={`assistant-provider-badge-${msg.message_id}`} className="rounded bg-[var(--bg-card-elevated)] px-2 py-0.5 text-[10px] font-medium text-[var(--text-secondary)]">
                      {formatAssistantProviderLabel(msg)}
                    </span>) : null}
                  {msg.insufficient_evidence ? (<span className="rounded bg-[var(--status-warning-bg)] px-2 py-0.5 text-[10px] font-semibold text-[var(--status-warning)]">
                      Limited document support
                    </span>) : null}
                </div>
                {msg.insufficient_evidence ? (
                  <p className="text-xs leading-relaxed text-[var(--status-warning)]">
                    This may include general learning context; it isn’t fully verified against passages in your document.
                  </p>
                ) : null}
                <AssistantMarkdown>{msg.content}</AssistantMarkdown>
                {msg.citations.length > 0 ? (<div className="flex flex-wrap gap-2 pt-1">
                    {msg.citations.map((cit) => (<Link key={cit.citation_id} to={`/documents/${cit.document_id}?page=${cit.page_number}&block=${cit.block_id}`} className="inline-flex items-center gap-1 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-card)] px-2.5 py-1 text-[11px] text-[var(--status-success)] hover:border-[var(--border-accent)]">
                        <span>
                          Page {cit.page_number} · {cit.block_id}
                          {cit.section_heading ? ` (${cit.section_heading})` : ""}
                        </span>
                        <ExternalLink className="h-3 w-3" aria-hidden="true"/>
                      </Link>))}
                  </div>) : null}
              </article>))}

          {utilityResult ? (<article className="rounded-md border border-[var(--border-accent)] bg-[var(--bg-input)] p-4 space-y-3">
              <div className="flex flex-wrap items-center gap-2">
                <p className="text-xs font-semibold uppercase tracking-wider text-[var(--accent-primary)]">
                  {utilityResult.learning_mode.replaceAll("_", " ")} Result (
                  {utilityResult.answer_language.toUpperCase()})
                </p>
                {formatAssistantProviderLabel(utilityResult) ? (<span data-testid="assistant-utility-provider-badge" className="rounded bg-[var(--bg-card-elevated)] px-2 py-0.5 text-[10px] font-medium text-[var(--text-secondary)]">
                    {formatAssistantProviderLabel(utilityResult)}
                  </span>) : null}
              </div>
              <AssistantMarkdown>{utilityResult.answer}</AssistantMarkdown>
              {utilityResult.citations.length > 0 ? (<div className="flex flex-wrap gap-2">
                  {utilityResult.citations.map((cit) => (<Link key={cit.citation_id} to={`/documents/${cit.document_id}?page=${cit.page_number}&block=${cit.block_id}`} className="inline-flex items-center gap-1 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-card)] px-2.5 py-1 text-[11px] text-[var(--status-success)] hover:border-[var(--border-accent)]">
                      <span>
                        Page {cit.page_number} · {cit.block_id}
                        {cit.section_heading ? ` (${cit.section_heading})` : ""}
                      </span>
                      <ExternalLink className="h-3 w-3" aria-hidden="true"/>
                    </Link>))}
                </div>) : null}
            </article>) : null}

          {sending ? (<div role="status" aria-live="polite" className="flex items-center gap-2 px-1 py-2 text-xs text-[var(--text-secondary)]">
              <span className="h-2 w-2 animate-pulse rounded-full bg-[var(--accent-primary)]" aria-hidden="true"/>
              {indexing ? "Preparing your document for study…" : "Reading your document and preparing a clear answer…"}
            </div>) : null}
        </div>

        {/* Prompt Composer */}
        <form onSubmit={handleSend} className="cobalt-composer rounded-md p-2.5 space-y-2">
          {mode === "compare" ? (<div>
              <label htmlFor="compare-b-input" className="visually-hidden">
                Second concept to compare
              </label>
              <input id="compare-b-input" value={compareB} onChange={(e) => setCompareB(e.target.value)} placeholder="Concept B to compare with Concept A below..." className="min-h-8 w-full rounded-md border border-[var(--border-subtle)] bg-[var(--bg-card)] px-3 text-xs text-[var(--text-primary)]"/>
            </div>) : null}

          <label htmlFor="assistant-prompt" className="visually-hidden">
            Ask a question about the document
          </label>
          <textarea id="assistant-prompt" rows={1} value={prompt} onChange={(e) => setPrompt(e.target.value)} onKeyDown={(e) => {
            if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
                e.preventDefault();
                void handleSend();
            }
        }} placeholder={mode === "compare"
            ? "Enter Concept A (and Concept B above)..."
            : "Write your question here… Ask for an explanation, example, or analogy."} className="w-full resize-none appearance-none border-0 bg-transparent px-2 py-1.5 text-sm text-[var(--text-primary)] shadow-none outline-none placeholder:text-[var(--text-muted)] focus-visible:border-0 focus-visible:outline-none"/>

          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex flex-wrap items-center gap-2">
              <LearningVoiceInput
                documentId={selectedDocId}
                conversationId={activeConv?.conversation_id}
                learningMode={mode}
                answerLanguage={answerLang}
                onAnswered={handleVoiceAnswered}
              />
              <label htmlFor="assistant-mode-select" className="visually-hidden">
                Learning mode
              </label>
              <select id="assistant-mode-select" value={mode} onChange={(e) => setMode(e.target.value)} className="min-h-8 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-card)] px-2.5 text-xs text-[var(--text-primary)]">
                {LEARNING_MODES.map((m) => (<option key={m.value} value={m.value}>
                    {m.label}
                  </option>))}
              </select>

              <label htmlFor="assistant-lang-select" className="visually-hidden">
                Answer language
              </label>
              <select id="assistant-lang-select" value={answerLang} onChange={(e) => setAnswerLang(e.target.value)} className="min-h-8 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-card)] px-2.5 text-xs text-[var(--text-primary)]">
                {languages.map((lang) => (<option key={lang.code} value={lang.code}>
                    {lang.name}
                  </option>))}
              </select>
            </div>

            <button type="submit" disabled={sending || !prompt.trim()} aria-label="Send message" className="cobalt-cta flex h-9 w-9 items-center justify-center rounded-md disabled:opacity-50">
              <Send className="h-4 w-4" aria-hidden="true"/>
            </button>
          </div>
        </form>
      </section>
      <DocumentUploadDialog open={uploadOpen} onClose={() => setUploadOpen(false)} pdfOnly onUploaded={(uploaded) => {
        setDocs((current) => [uploaded, ...current.filter((doc) => doc.document_id !== uploaded.document_id)]);
        setSelectedDocId(uploaded.document_id);
        setActiveConv(null);
        setUtilityResult(null);
        setIndexStatus(null);
      }}/>
    </div>);
}
