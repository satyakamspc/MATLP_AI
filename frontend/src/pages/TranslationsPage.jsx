import { useCallback, useEffect, useMemo, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { Check, Copy, FileOutput, History, Languages, Play, RefreshCw, ShieldCheck, Trash2, } from "lucide-react";
import { normalizeApiError } from "../api/client";
import { documentService, translationService } from "../api/services";
import { EmptyState, LoadingState } from "../components/FeedbackPrimitives";
import { ModalDialog } from "../components/ModalDialog";
import { StatusBadge } from "../components/StatusBadge";
import { useAuth } from "../contexts/AuthContext";
import { useToast } from "../contexts/ToastContext";
import { useJobPolling } from "../hooks/useJobPolling";
import { formatTranslationProviderLabel, getTranslationFallbackNotice } from "../utils/translationProvider";
function aggregateFallbackPageGroups(records) {
    const byPage = new Map();
    for (const rec of records) {
        const key = `${rec.page_number}:${rec.target_language}`;
        const list = byPage.get(key) ?? [];
        list.push(rec);
        byPage.set(key, list);
    }
    return Array.from(byPage.values())
        .map((groupRecs) => {
        const completed = groupRecs.filter((r) => r.translation_status === "completed").length;
        const needsReview = groupRecs.filter((r) => r.translation_status === "needs_review").length;
        const failed = groupRecs.filter((r) => r.translation_status === "failed").length;
        const stale = groupRecs.filter((r) => r.stale).length;
        const latestCreated = groupRecs.reduce((acc, r) => (r.created_at > acc ? r.created_at : acc), groupRecs[0].created_at);
        const latestUpdated = groupRecs.reduce((acc, r) => (r.updated_at > acc ? r.updated_at : acc), groupRecs[0].updated_at);
        return {
            page_number: groupRecs[0].page_number,
            target_language: groupRecs[0].target_language,
            source_language: groupRecs[0].source_language,
            block_count: groupRecs.length,
            completed_blocks: completed,
            needs_review_blocks: needsReview,
            failed_blocks: failed,
            stale_count: stale,
            combined_source_text: groupRecs
                .map((r) => r.sanitized_source_text.trim())
                .filter(Boolean)
                .join("\n\n"),
            combined_translated_text: groupRecs
                .map((r) => (r.translated_content ?? "").trim())
                .filter(Boolean)
                .join("\n\n"),
            status: failed === groupRecs.length
                ? "failed"
                : failed > 0 || needsReview > 0
                    ? "needs_review"
                    : "completed",
            created_at: latestCreated,
            updated_at: latestUpdated,
            blocks: groupRecs,
        };
    })
        .sort((a, b) => a.page_number - b.page_number);
}
export function TranslationsPage() {
    const { documentId } = useParams();
    const { user, sessionRevision } = useAuth();
    const { notify, dismissByKey } = useToast();
    const preferredLang = typeof user?.preferences?.target_language === "string"
        ? user.preferences.target_language
        : "hi";
    const [loading, setLoading] = useState(true);
    const [docs, setDocs] = useState([]);
    const [languages, setLanguages] = useState([]);
    const [selectedDocId, setSelectedDocId] = useState(documentId ?? "");
    const [sections, setSections] = useState([]);
    const [selectedSectionId, setSelectedSectionId] = useState("");
    const [sourceLang, setSourceLang] = useState("auto");
    const [targetLang, setTargetLang] = useState(preferredLang);
    const [subject, setSubject] = useState("general");
    const [privacyChoice, setPrivacyChoice] = useState("preserve");
    const [runInBackground, setRunInBackground] = useState(false);
    const [records, setRecords] = useState([]);
    const [serverPageGroups, setServerPageGroups] = useState([]);
    const [staleCount, setStaleCount] = useState(0);
    const [activeJob, setActiveJob] = useState(null);
    const [translating, setTranslating] = useState(false);
    const [sortOrder, setSortOrder] = useState("page");
    const [historyModalOpen, setHistoryModalOpen] = useState(false);
    const [historyItems, setHistoryItems] = useState([]);
    const [deleteTarget, setDeleteTarget] = useState(null);
    const [deletingId, setDeletingId] = useState(null);
    const [deletePageTarget, setDeletePageTarget] = useState(null);
    const [deletingPageKey, setDeletingPageKey] = useState(null);
    const [copiedPageKey, setCopiedPageKey] = useState(null);
    const [restoringOriginals, setRestoringOriginals] = useState(false);
    const [providerStatus, setProviderStatus] = useState(null);
    const [lastFallbackNotice, setLastFallbackNotice] = useState(null);
    const privacyPreferences = useMemo(() => {
        if (privacyChoice === "anonymize") {
            return {
                privacy_mode: "anonymize",
                apply_privacy_masking: true,
                include_pending_privacy_masks: false,
                restore_anonymized_values: false,
            };
        }
        if (privacyChoice === "anonymize_restore") {
            return {
                privacy_mode: "anonymize",
                apply_privacy_masking: true,
                include_pending_privacy_masks: false,
                restore_anonymized_values: true,
            };
        }
        return {
            privacy_mode: "preserve",
            apply_privacy_masking: false,
            include_pending_privacy_masks: false,
            restore_anonymized_values: false,
        };
    }, [privacyChoice]);
    const loadWorkspace = useCallback(async () => {
        setLoading(true);
        dismissByKey("tx-error");
        try {
            const [docsRes, langsRes, statusRes] = await Promise.all([
                documentService.list(50, 0),
                translationService.languages(),
                typeof translationService.providerStatus === "function"
                    ? translationService.providerStatus().catch(() => null)
                    : Promise.resolve(null),
            ]);
            setDocs(docsRes.documents);
            setLanguages(langsRes.languages);
            if (statusRes) {
                setProviderStatus(statusRes);
            }
            if (documentId) {
                setSelectedDocId(documentId);
            }
            else if (docsRes.documents.length > 0 && !selectedDocId) {
                setSelectedDocId(docsRes.documents[0].document_id);
            }
        }
        catch (err) {
            notify("Failed to load translation workspace", {
                description: normalizeApiError(err).message,
                tone: "error",
                dedupKey: "tx-error",
                action: { label: "Retry", onClick: () => void loadWorkspace() },
            });
        }
        finally {
            setLoading(false);
        }
    }, [dismissByKey, documentId, notify, selectedDocId]);
    useEffect(() => {
        void loadWorkspace();
    }, [loadWorkspace, sessionRevision]);
    const loadTranslationsAndSections = useCallback(async (docId, lang, sort = sortOrder) => {
        if (!docId)
            return;
        const apiSort = sort === "oldest" ? "oldest" : "newest";
        try {
            const [txRes, docRes] = await Promise.all([
                translationService.getDocumentTranslations(docId, lang, apiSort),
                documentService.get(docId).catch(() => null),
            ]);
            setRecords(txRes.translations);
            setServerPageGroups(txRes.page_groups ?? []);
            setStaleCount(txRes.stale_count);
            setSections(docRes?.sections ?? []);
            setSelectedSectionId("");
            const fbNotice = getTranslationFallbackNotice(txRes);
            if (fbNotice) {
                setLastFallbackNotice(fbNotice);
            }
            else if (txRes.provider && !txRes.fallback_triggered) {
                setLastFallbackNotice(null);
            }
        }
        catch {
            setRecords([]);
            setServerPageGroups([]);
        }
    }, [sortOrder]);
    const displayPageGroups = useMemo(() => {
        const base = serverPageGroups.length > 0 ? serverPageGroups : aggregateFallbackPageGroups(records);
        const copy = [...base];
        if (sortOrder === "newest") {
            return copy.sort((a, b) => new Date(b.created_at).getTime() - new Date(a.created_at).getTime() ||
                a.page_number - b.page_number);
        }
        if (sortOrder === "oldest") {
            return copy.sort((a, b) => new Date(a.created_at).getTime() - new Date(b.created_at).getTime() ||
                a.page_number - b.page_number);
        }
        return copy.sort((a, b) => a.page_number - b.page_number);
    }, [records, serverPageGroups, sortOrder]);
    useEffect(() => {
        if (selectedDocId) {
            void loadTranslationsAndSections(selectedDocId, targetLang, sortOrder);
        }
    }, [selectedDocId, targetLang, sortOrder, loadTranslationsAndSections]);
    const targetCapability = useMemo(() => languages.find((l) => l.code === targetLang) ?? null, [languages, targetLang]);
    useEffect(() => {
        if (targetCapability?.known_limitations?.length) {
            notify(
                `${targetCapability.name} (${targetCapability.script}) — ${targetCapability.translation_evaluation_status.replaceAll("_", " ")}`,
                {
                    description: targetCapability.known_limitations.join(" "),
                    tone: "info",
                    persistent: true,
                    dedupKey: "tx-lang-limitation",
                    dismissLabel: "Dismiss warning",
                    priority: 1,
                },
            );
        }
        else {
            dismissByKey("tx-lang-limitation");
        }
    }, [targetCapability, notify, dismissByKey]);
    useEffect(() => {
        if (lastFallbackNotice || providerStatus?.granite_quota_exhausted) {
            notify(lastFallbackNotice || "IBM quota exhausted. Automatically switched to Sarvam AI.", {
                tone: "warning",
                dedupKey: "tx-fallback-notice",
                testId: "translation-fallback-banner",
                dismissLabel: "Dismiss fallback notice",
            });
        }
        else {
            dismissByKey("tx-fallback-notice");
        }
    }, [lastFallbackNotice, providerStatus, notify, dismissByKey]);
    useEffect(() => {
        if (staleCount > 0) {
            notify("Stale Translations", {
                description: `${staleCount} block(s) marked stale due to OCR correction or glossary changes. Re-run translation to refresh them.`,
                tone: "warning",
                dedupKey: "tx-stale-warning",
                dismissLabel: "Dismiss warning",
                priority: 2,
            });
        }
        else {
            dismissByKey("tx-stale-warning");
        }
    }, [staleCount, notify, dismissByKey]);
    useJobPolling({
        enabled: Boolean(activeJob && selectedDocId) &&
            !["completed", "completed_with_warnings", "failed", "cancelled"].includes(activeJob?.status ?? ""),
        fetcher: () => translationService.getJob(selectedDocId, activeJob.job_id),
        isTerminal: (job) => ["completed", "completed_with_warnings", "failed", "cancelled"].includes(job.status),
        onData: (job) => {
            setActiveJob(job);
            if (["completed", "completed_with_warnings"].includes(job.status)) {
                notify("Background translation finished", { tone: "success" });
                void loadTranslationsAndSections(selectedDocId, targetLang);
            }
            else if (job.status === "failed") {
                notify("Background translation failed", {
                    description: job.error_message || "Translation job failed.",
                    tone: "error",
                    dedupKey: "tx-error",
                });
                void loadTranslationsAndSections(selectedDocId, targetLang);
            }
        },
    });
    const handleTranslateDocument = async () => {
        if (!selectedDocId)
            return;
        setTranslating(true);
        dismissByKey("tx-error");
        try {
            if (selectedSectionId) {
                const res = await translationService.translateSection(selectedDocId, selectedSectionId, {
                    target_language: targetLang,
                    source_language: sourceLang,
                    subject,
                    preferences: privacyPreferences,
                });
                const fbNotice = getTranslationFallbackNotice(res);
                if (fbNotice) {
                    setLastFallbackNotice(fbNotice);
                    notify(fbNotice, {
                        description: `${res.completed_blocks}/${res.total_blocks} blocks completed via Sarvam AI.`,
                        tone: "warning",
                        dedupKey: "tx-fallback-notice",
                        testId: "translation-fallback-banner",
                        dismissLabel: "Dismiss fallback notice",
                    });
                }
                else {
                    setLastFallbackNotice(null);
                    notify("Section translation complete", {
                        description: `${res.completed_blocks}/${res.total_blocks} blocks completed.`,
                        tone: res.failed_blocks > 0 ? "info" : "success",
                    });
                }
                await loadTranslationsAndSections(selectedDocId, targetLang);
                return;
            }
            const selectedDoc = docs.find((d) => d.document_id === selectedDocId);
            const shouldRunBackground = runInBackground || (selectedDoc?.total_blocks ?? 0) > 6;
            const res = await translationService.translateDocument(selectedDocId, {
                target_language: targetLang,
                source_language: sourceLang,
                subject,
                run_in_background: shouldRunBackground,
                preferences: privacyPreferences,
            });
            if (shouldRunBackground) {
                const job = await translationService.getJob(selectedDocId, res.job_id);
                setActiveJob(job);
                notify("Background translation started", {
                    description: !runInBackground && (selectedDoc?.total_blocks ?? 0) > 6
                        ? `Large document (${selectedDoc?.total_blocks} blocks) — tracking job ${res.job_id}`
                        : `Tracking job ${res.job_id}`,
                    tone: "info",
                });
            }
            else {
                if (res.failed_blocks === res.total_blocks && res.translations[0]?.error_message) {
                    notify("Translation failed", {
                        description: res.translations[0].error_message,
                        tone: "error",
                        dedupKey: "tx-error",
                    });
                }
                else if (res.fallback_triggered) {
                    const fbNotice = getTranslationFallbackNotice(res);
                    setLastFallbackNotice(fbNotice);
                    notify(fbNotice || "IBM quota exhausted. Automatically switched to Sarvam AI.", {
                        description: `${res.completed_blocks}/${res.total_blocks} blocks completed (${res.cache_hits} cached).`,
                        tone: "warning",
                        dedupKey: "tx-fallback-notice",
                        testId: "translation-fallback-banner",
                        dismissLabel: "Dismiss fallback notice",
                    });
                }
                else {
                    setLastFallbackNotice(null);
                    notify("Document translation complete", {
                        description: `${res.completed_blocks}/${res.total_blocks} blocks completed (${res.cache_hits} cached).`,
                        tone: res.failed_blocks > 0 ? "info" : "success",
                    });
                }
                await loadTranslationsAndSections(selectedDocId, targetLang);
            }
        }
        catch (err) {
            const apiErr = normalizeApiError(err);
            notify("Translation failed", { description: apiErr.message, tone: "error", dedupKey: "tx-error" });
        }
        finally {
            setTranslating(false);
        }
    };
    const handleApprovePage = async (group) => {
        if (!selectedDocId || group.blocks.length === 0)
            return;
        try {
            await Promise.all(group.blocks.map((blk) => translationService.reviewBlock(selectedDocId, blk.block_id, {
                target_language: blk.target_language,
                action: "approve",
            })));
            notify(`Page ${group.page_number} approved`, { tone: "success" });
            await loadTranslationsAndSections(selectedDocId, targetLang, sortOrder);
        }
        catch (err) {
            notify("Approval failed", { description: normalizeApiError(err).message, tone: "error" });
        }
    };
    const handleRetranslatePage = async (group) => {
        if (!selectedDocId || translating)
            return;
        setTranslating(true);
        dismissByKey("tx-error");
        try {
            const pageRes = await translationService.translateDocument(selectedDocId, {
                target_language: group.target_language,
                source_language: sourceLang,
                subject,
                block_ids: group.blocks.map((b) => b.block_id),
                run_in_background: false,
                preferences: privacyPreferences,
            });
            if (pageRes?.fallback_triggered) {
                const fbMsg = getTranslationFallbackNotice(pageRes) || "IBM quota exhausted. Automatically switched to Sarvam AI.";
                setLastFallbackNotice(fbMsg);
                notify(fbMsg, {
                    description: `Page ${group.page_number} translated via Sarvam AI.`,
                    tone: "warning",
                    dedupKey: "tx-fallback-notice",
                    testId: "translation-fallback-banner",
                    dismissLabel: "Dismiss fallback notice",
                });
            }
            else {
                notify(`Re-translated Page ${group.page_number}`, { tone: "success" });
            }
            await loadTranslationsAndSections(selectedDocId, targetLang, sortOrder);
        }
        catch (err) {
            const msg = normalizeApiError(err).message;
            notify(`Page ${group.page_number} translation failed`, { description: msg, tone: "error", dedupKey: "tx-error" });
        }
        finally {
            setTranslating(false);
        }
    };
    const handleRestoreOriginalValues = async () => {
        if (!selectedDocId || restoringOriginals)
            return;
        setRestoringOriginals(true);
        dismissByKey("tx-error");
        try {
            const res = await translationService.restoreDocumentValues(selectedDocId, targetLang);
            setRecords(res.translations);
            setServerPageGroups(res.page_groups);
            notify("Original names and identifiers restored", {
                description: `Updated ${res.restored_blocks_count} block(s) with authorized original values.`,
                tone: "success",
            });
        }
        catch (err) {
            const msg = normalizeApiError(err).message;
            notify("Restoration failed", { description: msg, tone: "error", dedupKey: "tx-error" });
        }
        finally {
            setRestoringOriginals(false);
        }
    };
    const handleCopyPageTranslation = async (group) => {
        const key = `${group.page_number}:${group.target_language}`;
        try {
            await navigator.clipboard?.writeText(group.combined_translated_text);
            setCopiedPageKey(key);
            notify(`Copied Page ${group.page_number} translation`, { tone: "success" });
            window.setTimeout(() => setCopiedPageKey((prev) => (prev === key ? null : prev)), 1800);
        }
        catch {
            notify("Clipboard copy unavailable", { tone: "error" });
        }
    };
    const openHistory = async (blockId) => {
        if (!selectedDocId)
            return;
        const apiSort = sortOrder === "oldest" ? "oldest" : "newest";
        try {
            const res = await translationService.history(selectedDocId, blockId, apiSort);
            setHistoryItems(res.history);
            setHistoryModalOpen(true);
        }
        catch (err) {
            notify("Failed to load history", { description: normalizeApiError(err).message, tone: "error" });
        }
    };
    const handleConfirmDeletePage = async () => {
        if (!deletePageTarget || deletingPageKey || !selectedDocId)
            return;
        const target = deletePageTarget;
        const key = `${target.page_number}:${target.target_language}`;
        setDeletingPageKey(key);
        try {
            await translationService.deletePage(selectedDocId, target.page_number, target.target_language);
            setRecords((prev) => prev.filter((item) => !(item.page_number === target.page_number && item.target_language === target.target_language)));
            setServerPageGroups((prev) => prev.filter((item) => !(item.page_number === target.page_number && item.target_language === target.target_language)));
            setHistoryItems((prev) => prev.filter((item) => !(item.page_number === target.page_number && item.target_language === target.target_language)));
            setDeletePageTarget(null);
            notify(`Deleted Page ${target.page_number} translation`, { tone: "success" });
        }
        catch (err) {
            const msg = normalizeApiError(err).message;
            setDeletePageTarget(null);
            notify("Delete failed", { description: msg, tone: "error", dedupKey: "tx-error" });
        }
        finally {
            setDeletingPageKey(null);
        }
    };
    const handleConfirmDelete = async () => {
        if (!deleteTarget || deletingId)
            return;
        const target = deleteTarget;
        setDeletingId(target.translation_id);
        try {
            await translationService.deleteRecord(target.translation_id);
            setRecords((prev) => prev.filter((item) => item.translation_id !== target.translation_id));
            setHistoryItems((prev) => prev.filter((item) => item.translation_id !== target.translation_id));
            setDeleteTarget(null);
            notify("Translation version deleted", { tone: "success" });
            await loadTranslationsAndSections(selectedDocId, targetLang, sortOrder);
        }
        catch (err) {
            const msg = normalizeApiError(err).message;
            setDeleteTarget(null);
            notify("Delete failed", { description: msg, tone: "error", dedupKey: "tx-error" });
        }
        finally {
            setDeletingId(null);
        }
    };
    if (loading)
        return <LoadingState label="Loading translation capabilities..."/>;
    return (<div className="space-y-5">
      <div className="flex flex-col gap-3 xl:flex-row xl:flex-wrap xl:items-center xl:justify-between">
        <div>
          <h1 className="font-editorial text-2xl font-semibold text-[var(--text-primary)] sm:text-3xl">
            Multilingual Translation Workspace
          </h1>
          <p className="mt-1 text-xs text-[var(--text-secondary)]">
            Side-by-side academic translation preserving LaTeX equations, glossaries, and source links
          </p>
        </div>

        <div className="grid w-full min-w-0 grid-cols-1 gap-2 sm:flex sm:w-auto sm:flex-wrap sm:items-center">
          <label htmlFor="tx-doc-select" className="visually-hidden">
            Document
          </label>
          <select id="tx-doc-select" value={selectedDocId} onChange={(e) => setSelectedDocId(e.target.value)} className="min-h-11 w-full min-w-0 max-w-full rounded-md border border-[var(--border-subtle)] bg-[var(--bg-card)] px-3 text-xs font-medium text-[var(--text-primary)] sm:min-h-10 sm:w-auto sm:max-w-xs">
            {docs.map((d) => (<option key={d.document_id} value={d.document_id}>
                {d.title || d.filename}
              </option>))}
          </select>

          {sections.length > 0 ? (<>
              <label htmlFor="tx-section-select" className="visually-hidden">
                Section filter
              </label>
              <select id="tx-section-select" value={selectedSectionId} onChange={(e) => setSelectedSectionId(e.target.value)} className="min-h-11 w-full rounded-md border border-[var(--border-subtle)] bg-[var(--bg-card)] px-3 text-xs font-medium text-[var(--text-primary)] sm:min-h-10 sm:w-auto sm:max-w-48">
                <option value="">All Sections</option>
                {sections.map((s) => (<option key={s.section_id} value={s.section_id}>
                    {s.title}
                  </option>))}
              </select>
            </>) : null}

          <label htmlFor="tx-src-select" className="visually-hidden">
            Source language
          </label>
          <select id="tx-src-select" value={sourceLang} onChange={(e) => setSourceLang(e.target.value)} className="min-h-10 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-card)] px-3 text-xs font-medium text-[var(--text-primary)]">
            <option value="auto">Auto-detect source</option>
            {languages.map((lang) => (<option key={lang.code} value={lang.code}>
                From: {lang.name}
              </option>))}
          </select>

          <label htmlFor="tx-lang-select" className="visually-hidden">
            Target language
          </label>
          <select id="tx-lang-select" value={targetLang} onChange={(e) => setTargetLang(e.target.value)} className="min-h-10 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-card)] px-3 text-xs font-medium text-[var(--text-primary)]">
            {languages.map((lang) => (<option key={lang.code} value={lang.code}>
                To: {lang.name} ({lang.native_name})
              </option>))}
          </select>

          <label htmlFor="tx-subject-input" className="visually-hidden">
            Subject domain
          </label>
          <input id="tx-subject-input" value={subject} onChange={(e) => setSubject(e.target.value)} placeholder="Subject (e.g. cs)" className="min-h-10 w-28 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-card)] px-3 text-xs text-[var(--text-primary)]"/>

          <label className="inline-flex items-center gap-1.5 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-card)] px-3 py-2 text-xs text-[var(--text-secondary)]">
            <input type="checkbox" checked={runInBackground} onChange={(e) => setRunInBackground(e.target.checked)} className="accent-[var(--accent-primary)]"/>
            <span>Background</span>
          </label>

          <label htmlFor="tx-privacy-select" className="visually-hidden">
            Privacy mode
          </label>
          <select id="tx-privacy-select" aria-label="Privacy handling mode" value={privacyChoice} onChange={(e) => setPrivacyChoice(e.target.value)} className="min-h-10 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-card)] px-3 text-xs font-medium text-[var(--text-primary)]">
            <option value="preserve">Privacy: Preserve original names &amp; info</option>
            <option value="anonymize">Privacy: Anonymize selected entities</option>
            <option value="anonymize_restore">Privacy: Mask for AI, restore in output</option>
          </select>

          <Link to="/privacy" className="min-h-10 inline-flex items-center gap-1.5 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-card)] px-3 text-xs font-medium text-[var(--text-secondary)] hover:text-[var(--text-primary)]">
            <ShieldCheck className="h-3.5 w-3.5 text-[var(--status-success)]" aria-hidden="true"/>
            <span>Review Entities</span>
          </Link>

          <label htmlFor="tx-sort-select" className="visually-hidden">
            Sort translated pages
          </label>
          <select id="tx-sort-select" aria-label="Sort translated pages" value={sortOrder} onChange={(e) => setSortOrder(e.target.value)} className="min-h-10 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-card)] px-3 text-xs font-medium text-[var(--text-primary)]">
            <option value="page">Page order (1 → N)</option>
            <option value="newest">Newest first</option>
            <option value="oldest">Oldest first</option>
          </select>

          <button type="button" onClick={() => openHistory()} disabled={!selectedDocId} className="min-h-10 inline-flex items-center gap-1.5 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-card)] px-3.5 text-xs font-semibold text-[var(--text-secondary)] hover:text-[var(--text-primary)]">
            <History className="h-3.5 w-3.5" aria-hidden="true"/>
            <span>History</span>
          </button>

          <button type="button" onClick={handleTranslateDocument} disabled={!selectedDocId || translating} className="cobalt-cta inline-flex min-h-11 w-full items-center justify-center gap-2 rounded-md px-4 text-xs font-semibold disabled:opacity-60 sm:min-h-10 sm:w-auto">
            <Play className="h-3.5 w-3.5" aria-hidden="true"/>
            <span>
              {translating
            ? "Translating..."
            : selectedSectionId
                ? "Translate Section"
                : "Translate Document"}
            </span>
          </button>
        </div>
      </div>

      {activeJob &&
            !["completed", "completed_with_warnings", "failed", "cancelled"].includes(activeJob.status) ? (<div className="obsidian-card space-y-2 p-4 text-xs">
          <div className="flex items-center justify-between">
            <span className="font-semibold text-[var(--text-primary)]">
              Background Job {activeJob.job_id} ({activeJob.status})
            </span>
            <span className="tabular-nums text-[var(--accent-primary)]">
              {activeJob.progress_percent ?? 0}%
            </span>
          </div>
          <progress max={100} value={activeJob.progress_percent ?? 0} className="h-2 w-full overflow-hidden rounded-md accent-[var(--accent-primary)]"/>
        </div>) : null}

      {docs.length === 0 ? (<EmptyState icon={<Languages className="h-6 w-6" aria-hidden="true"/>} title="No documents available" description="Upload a course document first, then translate sections or entire chapters into your target language."/>) : displayPageGroups.length === 0 ? (<EmptyState icon={<Languages className="h-6 w-6" aria-hidden="true"/>} title="No translations yet for this language" description="Click Translate Document above to generate privacy-sanitized, glossary-grounded translations."/>) : (<div data-testid="translation-records-scroll" className="matlp-scroll max-h-[72vh] space-y-5 overflow-y-auto pr-1">
          {displayPageGroups.map((group) => {
                const pageKey = `${group.page_number}:${group.target_language}`;
                const isDeletingPage = deletingPageKey === pageKey;
                const isCopied = copiedPageKey === pageKey;
                const pageProviderLabel = formatTranslationProviderLabel({
                    provider: group.provider ?? group.blocks.find((b) => b.provider)?.provider,
                    model_id: group.model_id ?? group.blocks.find((b) => !["preserved_equation", "identity_same_language"].includes(b.model_id))?.model_id,
                    fallback_triggered: group.fallback_triggered,
                });
                return (<article key={pageKey} data-testid={`page-translation-box-${group.page_number}`} className="obsidian-card space-y-3 p-5">
                <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border-subtle)] pb-3">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="rounded-md bg-[var(--bg-card-elevated)] px-3 py-1 text-xs font-bold text-[var(--text-primary)]">
                      Page {group.page_number}
                    </span>
                    <span className="text-xs text-[var(--text-muted)]">
                      {group.target_language.toUpperCase()} · {group.block_count}{" "}
                      {group.block_count === 1 ? "block" : "blocks"}
                    </span>
                    <StatusBadge status={group.status}/>
                    {pageProviderLabel ? (<span data-testid={`page-provider-badge-${group.page_number}`} className="rounded-md border border-[var(--border-subtle)] bg-[var(--bg-input)] px-2.5 py-0.5 text-[11px] font-medium text-[var(--text-secondary)]">
                        {pageProviderLabel}
                      </span>) : null}
                    {group.stale_count > 0 ? (<StatusBadge status="needs_review" label={`${group.stale_count} stale`}/>) : null}
                    <time dateTime={group.created_at} title={`Created UTC: ${group.created_at}`} className="text-[11px] text-[var(--text-muted)]">
                      {new Date(group.created_at).toLocaleString()}
                    </time>
                  </div>

                  <div className="flex flex-wrap items-center gap-2">
                    <button type="button" onClick={() => handleCopyPageTranslation(group)} aria-label={`Copy translation for Page ${group.page_number}`} className="inline-flex items-center gap-1 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-input)] px-2.5 py-1 text-xs font-medium text-[var(--text-secondary)] hover:text-[var(--text-primary)]">
                      {isCopied ? (<Check className="h-3 w-3 text-emerald-400" aria-hidden="true"/>) : (<Copy className="h-3 w-3" aria-hidden="true"/>)}
                      <span>{isCopied ? "Copied" : "Copy"}</span>
                    </button>
                    <button type="button" onClick={() => handleRetranslatePage(group)} disabled={translating} className="inline-flex items-center gap-1 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-input)] px-2.5 py-1 text-xs text-[var(--text-secondary)] hover:text-[var(--text-primary)] disabled:opacity-50">
                      <RefreshCw className="h-3 w-3" aria-hidden="true"/>
                      <span>Re-translate Page</span>
                    </button>
                    <Link to={`/exports?doc=${encodeURIComponent(selectedDocId)}&lang=${encodeURIComponent(group.target_language)}`} className="inline-flex items-center gap-1 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-input)] px-2.5 py-1 text-xs text-[var(--text-secondary)] hover:text-[var(--text-primary)]">
                      <FileOutput className="h-3 w-3" aria-hidden="true"/>
                      <span>Export PDF</span>
                    </Link>
                    {group.blocks.some((b) => b.privacy_mode === "anonymize") ? (<button type="button" onClick={handleRestoreOriginalValues} disabled={restoringOriginals} className="inline-flex items-center gap-1 rounded-md border border-[var(--border-accent)]/50 bg-[var(--bg-card-elevated)] px-2.5 py-1 text-xs font-semibold text-[var(--accent-primary)] hover:opacity-90 disabled:opacity-50">
                        <ShieldCheck className="h-3 w-3" aria-hidden="true"/>
                        <span>{restoringOriginals ? "Restoring..." : "Restore Originals"}</span>
                      </button>) : null}
                    <button type="button" onClick={() => openHistory()} className="rounded-md border border-[var(--border-subtle)] bg-[var(--bg-input)] px-2.5 py-1 text-xs text-[var(--text-secondary)] hover:text-[var(--text-primary)]">
                      Versions
                    </button>
                    <button type="button" onClick={() => handleApprovePage(group)} className="inline-flex items-center gap-1 rounded-md bg-[var(--status-success-bg)] px-2.5 py-1 text-xs font-semibold text-[var(--status-success)]">
                      <Check className="h-3.5 w-3.5" aria-hidden="true"/>
                      <span>Approve</span>
                    </button>
                    <button type="button" onClick={() => setDeletePageTarget(group)} disabled={isDeletingPage} aria-label={`Delete translation for Page ${group.page_number}`} className="inline-flex items-center gap-1 rounded-md border border-[var(--status-danger)]/35 bg-[var(--status-danger-bg)] px-2.5 py-1 text-xs font-semibold text-[var(--status-danger)] hover:opacity-90 disabled:opacity-50">
                      <Trash2 className="h-3 w-3" aria-hidden="true"/>
                      <span>{isDeletingPage ? "Deleting..." : "Delete"}</span>
                    </button>
                  </div>
                </div>

                <div className="grid gap-4 lg:grid-cols-2">
                  <div className="rounded-md border border-[var(--border-subtle)] bg-[var(--bg-input)] p-4">
                    <p className="mb-2 text-[11px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">
                      Source — Page {group.page_number} ({group.source_language.toUpperCase()})
                    </p>
                    <div className="matlp-scroll max-h-[380px] overflow-y-auto whitespace-pre-wrap pr-1 text-sm leading-relaxed text-[var(--text-secondary)]">
                      {group.combined_source_text || "(no source text)"}
                    </div>
                  </div>

                  <div className="rounded-md border border-[var(--border-accent)]/40 bg-[var(--bg-input)] p-4">
                    <p className="mb-2 text-[11px] font-semibold uppercase tracking-wider text-[var(--accent-primary)]">
                      Translated Output — Page {group.page_number} ({group.target_language.toUpperCase()})
                    </p>
                    <div data-testid={`page-translation-content-${group.page_number}`} className="matlp-scroll max-h-[380px] overflow-y-auto whitespace-pre-wrap pr-1 text-sm leading-relaxed text-[var(--text-primary)]">
                      {group.combined_translated_text || "(no translated output)"}
                    </div>
                  </div>
                </div>
              </article>);
            })}
        </div>)}

      <ModalDialog open={historyModalOpen} onClose={() => setHistoryModalOpen(false)} title="Translation Version History" subtitle="Audit trail of machine translations, edits, and reviewer approvals">
        <div className="matlp-scroll max-h-96 space-y-3 overflow-y-auto pr-1">
          {historyItems.length === 0 ? (<p className="text-sm text-[var(--text-secondary)]">No version history recorded.</p>) : (historyItems.map((item) => (<div key={item.translation_id} className="rounded-md border border-[var(--border-subtle)] bg-[var(--bg-input)] p-3 text-xs">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="font-semibold text-[var(--text-primary)]">
                    {item.block_id} · {item.target_language.toUpperCase()}
                  </span>
                  <div className="flex items-center gap-2">
                    <StatusBadge status={item.translation_status}/>
                    <button type="button" onClick={() => setDeleteTarget(item)} disabled={deletingId === item.translation_id} aria-label={`Delete history record ${item.translation_id}`} className="inline-flex items-center gap-1 rounded-md border border-[var(--status-danger)]/35 bg-[var(--status-danger-bg)] px-2 py-0.5 text-[11px] font-semibold text-[var(--status-danger)] disabled:opacity-50">
                      <Trash2 className="h-3 w-3" aria-hidden="true"/>
                      <span>Delete</span>
                    </button>
                  </div>
                </div>
                <p className="mt-2 whitespace-pre-wrap text-[var(--text-secondary)]">
                  {item.translated_content || "(no output)"}
                </p>
                <p className="mt-1 text-[11px] text-[var(--text-muted)]">
                  Created {new Date(item.created_at).toLocaleString()}
                </p>
              </div>)))}
        </div>
      </ModalDialog>

      <ModalDialog open={Boolean(deletePageTarget)} onClose={() => {
            if (!deletingPageKey)
                setDeletePageTarget(null);
        }} title={deletePageTarget ? `Delete Page ${deletePageTarget.page_number} Translation?` : "Delete Page Translation?"} subtitle="This permanently removes all translated output for this page while keeping your source document and other pages intact.">
        <div className="space-y-4">
          {deletePageTarget ? (<div className="rounded-md border border-[var(--border-subtle)] bg-[var(--bg-input)] p-3 text-xs text-[var(--text-secondary)]">
              <p className="font-semibold text-[var(--text-primary)]">
                Page {deletePageTarget.page_number} · {deletePageTarget.target_language.toUpperCase()} (
                {deletePageTarget.block_count} blocks)
              </p>
              <p className="mt-1 line-clamp-3 whitespace-pre-wrap">
                {deletePageTarget.combined_translated_text || "(empty output)"}
              </p>
            </div>) : null}
          <div className="flex justify-end gap-3">
            <button type="button" disabled={Boolean(deletingPageKey)} onClick={() => setDeletePageTarget(null)} className="min-h-10 rounded-md border border-[var(--border-subtle)] px-4 text-xs font-semibold text-[var(--text-secondary)] disabled:opacity-50">
              Cancel
            </button>
            <button type="button" disabled={Boolean(deletingPageKey)} onClick={handleConfirmDeletePage} className="min-h-10 rounded-md bg-[#9e2a2b] px-4 text-xs font-semibold uppercase tracking-[0.14em] text-white hover:bg-[#7d2021] disabled:opacity-50">
              {deletingPageKey ? "Deleting..." : "Confirm Delete"}
            </button>
          </div>
        </div>
      </ModalDialog>

      <ModalDialog open={Boolean(deleteTarget)} onClose={() => {
            if (!deletingId)
                setDeleteTarget(null);
        }} title="Delete Translated Answer?" subtitle="This permanently removes this translated record while keeping your source document intact.">
        <div className="space-y-4">
          {deleteTarget ? (<div className="rounded-md border border-[var(--border-subtle)] bg-[var(--bg-input)] p-3 text-xs text-[var(--text-secondary)]">
              <p className="font-semibold text-[var(--text-primary)]">
                Block {deleteTarget.block_id} · {deleteTarget.target_language.toUpperCase()}
              </p>
              <p className="mt-1 line-clamp-3 whitespace-pre-wrap">
                {deleteTarget.translated_content || "(empty output)"}
              </p>
            </div>) : null}
          <div className="flex justify-end gap-3">
            <button type="button" disabled={Boolean(deletingId)} onClick={() => setDeleteTarget(null)} className="min-h-10 rounded-md border border-[var(--border-subtle)] px-4 text-xs font-semibold text-[var(--text-secondary)] disabled:opacity-50">
              Cancel
            </button>
            <button type="button" disabled={Boolean(deletingId)} onClick={handleConfirmDelete} className="min-h-10 rounded-md bg-[#9e2a2b] px-4 text-xs font-semibold uppercase tracking-[0.14em] text-white hover:bg-[#7d2021] disabled:opacity-50">
              {deletingId ? "Deleting..." : "Confirm Delete"}
            </button>
          </div>
        </div>
      </ModalDialog>
    </div>);
}
