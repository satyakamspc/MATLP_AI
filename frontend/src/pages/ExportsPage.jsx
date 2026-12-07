import React, { useCallback, useEffect, useState } from "react";
import { useSearchParams } from "react-router-dom";
import { Download, Eye, FileOutput, FileText, Info, Trash2, X, XCircle } from "lucide-react";
import { normalizeApiError } from "../api/client";
import { documentService, exportService, translationService } from "../api/services";
import { EmptyState, LoadingState } from "../components/FeedbackPrimitives";
import { FilenameText } from "../components/FilenameText";
import { ModalDialog } from "../components/ModalDialog";
import { StatusBadge } from "../components/StatusBadge";
import { useAuth } from "../contexts/AuthContext";
import { useToast } from "../contexts/ToastContext";
import { useJobPolling } from "../hooks/useJobPolling";
export function ExportsPage() {
    const [searchParams] = useSearchParams();
    const initialDocParam = searchParams.get("doc") || "";
    const initialLangParam = searchParams.get("lang") || "";
    const { sessionRevision } = useAuth();
    const { notify, dismissByKey } = useToast();
    const [loading, setLoading] = useState(true);
    const [docs, setDocs] = useState([]);
    const [languages, setLanguages] = useState([]);
    const [exportsList, setExportsList] = useState([]);
    const [scriptFonts, setScriptFonts] = useState({});
    const [selectedDocId, setSelectedDocId] = useState(initialDocParam);
    const [outputFormat, setOutputFormat] = useState("pdf");
    const [mode, setMode] = useState("layout_preserving");
    const [policy, setPolicy] = useState("approved_with_original_fallback");
    const [targetLang, setTargetLang] = useState(initialLangParam || "hi");
    const [creating, setCreating] = useState(false);
    const [activePollId, setActivePollId] = useState(null);
    const [reportModal, setReportModal] = useState(null);
    const [previewModal, setPreviewModal] = useState(null);
    const [dismissedModalWarnings, setDismissedModalWarnings] = useState([]);
    const loadData = useCallback(async () => {
        setLoading(true);
        dismissByKey("exports-error");
        try {
            const [docsRes, langsRes, expRes, fmtRes] = await Promise.all([
                documentService.list(50, 0),
                translationService.languages(),
                exportService.list(),
                exportService.formats().catch(() => null),
            ]);
            setDocs(docsRes.documents);
            setLanguages(langsRes.languages);
            setExportsList(expRes.exports);
            if (fmtRes?.available_script_fonts) {
                setScriptFonts(fmtRes.available_script_fonts);
            }
            if (docsRes.documents.length > 0 && !selectedDocId) {
                setSelectedDocId(docsRes.documents[0].document_id);
            }
        }
        catch (err) {
            notify("Failed to load export center", {
                description: normalizeApiError(err).message,
                tone: "error",
                dedupKey: "exports-error",
                action: { label: "Retry", onClick: () => void loadData() },
            });
        }
        finally {
            setLoading(false);
        }
    }, [dismissByKey, notify, selectedDocId]);
    useEffect(() => {
        void loadData();
    }, [loadData, sessionRevision]);
    useJobPolling({
        enabled: Boolean(activePollId),
        fetcher: () => exportService.getJob(activePollId),
        isTerminal: (job) => ["completed", "completed_with_warnings", "failed", "cancelled"].includes(job.status),
        onData: (job) => {
            setExportsList((prev) => prev.map((e) => (e.job_id === job.job_id ? job : e)));
            if (["completed", "completed_with_warnings", "failed", "cancelled"].includes(job.status)) {
                setActivePollId(null);
            }
        },
    });
    const handleCreateExport = async (e) => {
        e.preventDefault();
        if (!selectedDocId)
            return;
        setCreating(true);
        dismissByKey("exports-error");
        try {
            const job = await exportService.create(selectedDocId, {
                output_format: outputFormat,
                mode,
                translation_policy: policy,
                target_language: policy === "original_only" ? undefined : targetLang,
                include_export_report: true,
            });
            setExportsList((prev) => [job, ...prev]);
            if (!["completed", "completed_with_warnings", "failed", "cancelled"].includes(job.status)) {
                setActivePollId(job.job_id);
            }
            notify("Export generated", {
                description: `${job.download_filename} (${job.status})`,
                tone: "success",
            });
        }
        catch (err) {
            const msg = normalizeApiError(err).message;
            notify("Export failed", { description: msg, tone: "error", dedupKey: "exports-error" });
        }
        finally {
            setCreating(false);
        }
    };
    const handlePreview = async (job) => {
        try {
            const blob = await exportService.download(job.job_id, true);
            const url = URL.createObjectURL(blob);
            setPreviewModal({ filename: job.download_filename, url });
        }
        catch (err) {
            notify("Preview unavailable", { description: normalizeApiError(err).message, tone: "error" });
        }
    };
    const closePreviewModal = () => {
        if (previewModal?.url) {
            URL.revokeObjectURL(previewModal.url);
        }
        setPreviewModal(null);
    };
    const handleDownload = async (job) => {
        try {
            const blob = await exportService.download(job.job_id);
            const url = URL.createObjectURL(blob);
            const a = document.createElement("a");
            a.href = url;
            a.download = job.download_filename;
            a.click();
            URL.revokeObjectURL(url);
            notify("Download started", { description: job.download_filename, tone: "success" });
        }
        catch (err) {
            notify("Download failed", { description: normalizeApiError(err).message, tone: "error" });
        }
    };
    if (loading)
        return <LoadingState label="Loading export center..."/>;
    return (<div className="space-y-5">
      <div>
        <h1 className="font-editorial text-2xl font-semibold text-[var(--text-primary)] sm:text-3xl">
          Document Reconstruction &amp; Export Center
        </h1>
        <p className="mt-1 text-xs text-[var(--text-secondary)]">
          Rebuild translated or bilingual PDF, DOCX, and PPTX files with layout validation reports
        </p>
      </div>

      {docs.length === 0 ? (<EmptyState icon={<FileOutput className="h-6 w-6" aria-hidden="true"/>} title="No documents available for export" description="Upload and translate an academic document before generating PDF, DOCX, or PPTX exports."/>) : (<div className="grid gap-5 xl:grid-cols-12">
          {/* Export Form */}
          <form onSubmit={handleCreateExport} className="obsidian-card space-y-3.5 p-5 xl:col-span-4">
            <h2 className="text-base font-semibold text-[var(--text-primary)]">Configure Export</h2>
            <div>
              <label htmlFor="exp-doc" className="mb-1 block text-xs text-[var(--text-secondary)]">
                Source Document
              </label>
              <select id="exp-doc" value={selectedDocId} onChange={(e) => setSelectedDocId(e.target.value)} className="min-h-10 w-full min-w-0 max-w-full rounded-md border border-[var(--border-subtle)] bg-[var(--bg-input)] px-3 text-xs text-[var(--text-primary)]">
                {docs.map((d) => (<option key={d.document_id} value={d.document_id}>
                    {d.title || d.filename}
                  </option>))}
              </select>
            </div>

            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
              <div>
                <label htmlFor="exp-format" className="mb-1 block text-xs text-[var(--text-secondary)]">
                  Output Format
                </label>
                <select id="exp-format" value={outputFormat} onChange={(e) => setOutputFormat(e.target.value)} className="min-h-10 w-full rounded-md border border-[var(--border-subtle)] bg-[var(--bg-input)] px-3 text-xs text-[var(--text-primary)]">
                  <option value="pdf">PDF</option>
                  <option value="docx">DOCX</option>
                  <option value="pptx">PPTX</option>
                </select>
              </div>
              <div>
                <label htmlFor="exp-lang" className="mb-1 block text-xs text-[var(--text-secondary)]">
                  Target Language
                </label>
                <select id="exp-lang" value={targetLang} onChange={(e) => setTargetLang(e.target.value)} className="min-h-10 w-full rounded-md border border-[var(--border-subtle)] bg-[var(--bg-input)] px-3 text-xs text-[var(--text-primary)]">
                  {languages.map((l) => (<option key={l.code} value={l.code}>
                      {l.name}
                    </option>))}
                </select>
              </div>
            </div>

            <div>
              <label htmlFor="exp-mode" className="mb-1 block text-xs text-[var(--text-secondary)]">
                Reconstruction Mode
              </label>
              <select id="exp-mode" value={mode} onChange={(e) => setMode(e.target.value)} className="min-h-10 w-full rounded-md border border-[var(--border-subtle)] bg-[var(--bg-input)] px-3 text-xs text-[var(--text-primary)]">
                <option value="layout_preserving">Layout Preserving</option>
                <option value="clean_academic">Clean Academic Reflow</option>
              </select>
            </div>

            <div>
              <label htmlFor="exp-policy" className="mb-1 block text-xs text-[var(--text-secondary)]">
                Translation Policy
              </label>
              <select id="exp-policy" value={policy} onChange={(e) => setPolicy(e.target.value)} className="min-h-10 w-full rounded-md border border-[var(--border-subtle)] bg-[var(--bg-input)] px-3 text-xs text-[var(--text-primary)]">
                <option value="approved_with_original_fallback">
                  Translated + Original Fallback
                </option>
                <option value="bilingual">Bilingual Side-by-Side / Paired</option>
                <option value="approved_only">Approved Translations Only</option>
                <option value="original_only">Original / OCR-Corrected Only</option>
              </select>
            </div>

            <button type="submit" disabled={creating} className="cobalt-cta min-h-10 inline-flex w-full items-center justify-center gap-2 rounded-md text-xs font-semibold disabled:opacity-60">
              <FileOutput className="h-4 w-4" aria-hidden="true"/>
              <span>{creating ? "Reconstructing..." : "Build Export Artifact"}</span>
            </button>

            {Object.keys(scriptFonts).length > 0 ? (<div className="rounded-md border border-[var(--border-subtle)] bg-[var(--bg-input)] p-3 text-[11px] text-[var(--text-secondary)]">
                <p className="flex items-center gap-1.5 font-semibold text-[var(--text-primary)]">
                  <Info className="h-3.5 w-3.5 text-[var(--accent-primary)]" aria-hidden="true"/>
                  <span>Local Script Font Coverage</span>
                </p>
                <p className="mt-1">
                  Discovered scripts:{" "}
                  {Object.entries(scriptFonts)
                    .filter(([, meta]) => Boolean(meta?.available))
                    .map(([script]) => script)
                    .join(", ") || "Latin fallback only"}
                </p>
              </div>) : null}
          </form>

          {/* Export Queue Table */}
          <section className="obsidian-card min-w-0 space-y-4 p-5 xl:col-span-8">
            <h2 className="text-base font-semibold text-[var(--text-primary)]">
              Export Jobs ({exportsList.length})
            </h2>
            {exportsList.length === 0 ? (<p className="text-sm text-[var(--text-secondary)]">
                No exports created yet. Configure an export on the left to build a downloadable file.
              </p>) : (<div data-testid="exports-list-scroll" className="matlp-scroll max-h-[65vh] space-y-3 overflow-y-auto pr-1">
                {exportsList.map((job) => (<div key={job.job_id} className="flex flex-wrap items-center justify-between gap-3 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-input)] p-4">
                    <div className="min-w-0 flex-1 space-y-1">
                      <div className="flex min-w-0 items-center gap-2">
                        <FileText className="h-4 w-4 shrink-0 text-[var(--accent-primary)]" aria-hidden="true"/>
                        <div className="min-w-0 flex-1">
                          <FilenameText filename={job.download_filename} mode="truncate" copyable className="text-sm font-semibold text-[var(--text-primary)]"/>
                        </div>
                        <StatusBadge status={job.status}/>
                      </div>
                      <p className="text-xs text-[var(--text-muted)]">
                        {job.output_format.toUpperCase()} · {job.mode.replaceAll("_", " ")} ·{" "}
                        {job.translation_policy.replaceAll("_", " ")}
                        {job.file_size_bytes ? ` · ${(job.file_size_bytes / 1024).toFixed(1)} KB` : ""}
                      </p>
                    </div>

                    <div className="flex items-center gap-2">
                      {job.validation_report ? (<button type="button" onClick={() => {
                            setDismissedModalWarnings([]);
                            setReportModal(job.validation_report);
                        }} className="rounded-md border border-[var(--border-subtle)] bg-[var(--bg-card)] px-2.5 py-1.5 text-xs font-medium text-[var(--text-secondary)] hover:text-[var(--text-primary)]">
                          Report
                        </button>) : null}

                      {(job.status === "completed" || job.status === "completed_with_warnings") ? (<>
                          {job.output_format === "pdf" ? (<button type="button" onClick={() => handlePreview(job)} className="inline-flex min-h-8 items-center gap-1 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-card)] px-2.5 text-xs font-medium text-[var(--text-secondary)] hover:text-[var(--text-primary)]">
                              <Eye className="h-3.5 w-3.5" aria-hidden="true"/>
                              <span>Preview</span>
                            </button>) : null}
                          <button type="button" onClick={() => handleDownload(job)} className="cobalt-cta min-h-8 inline-flex items-center gap-1.5 rounded-md px-3 text-xs font-semibold">
                            <Download className="h-3.5 w-3.5" aria-hidden="true"/>
                            <span>Download</span>
                          </button>
                        </>) : job.status === "processing" || job.status === "pending" ? (<button type="button" onClick={async () => {
                            await exportService.cancel(job.job_id);
                            await loadData();
                        }} className="inline-flex items-center gap-1 rounded-md bg-[var(--status-warning-bg)] px-2.5 py-1.5 text-xs font-semibold text-[var(--status-warning)]">
                          <XCircle className="h-3.5 w-3.5" aria-hidden="true"/>
                          <span>Cancel</span>
                        </button>) : null}

                      <button type="button" onClick={async () => {
                        await exportService.remove(job.job_id);
                        await loadData();
                        notify("Export removed", { tone: "success" });
                    }} aria-label={`Delete export ${job.download_filename}`} className="rounded-md p-1.5 text-[var(--text-muted)] hover:text-[var(--status-danger)]">
                        <Trash2 className="h-3.5 w-3.5" aria-hidden="true"/>
                      </button>
                    </div>
                  </div>))}
              </div>)}
          </section>
        </div>)}

      <ModalDialog open={Boolean(reportModal)} onClose={() => setReportModal(null)} title="Export Validation Report">
        {reportModal ? (<div className="space-y-3 text-xs">
            <div className="grid grid-cols-2 gap-3 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-input)] p-3.5">
              <div>Pages: {reportModal.actual_pages}/{reportModal.expected_pages}</div>
              <div>Blocks: {reportModal.represented_text_blocks}/{reportModal.expected_text_blocks}</div>
              <div>Missing glyphs: {reportModal.missing_glyph_count}</div>
              <div>Overflow blocks: {reportModal.overflow_count}</div>
            </div>
            {reportModal.warnings.length > 0 ? (<ul className="space-y-1.5">
                {reportModal.warnings.map((w, idx) => dismissedModalWarnings.includes(idx) ? null : (<li key={idx} className="flex items-start justify-between gap-2 rounded-md bg-[var(--status-warning-bg)] p-2.5 text-[var(--text-primary)]">
                      <span className="min-w-0 flex-1">
                        [{w.code}] {w.message}
                      </span>
                      <button type="button" onClick={() => setDismissedModalWarnings((prev) => [...prev, idx])} aria-label="Dismiss warning" className="inline-flex h-5 w-5 shrink-0 items-center justify-center rounded text-[var(--text-muted)] hover:text-[var(--text-primary)] focus-visible:outline-2 focus-visible:outline-[var(--accent-primary)]">
                        <X className="h-3.5 w-3.5" aria-hidden="true"/>
                      </button>
                    </li>))}
              </ul>) : (<p className="text-[var(--status-success)]">All layout and script glyph checks passed.</p>)}
          </div>) : null}
      </ModalDialog>
      <ModalDialog open={Boolean(previewModal)} onClose={closePreviewModal} title={previewModal ? `Preview — ${previewModal.filename}` : "PDF Preview"}>
        {previewModal ? (<iframe title={`Preview ${previewModal.filename}`} src={previewModal.url} className="h-[72vh] w-full rounded-md border border-[var(--border-subtle)] bg-white"/>) : null}
      </ModalDialog>
    </div>);
}
