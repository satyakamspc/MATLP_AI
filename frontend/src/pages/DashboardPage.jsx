import { useCallback, useEffect, useMemo, useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { ArrowUpRight, BookOpen, Download, FileText, Languages, Plus, Sparkles, } from "lucide-react";
import { Area, AreaChart, Bar, BarChart, Cell, Pie, PieChart, ResponsiveContainer, Tooltip, } from "recharts";
import { normalizeApiError } from "../api/client";
import { documentService, exportService, glossaryService, learningService, translationService, } from "../api/services";
import { DocumentUploadDialog } from "../components/DocumentUploadDialog";
import { EmptyState, LoadingState } from "../components/FeedbackPrimitives";
import { FilenameText } from "../components/FilenameText";
import { StatusBadge } from "../components/StatusBadge";
import { useAuth } from "../contexts/AuthContext";
import { useToast } from "../contexts/ToastContext";
export function DashboardPage() {
    const { sessionRevision } = useAuth();
    const { notify, dismissByKey } = useToast();
    const navigate = useNavigate();
    const [loading, setLoading] = useState(true);
    const [uploadOpen, setUploadOpen] = useState(false);
    const [documents, setDocuments] = useState([]);
    const [conversations, setConversations] = useState([]);
    const [exportsList, setExportsList] = useState([]);
    const [recentTranslations, setRecentTranslations] = useState([]);
    const [glossaryTotal, setGlossaryTotal] = useState(0);
    const loadDashboard = useCallback(async () => {
        setLoading(true);
        dismissByKey("dashboard-error");
        try {
            const [docsRes, convRes, expRes, txRes, glossRes] = await Promise.all([
                documentService.list(50, 0),
                learningService.listConversations(),
                exportService.list(),
                translationService.recent(20),
                glossaryService.list(),
            ]);
            setDocuments(docsRes.documents);
            setConversations(convRes.conversations);
            setExportsList(expRes.exports);
            setRecentTranslations(txRes.translations);
            setGlossaryTotal(glossRes.total);
        }
        catch (err) {
            notify("Failed to load dashboard", {
                description: normalizeApiError(err).message,
                tone: "error",
                dedupKey: "dashboard-error",
                action: { label: "Retry", onClick: () => void loadDashboard() },
            });
        }
        finally {
            setLoading(false);
        }
    }, [dismissByKey, notify]);
    useEffect(() => {
        void loadDashboard();
    }, [loadDashboard, sessionRevision]);
    const metrics = useMemo(() => {
        const totalBlocks = documents.reduce((acc, d) => acc + d.total_blocks, 0);
        const totalPages = documents.reduce((acc, d) => acc + d.page_count, 0);
        const completedTx = recentTranslations.filter((t) => t.translation_status === "completed").length;
        const txCompletionPct = recentTranslations.length > 0
            ? Math.round((completedTx / recentTranslations.length) * 100)
            : 0;
        const formatCounts = documents.reduce((acc, d) => {
            acc[d.file_format.toUpperCase()] = (acc[d.file_format.toUpperCase()] ?? 0) + 1;
            return acc;
        }, {});
        const SUPPORTED_FORMATS = ["PDF", "DOCX", "PPTX"];
        const extraFormats = Object.keys(formatCounts).filter((f) => !SUPPORTED_FORMATS.includes(f));
        const orderedFormats = [...SUPPORTED_FORMATS, ...extraFormats];
        const totalDocs = documents.length;
        const formatRows = orderedFormats.map((label) => {
            const count = formatCounts[label] ?? 0;
            return {
                label,
                count,
                pct: totalDocs > 0 ? Math.round((count / totalDocs) * 100) : 0,
            };
        });
        const pageSeries = documents.length > 0
            ? documents.slice(0, 7).map((d, idx) => ({
                name: d.filename.slice(0, 8),
                blocks: d.total_blocks,
                pages: d.page_count,
                order: idx + 1,
            }))
            : [{ name: "Empty", blocks: 0, pages: 0, order: 1 }];
        const languageBreakdownMap = recentTranslations.reduce((acc, t) => {
            const key = t.target_language.toUpperCase();
            acc[key] = (acc[key] ?? 0) + 1;
            return acc;
        }, {});
        const languageBreakdown = Object.entries(languageBreakdownMap).map(([name, value]) => ({
            name,
            value,
        }));
        return {
            totalBlocks,
            totalPages,
            completedTx,
            txCompletionPct,
            formatRows,
            pageSeries,
            languageBreakdown,
        };
    }, [documents, recentTranslations]);
    if (loading) {
        return <LoadingState label="Loading dashboard metrics..."/>;
    }
    return (<div data-testid="dashboard-viewport-shell" className="flex flex-col gap-4 lg:h-[calc(100dvh-114px)] lg:min-h-0 lg:gap-3.5">
      {/* Top Toolbar */}
      <div className="flex shrink-0 flex-col gap-3 sm:flex-row sm:flex-wrap sm:items-center sm:justify-between">
        <div>
          <h1 className="font-editorial text-2xl font-semibold text-[var(--text-primary)]">
            Academic Control Center
          </h1>
          <p className="mt-0.5 text-xs text-[var(--text-secondary)]">
            Live overview of extracted documents, translations, study sessions, and exports
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2.5">
          <Link to="/exports" className="inline-flex min-h-11 items-center gap-2 rounded-md border border-[var(--border-strong)] bg-[var(--bg-card)] px-4 text-xs font-semibold text-[var(--text-primary)] hover:bg-[var(--bg-card-elevated)] sm:min-h-10">
            <Download className="h-3.5 w-3.5" aria-hidden="true"/>
            <span>Export Center</span>
          </Link>
          <button type="button" onClick={() => setUploadOpen(true)} className="cobalt-cta inline-flex min-h-11 items-center gap-2 rounded-md px-4 text-xs font-semibold sm:min-h-10">
            <Plus className="h-4 w-4" aria-hidden="true"/>
            <span>Upload Document</span>
          </button>
        </div>
      </div>

      {/* Row 1: Course Corpus (3) + Document & Block Density (6) + AI Insights (3) */}
      <div className="grid shrink-0 grid-cols-1 gap-4 md:grid-cols-12 lg:gap-3.5">
        <section className="obsidian-card flex flex-col justify-between p-4 md:col-span-6 lg:col-span-3">
          <div className="flex items-start justify-between gap-2">
            <div>
              <p className="text-xs font-medium text-[var(--text-secondary)]">Course Corpus</p>
              <p className="tabular-nums mt-1.5 text-3xl font-bold text-[var(--text-primary)]">
                {documents.length}
                <span className="ml-2 text-xs font-semibold text-[var(--status-success)]">
                  {metrics.totalPages} pages
                </span>
              </p>
            </div>
            <Link to="/documents" aria-label="Open documents workspace" className="flex h-9 w-9 shrink-0 items-center justify-center rounded-md border border-[var(--border-subtle)] bg-[var(--bg-card-elevated)] text-[var(--text-secondary)] hover:text-[var(--text-primary)]">
              <ArrowUpRight className="h-4 w-4" aria-hidden="true"/>
            </Link>
          </div>
          <div className="mt-4 grid grid-cols-3 gap-2 border-t border-[var(--border-subtle)] pt-3">
            <div>
              <p className="text-[11px] text-[var(--text-muted)]">Blocks</p>
              <p className="tabular-nums mt-0.5 text-sm font-semibold text-[var(--text-primary)]">
                {metrics.totalBlocks}
              </p>
            </div>
            <div>
              <p className="text-[11px] text-[var(--text-muted)]">Glossary</p>
              <p className="tabular-nums mt-0.5 text-sm font-semibold text-[var(--status-success)]">
                {glossaryTotal} terms
              </p>
            </div>
            <div>
              <p className="text-[11px] text-[var(--text-muted)]">Chats</p>
              <p className="tabular-nums mt-0.5 text-sm font-semibold text-[var(--status-violet)]">
                {conversations.length}
              </p>
            </div>
          </div>
        </section>

        <section className="obsidian-card p-4 md:order-3 md:col-span-12 lg:order-2 lg:col-span-6">
          <div className="mb-2.5 flex items-center justify-between">
            <h2 className="text-sm font-semibold text-[var(--text-primary)]">
              Document &amp; Block Density
            </h2>
            <Link to="/translations" aria-label="Open translation workspace" className="flex h-7 w-7 items-center justify-center rounded-md border border-[var(--border-subtle)] bg-[var(--bg-card-elevated)] text-[var(--text-secondary)] hover:text-[var(--text-primary)]">
              <ArrowUpRight className="h-3.5 w-3.5" aria-hidden="true"/>
            </Link>
          </div>
          <div className="grid gap-3 sm:grid-cols-3">
            <div className="rounded-md border border-[var(--border-subtle)] bg-[var(--bg-input)] p-2.5">
              <div className="flex items-center gap-1.5 text-xs font-medium text-[var(--text-secondary)]">
                <FileText className="h-3.5 w-3.5 text-[var(--accent-primary)]" aria-hidden="true"/>
                <span>Extracted Blocks</span>
              </div>
              <p className="tabular-nums mt-0.5 text-lg font-bold text-[var(--text-primary)]">
                {metrics.totalBlocks}
              </p>
              <div className="mt-1 h-11">
                <ResponsiveContainer width="100%" height="100%">
                  <AreaChart data={metrics.pageSeries.length === 1
            ? [{ name: "Start", blocks: 0, pages: 0, order: 0 }, ...metrics.pageSeries]
            : metrics.pageSeries}>
                    <defs>
                      <linearGradient id="cobaltGrad" x1="0" y1="0" x2="0" y2="1">
                        <stop offset="5%" stopColor="#0f5c4e" stopOpacity={0.22}/>
                        <stop offset="95%" stopColor="#0f5c4e" stopOpacity={0.02}/>
                      </linearGradient>
                    </defs>
                    <Area type="monotone" dataKey="blocks" stroke="#0f5c4e" strokeWidth={2} fill="url(#cobaltGrad)"/>
                  </AreaChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="rounded-md border border-[var(--border-subtle)] bg-[var(--bg-input)] p-2.5">
              <div className="flex items-center gap-1.5 text-xs font-medium text-[var(--text-secondary)]">
                <Languages className="h-3.5 w-3.5 text-[var(--status-violet)]" aria-hidden="true"/>
                <span>Translated Blocks</span>
              </div>
              <p className="tabular-nums mt-0.5 text-lg font-bold text-[var(--text-primary)]">
                {recentTranslations.length}
              </p>
              <div className="mt-1 h-11">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={metrics.pageSeries}>
                    <Bar dataKey="pages" fill="#2b4c9b" maxBarSize={24} radius={[3, 3, 0, 0]}/>
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="rounded-md border border-[var(--border-subtle)] bg-[var(--bg-input)] p-2.5">
              <div className="flex items-center gap-1.5 text-xs font-medium text-[var(--text-secondary)]">
                <BookOpen className="h-3.5 w-3.5 text-[var(--status-success)]" aria-hidden="true"/>
                <span>Exports Generated</span>
              </div>
              <p className="tabular-nums mt-0.5 text-lg font-bold text-[var(--text-primary)]">
                {exportsList.length}
              </p>
              <div className="mt-1 h-11">
                <ResponsiveContainer width="100%" height="100%">
                  <PieChart>
                    <Pie data={metrics.languageBreakdown.length > 0
            ? metrics.languageBreakdown
            : [{ name: "Ready", value: 1 }]} dataKey="value" innerRadius={13} outerRadius={20} stroke="none">
                      {(metrics.languageBreakdown.length > 0
            ? metrics.languageBreakdown
            : [{ name: "Ready", value: 1 }]).map((_, idx) => (<Cell key={idx} fill={metrics.languageBreakdown.length > 0
                ? ["#0f5c4e", "#2b4c9b", "#8f5600", "#666d69"][idx % 4]
                : "var(--border-strong)"}/>))}
                    </Pie>
                    <Tooltip />
                  </PieChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>
        </section>

        <section className="cobalt-grid-card flex flex-col justify-between p-4 md:order-2 md:col-span-6 lg:order-3 lg:col-span-3">
          <div className="flex items-center justify-between gap-2">
            <span className="inline-flex items-center gap-1.5 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-card)] px-2.5 py-1 text-xs font-semibold text-[var(--text-primary)]">
              <Sparkles className="h-3.5 w-3.5 text-[var(--accent-primary)]" aria-hidden="true"/>
              AI Insights
            </span>
            <span className="text-[11px] font-medium text-[var(--text-secondary)]">
              Granite + RAG
            </span>
          </div>
          <p className="my-3 text-xs leading-relaxed text-[var(--text-primary)] sm:text-[13px]">
            {documents.length === 0
            ? "Upload a lecture deck or textbook chapter to run privacy scans, translations, and citation Q&A."
            : `You have ${documents.length} course document${documents.length === 1 ? "" : "s"} and ${conversations.length} active assistant thread${conversations.length === 1 ? "" : "s"} ready for study and export.`}
          </p>
          <div className="flex items-center justify-between border-t border-[var(--border-subtle)] pt-3">
            <span className="text-xs font-medium text-[var(--text-secondary)]">
              Launch guided study
            </span>
            <button type="button" onClick={() => navigate("/assistant")} aria-label="Open Learning Assistant" className="flex h-9 w-9 items-center justify-center rounded-md border border-[var(--border-strong)] bg-[var(--bg-card)] text-[var(--text-primary)] transition hover:border-[var(--accent-primary)] hover:text-[var(--accent-primary)]">
              <ArrowUpRight className="h-4 w-4" aria-hidden="true"/>
            </button>
          </div>
        </section>
      </div>

      {/* Row 2: Recent Documents (6) + Recent Translations (6) — component-level scroll on desktop */}
      {documents.length === 0 ? (<div className="shrink-0"><EmptyState icon={<FileText className="h-6 w-6" aria-hidden="true"/>} title="No academic documents yet" description="Upload a PDF lecture note, DOCX handout, or PPTX slide deck to start extracting structure, translating, and studying." action={<button type="button" onClick={() => setUploadOpen(true)} className="cobalt-cta min-h-10 inline-flex items-center gap-2 rounded-md px-5 text-sm font-semibold">
              <Plus className="h-4 w-4" aria-hidden="true"/>
              <span>Upload your first document</span>
            </button>}/></div>) : (<div className="grid min-h-0 grid-cols-1 gap-4 md:grid-cols-12 lg:flex-1 lg:gap-3.5">
          <section className="obsidian-card flex min-h-0 flex-col p-4 md:col-span-6 lg:h-full">
            <div className="mb-2.5 flex shrink-0 items-center justify-between">
              <h2 className="text-base font-semibold text-[var(--text-primary)]">
                Recent Documents
              </h2>
              <Link to="/documents" className="text-xs font-semibold text-[var(--accent-primary)] hover:underline">
                View workspace
              </Link>
            </div>
            <div data-testid="dashboard-recent-documents-scroll" className="matlp-scroll min-h-0 max-h-64 flex-1 space-y-2 overflow-y-auto pr-1 lg:max-h-none">
              {documents.map((doc) => (<Link key={doc.document_id} to={`/documents/${doc.document_id}`} className="flex items-center justify-between gap-3 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-input)] p-2.5 hover:border-[var(--border-accent)]">
                  <div className="min-w-0 flex-1">
                    <FilenameText filename={doc.title || doc.filename} mode="truncate" className="text-sm font-semibold text-[var(--text-primary)]"/>
                    <p className="mt-0.5 text-xs text-[var(--text-muted)]">
                      {doc.file_format.toUpperCase()} · {doc.page_count} pages · {doc.total_blocks}{" "}
                      blocks
                    </p>
                  </div>
                  <StatusBadge status={doc.processing_status}/>
                </Link>))}
            </div>
          </section>

          <section className="obsidian-card flex min-h-0 flex-col p-4 md:col-span-6 lg:h-full">
            <div className="mb-2.5 flex shrink-0 items-center justify-between">
              <h2 className="text-base font-semibold text-[var(--text-primary)]">
                Recent Translations
              </h2>
              <Link to="/translations" className="text-xs font-semibold text-[var(--accent-primary)] hover:underline">
                Open translator
              </Link>
            </div>
            {recentTranslations.length === 0 ? (<div className="flex flex-1 items-center rounded-md border border-dashed border-[var(--border-subtle)] bg-[var(--bg-input)] px-4 py-4">
                <p className="text-sm leading-relaxed text-[var(--text-secondary)]">
                  No translations run yet. Open the Translation Workspace to translate any uploaded
                  document.
                </p>
              </div>) : (<div data-testid="dashboard-recent-translations-scroll" className="matlp-scroll min-h-0 max-h-64 flex-1 space-y-2 overflow-y-auto pr-1 lg:max-h-none">
                {recentTranslations.map((tx) => (<Link key={tx.translation_id} to={`/documents/${tx.document_id}/translations`} className="flex items-center justify-between gap-3 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-input)] p-2.5 hover:border-[var(--border-accent)]">
                    <div className="min-w-0">
                      <p className="truncate text-sm font-medium text-[var(--text-primary)]">
                        {tx.translated_content || tx.sanitized_source_text}
                      </p>
                      <p className="mt-0.5 text-xs text-[var(--text-muted)]">
                        {tx.source_language.toUpperCase()} → {tx.target_language.toUpperCase()} ·
                        Page {tx.page_number}
                      </p>
                    </div>
                    <StatusBadge status={tx.translation_status}/>
                  </Link>))}
              </div>)}
          </section>
        </div>)}

      {/* Row 3: Document Formats Breakdown (7) + Review Health (5) */}
      <div className="grid shrink-0 grid-cols-1 gap-4 md:grid-cols-12 lg:max-h-[210px] lg:gap-3.5">
        <section className="obsidian-card flex min-h-0 flex-col p-4 md:col-span-7 lg:h-full">
          <div className="mb-2.5 flex shrink-0 flex-wrap items-start justify-between gap-2">
            <div>
              <h2 className="text-base font-semibold text-[var(--text-primary)]">
                Document Formats Breakdown
              </h2>
              <p className="mt-0.5 text-xs text-[var(--text-muted)]">
                Percentage of all uploaded documents by file format.
              </p>
            </div>
            <div className="flex items-center gap-3">
              <span className="tabular-nums rounded-md border border-[var(--border-subtle)] bg-[var(--bg-input)] px-2 py-0.5 text-[11px] font-medium text-[var(--text-secondary)]">
                Total documents: {documents.length}
              </span>
              <Link to="/documents" className="text-xs font-semibold text-[var(--accent-primary)] hover:underline">
                Manage all
              </Link>
            </div>
          </div>

          {documents.length === 0 ? (<p className="mb-2 shrink-0 text-xs text-[var(--text-secondary)]">
              No documents uploaded yet. Upload a PDF, DOCX, or PPTX file to compute file distribution.
            </p>) : null}

          <div data-testid="dashboard-formats-scroll" className="matlp-scroll min-h-0 flex-1 overflow-x-auto overflow-y-auto pr-1">
            <table className="w-full text-left text-xs">
              <caption className="visually-hidden">
                Percentage of all uploaded documents by file format
              </caption>
              <thead className="sticky top-0 bg-[var(--bg-card)]">
                <tr className="border-b border-[var(--border-subtle)] text-[var(--text-muted)]">
                  <th scope="col" className="pb-2 font-medium">#</th>
                  <th scope="col" className="pb-2 font-medium">Format</th>
                  <th scope="col" className="pb-2 text-right font-medium">Files</th>
                  <th scope="col" className="pb-2 pl-4 font-medium">% of Total Files</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--border-subtle)]">
                {metrics.formatRows.map((row, idx) => (<tr key={row.label}>
                    <td className="tabular-nums py-2 text-[var(--text-muted)]">
                      {String(idx + 1).padStart(2, "0")}
                    </td>
                    <td className="py-2 font-medium text-[var(--text-primary)]">{row.label}</td>
                    <td className="tabular-nums py-2 text-right text-[var(--text-secondary)]">
                      {row.count} {row.count === 1 ? "file" : "files"}
                    </td>
                    <td className="py-2 pl-4">
                      <div className="flex items-center gap-2.5">
                        <span className={`tabular-nums w-11 rounded border border-[var(--border-subtle)] px-1.5 py-0.5 text-center text-[11px] font-semibold ${row.count > 0 ? "text-[var(--accent-primary)]" : "text-[var(--text-muted)]"}`}>
                          {row.pct}%
                        </span>
                        <div className="h-1.5 flex-1 rounded-md bg-[var(--bg-card-elevated)]">
                          <div className="h-1.5 rounded-md bg-[var(--accent-primary)] transition-all duration-300" style={{ width: `${row.pct}%` }}/>
                        </div>
                      </div>
                    </td>
                  </tr>))}
              </tbody>
            </table>
          </div>
        </section>

        <section className="obsidian-card flex items-center justify-between gap-4 p-4 md:col-span-5">
          <div className="min-w-0 flex-1">
            <div className="flex items-center gap-2">
              <h2 className="text-base font-semibold text-[var(--text-primary)]">Review Health</h2>
              <Link to="/translations" aria-label="Review translations" className="inline-flex h-6 w-6 items-center justify-center rounded-md border border-[var(--border-subtle)] bg-[var(--bg-card-elevated)] text-[var(--text-secondary)] hover:text-[var(--text-primary)]">
                <ArrowUpRight className="h-3.5 w-3.5" aria-hidden="true"/>
              </Link>
            </div>
            <p className="tabular-nums mt-1.5 text-2xl font-bold text-[var(--text-primary)]">
              {metrics.txCompletionPct}%
              <span className="ml-2 text-xs font-normal text-[var(--text-muted)]">
                Approved blocks
              </span>
            </p>
            <div className="mt-2 flex items-center gap-4 text-xs text-[var(--text-secondary)]">
              <span>Completed: {metrics.completedTx}</span>
              <span>Recent: {recentTranslations.length}</span>
            </div>
          </div>

          <div className="h-24 w-36 shrink-0">
            <ResponsiveContainer width="100%" height="100%">
              <PieChart>
                <Pie data={metrics.txCompletionPct > 0
            ? [
                { name: "Approved", value: metrics.txCompletionPct },
                { name: "Remaining", value: Math.max(100 - metrics.txCompletionPct, 0) },
            ]
            : [{ name: "Remaining", value: 100 }]} cx="50%" cy="82%" startAngle={180} endAngle={0} innerRadius={36} outerRadius={52} dataKey="value" stroke="none">
                  {metrics.txCompletionPct > 0 ? (<>
                      <Cell fill="#0f5c4e"/>
                      <Cell fill="var(--bg-card-elevated)"/>
                    </>) : (<Cell fill="var(--bg-card-elevated)"/>)}
                </Pie>
              </PieChart>
            </ResponsiveContainer>
          </div>
        </section>
      </div>

      <DocumentUploadDialog open={uploadOpen} onClose={() => setUploadOpen(false)} onUploaded={(res) => {
            void loadDashboard();
            navigate(`/documents/${res.document_id}`);
        }}/>
    </div>);
}
