import { useCallback, useEffect, useMemo, useState } from "react";
import { Link, useNavigate, useParams, useSearchParams } from "react-router-dom";
import { ArrowUpRight, Check, FileText, Filter, Image as ImageIcon, Plus, ScanText, Trash2, } from "lucide-react";
import { normalizeApiError } from "../api/client";
import { documentService, ocrService } from "../api/services";
import { DocumentUploadDialog } from "../components/DocumentUploadDialog";
import { EmptyState, LoadingState } from "../components/FeedbackPrimitives";
import { FilenameText } from "../components/FilenameText";
import { ModalDialog } from "../components/ModalDialog";
import { StatusBadge } from "../components/StatusBadge";
import { useAuth } from "../contexts/AuthContext";
import { useToast } from "../contexts/ToastContext";
export function DocumentsPage() {
    const { documentId } = useParams();
    const [searchParams] = useSearchParams();
    const navigate = useNavigate();
    const { sessionRevision } = useAuth();
    const { notify, dismissByKey } = useToast();
    const citedPage = Number.parseInt(searchParams.get("page") ?? "", 10);
    const citedBlockId = searchParams.get("block");
    const [loading, setLoading] = useState(true);
    const [documents, setDocuments] = useState([]);
    const [selectedId, setSelectedId] = useState(documentId ?? null);
    const [activeTab, setActiveTab] = useState("all");
    const [formatFilter, setFormatFilter] = useState("all");
    const [uploadOpen, setUploadOpen] = useState(false);
    const [detailLoading, setDetailLoading] = useState(false);
    const [detailDoc, setDetailDoc] = useState(null);
    const [ocrQueue, setOcrQueue] = useState(null);
    const [selectedPageNum, setSelectedPageNum] = useState(1);
    const [assetUrls, setAssetUrls] = useState({});
    const [ocrBusy, setOcrBusy] = useState(false);
    const [ocrEditMap, setOcrEditMap] = useState({});
    const [deleteTarget, setDeleteTarget] = useState(null);
    const [deleting, setDeleting] = useState(false);
    const loadList = useCallback(async () => {
        setLoading(true);
        dismissByKey("docs-list-error");
        try {
            const res = await documentService.list(50, 0);
            setDocuments(res.documents);
            if (documentId) {
                setSelectedId(documentId);
            }
            else if (res.documents.length > 0 && !selectedId) {
                setSelectedId(res.documents[0].document_id);
            }
        }
        catch (err) {
            notify("Failed to load documents", {
                description: normalizeApiError(err).message,
                tone: "error",
                dedupKey: "docs-list-error",
                action: { label: "Retry", onClick: () => void loadList() },
            });
        }
        finally {
            setLoading(false);
        }
    }, [dismissByKey, documentId, notify, selectedId]);
    useEffect(() => {
        void loadList();
    }, [loadList, sessionRevision]);
    const loadDocumentDetails = useCallback(async (docId) => {
        setDetailLoading(true);
        try {
            const [doc, queue] = await Promise.all([
                documentService.get(docId),
                ocrService.reviewQueue(docId, true).catch(() => null),
            ]);
            setDetailDoc(doc);
            setOcrQueue(queue);
            setSelectedPageNum(Number.isFinite(citedPage) && citedPage >= 1 && citedPage <= doc.page_count
                ? citedPage
                : 1);
            const initialEdits = {};
            queue?.items.forEach((item) => {
                initialEdits[item.block_id] = item.content ?? "";
            });
            setOcrEditMap(initialEdits);
        }
        catch (err) {
            notify("Could not load document details", {
                description: normalizeApiError(err).message,
                tone: "error",
            });
        }
        finally {
            setDetailLoading(false);
        }
    }, [citedPage, notify]);
    useEffect(() => {
        if (selectedId) {
            void loadDocumentDetails(selectedId);
        }
        else {
            setDetailDoc(null);
            setOcrQueue(null);
        }
    }, [selectedId, loadDocumentDetails]);
    useEffect(() => {
        if (detailDoc?.validation_report?.issues?.length) {
            const summary = detailDoc.validation_report.issues
                .slice(0, 3)
                .map((issue) => `[${issue.code}] ${issue.message}`)
                .join("\n");
            notify(`Extraction Notices (${detailDoc.validation_report.issues.length})`, {
                description: summary,
                tone: "warning",
                dedupKey: `doc-issues:${detailDoc.document_id}`,
                dismissLabel: "Dismiss warning",
            });
        }
    }, [detailDoc, notify]);
    const activePage = useMemo(() => {
        if (!detailDoc)
            return null;
        return detailDoc.pages.find((p) => p.page_number === selectedPageNum) ?? detailDoc.pages[0] ?? null;
    }, [detailDoc, selectedPageNum]);
    useEffect(() => {
        let active = true;
        const created = [];
        if (!detailDoc || !activePage)
            return;
        const imageAssetIds = Array.from(new Set(activePage.blocks
            .map((b) => b.asset_id)
            .filter((id) => Boolean(id))));
        if (imageAssetIds.length === 0)
            return;
        (async () => {
            const next = {};
            for (const aid of imageAssetIds) {
                const assetMeta = detailDoc.assets.find((a) => a.asset_id === aid);
                if (!assetMeta || !assetMeta.mime_type.startsWith("image/"))
                    continue;
                try {
                    const url = await documentService.fetchAssetBlobUrl(detailDoc.document_id, aid);
                    created.push(url);
                    if (active)
                        next[aid] = url;
                }
                catch {
                    // Ignore individual preview load failure
                }
            }
            if (active) {
                setAssetUrls((prev) => ({ ...prev, ...next }));
            }
        })();
        return () => {
            active = false;
            created.forEach((url) => URL.revokeObjectURL(url));
        };
    }, [detailDoc, activePage]);
    const filteredDocs = useMemo(() => {
        return documents.filter((doc) => {
            if (activeTab === "needs_ocr" && doc.pages_needing_ocr.length === 0)
                return false;
            if (activeTab === "completed" && doc.processing_status !== "completed")
                return false;
            if (formatFilter !== "all" && doc.file_format !== formatFilter)
                return false;
            return true;
        });
    }, [documents, activeTab, formatFilter]);
    const selectedSummary = useMemo(() => documents.find((d) => d.document_id === selectedId) ?? null, [documents, selectedId]);
    const handleRunOcr = async () => {
        if (!detailDoc)
            return;
        setOcrBusy(true);
        try {
            const res = await ocrService.run(detailDoc.document_id, {});
            notify("OCR execution finished", {
                description: res.engine_available
                    ? `Processed pages: ${res.processed_pages.join(", ") || "none needed"}`
                    : "OCR engine reported unavailable; check server Tesseract installation.",
                tone: res.engine_available ? "success" : "info",
            });
            await loadDocumentDetails(detailDoc.document_id);
            await loadList();
        }
        catch (err) {
            notify("OCR run failed", { description: normalizeApiError(err).message, tone: "error" });
        }
        finally {
            setOcrBusy(false);
        }
    };
    const handleSaveOcrBlock = async (blockId, reviewStatus) => {
        if (!detailDoc)
            return;
        try {
            await ocrService.correctBlock(detailDoc.document_id, blockId, {
                corrected_content: reviewStatus === "corrected" ? ocrEditMap[blockId] ?? "" : null,
                review_status: reviewStatus,
                correction_note: reviewStatus === "corrected" ? "Corrected in Document Workspace" : "Accepted as accurate",
            });
            notify("OCR block updated", { tone: "success" });
            await loadDocumentDetails(detailDoc.document_id);
        }
        catch (err) {
            notify("Failed to update OCR block", {
                description: normalizeApiError(err).message,
                tone: "error",
            });
        }
    };
    const confirmDelete = async () => {
        if (!deleteTarget)
            return;
        setDeleting(true);
        try {
            await documentService.remove(deleteTarget.document_id);
            notify("Document deleted", { description: deleteTarget.filename, tone: "success" });
            if (selectedId === deleteTarget.document_id) {
                setSelectedId(null);
                navigate("/documents", { replace: true });
            }
            setDeleteTarget(null);
            await loadList();
        }
        catch (err) {
            notify("Delete failed", { description: normalizeApiError(err).message, tone: "error" });
        }
        finally {
            setDeleting(false);
        }
    };
    if (loading) {
        return <LoadingState label="Loading document library..."/>;
    }
    return (<div className="space-y-5">
      {/* Header Row */}
      <div className="flex flex-col gap-3 lg:flex-row lg:flex-wrap lg:items-center lg:justify-between">
        <div role="tablist" aria-label="Document filter tabs" className="inline-flex w-full flex-wrap rounded-md border border-[var(--border-subtle)] bg-[var(--bg-card)] p-1 sm:w-auto">
          {[
            ["all", "All Documents"],
            ["needs_ocr", "Needs OCR"],
            ["completed", "Completed"],
        ].map(([id, label]) => (<button key={id} type="button" role="tab" aria-selected={activeTab === id} onClick={() => setActiveTab(id)} className={`min-h-10 flex-1 rounded-md px-3.5 text-xs font-semibold transition sm:min-h-9 sm:flex-none ${activeTab === id
                ? "bg-[var(--pill-active-bg)] text-[var(--pill-active-text)]"
                : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"}`}>
              {label}
            </button>))}
        </div>

        <div className="flex w-full flex-wrap items-center gap-2.5 sm:w-auto">
          <div className="inline-flex min-h-11 flex-1 items-center gap-2 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-card)] px-3 py-1.5 sm:min-h-10 sm:flex-none">
            <Filter className="h-3.5 w-3.5 shrink-0 text-[var(--text-muted)]" aria-hidden="true"/>
            <label htmlFor="doc-format-filter" className="visually-hidden">
              Filter by format
            </label>
            <select id="doc-format-filter" value={formatFilter} onChange={(e) => setFormatFilter(e.target.value)} className="w-full bg-transparent text-xs font-medium text-[var(--text-primary)] outline-none">
              <option value="all">All Types</option>
              <option value="pdf">PDF</option>
              <option value="docx">DOCX</option>
              <option value="pptx">PPTX</option>
            </select>
          </div>
          <button type="button" onClick={() => setUploadOpen(true)} className="cobalt-cta inline-flex min-h-11 flex-1 items-center justify-center gap-2 rounded-md px-4 text-xs font-semibold sm:min-h-10 sm:flex-none">
            <Plus className="h-4 w-4" aria-hidden="true"/>
            <span>Add Document</span>
          </button>
        </div>
      </div>

      {filteredDocs.length === 0 ? (<EmptyState icon={<FileText className="h-6 w-6" aria-hidden="true"/>} title="No matching documents" description="Upload a course PDF, DOCX, or PPTX file or clear your active filter." action={<button type="button" onClick={() => setUploadOpen(true)} className="cobalt-cta min-h-10 inline-flex items-center gap-2 rounded-md px-5 text-sm font-semibold">
              <Plus className="h-4 w-4" aria-hidden="true"/>
              <span>Upload Document</span>
            </button>}/>) : (<div className="grid gap-5 xl:grid-cols-12">
          <div data-testid="documents-list-scroll" className="matlp-scroll grid max-h-[460px] content-start gap-3 overflow-y-auto pr-1 sm:grid-cols-2 lg:max-h-[540px] xl:col-span-7">
            {filteredDocs.map((doc) => {
                const isSelected = doc.document_id === selectedId;
                return (<article key={doc.document_id} onClick={() => {
                        setSelectedId(doc.document_id);
                        navigate(`/documents/${doc.document_id}`);
                    }} className={`min-w-0 cursor-pointer p-4 transition ${isSelected ? "obsidian-card-active" : "obsidian-card hover:border-[var(--border-strong)]"}`}>
                  <div className="flex min-w-0 items-start justify-between gap-2">
                    <h2 className="min-w-0 flex-1 text-sm font-semibold text-[var(--text-primary)]">
                      <FilenameText filename={doc.title || doc.filename} mode="truncate"/>
                    </h2>
                    <button type="button" onClick={(e) => {
                        e.stopPropagation();
                        setDeleteTarget(doc);
                    }} aria-label={`Delete ${doc.filename}`} className="shrink-0 rounded-md p-1 text-[var(--text-muted)] hover:bg-[var(--status-danger-bg)] hover:text-[var(--status-danger)]">
                      <Trash2 className="h-3.5 w-3.5" aria-hidden="true"/>
                    </button>
                  </div>
                  <div className="mt-2.5 flex flex-wrap items-center gap-2 text-xs text-[var(--text-secondary)]">
                    <span className="rounded bg-[var(--bg-card-elevated)] px-1.5 py-0.5 text-[11px] font-semibold uppercase">
                      {doc.file_format}
                    </span>
                    <span>{doc.page_count}p</span>
                    <StatusBadge status={doc.processing_status}/>
                  </div>
                  <p className="mt-3 text-xs text-[var(--text-muted)]">
                    {new Date(doc.created_at).toLocaleDateString()} · {doc.total_blocks} blocks
                  </p>
                </article>);
            })}
          </div>

          <aside className="obsidian-card min-w-0 p-5 xl:col-span-5">
            {selectedSummary ? (<div className="min-w-0 space-y-4">
                <div className="flex min-w-0 items-start justify-between gap-3 border-b border-[var(--border-subtle)] pb-4">
                  <div className="min-w-0 flex-1">
                    <h2 className="min-w-0 text-base font-bold text-[var(--text-primary)]">
                      <FilenameText filename={selectedSummary.title || selectedSummary.filename} mode="truncate"/>
                    </h2>
                    <p className="mt-0.5 truncate text-xs text-[var(--text-muted)]">
                      ID: {selectedSummary.document_id}
                    </p>
                  </div>
                  <Link to={`/documents/${selectedSummary.document_id}/translations`} aria-label="Open translations for this document" className="flex h-8 w-8 shrink-0 items-center justify-center rounded-md border border-[var(--border-subtle)] bg-[var(--bg-card-elevated)] text-[var(--text-secondary)] hover:text-[var(--text-primary)]">
                    <ArrowUpRight className="h-4 w-4" aria-hidden="true"/>
                  </Link>
                </div>

                <dl className="space-y-2.5 text-xs">
                  <div className="flex items-start justify-between gap-3">
                    <dt className="shrink-0 text-[var(--text-muted)]">Filename</dt>
                    <dd className="min-w-0 flex-1 text-right font-medium text-[var(--text-primary)]">
                      <FilenameText filename={selectedSummary.filename} mode="wrap" copyable/>
                    </dd>
                  </div>
                  <div className="flex justify-between">
                    <dt className="text-[var(--text-muted)]">Format / Pages</dt>
                    <dd className="tabular-nums font-medium text-[var(--text-primary)]">
                      {selectedSummary.file_format.toUpperCase()} · {selectedSummary.page_count}
                    </dd>
                  </div>
                  <div className="flex justify-between">
                    <dt className="text-[var(--text-muted)]">Blocks / Assets</dt>
                    <dd className="tabular-nums font-medium text-[var(--text-primary)]">
                      {selectedSummary.total_blocks} blocks · {selectedSummary.total_assets} assets
                    </dd>
                  </div>
                  <div className="flex justify-between">
                    <dt className="text-[var(--text-muted)]">OCR Pages Flagged</dt>
                    <dd className="font-medium text-[var(--text-primary)]">
                      {selectedSummary.pages_needing_ocr.length > 0
                    ? selectedSummary.pages_needing_ocr.join(", ")
                    : "None"}
                    </dd>
                  </div>
                </dl>

                <div className="grid grid-cols-1 gap-2 pt-2 sm:grid-cols-2">
                  <Link to={`/documents/${selectedSummary.document_id}/privacy`} className="inline-flex min-h-11 items-center justify-center rounded-md border border-[var(--border-subtle)] bg-[var(--bg-card-elevated)] text-xs font-semibold text-[var(--text-primary)] hover:border-[var(--border-accent)] sm:min-h-10">
                    Privacy Scan
                  </Link>
                  <Link to={`/documents/${selectedSummary.document_id}/translations`} className="cobalt-cta inline-flex min-h-11 items-center justify-center rounded-md text-xs font-semibold sm:min-h-10">
                    Translate
                  </Link>
                </div>

                <button type="button" onClick={handleRunOcr} disabled={ocrBusy} className="inline-flex min-h-11 w-full items-center justify-center gap-2 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-input)] text-xs font-semibold text-[var(--text-secondary)] hover:text-[var(--text-primary)] disabled:opacity-50 sm:min-h-10">
                  <ScanText className="h-3.5 w-3.5" aria-hidden="true"/>
                  <span>{ocrBusy ? "Running selective OCR..." : "Run Selective OCR"}</span>
                </button>
              </div>) : null}
          </aside>
        </div>)}

      {/* Structured Document Content & Validation Issues */}
      {detailDoc ? (<section className="obsidian-card space-y-5 p-5">
          <div className="flex min-w-0 flex-wrap items-center justify-between gap-3 border-b border-[var(--border-subtle)] pb-4">
            <div className="min-w-0 flex-1">
              <h2 className="flex min-w-0 flex-wrap items-center gap-1.5 text-base font-bold text-[var(--text-primary)]">
                <span className="shrink-0">Structured Block Reader —</span>
                <FilenameText filename={detailDoc.filename} mode="wrap" copyable className="text-base"/>
              </h2>
              <p className="text-xs text-[var(--text-secondary)]">
                Inspect preserved headings, paragraphs, tables, equations, figures, and OCR review items
              </p>
            </div>
            <div className="flex items-center gap-2">
              <label htmlFor="reader-page-select" className="text-xs text-[var(--text-secondary)]">
                Page:
              </label>
              <select id="reader-page-select" value={selectedPageNum} onChange={(e) => setSelectedPageNum(Number(e.target.value))} className="min-h-9 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-input)] px-3 text-xs font-medium text-[var(--text-primary)]">
                {detailDoc.pages.map((p) => (<option key={p.page_id} value={p.page_number}>
                    Page {p.page_number} ({p.blocks.length} blocks)
                  </option>))}
              </select>
            </div>
          </div>

          {detailLoading ? (<LoadingState label="Loading blocks and OCR metadata..."/>) : (<div className="grid gap-5 lg:grid-cols-12">
              <div data-testid="document-blocks-scroll" className="matlp-scroll max-h-[65vh] space-y-3 overflow-y-auto pr-1 lg:col-span-8">
                {activePage?.blocks.map((blk) => {
                    const isCited = citedBlockId === blk.block_id;
                    const assetUrl = blk.asset_id ? assetUrls[blk.asset_id] : undefined;
                    return (<div key={blk.block_id} className={`rounded-md p-4 ${isCited
                            ? "obsidian-card-active"
                            : "border border-[var(--border-subtle)] bg-[var(--bg-input)]"}`}>
                      <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
                        <span className="rounded-md bg-[var(--bg-card-elevated)] px-2 py-0.5 text-[11px] font-semibold uppercase tracking-wide text-[var(--accent-primary)]">
                          {blk.block_type} · #{blk.reading_order + 1} · {blk.block_id}
                        </span>
                        <div className="flex items-center gap-2">
                          {isCited ? (<StatusBadge status="completed" label="Cited Source"/>) : null}
                          {blk.ocr_metadata ? (<StatusBadge status={blk.ocr_metadata.review_status} label={`OCR ${blk.ocr_metadata.confidence.toFixed(0)}%`}/>) : null}
                        </div>
                      </div>

                      {assetUrl ? (<img src={assetUrl} alt={`${blk.block_type} preview from page ${blk.page_number}`} className="mb-2 max-h-64 rounded-md border border-[var(--border-subtle)] bg-white object-contain p-1"/>) : blk.asset_id && !blk.content ? (<div className="flex items-center gap-2 text-xs text-[var(--text-secondary)]">
                          <ImageIcon className="h-4 w-4" aria-hidden="true"/>
                          <span>Embedded figure asset ({blk.asset_id})</span>
                        </div>) : null}

                      {blk.content ? (<p className="whitespace-pre-wrap text-sm leading-relaxed text-[var(--text-primary)]">
                          {blk.content}
                        </p>) : null}
                    </div>);
                })}
              </div>

              <div className="space-y-3 lg:col-span-4">
                <h3 className="text-sm font-semibold text-[var(--text-primary)]">
                  OCR Review Queue ({ocrQueue?.uncertain_count ?? 0} uncertain)
                </h3>
                {!ocrQueue || ocrQueue.items.length === 0 ? (<p className="rounded-md border border-[var(--border-subtle)] bg-[var(--bg-input)] p-3.5 text-xs text-[var(--text-secondary)]">
                    No OCR corrections queued for this document.
                  </p>) : (<div data-testid="ocr-queue-scroll" className="matlp-scroll max-h-[60vh] space-y-3 overflow-y-auto pr-1">
                    {ocrQueue.items.map((item) => (<div key={item.block_id} className="space-y-2 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-input)] p-3.5">
                        <div className="flex items-center justify-between">
                          <span className="text-xs font-semibold text-[var(--text-primary)]">
                            Page {item.page_number} · {item.confidence.toFixed(1)}%
                          </span>
                          <StatusBadge status={item.review_status}/>
                        </div>
                        <label htmlFor={`ocr-${item.block_id}`} className="visually-hidden">
                          OCR text for block {item.block_id}
                        </label>
                        <textarea id={`ocr-${item.block_id}`} rows={3} value={ocrEditMap[item.block_id] ?? ""} onChange={(e) => setOcrEditMap((prev) => ({ ...prev, [item.block_id]: e.target.value }))} className="w-full rounded-md border border-[var(--border-subtle)] bg-[var(--bg-card)] p-2 text-xs text-[var(--text-primary)]"/>
                        <div className="flex gap-2">
                          <button type="button" onClick={() => handleSaveOcrBlock(item.block_id, "corrected")} className="cobalt-cta min-h-8 flex-1 rounded-md px-2.5 text-xs font-semibold">
                            Save Correction
                          </button>
                          <button type="button" onClick={() => handleSaveOcrBlock(item.block_id, "accepted")} className="min-h-8 inline-flex items-center gap-1 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-card)] px-2.5 text-xs font-semibold text-[var(--status-success)]">
                            <Check className="h-3.5 w-3.5" aria-hidden="true"/>
                            <span>Accept</span>
                          </button>
                        </div>
                      </div>))}
                  </div>)}
              </div>
            </div>)}
        </section>) : null}

      <DocumentUploadDialog open={uploadOpen} onClose={() => setUploadOpen(false)} onUploaded={(res) => {
            void loadList();
            setSelectedId(res.document_id);
            navigate(`/documents/${res.document_id}`);
        }}/>

      <ModalDialog open={Boolean(deleteTarget)} onClose={() => setDeleteTarget(null)} title="Delete document?" subtitle="This removes the document, blocks, translations, exports, and vector index entries.">
        <div className="space-y-4">
          <div className="space-y-2 text-sm text-[var(--text-secondary)]">
            <p>Are you sure you want to permanently delete this document?</p>
            <div className="rounded-md border border-[var(--border-subtle)] bg-[var(--bg-input)] px-3 py-2 text-xs font-semibold text-[var(--text-primary)]">
              <FilenameText filename={deleteTarget?.filename} mode="wrap"/>
            </div>
          </div>
          <div className="flex justify-end gap-2.5">
            <button type="button" onClick={() => setDeleteTarget(null)} autoFocus className="min-h-9 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-card-elevated)] px-4 text-xs font-semibold text-[var(--text-primary)]">
              Cancel
            </button>
            <button type="button" onClick={confirmDelete} disabled={deleting} className="min-h-9 rounded-md bg-[#9e2a2b] px-4 text-xs font-semibold uppercase tracking-[0.14em] text-white hover:bg-[#7d2021] disabled:opacity-60">
              {deleting ? "Deleting..." : "Delete Document"}
            </button>
          </div>
        </div>
      </ModalDialog>
    </div>);
}
