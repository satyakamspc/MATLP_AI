import React, { useCallback, useEffect, useState } from "react";
import { useParams } from "react-router-dom";
import { Check, Eye, Lock, Plus, ShieldCheck, XCircle } from "lucide-react";
import { normalizeApiError } from "../api/client";
import { documentService, privacyService } from "../api/services";
import { EmptyState, LoadingState } from "../components/FeedbackPrimitives";
import { StatusBadge } from "../components/StatusBadge";
import { useAuth } from "../contexts/AuthContext";
import { useToast } from "../contexts/ToastContext";
export function PrivacyPage() {
    const { documentId } = useParams();
    const { sessionRevision } = useAuth();
    const { notify, dismissByKey } = useToast();
    const [loading, setLoading] = useState(true);
    const [docs, setDocs] = useState([]);
    const [selectedDocId, setSelectedDocId] = useState(documentId ?? "");
    const [report, setReport] = useState(null);
    const [sanitizeResult, setSanitizeResult] = useState(null);
    const [busyAction, setBusyAction] = useState(null);
    const [ruleName, setRuleName] = useState("");
    const [ruleEntity, setRuleEntity] = useState("STUDENT_ID");
    const [rulePattern, setRulePattern] = useState("");
    const loadDocuments = useCallback(async () => {
        setLoading(true);
        dismissByKey("privacy-error");
        try {
            const res = await documentService.list(50, 0);
            setDocs(res.documents);
            if (documentId) {
                setSelectedDocId(documentId);
            }
            else if (res.documents.length > 0 && !selectedDocId) {
                setSelectedDocId(res.documents[0].document_id);
            }
        }
        catch (err) {
            notify("Failed to load documents", {
                description: normalizeApiError(err).message,
                tone: "error",
                dedupKey: "privacy-error",
                action: { label: "Retry", onClick: () => void loadDocuments() },
            });
        }
        finally {
            setLoading(false);
        }
    }, [dismissByKey, documentId, notify, selectedDocId]);
    useEffect(() => {
        void loadDocuments();
    }, [loadDocuments, sessionRevision]);
    const loadReport = useCallback(async (docId) => {
        if (!docId)
            return;
        setSanitizeResult(null);
        try {
            const rep = await privacyService.report(docId);
            setReport(rep);
        }
        catch {
            setReport(null);
        }
    }, []);
    useEffect(() => {
        if (selectedDocId) {
            void loadReport(selectedDocId);
        }
    }, [selectedDocId, loadReport]);
    useEffect(() => {
        if (report?.warnings?.length) {
            notify(`Privacy Engine Warnings (${report.warnings.length})`, {
                description: report.warnings.join("\n"),
                tone: "warning",
                dedupKey: `privacy-warn:${report.report_id}`,
                dismissLabel: "Dismiss warning",
            });
        }
    }, [report, notify]);
    const handleScan = async () => {
        if (!selectedDocId)
            return;
        setBusyAction("scan");
        try {
            const rep = await privacyService.scan(selectedDocId, {});
            setReport(rep);
            notify("Privacy scan completed", {
                description: `Detected ${rep.total_detections} potential sensitive span(s).`,
                tone: "success",
            });
        }
        catch (err) {
            notify("Privacy scan failed", { description: normalizeApiError(err).message, tone: "error" });
        }
        finally {
            setBusyAction(null);
        }
    };
    const handleDecision = async (detectionId, decision) => {
        if (!selectedDocId)
            return;
        setBusyAction(detectionId);
        try {
            const rep = await privacyService.review(selectedDocId, [{ detection_id: detectionId, decision }]);
            setReport(rep);
            notify(`Detection marked ${decision}`, { tone: "success" });
        }
        catch (err) {
            notify("Review update failed", { description: normalizeApiError(err).message, tone: "error" });
        }
        finally {
            setBusyAction(null);
        }
    };
    const handleAddRule = async (e) => {
        e.preventDefault();
        if (!selectedDocId || !ruleName.trim() || !rulePattern.trim())
            return;
        setBusyAction("rule");
        const newRule = {
            rule_id: `rule_${Date.now()}`,
            name: ruleName.trim(),
            entity_type: ruleEntity.trim() || "CUSTOM",
            pattern: rulePattern.trim(),
            confidence: 0.85,
            enabled: true,
        };
        try {
            const existing = report?.custom_rules ?? [];
            const updated = await privacyService.updateRules(selectedDocId, {
                custom_rules: [...existing, newRule],
            });
            setReport(updated);
            setRuleName("");
            setRulePattern("");
            notify("Custom regex rule saved", { tone: "success" });
        }
        catch (err) {
            notify("Failed to add rule", { description: normalizeApiError(err).message, tone: "error" });
        }
        finally {
            setBusyAction(null);
        }
    };
    const handleSanitize = async () => {
        if (!selectedDocId)
            return;
        setBusyAction("sanitize");
        try {
            const res = await privacyService.sanitize(selectedDocId, { include_pending: true });
            setSanitizeResult(res);
            notify("Document sanitized for external AI inference", {
                description: `Masked ${res.record.total_masked_spans} span(s).`,
                tone: "success",
            });
        }
        catch (err) {
            notify("Sanitization failed", { description: normalizeApiError(err).message, tone: "error" });
        }
        finally {
            setBusyAction(null);
        }
    };
    if (loading)
        return <LoadingState label="Loading privacy controls..."/>;
    return (<div className="space-y-5">
      <div className="flex flex-col gap-3 lg:flex-row lg:flex-wrap lg:items-center lg:justify-between">
        <div>
          <h1 className="font-editorial text-2xl font-semibold text-[var(--text-primary)] sm:text-3xl">
            Privacy &amp; PII Review
          </h1>
          <p className="mt-1 text-xs text-[var(--text-secondary)]">
            Detect, inspect, and mask sensitive spans prior to Granite translation or RAG
          </p>
        </div>

        <div className="flex w-full flex-col gap-2.5 sm:w-auto sm:flex-row sm:flex-wrap sm:items-center">
          <label htmlFor="privacy-doc-select" className="visually-hidden">
            Select document
          </label>
          <select id="privacy-doc-select" value={selectedDocId} onChange={(e) => setSelectedDocId(e.target.value)} className="min-h-11 w-full min-w-0 max-w-full rounded-md border border-[var(--border-subtle)] bg-[var(--bg-card)] px-3 text-xs font-medium text-[var(--text-primary)] sm:min-h-10 sm:w-auto sm:max-w-xs">
            {docs.map((d) => (<option key={d.document_id} value={d.document_id}>
                {d.title || d.filename}
              </option>))}
          </select>

          <button type="button" onClick={handleScan} disabled={!selectedDocId || busyAction !== null} className="cobalt-cta inline-flex min-h-11 w-full items-center justify-center gap-2 rounded-md px-4 text-xs font-semibold disabled:opacity-60 sm:min-h-10 sm:w-auto">
            <ShieldCheck className="h-4 w-4" aria-hidden="true"/>
            <span>{busyAction === "scan" ? "Scanning..." : "Scan Document"}</span>
          </button>

          <button type="button" onClick={handleSanitize} disabled={!selectedDocId || busyAction !== null} className="inline-flex min-h-11 w-full items-center justify-center gap-2 rounded-md border border-[var(--border-accent)] bg-[var(--bg-card)] px-4 text-xs font-semibold text-[var(--text-primary)] hover:bg-[var(--bg-card-elevated)] disabled:opacity-60 sm:min-h-10 sm:w-auto">
            <Lock className="h-3.5 w-3.5 text-[var(--status-success)]" aria-hidden="true"/>
            <span>{busyAction === "sanitize" ? "Masking..." : "Generate Sanitized View"}</span>
          </button>
        </div>
      </div>

      {docs.length === 0 ? (<EmptyState icon={<ShieldCheck className="h-6 w-6" aria-hidden="true"/>} title="No documents to scan" description="Upload an academic document first to inspect emails, phone numbers, IDs, and citation context."/>) : (<div className="grid gap-5 xl:grid-cols-12">
          {/* Detections Table / List */}
          <div className="obsidian-card space-y-4 p-5 xl:col-span-8">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border-subtle)] pb-3">
              <h2 className="text-base font-semibold text-[var(--text-primary)]">
                Detected Entities ({report?.total_detections ?? 0})
              </h2>
              {report ? (<span className="text-xs text-[var(--text-muted)]">
                  Engine: {report.nlp_engine} ({report.spacy_model}) · Blocks scanned:{" "}
                  {report.total_blocks_scanned}
                </span>) : null}
            </div>

            {!report ? (<p className="text-sm text-[var(--text-secondary)]">
                Run <strong>Scan Document</strong> to detect PII or sensitive institutional identifiers.
              </p>) : report.detections.length === 0 ? (<p className="rounded-md border border-[var(--border-subtle)] bg-[var(--bg-input)] p-4 text-sm text-[var(--status-success)]">
                Zero sensitive entities detected in this document.
              </p>) : (<div className="matlp-scroll max-h-[52vh] overflow-x-auto overflow-y-auto pr-1">
                <table className="w-full text-left text-xs">
                  <caption className="visually-hidden">Detected privacy spans</caption>
                  <thead>
                    <tr className="border-b border-[var(--border-subtle)] text-[var(--text-muted)]">
                      <th scope="col" className="pb-2.5 font-medium">Entity</th>
                      <th scope="col" className="pb-2.5 font-medium">Preview</th>
                      <th scope="col" className="pb-2.5 font-medium">Location</th>
                      <th scope="col" className="pb-2.5 font-medium">Status</th>
                      <th scope="col" className="pb-2.5 text-right font-medium">Actions</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[var(--border-subtle)]">
                    {report.detections.map((det) => (<tr key={det.detection_id}>
                        <td className="py-3 font-semibold text-[var(--text-primary)]">
                          {det.entity_type}
                          {det.context_flag ? (<span className="ml-2 rounded bg-[var(--status-violet-bg)] px-1.5 py-0.5 text-[10px] font-medium text-[var(--status-violet)]">
                              {det.context_flag}
                            </span>) : null}
                        </td>
                        <td className="py-3 font-mono text-[var(--text-secondary)]">
                          {det.value_preview}
                        </td>
                        <td className="tabular-nums py-3 text-[var(--text-muted)]">
                          Page {det.page_number} · {(det.confidence_score * 100).toFixed(0)}%
                        </td>
                        <td className="py-3">
                          <StatusBadge status={det.review_status}/>
                        </td>
                        <td className="py-3 text-right">
                          <div className="inline-flex gap-1.5">
                            <button type="button" onClick={() => handleDecision(det.detection_id, "approved")} disabled={busyAction === det.detection_id} aria-label={`Approve masking for ${det.entity_type}`} className="inline-flex h-8 items-center gap-1 rounded-md bg-[var(--status-success-bg)] px-2.5 font-semibold text-[var(--status-success)]">
                              <Check className="h-3.5 w-3.5" aria-hidden="true"/>
                              <span>Mask</span>
                            </button>
                            <button type="button" onClick={() => handleDecision(det.detection_id, "rejected")} disabled={busyAction === det.detection_id} aria-label={`Ignore detection ${det.entity_type}`} className="inline-flex h-8 items-center gap-1 rounded-md bg-[var(--bg-card-elevated)] px-2.5 font-semibold text-[var(--text-secondary)] hover:text-[var(--text-primary)]">
                              <XCircle className="h-3.5 w-3.5" aria-hidden="true"/>
                              <span>Keep</span>
                            </button>
                          </div>
                        </td>
                      </tr>))}
                  </tbody>
                </table>
              </div>)}
          </div>

          {/* Custom Regex Rules */}
          <aside className="obsidian-card space-y-4 p-5 xl:col-span-4">
            <h2 className="text-base font-semibold text-[var(--text-primary)]">
              Custom Masking Rules
            </h2>
            <form onSubmit={handleAddRule} className="space-y-3">
              <div>
                <label htmlFor="rule-name" className="mb-1 block text-xs text-[var(--text-secondary)]">
                  Rule name
                </label>
                <input id="rule-name" required value={ruleName} onChange={(e) => setRuleName(e.target.value)} placeholder="University Roll Number" className="min-h-10 w-full rounded-md border border-[var(--border-subtle)] bg-[var(--bg-input)] px-3 text-xs text-[var(--text-primary)]"/>
              </div>
              <div>
                <label htmlFor="rule-entity" className="mb-1 block text-xs text-[var(--text-secondary)]">
                  Entity label
                </label>
                <input id="rule-entity" required value={ruleEntity} onChange={(e) => setRuleEntity(e.target.value)} placeholder="STUDENT_ID" className="min-h-10 w-full rounded-md border border-[var(--border-subtle)] bg-[var(--bg-input)] px-3 text-xs text-[var(--text-primary)]"/>
              </div>
              <div>
                <label htmlFor="rule-pattern" className="mb-1 block text-xs text-[var(--text-secondary)]">
                  Regex pattern
                </label>
                <input id="rule-pattern" required value={rulePattern} onChange={(e) => setRulePattern(e.target.value)} placeholder="\bROLL-\d{6}\b" className="min-h-10 w-full rounded-md border border-[var(--border-subtle)] bg-[var(--bg-input)] px-3 font-mono text-xs text-[var(--text-primary)]"/>
              </div>
              <button type="submit" disabled={busyAction === "rule" || !selectedDocId} className="cobalt-cta min-h-9 inline-flex w-full items-center justify-center gap-1.5 rounded-md text-xs font-semibold">
                <Plus className="h-3.5 w-3.5" aria-hidden="true"/>
                <span>Add Regex Rule</span>
              </button>
            </form>

            {report && report.custom_rules.length > 0 ? (<div className="matlp-scroll max-h-72 space-y-2 overflow-y-auto border-t border-[var(--border-subtle)] pt-3 pr-1">
                <p className="text-xs font-semibold text-[var(--text-secondary)]">Active Custom Rules</p>
                {report.custom_rules.map((r) => (<div key={r.rule_id} className="rounded-md border border-[var(--border-subtle)] bg-[var(--bg-input)] p-2.5 text-xs">
                    <p className="font-semibold text-[var(--text-primary)]">{r.name}</p>
                    <p className="mt-0.5 font-mono text-[11px] text-[var(--text-muted)]">
                      {r.entity_type}: {r.pattern}
                    </p>
                  </div>))}
              </div>) : null}
          </aside>
        </div>)}

      {/* Side-by-side Sanitized Preview */}
      {sanitizeResult ? (<section className="obsidian-card space-y-4 p-5">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2">
              <Eye className="h-4 w-4 text-[var(--status-success)]" aria-hidden="true"/>
              <h2 className="text-base font-semibold text-[var(--text-primary)]">
                Sanitized Preview ({sanitizeResult.record.total_masked_spans} spans masked)
              </h2>
            </div>
          </div>
          <p className="text-xs text-[var(--text-muted)]">{sanitizeResult.record.disclaimer}</p>
          <div className="matlp-scroll max-h-[60vh] space-y-3 overflow-y-auto pr-1">
            {sanitizeResult.blocks.slice(0, 10).map((blk) => (<div key={blk.block_id} className="grid gap-3 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-input)] p-3.5 md:grid-cols-2">
                <div>
                  <p className="mb-1 text-[11px] font-semibold uppercase text-[var(--text-muted)]">
                    Original (Page {blk.page_number})
                  </p>
                  <p className="text-xs text-[var(--text-secondary)]">{blk.original_content}</p>
                </div>
                <div>
                  <p className="mb-1 text-[11px] font-semibold uppercase text-[var(--status-success)]">
                    Sanitized ({blk.masked_count} masked)
                  </p>
                  <p className="text-xs text-[var(--text-primary)]">{blk.sanitized_content}</p>
                </div>
              </div>))}
          </div>
        </section>) : null}
    </div>);
}
