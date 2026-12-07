import { AlertTriangle, CheckCircle2, Clock, ShieldAlert } from "lucide-react";
const TONE_CLASSES = {
    completed: { bg: "var(--status-success-bg)", text: "var(--status-success)", icon: "ok" },
    accepted: { bg: "var(--status-success-bg)", text: "var(--status-success)", icon: "ok" },
    approved: { bg: "var(--status-success-bg)", text: "var(--status-success)", icon: "ok" },
    corrected: { bg: "var(--status-success-bg)", text: "var(--status-success)", icon: "ok" },
    confirmed: { bg: "var(--status-success-bg)", text: "var(--status-success)", icon: "ok" },
    submitted: { bg: "var(--status-success-bg)", text: "var(--status-success)", icon: "ok" },
    completed_with_warnings: { bg: "var(--status-warning-bg)", text: "var(--status-warning)", icon: "warn" },
    needs_review: { bg: "var(--status-warning-bg)", text: "var(--status-warning)", icon: "warn" },
    pending_review: { bg: "var(--status-violet-bg)", text: "var(--status-violet)", icon: "wait" },
    pending_confirmation: { bg: "var(--status-violet-bg)", text: "var(--status-violet)", icon: "wait" },
    pending: { bg: "var(--status-violet-bg)", text: "var(--status-violet)", icon: "wait" },
    processing: { bg: "var(--status-violet-bg)", text: "var(--accent-primary)", icon: "wait" },
    validating: { bg: "var(--status-violet-bg)", text: "var(--accent-primary)", icon: "wait" },
    failed: { bg: "var(--status-danger-bg)", text: "var(--status-danger)", icon: "err" },
    rejected: { bg: "var(--status-danger-bg)", text: "var(--status-danger)", icon: "err" },
    cancelled: { bg: "var(--status-danger-bg)", text: "var(--status-danger)", icon: "err" },
};
export function StatusBadge({ status, label }) {
    const key = status.toLowerCase();
    const cfg = TONE_CLASSES[key] ?? {
        bg: "var(--bg-card-elevated)",
        text: "var(--text-secondary)",
        icon: "wait",
    };
    const display = label ?? status.replaceAll("_", " ");
    return (<span className="inline-flex items-center gap-1.5 rounded-md border border-current/15 px-2.5 py-0.5 text-xs font-semibold capitalize" style={{ backgroundColor: cfg.bg, color: cfg.text }}>
      {cfg.icon === "ok" ? (<CheckCircle2 className="h-3.5 w-3.5" aria-hidden="true"/>) : cfg.icon === "warn" ? (<AlertTriangle className="h-3.5 w-3.5" aria-hidden="true"/>) : cfg.icon === "err" ? (<ShieldAlert className="h-3.5 w-3.5" aria-hidden="true"/>) : (<Clock className="h-3.5 w-3.5" aria-hidden="true"/>)}
      <span>{display}</span>
    </span>);
}
