import React, { useState } from "react";
import { AlertCircle, AlertTriangle, Info, Loader2, X } from "lucide-react";
export function LoadingState({ label = "Loading workspace data..." }) {
    return (<div role="status" aria-live="polite" className="obsidian-card flex min-h-48 flex-col items-center justify-center gap-3 p-8 text-center">
      <Loader2 className="h-7 w-7 animate-spin text-[var(--accent-primary)]" aria-hidden="true"/>
      <p className="text-sm text-[var(--text-secondary)]">{label}</p>
    </div>);
}
export function ErrorBanner({ title = "Request could not be completed", message, onRetry, dismissible = true, dismissLabel = "Dismiss error", resetKey, onDismiss, }) {
    const [dismissedForKey, setDismissedForKey] = useState(null);
    const currentKey = String(resetKey ?? `${title}::${message}`);
    if (dismissible && dismissedForKey === currentKey) {
        return null;
    }
    return (<div role="alert" className="flex flex-col gap-3 rounded-lg border border-[var(--status-danger)]/35 bg-[var(--status-danger-bg)] p-4 sm:flex-row sm:items-start sm:justify-between">
      <div className="flex min-w-0 flex-1 items-start gap-3">
        <AlertCircle className="mt-0.5 h-5 w-5 shrink-0 text-[var(--status-danger)]" aria-hidden="true"/>
        <div className="min-w-0 flex-1">
          <p className="text-sm font-semibold text-[var(--text-primary)]">{title}</p>
          <p className="mt-0.5 text-xs text-[var(--text-secondary)]">{message}</p>
        </div>
      </div>
      <div className="flex shrink-0 items-center justify-end gap-2">
        {onRetry ? (<button type="button" onClick={onRetry} className="min-h-10 shrink-0 rounded-md border border-[var(--border-strong)] bg-[var(--bg-card)] px-3.5 py-1.5 text-xs font-semibold text-[var(--text-primary)] hover:bg-[var(--bg-card-elevated)]">
            Retry
          </button>) : null}
        {dismissible ? (<button type="button" onClick={() => {
                setDismissedForKey(currentKey);
                onDismiss?.();
            }} aria-label={dismissLabel} title={dismissLabel} className="inline-flex h-9 w-9 shrink-0 items-center justify-center rounded-md text-[var(--text-muted)] transition-colors hover:bg-[var(--bg-card)] hover:text-[var(--text-primary)] focus-visible:outline-2 focus-visible:outline-[var(--accent-primary)]">
            <X className="h-4 w-4" aria-hidden="true"/>
          </button>) : null}
      </div>
    </div>);
}
export function WarningBanner({ title, message, children, tone = "warning", dismissible = true, dismissLabel = "Dismiss warning", resetKey, onDismiss, }) {
    const [dismissedForKey, setDismissedForKey] = useState(null);
    const currentKey = String(resetKey ?? (typeof message === "string" ? message : title ?? "warning"));
    if (dismissible && dismissedForKey === currentKey) {
        return null;
    }
    const isInfo = tone === "info";
    return (<div role={isInfo ? "status" : "alert"} className={isInfo
            ? "flex items-start justify-between gap-3 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-card)] px-4 py-3 text-xs text-[var(--text-secondary)]"
            : "flex items-start justify-between gap-3 rounded-lg border border-[var(--status-warning)]/35 bg-[var(--status-warning-bg)] px-4 py-3 text-xs text-[var(--text-primary)]"}>
      <div className="flex min-w-0 flex-1 items-start gap-2.5">
        {isInfo ? (<Info className="mt-0.5 h-4 w-4 shrink-0 text-[var(--accent-primary)]" aria-hidden="true"/>) : (<AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-[var(--status-warning)]" aria-hidden="true"/>)}
        <div className="min-w-0 flex-1 space-y-1">
          {title ? (<p className={isInfo
                ? "font-semibold text-[var(--text-primary)]"
                : "font-semibold text-[var(--status-warning)]"}>
              {title}
            </p>) : null}
          {message ? <div>{message}</div> : null}
          {children}
        </div>
      </div>

      {dismissible ? (<button type="button" onClick={() => {
                setDismissedForKey(currentKey);
                onDismiss?.();
            }} aria-label={dismissLabel} title={dismissLabel} className="inline-flex h-9 w-9 shrink-0 items-center justify-center rounded-md text-[var(--text-muted)] transition-colors hover:bg-[var(--bg-card-elevated)] hover:text-[var(--text-primary)] focus-visible:outline-2 focus-visible:outline-[var(--accent-primary)]">
          <X className="h-4 w-4" aria-hidden="true"/>
        </button>) : null}
    </div>);
}
export function EmptyState({ icon, title, description, action, }) {
    return (<div className="obsidian-card flex flex-col items-center justify-center gap-3 p-10 text-center">
      <div className="flex h-12 w-12 items-center justify-center rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-card-elevated)] text-[var(--accent-primary)]">
        {icon}
      </div>
      <h2 className="text-base font-semibold text-[var(--text-primary)]">{title}</h2>
      <p className="max-w-md text-sm text-[var(--text-secondary)]">{description}</p>
      {action ? <div className="mt-2">{action}</div> : null}
    </div>);
}
