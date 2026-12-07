import { useState } from "react";
import { Check, Copy } from "lucide-react";
/**
 * Safely renders arbitrarily long filenames (without spaces, multiple extensions,
 * or long Unicode paths) inside flex/grid layouts without overflowing cards or dialogs.
 */
export function FilenameText({ filename, mode = "truncate", copyable = false, className = "", }) {
    const [copied, setCopied] = useState(false);
    const safeName = filename?.trim() || "Untitled file";
    async function handleCopy(event) {
        event.preventDefault();
        event.stopPropagation();
        try {
            await navigator.clipboard?.writeText(safeName);
            setCopied(true);
            window.setTimeout(() => setCopied(false), 1600);
        }
        catch {
            // Clipboard API may be unavailable in restricted contexts; ignore silently.
        }
    }
    const textClass = mode === "wrap"
        ? `min-w-0 break-words [overflow-wrap:anywhere] ${className}`
        : `min-w-0 truncate overflow-hidden text-ellipsis whitespace-nowrap ${className}`;
    if (!copyable) {
        return (<span className={`block max-w-full ${textClass}`} title={safeName}>
        {safeName}
      </span>);
    }
    return (<span className="inline-flex min-w-0 max-w-full items-center gap-1.5">
      <span className={`block max-w-full ${textClass}`} title={safeName}>
        {safeName}
      </span>
      <button type="button" onClick={handleCopy} aria-label={`Copy filename ${safeName}`} title={copied ? "Copied" : "Copy full filename"} className="inline-flex h-6 w-6 shrink-0 items-center justify-center rounded-md border border-[var(--border-subtle)] bg-[var(--bg-card-elevated)] text-[var(--text-secondary)] transition-colors hover:text-[var(--text-primary)]">
        {copied ? (<Check className="h-3 w-3 text-emerald-400" aria-hidden="true"/>) : (<Copy className="h-3 w-3" aria-hidden="true"/>)}
      </button>
    </span>);
}
