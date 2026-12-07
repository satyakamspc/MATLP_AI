import React, { useEffect, useId, useRef } from "react";
import { X } from "lucide-react";
export function ModalDialog({ open, onClose, title, subtitle, children }) {
    const dialogRef = useRef(null);
    const titleId = useId();
    useEffect(() => {
        const dialog = dialogRef.current;
        if (!dialog)
            return;
        if (open && !dialog.open) {
            if (typeof dialog.showModal === "function") {
                dialog.showModal();
            }
            else {
                dialog.setAttribute("open", "true");
            }
        }
        else if (!open && dialog.open) {
            if (typeof dialog.close === "function") {
                dialog.close();
            }
            else {
                dialog.removeAttribute("open");
            }
        }
    }, [open]);
    return (<dialog ref={dialogRef} aria-labelledby={titleId} onClose={onClose} onCancel={(e) => {
            e.preventDefault();
            onClose();
        }} onClick={(e) => {
            if (e.target === dialogRef.current) {
                onClose();
            }
        }}>
      <div className="p-6">
        <div className="flex items-start justify-between gap-4 border-b border-[var(--border-subtle)] pb-4">
          <div>
            <h1 id={titleId} className="font-editorial text-xl font-semibold text-[var(--text-primary)]">
              {title}
            </h1>
            {subtitle ? (<p className="mt-1 text-xs text-[var(--text-secondary)]">{subtitle}</p>) : null}
          </div>
          <button type="button" onClick={onClose} aria-label={`Close ${title}`} className="min-h-10 min-w-10 inline-flex items-center justify-center rounded-md border border-[var(--border-subtle)] bg-[var(--bg-card-elevated)] text-[var(--text-secondary)] hover:text-[var(--text-primary)]">
            <X className="h-4 w-4" aria-hidden="true"/>
          </button>
        </div>
        <div className="mt-5">{children}</div>
      </div>
    </dialog>);
}
