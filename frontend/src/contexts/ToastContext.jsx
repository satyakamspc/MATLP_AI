import React, { createContext, useCallback, useContext, useEffect, useRef, useState } from "react";
import { AlertCircle, AlertTriangle, CheckCircle2, Info, X } from "lucide-react";

const ToastContext = createContext(null);

const TONE_STYLES = {
    success: {
        border: "var(--status-success)",
        bg: "var(--bg-card)",
        accentBg: "var(--status-success-bg)",
        color: "var(--status-success)",
        Icon: CheckCircle2,
    },
    warning: {
        border: "var(--status-warning)",
        bg: "var(--bg-card)",
        accentBg: "var(--status-warning-bg)",
        color: "var(--status-warning)",
        Icon: AlertTriangle,
    },
    error: {
        border: "var(--status-danger)",
        bg: "var(--bg-card)",
        accentBg: "var(--status-danger-bg)",
        color: "var(--status-danger)",
        Icon: AlertCircle,
    },
    info: {
        border: "var(--accent-primary)",
        bg: "var(--bg-card)",
        accentBg: "var(--accent-tint)",
        color: "var(--accent-primary)",
        Icon: Info,
    },
};

export function ToastProvider({ children }) {
    const [alerts, setAlerts] = useState([]);
    const timersRef = useRef(new Map());

    const clearTimer = useCallback((id) => {
        const existing = timersRef.current.get(id);
        if (existing) {
            window.clearTimeout(existing);
            timersRef.current.delete(id);
        }
    }, []);

    const dismiss = useCallback((id) => {
        clearTimer(id);
        setAlerts((prev) => prev.filter((item) => item.id !== id));
    }, [clearTimer]);

    const dismissByKey = useCallback((dedupKey) => {
        if (!dedupKey)
            return;
        setAlerts((prev) => {
            const matches = prev.filter((item) => item.dedupKey === dedupKey);
            matches.forEach((m) => clearTimer(m.id));
            return matches.length > 0 ? prev.filter((item) => item.dedupKey !== dedupKey) : prev;
        });
    }, [clearTimer]);

    const clearAll = useCallback(() => {
        timersRef.current.forEach((t) => window.clearTimeout(t));
        timersRef.current.clear();
        setAlerts([]);
    }, []);

    useEffect(() => () => {
        timersRef.current.forEach((t) => window.clearTimeout(t));
        timersRef.current.clear();
    }, []);

    const notify = useCallback((title, options = {}) => {
        const tone = options?.tone ?? "success";
        const dedupKey = options?.dedupKey || null;
        const keepVisible = options?.persistent ?? (tone === "error" || tone === "warning");
        const durationMs = options?.durationMs ?? (tone === "info" ? 6000 : 4500);
        const generatedId = `alert_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`;

        let targetId = generatedId;
        setAlerts((prev) => {
            const nextItem = {
                id: generatedId,
                dedupKey,
                title,
                description: options?.description,
                tone,
                testId: options?.testId,
                dismissLabel: options?.dismissLabel,
                action: options?.action,
                priority: options?.priority ?? 0,
            };
            let nextList;
            if (dedupKey) {
                const idx = prev.findIndex((item) => item.dedupKey === dedupKey);
                if (idx !== -1) {
                    targetId = prev[idx].id;
                    clearTimer(targetId);
                    const updated = [...prev];
                    updated[idx] = { ...nextItem, id: targetId };
                    nextList = updated;
                }
                else {
                    const trimmed = prev.length >= 4 ? prev.slice(-3) : prev;
                    nextList = [...trimmed, nextItem];
                }
            }
            else {
                const trimmed = prev.length >= 4 ? prev.slice(-3) : prev;
                nextList = [...trimmed, nextItem];
            }
            if (nextList.some((item) => item.priority !== 0)) {
                nextList = [...nextList].sort((a, b) => (a.priority ?? 0) - (b.priority ?? 0));
            }
            return nextList;
        });

        if (!keepVisible) {
            const t = window.setTimeout(() => {
                dismiss(targetId);
            }, durationMs);
            timersRef.current.set(targetId, t);
        }
        return targetId;
    }, [clearTimer, dismiss]);

    return (
        <ToastContext.Provider value={{ notify, dismiss, dismissByKey, clearAll }}>
            {children}
            <div
                data-testid="global-alert-overlay"
                aria-live="polite"
                aria-atomic="false"
                className="pointer-events-none fixed top-16 right-3 left-3 z-50 flex max-h-[calc(100dvh-5rem)] flex-col gap-2.5 overflow-y-auto sm:left-auto sm:right-5 sm:top-[4.5rem] sm:w-full sm:max-w-md"
            >
                {alerts.map((alert) => {
                    const style = TONE_STYLES[alert.tone] || TONE_STYLES.info;
                    const Icon = style.Icon;
                    const closeLabel =
                        alert.dismissLabel ||
                        (alert.tone === "warning" ? `Dismiss warning: ${alert.title}` : `Dismiss ${alert.title}`);
                    return (
                        <div
                            key={alert.id}
                            data-testid={alert.testId}
                            role={alert.tone === "error" || alert.tone === "warning" ? "alert" : "status"}
                            style={{
                                borderColor: style.border,
                                backgroundColor: style.bg,
                            }}
                            className="pointer-events-auto flex items-start gap-3 rounded-lg border border-l-4 p-3.5 shadow-xl"
                        >
                            <div
                                className="mt-0.5 flex h-7 w-7 shrink-0 items-center justify-center rounded-md"
                                style={{ backgroundColor: style.accentBg, color: style.color }}
                            >
                                <Icon className="h-4 w-4" aria-hidden="true"/>
                            </div>
                            <div className="min-w-0 flex-1">
                                <p className="text-xs font-semibold sm:text-sm" style={{ color: style.color }}>
                                    {alert.title}
                                </p>
                                {alert.description ? (
                                    <p className="mt-1 whitespace-pre-line text-xs leading-relaxed text-[var(--text-secondary)]">
                                        {alert.description}
                                    </p>
                                ) : null}
                                {alert.action?.label && typeof alert.action?.onClick === "function" ? (
                                    <div className="mt-2">
                                        <button
                                            type="button"
                                            onClick={() => {
                                                alert.action.onClick();
                                                dismiss(alert.id);
                                            }}
                                            className="rounded-md border border-[var(--border-accent)] bg-[var(--bg-card-elevated)] px-2.5 py-1 text-[11px] font-semibold text-[var(--text-primary)] hover:bg-[var(--bg-card-hover)]"
                                        >
                                            {alert.action.label}
                                        </button>
                                    </div>
                                ) : null}
                            </div>
                            <button
                                type="button"
                                onClick={() => dismiss(alert.id)}
                                className="inline-flex h-8 w-8 shrink-0 items-center justify-center rounded-md text-[var(--text-muted)] transition-colors hover:bg-[var(--bg-card-elevated)] hover:text-[var(--text-primary)] focus-visible:outline-2 focus-visible:outline-[var(--accent-primary)]"
                                aria-label={closeLabel}
                                title={closeLabel}
                            >
                                <X className="h-4 w-4" aria-hidden="true"/>
                            </button>
                        </div>
                    );
                })}
            </div>
        </ToastContext.Provider>
    );
}

export function useToast() {
    const ctx = useContext(ToastContext);
    if (!ctx) {
        throw new Error("useToast must be used inside ToastProvider");
    }
    return ctx;
}
