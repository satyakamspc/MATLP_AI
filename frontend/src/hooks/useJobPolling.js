import { useEffect, useRef } from "react";
export function useJobPolling({ enabled, intervalMs = 1500, fetcher, isTerminal, onData, onError, }) {
    const fetcherRef = useRef(fetcher);
    const terminalRef = useRef(isTerminal);
    const onDataRef = useRef(onData);
    const onErrorRef = useRef(onError);
    fetcherRef.current = fetcher;
    terminalRef.current = isTerminal;
    onDataRef.current = onData;
    onErrorRef.current = onError;
    useEffect(() => {
        if (!enabled)
            return;
        let cancelled = false;
        let timerId;
        const tick = async () => {
            try {
                const result = await fetcherRef.current();
                if (cancelled)
                    return;
                onDataRef.current(result);
                if (!terminalRef.current(result)) {
                    timerId = window.setTimeout(tick, intervalMs);
                }
            }
            catch (err) {
                if (cancelled)
                    return;
                onErrorRef.current?.(err);
            }
        };
        timerId = window.setTimeout(tick, intervalMs);
        return () => {
            cancelled = true;
            if (timerId !== undefined)
                window.clearTimeout(timerId);
        };
    }, [enabled, intervalMs]);
}
