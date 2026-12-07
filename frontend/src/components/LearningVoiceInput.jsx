import { useEffect, useRef, useState } from "react";
import { Check, Mic, Square, Upload } from "lucide-react";
import { normalizeApiError } from "../api/client";
import { voiceService } from "../api/services";
import { useToast } from "../contexts/ToastContext";
import { normalizeRecordedBlobToUpload } from "../utils/audioWav";

export function LearningVoiceInput({ documentId, conversationId, learningMode, answerLanguage, onAnswered }) {
    const { notify } = useToast();
    const fileInputRef = useRef(null);
    const recorderRef = useRef(null);
    const streamRef = useRef(null);
    const chunksRef = useRef([]);
    const audioContextRef = useRef(null);
    const analyserRef = useRef(null);
    const meterFrameRef = useRef(null);
    const lastMeterUpdateRef = useRef(0);
    const [expanded, setExpanded] = useState(false);
    const [providers, setProviders] = useState([]);
    const [provider, setProvider] = useState("sarvam");
    const [providerConsent, setProviderConsent] = useState(false);
    const [approveSensitive, setApproveSensitive] = useState(false);
    const [recording, setRecording] = useState(false);
    const [busy, setBusy] = useState(false);
    const [transcription, setTranscription] = useState(null);
    const [transcriptText, setTranscriptText] = useState("");
    const [answered, setAnswered] = useState(false);
    const [waveform, setWaveform] = useState(() => Array(24).fill(0.08));

    const stopAudioMeter = (resetWaveform = true) => {
        if (meterFrameRef.current !== null) cancelAnimationFrame(meterFrameRef.current);
        meterFrameRef.current = null;
        analyserRef.current = null;
        const audioContext = audioContextRef.current;
        audioContextRef.current = null;
        if (audioContext && audioContext.state !== "closed") void audioContext.close();
        if (resetWaveform) setWaveform(Array(24).fill(0.08));
    };

    const startAudioMeter = async (stream) => {
        const AudioContextType = window.AudioContext || window.webkitAudioContext;
        if (!AudioContextType) return;
        try {
            const audioContext = new AudioContextType();
            const analyser = audioContext.createAnalyser();
            analyser.fftSize = 256;
            audioContext.createMediaStreamSource(stream).connect(analyser);
            await audioContext.resume?.();
            audioContextRef.current = audioContext;
            analyserRef.current = analyser;
            const samples = new Uint8Array(analyser.fftSize);
            const draw = (now = 0) => {
                if (!analyserRef.current) return;
                analyserRef.current.getByteTimeDomainData(samples);
                if (now - lastMeterUpdateRef.current >= 70) {
                    const groupSize = Math.floor(samples.length / 24);
                    const levels = Array.from({ length: 24 }, (_, group) => {
                        const start = group * groupSize;
                        let energy = 0;
                        for (let i = start; i < start + groupSize; i += 1) {
                            const centered = (samples[i] - 128) / 128;
                            energy += centered * centered;
                        }
                        return Math.min(1, Math.max(0.08, Math.sqrt(energy / groupSize) * 3.5));
                    });
                    setWaveform(levels);
                    lastMeterUpdateRef.current = now;
                }
                meterFrameRef.current = requestAnimationFrame(draw);
            };
            meterFrameRef.current = requestAnimationFrame(draw);
        }
        catch {
            // Keep the live listening state visible when waveform analysis is unavailable.
        }
    };

    useEffect(() => () => {
        stopAudioMeter(false);
        if (recorderRef.current?.state === "recording") {
            recorderRef.current.onstop = null;
            recorderRef.current.stop();
        }
        streamRef.current?.getTracks().forEach((track) => track.stop());
    }, []);

    const openPanel = async () => {
        setExpanded((value) => !value);
        if (providers.length) return;
        try {
            const data = await voiceService.languages();
            const configuredProviders = data.stt_providers || [];
            setProviders(configuredProviders);
            const preferred = configuredProviders.find((item) => item.provider_id === data.stt_provider && item.configured !== false)
                || configuredProviders.find((item) => item.configured !== false)
                || configuredProviders[0];
            setProvider(preferred?.provider_id || data.stt_provider || "sarvam");
        }
        catch (err) {
            notify("Could not load speech providers", { description: normalizeApiError(err).message, tone: "error", dedupKey: "assistant-voice-error" });
        }
    };

    const transcribe = async (blob, filename) => {
        if (!providerConsent) {
            notify("Speech provider consent required", { description: "Allow the selected speech provider to process this audio before recording or uploading.", tone: "warning", dedupKey: "assistant-voice-consent" });
            return;
        }
        setBusy(true);
        setAnswered(false);
        try {
            const form = new FormData();
            form.append("file", blob, filename);
            if (documentId) form.append("document_id", documentId);
            if (conversationId) form.append("conversation_id", conversationId);
            form.append("interaction_mode", "confirm_before_submit");
            form.append("action", "ask_question");
            form.append("learning_mode", learningMode || "explain");
            form.append("requested_language", "auto");
            form.append("preferred_response_language", answerLanguage || "en");
            form.append("stt_provider", provider);
            form.append("stt_mode", "transcribe");
            form.append("synthesize_audio", "false");
            form.append("allow_external_provider", "true");
            const result = await voiceService.interact(form);
            setTranscription(result.transcription);
            setTranscriptText(result.transcription?.effective_text || "");
            setApproveSensitive(false);
            notify("Audio transcribed", { description: "Review the transcript, then add it to this Learning AI conversation.", tone: "success", dedupKey: "assistant-voice-transcribed" });
        }
        catch (err) {
            notify("Transcription failed", { description: normalizeApiError(err).message, tone: "error", dedupKey: "assistant-voice-error" });
        }
        finally {
            setBusy(false);
        }
    };

    const handleFile = async (event) => {
        const file = event.target.files?.[0];
        event.target.value = "";
        if (file) await transcribe(file, file.name || "learning-question-audio");
    };

    const toggleRecording = async () => {
        if (recording && recorderRef.current) {
            recorderRef.current.stop();
            setRecording(false);
            return;
        }
        if (!providerConsent) {
            notify("Speech provider consent required", { description: "Allow the selected speech provider before using the microphone.", tone: "warning", dedupKey: "assistant-voice-consent" });
            return;
        }
        if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === "undefined") {
            notify("Microphone unavailable", { description: "Upload an audio file instead.", tone: "error", dedupKey: "assistant-voice-error" });
            return;
        }
        try {
            const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
            streamRef.current = stream;
            await startAudioMeter(stream);
            const recorder = new MediaRecorder(stream);
            recorderRef.current = recorder;
            chunksRef.current = [];
            recorder.ondataavailable = (event) => {
                if (event.data.size) chunksRef.current.push(event.data);
            };
            recorder.onstop = () => {
                stopAudioMeter();
                stream.getTracks().forEach((track) => track.stop());
                streamRef.current = null;
                const mime = recorder.mimeType || "audio/webm";
                const blob = new Blob(chunksRef.current, { type: mime });
                void (async () => {
                    try {
                        const normalized = await normalizeRecordedBlobToUpload(blob, mime);
                        await transcribe(normalized.blob, normalized.filename);
                    }
                    catch (err) {
                        notify("Could not prepare recording", { description: normalizeApiError(err).message, tone: "error", dedupKey: "assistant-voice-error" });
                    }
                })();
            };
            recorder.start();
            setRecording(true);
        }
        catch (err) {
            notify("Microphone unavailable", { description: err?.message || "Allow microphone access or upload an audio file.", tone: "error", dedupKey: "assistant-voice-error" });
        }
    };

    const askLearningAI = async () => {
        if (!transcription || !transcriptText.trim()) return;
        if (transcription.privacy?.requires_user_review && !approveSensitive) {
            notify("Transcript review required", { description: "Approve sending the detected sensitive content to Learning AI, or edit it out first.", tone: "warning", dedupKey: "assistant-voice-sensitive" });
            return;
        }
        setBusy(true);
        try {
            const confirmed = await voiceService.confirmTranscription(transcription.transcription_id, {
                corrected_text: transcriptText.trim(),
                approve_sensitive_transmission: approveSensitive,
            });
            const result = await voiceService.submitTranscription(confirmed.transcription_id, {
                document_id: documentId || undefined,
                conversation_id: conversationId || undefined,
                preferred_response_language: answerLanguage || "en",
                learning_mode: learningMode || "explain",
                synthesize_audio: false,
                approve_sensitive_transmission: approveSensitive,
            });
            setTranscription(result.transcription || confirmed);
            setTranscriptText(result.transcription?.effective_text || transcriptText.trim());
            setAnswered(true);
            await onAnswered?.(result);
            setExpanded(false);
            notify("Voice question added to this chat", { tone: "success", dedupKey: "assistant-voice-answered" });
        }
        catch (err) {
            notify("Could not ask Learning AI", { description: normalizeApiError(err).message, tone: "error", dedupKey: "assistant-voice-error" });
        }
        finally {
            setBusy(false);
        }
    };

    return (
        <section className="relative shrink-0">
            <button type="button" onClick={openPanel} aria-label="Ask by voice" title="Ask by voice" aria-expanded={expanded} className={`flex h-9 w-9 items-center justify-center rounded-md border text-[var(--text-secondary)] transition-colors hover:text-[var(--text-primary)] ${recording ? "border-[var(--status-danger)] bg-[var(--status-danger-bg)] text-[var(--status-danger)]" : "border-[var(--border-subtle)] bg-[var(--bg-card)]"}`}>
                <Mic className="h-4 w-4" aria-hidden="true"/>
            </button>
            {expanded ? (
                <div className="absolute bottom-full left-0 z-30 mb-2 max-h-[70dvh] w-[min(30rem,calc(100vw-2rem))] space-y-3 overflow-y-auto rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-card)] p-3 text-left shadow-xl">
                    <div className="flex items-center justify-between gap-2">
                        <p className="text-xs font-semibold text-[var(--text-primary)]">Ask by voice</p>
                        <button type="button" onClick={() => setExpanded(false)} className="rounded px-2 py-1 text-[11px] text-[var(--text-muted)] hover:text-[var(--text-primary)]">Close</button>
                    </div>
                    <div className="flex flex-wrap items-center gap-2">
                        <label htmlFor="learning-voice-provider" className="text-[11px] text-[var(--text-secondary)]">Speech provider</label>
                        <select id="learning-voice-provider" value={provider} onChange={(event) => setProvider(event.target.value)} className="min-h-8 rounded border border-[var(--border-subtle)] bg-[var(--bg-input)] px-2 text-xs text-[var(--text-primary)]">
                            {(providers.length ? providers : [{ provider_id: "sarvam", display_name: "Sarvam AI", configured: false }, { provider_id: "groq", display_name: "Groq Whisper", configured: false }]).map((item) => (
                                <option key={item.provider_id} value={item.provider_id} disabled={item.configured === false}>{item.display_name || item.provider_id}{item.configured === false ? " · unavailable" : ""}</option>
                            ))}
                        </select>
                        <label className="ml-auto flex items-start gap-2 text-[11px] text-[var(--text-secondary)]">
                            <input type="checkbox" checked={providerConsent} onChange={(event) => setProviderConsent(event.target.checked)} className="mt-0.5 accent-[var(--accent-primary)]"/>
                            Allow selected speech provider to process audio
                        </label>
                    </div>
                    <div className="flex flex-wrap gap-2">
                        <button type="button" onClick={() => void toggleRecording()} disabled={busy} className="inline-flex min-h-9 items-center gap-2 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-card-elevated)] px-3 text-xs font-semibold text-[var(--text-primary)] disabled:opacity-50">
                            {recording ? <Square className="h-3.5 w-3.5" aria-hidden="true"/> : <Mic className="h-3.5 w-3.5" aria-hidden="true"/>}
                            {recording ? "Stop recording" : "Record question"}
                        </button>
                        <button type="button" onClick={() => fileInputRef.current?.click()} disabled={busy} className="inline-flex min-h-9 items-center gap-2 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-card-elevated)] px-3 text-xs font-semibold text-[var(--text-primary)] disabled:opacity-50">
                            <Upload className="h-3.5 w-3.5" aria-hidden="true"/>Upload audio
                        </button>
                        <input ref={fileInputRef} type="file" accept="audio/wav,audio/mpeg,audio/mp4,audio/flac,audio/webm,.wav,.mp3,.m4a,.flac,.webm" onChange={(event) => void handleFile(event)} className="hidden" aria-label="Upload a voice question"/>
                        {busy ? <span className="self-center text-[11px] text-[var(--text-muted)]">Transcribing or sending to Learning AI…</span> : null}
                    </div>
                    {recording ? (
                        <div role="img" aria-label="Live microphone waveform. Learning AI is hearing you now." className="flex min-h-14 items-center gap-3 rounded-md border border-[var(--status-danger)]/40 bg-[var(--status-danger-bg)] px-3 py-2">
                            <span className="relative flex h-2.5 w-2.5 shrink-0">
                                <span className="absolute inline-flex h-full w-full animate-ping rounded-full bg-[var(--status-danger)] opacity-50"/>
                                <span className="relative inline-flex h-2.5 w-2.5 rounded-full bg-[var(--status-danger)]"/>
                            </span>
                            <span className="shrink-0 text-[11px] font-semibold text-[var(--status-danger)]">Listening</span>
                            <div className="flex h-9 min-w-0 flex-1 items-center justify-center gap-1" aria-hidden="true">
                                {waveform.map((level, index) => (
                                    <span key={index} className="w-1 rounded-full bg-[var(--status-danger)] transition-[height] duration-75" style={{ height: `${Math.max(4, level * 34)}px` }}/>
                                ))}
                            </div>
                            <span className="hidden text-[10px] text-[var(--text-secondary)] sm:inline">Speak now · stop when finished</span>
                        </div>
                    ) : null}
                    {transcription ? (
                        <div className="space-y-2 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-input)] p-3">
                            <div className="flex items-center justify-between gap-2">
                                <div>
                                    <p className="text-[11px] font-semibold text-[var(--text-primary)]">Here’s what I heard. Is this right?</p>
                                    <p className="mt-0.5 text-[10px] text-[var(--text-muted)]">Transcribed by {transcription.stt_provider}. Edit anything I misheard before sending.</p>
                                </div>
                                {answered ? <span className="inline-flex items-center gap-1 text-[10px] font-medium text-[var(--status-success)]"><Check className="h-3 w-3" aria-hidden="true"/>Sent to chat</span> : null}
                            </div>
                            <textarea aria-label="What I heard" rows={3} value={transcriptText} onChange={(event) => { setTranscriptText(event.target.value); setAnswered(false); }} className="w-full resize-y rounded border border-[var(--border-subtle)] bg-[var(--bg-card)] p-2.5 text-sm text-[var(--text-primary)]"/>
                            {transcription.privacy?.requires_user_review ? (
                                <label className="flex items-start gap-2 text-[11px] text-[var(--status-warning)]">
                                    <input type="checkbox" checked={approveSensitive} onChange={(event) => setApproveSensitive(event.target.checked)} className="mt-0.5 accent-[var(--accent-primary)]"/>
                                    I reviewed this transcript and approve sending its sensitive content to Learning AI.
                                </label>
                            ) : null}
                            <div className="flex flex-wrap items-center justify-between gap-2">
                                <p className="text-[10px] text-[var(--text-muted)]">Nothing is added to chat until you confirm by sending it.</p>
                                <button type="button" onClick={() => void askLearningAI()} disabled={busy || answered || !transcriptText.trim() || (transcription.privacy?.requires_user_review && !approveSensitive)} className="cobalt-cta min-h-9 rounded-md px-3 text-xs font-semibold disabled:opacity-50">Send to chat</button>
                            </div>
                        </div>
                    ) : null}
                </div>
            ) : null}
        </section>
    );
}
