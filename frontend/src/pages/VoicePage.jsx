import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
    AlertTriangle,
    Check,
    Info,
    Languages,
    Mic,
    Pause,
    Play,
    RefreshCw,
    RotateCcw,
    Save,
    Send,
    ShieldCheck,
    Square,
    Trash2,
    Upload,
    Volume2,
    VolumeX,
} from "lucide-react";
import { normalizeApiError } from "../api/client";
import { documentService, voiceService } from "../api/services";
import { LoadingState } from "../components/FeedbackPrimitives";
import { StatusBadge } from "../components/StatusBadge";
import { useAuth } from "../contexts/AuthContext";
import { useToast } from "../contexts/ToastContext";
import { normalizeRecordedBlobToUpload } from "../utils/audioWav";
import { formatTranslationProviderLabel, getTranslationFallbackNotice } from "../utils/translationProvider";

const DEFAULT_STT_PROVIDERS = [
    {
        provider_id: "sarvam",
        display_name: "Sarvam AI",
        role: "primary",
        model_id: "saaras:v4",
        configured: false,
        supported_languages: ["en", "hi", "or", "bn", "as", "mr", "gu", "ta", "te", "kn", "ml", "pa"],
        supported_modes: ["transcribe", "translate", "verbatim", "translit", "codemix"],
    },
    {
        provider_id: "groq",
        display_name: "Groq Whisper",
        role: "fallback",
        model_id: "whisper-large-v3",
        configured: false,
        supported_languages: ["en", "hi", "or", "bn", "as", "mr", "gu", "ta", "te", "kn", "ml", "pa", "es", "fr", "de", "ja"],
        supported_modes: ["transcribe", "translate"],
    },
];

const DEFAULT_TTS_PROVIDERS = [
    {
        provider_id: "sarvam",
        display_name: "Sarvam Bulbul",
        role: "primary",
        model_id: "bulbul:v4-flash",
        configured: false,
        supported_languages: ["en", "hi", "or", "bn", "ta", "te", "kn", "ml", "mr", "gu", "pa"],
    },
    {
        provider_id: "elevenlabs",
        display_name: "ElevenLabs",
        role: "fallback",
        model_id: "eleven_v4",
        configured: false,
        supported_languages: ["en", "hi", "or", "bn", "as", "mr", "gu", "ta", "te", "kn", "ml", "pa", "es", "fr", "de", "ja"],
    },
];

function normalizeLanguageCapability(entry) {
    const code = entry?.language_code ?? entry?.code ?? "";
    const name = entry?.language_name ?? entry?.name ?? code;
    const sttStatus = entry?.stt_support_status ?? (entry?.stt_supported ? "supported" : "unsupported");
    const ttsStatus = entry?.tts_support_status ?? (entry?.tts_supported ? "available" : "unavailable");
    const sttSupported =
        typeof entry?.stt_supported === "boolean"
            ? entry.stt_supported
            : !String(sttStatus).includes("uninstalled") && !String(sttStatus).includes("unsupported");
    const ttsSupported =
        typeof entry?.tts_supported === "boolean"
            ? entry.tts_supported
            : String(ttsStatus) === "available";
    return {
        code,
        name,
        nativeName: entry?.native_name ?? name,
        sttStatus,
        ttsStatus,
        sttSupported,
        ttsSupported,
        availableVoices: Array.isArray(entry?.available_voices) ? entry.available_voices : [],
        limitations: Array.isArray(entry?.known_limitations)
            ? entry.known_limitations
            : Array.isArray(entry?.limitations)
                ? entry.limitations
                : [],
    };
}

function isGraniteUnavailableError(apiError) {
    const code = String(apiError?.code || "").toLowerCase();
    const msg = String(apiError?.message || "").toLowerCase();
    const status = Number(apiError?.status || 0);
    return (
        status === 503 ||
        status === 502 ||
        code.includes("watsonx") ||
        code.includes("granite") ||
        code.includes("inference") ||
        code.includes("model_not_configured") ||
        msg.includes("watsonx") ||
        msg.includes("granite") ||
        msg.includes("quota") ||
        msg.includes("api key")
    );
}

export function VoicePage() {
    const { user, sessionRevision } = useAuth();
    const { notify, dismissByKey } = useToast();
    const defaultLang = typeof user?.preferences?.target_language === "string"
        ? user.preferences.target_language
        : "en";

    const [loading, setLoading] = useState(true);

    const [docs, setDocs] = useState([]);
    const [languages, setLanguages] = useState([]);
    const [providerMeta, setProviderMeta] = useState(null);
    const [sttProviders, setSttProviders] = useState(DEFAULT_STT_PROVIDERS);
    const [ttsProviders, setTtsProviders] = useState(DEFAULT_TTS_PROVIDERS);

    const [selectedSttProvider, setSelectedSttProvider] = useState("sarvam");
    const [selectedSttMode, setSelectedSttMode] = useState("transcribe");
    const [selectedTtsProvider, setSelectedTtsProvider] = useState("sarvam");
    const [voices, setVoices] = useState([]);
    const [ttsQuota, setTtsQuota] = useState(null);

    const [selectedDocId, setSelectedDocId] = useState("");
    const [sourceAudioLang, setSourceAudioLang] = useState("auto");
    const [targetLang, setTargetLang] = useState(defaultLang);
    const [selectedVoiceId, setSelectedVoiceId] = useState("");
    const [speechRate, setSpeechRate] = useState(1.0);
    const [externalProviderConsent, setExternalProviderConsent] = useState(true);

    const [recording, setRecording] = useState(false);
    const recorderRef = useRef(null);
    const chunksRef = useRef([]);
    const lastUploadedAudioRef = useRef(null);

    const [activeTranscript, setActiveTranscript] = useState(null);
    const [transcriptText, setTranscriptText] = useState("");
    const [approveSensitive, setApproveSensitive] = useState(false);
    const [translationResult, setTranslationResult] = useState(null);
    const [interactionResult, setInteractionResult] = useState(null);
    const [lastTtsMeta, setLastTtsMeta] = useState(null);

    const [audioPlaybackUrl, setAudioPlaybackUrl] = useState(null);
    const [playingAudioId, setPlayingAudioId] = useState(null);
    const [playbackState, setPlaybackState] = useState("idle");
    const audioPlayerRef = useRef(null);

    const [ttsInput, setTtsInput] = useState("");
    const [transcriptions, setTranscriptions] = useState([]);
    const [audioAssets, setAudioAssets] = useState([]);
    const [busy, setBusy] = useState(false);

    const loadVoicesForProvider = useCallback(async (providerId) => {
        try {
            const vRes = await voiceService.voices(undefined, providerId);
            setVoices(vRes.voices || []);
            setTtsQuota(vRes.quota || null);
        }
        catch {
            setVoices([]);
        }
    }, []);

    const loadVoiceData = useCallback(async () => {
        setLoading(true);
        dismissByKey("voice-error");
        try {
            const [docsRes, langsRes, txRes, audRes] = await Promise.all([
                documentService.list(50, 0),
                voiceService.languages(),
                voiceService.listTranscriptions(),
                voiceService.listAudio(),
            ]);
            const normalizedLangs = (langsRes.languages || []).map(normalizeLanguageCapability);
            setDocs(docsRes.documents || []);
            setLanguages(normalizedLangs);
            const serverSttList = Array.isArray(langsRes.stt_providers) && langsRes.stt_providers.length > 0
                ? langsRes.stt_providers
                : DEFAULT_STT_PROVIDERS;
            const serverTtsList = Array.isArray(langsRes.tts_providers) && langsRes.tts_providers.length > 0
                ? langsRes.tts_providers
                : DEFAULT_TTS_PROVIDERS;
            setSttProviders(serverSttList);
            setTtsProviders(serverTtsList);

            setProviderMeta({
                sttProvider: langsRes.stt_provider || "sarvam",
                sttModel: langsRes.stt_model || "saaras:v4",
                sttAvailable: Boolean(langsRes.stt_available),
                ttsProvider: langsRes.tts_provider || "sarvam",
                ttsAvailable: Boolean(langsRes.tts_available),
                audioRetentionEnabled: langsRes.audio_retention_enabled ?? true,
                graniteConfigured: Boolean(langsRes.granite_configured),
            });

            setTranscriptions(txRes.transcriptions || []);
            setAudioAssets(audRes.audio_assets || []);
            if ((docsRes.documents || []).length > 0 && !selectedDocId) {
                setSelectedDocId(docsRes.documents[0].document_id);
            }
            if (normalizedLangs.length > 0 && !normalizedLangs.some((l) => l.code === targetLang)) {
                setTargetLang(normalizedLangs[0].code);
            }
        }
        catch (err) {
            notify("Failed to load voice workspace", {
                description: normalizeApiError(err).message,
                tone: "error",
                dedupKey: "voice-error",
                action: { label: "Retry", onClick: () => void loadVoiceData() },
            });
        }
        finally {
            setLoading(false);
        }
    }, [dismissByKey, notify, selectedDocId, targetLang]);

    useEffect(() => {
        void loadVoiceData();
    }, [loadVoiceData, sessionRevision]);

    useEffect(() => {
        void loadVoicesForProvider(selectedTtsProvider);
    }, [loadVoicesForProvider, selectedTtsProvider]);

    useEffect(() => {
        return () => {
            if (audioPlaybackUrl)
                URL.revokeObjectURL(audioPlaybackUrl);
        };
    }, [audioPlaybackUrl]);

    const selectedSttInfo = useMemo(
        () => sttProviders.find((p) => p.provider_id === selectedSttProvider) || sttProviders[0],
        [sttProviders, selectedSttProvider],
    );
    const selectedTtsInfo = useMemo(
        () => ttsProviders.find((p) => p.provider_id === selectedTtsProvider) || ttsProviders[0],
        [ttsProviders, selectedTtsProvider],
    );

    const allowedSttModes = useMemo(() => {
        if (selectedSttInfo?.supported_modes?.length)
            return selectedSttInfo.supported_modes;
        return selectedSttProvider === "groq"
            ? ["transcribe", "translate"]
            : ["transcribe", "translate", "verbatim", "translit", "codemix"];
    }, [selectedSttInfo, selectedSttProvider]);

    useEffect(() => {
        if (!allowedSttModes.includes(selectedSttMode)) {
            setSelectedSttMode("transcribe");
        }
    }, [allowedSttModes, selectedSttMode]);

    const voicesForTargetLang = useMemo(() => {
        const providerVoices = voices.filter(
            (v) => !v.provider || v.provider.toLowerCase() === selectedTtsProvider.toLowerCase(),
        );
        if (selectedTtsProvider === "elevenlabs") {
            return providerVoices;
        }
        const matched = providerVoices.filter(
            (v) => !v.language_code || String(v.language_code).toLowerCase() === String(targetLang).toLowerCase(),
        );
        return matched.length > 0 ? matched : providerVoices;
    }, [voices, selectedTtsProvider, targetLang]);

    useEffect(() => {
        if (!selectedVoiceId)
            return;
        if (!voicesForTargetLang.some((v) => v.voice_id === selectedVoiceId)) {
            setSelectedVoiceId("");
        }
    }, [voicesForTargetLang, selectedVoiceId]);

    const targetLangCap = useMemo(
        () => languages.find((l) => l.code === targetLang) ?? null,
        [languages, targetLang],
    );

    const loadAudioIntoPlayer = async (audioId, ttsResponse = null) => {
        if (!audioId)
            return;
        try {
            const url = await voiceService.fetchAudioBlobUrl(audioId);
            setAudioPlaybackUrl((prev) => {
                if (prev)
                    URL.revokeObjectURL(prev);
                return url;
            });
            setPlayingAudioId(audioId);
            setPlaybackState("ready");
            if (ttsResponse)
                setLastTtsMeta(ttsResponse);
        }
        catch (err) {
            const msg = normalizeApiError(err).message;
            notify("Unable to load audio for playback", {
                description: msg,
                tone: "error",
                dedupKey: "voice-error",
            });
        }
    };

    const attachPlaybackFromTts = async (tts) => {
        if (tts)
            setLastTtsMeta(tts);
        if (!tts?.audio?.audio_id)
            return;
        await loadAudioIntoPlayer(tts.audio.audio_id, tts);
    };

    const processAudioFile = async (blob, filename, overrideSttProvider = null) => {
        if (!externalProviderConsent) {
            notify("Consent required", {
                description: "Confirm external speech API selection before uploading or transcribing audio.",
                tone: "warning",
                dedupKey: "voice-consent",
            });
            return;
        }
        const activeStt = overrideSttProvider || selectedSttProvider;
        lastUploadedAudioRef.current = { blob, filename };
        setBusy(true);
        dismissByKey("voice-error");
        dismissByKey("voice-stt-fallback");
        try {
            const form = new FormData();
            form.append("file", blob, filename);
            if (selectedDocId)
                form.append("document_id", selectedDocId);
            form.append("interaction_mode", "confirm_before_submit");
            form.append("requested_language", sourceAudioLang);
            form.append("preferred_response_language", targetLang);
            form.append("stt_provider", activeStt);
            form.append("stt_mode", selectedSttMode);
            form.append("tts_provider", selectedTtsProvider);
            form.append("speech_rate", String(speechRate));
            if (selectedVoiceId)
                form.append("voice_id", selectedVoiceId);
            form.append("allow_external_provider", String(externalProviderConsent));

            const res = await voiceService.interact(form);
            setInteractionResult(res);
            setActiveTranscript(res.transcription);
            setTranscriptText(res.transcription.effective_text);
            setTranslationResult(null);
            setApproveSensitive(false);
            if (overrideSttProvider)
                setSelectedSttProvider(overrideSttProvider);
            await loadVoiceData();
            if (res.transcription?.fallback_triggered) {
                notify(`Automatically switched STT to ${res.transcription.stt_provider}`, {
                    description: res.transcription.fallback_reason || undefined,
                    tone: "warning",
                    dedupKey: "voice-stt-fallback",
                });
            }
            else {
                notify(`Audio transcribed via ${res.transcription.stt_provider}`, { tone: "success" });
            }
        }
        catch (err) {
            const apiErr = normalizeApiError(err);
            const details = apiErr.details || {};
            if (details.can_offer_alternative && details.alternative_provider) {
                const altProv = details.alternative_provider;
                notify(`${activeStt.toUpperCase()} STT failed due to a temporary outage or timeout.`, {
                    description: `You can explicitly retry the same recording with ${altProv.toUpperCase()}.`,
                    tone: "warning",
                    dedupKey: "voice-stt-fallback",
                    action: lastUploadedAudioRef.current
                        ? {
                            label: `Retry STT with ${altProv}`,
                            onClick: () => void processAudioFile(lastUploadedAudioRef.current.blob, lastUploadedAudioRef.current.filename, altProv),
                        }
                        : undefined,
                });
            }
            else {
                notify("Transcription notice", { description: apiErr.message, tone: "error", dedupKey: "voice-error" });
            }
        }
        finally {
            setBusy(false);
        }
    };

    const toggleRecording = async () => {
        if (recording && recorderRef.current) {
            recorderRef.current.stop();
            setRecording(false);
            return;
        }
        if (!externalProviderConsent) {
            notify("Consent required", {
                description: "Confirm external speech API selection before accessing the microphone.",
                tone: "warning",
                dedupKey: "voice-consent",
            });
            return;
        }
        if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === "undefined") {
            notify("Microphone unavailable", {
                description: "Browser microphone capture is unavailable. Upload a WAV, MP3, M4A, FLAC, or WebM file instead.",
                tone: "error",
                dedupKey: "voice-error",
            });
            return;
        }
        dismissByKey("voice-error");
        try {
            const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
            const recorder = new MediaRecorder(stream);
            chunksRef.current = [];
            recorder.ondataavailable = (ev) => {
                if (ev.data.size > 0)
                    chunksRef.current.push(ev.data);
            };
            recorder.onstop = () => {
                stream.getTracks().forEach((t) => t.stop());
                const rawMime = recorder.mimeType || "audio/webm";
                const rawBlob = new Blob(chunksRef.current, { type: rawMime });
                void (async () => {
                    const normalized = await normalizeRecordedBlobToUpload(rawBlob, rawMime);
                    await processAudioFile(normalized.blob, normalized.filename);
                })();
            };
            recorder.start();
            recorderRef.current = recorder;
            setRecording(true);
        }
        catch (err) {
            const name = err?.name || "";
            if (name === "NotAllowedError" || name === "PermissionDeniedError") {
                notify("Microphone permission was denied", {
                    description: "Allow microphone access in browser settings or upload an audio file.",
                    tone: "error",
                    dedupKey: "voice-error",
                });
            }
            else if (name === "NotFoundError" || name === "DevicesNotFoundError") {
                notify("No microphone detected", {
                    description: "Connect a microphone or upload an audio file.",
                    tone: "error",
                    dedupKey: "voice-error",
                });
            }
            else {
                notify("Microphone unavailable", {
                    description: "Microphone access denied or unavailable.",
                    tone: "error",
                    dedupKey: "voice-error",
                });
            }
        }
    };

    const handleSaveCorrection = async (applyMask = false) => {
        if (!activeTranscript || !transcriptText.trim())
            return;
        setBusy(true);
        dismissByKey("voice-error");
        try {
            const updated = await voiceService.editTranscription(activeTranscript.transcription_id, {
                corrected_text: transcriptText.trim(),
                corrected_language: sourceAudioLang !== "auto" ? sourceAudioLang : activeTranscript.transcription_language,
                apply_privacy_masking: applyMask,
                edit_note: applyMask ? "Masked sensitive entities" : "Manual transcript edit before translation",
            });
            setActiveTranscript(updated);
            setTranscriptText(updated.effective_text);
            await loadVoiceData();
            notify(applyMask ? "Sensitive entities masked" : "Transcript edit saved", { tone: "success" });
        }
        catch (err) {
            const msg = normalizeApiError(err).message;
            notify("Failed to save correction", { description: msg, tone: "error", dedupKey: "voice-error" });
        }
        finally {
            setBusy(false);
        }
    };

    const handleConfirmTranscriptOnly = async () => {
        if (!activeTranscript || !transcriptText.trim())
            return;
        setBusy(true);
        dismissByKey("voice-error");
        try {
            const confirmed = await voiceService.confirmTranscription(activeTranscript.transcription_id, {
                corrected_text: transcriptText.trim(),
                approve_sensitive_transmission: approveSensitive,
            });
            setActiveTranscript(confirmed);
            setTranscriptText(confirmed.effective_text);
            await loadVoiceData();
            notify("Transcript confirmed", { tone: "success" });
        }
        catch (err) {
            const msg = normalizeApiError(err).message;
            notify("Confirmation failed", { description: msg, tone: "error", dedupKey: "voice-error" });
        }
        finally {
            setBusy(false);
        }
    };

    const handleTranslateConfirmedTranscript = async () => {
        if (!activeTranscript || !transcriptText.trim())
            return;
        setBusy(true);
        dismissByKey("voice-error");
        dismissByKey("voice-granite-notice");
        try {
            const res = await voiceService.translateTranscription(activeTranscript.transcription_id, {
                target_language: targetLang,
                source_language: sourceAudioLang !== "auto" ? sourceAudioLang : activeTranscript.transcription_language,
                corrected_text: transcriptText.trim(),
                approve_sensitive_transmission: approveSensitive,
            });
            setActiveTranscript(res.transcription);
            setTranslationResult(res);
            await loadVoiceData();
            if (res.fallback_triggered) {
                const fbMsg = getTranslationFallbackNotice(res);
                notify(fbMsg || "IBM quota exhausted. Automatically switched to Sarvam AI.", {
                    description: `Translated into ${res.target_language} using Sarvam AI.`,
                    tone: "warning",
                    dedupKey: "voice-granite-notice",
                });
            }
            else {
                notify(`Translated into ${res.target_language}`, { tone: "success" });
            }
        }
        catch (err) {
            const apiErr = normalizeApiError(err);
            if (isGraniteUnavailableError(apiErr)) {
                notify("IBM Granite Unavailable", {
                    description: "IBM Granite translation is unavailable (credentials missing or quota exhausted). Your transcript remains saved for editing and TTS synthesis.",
                    tone: "warning",
                    dedupKey: "voice-granite-notice",
                });
            }
            else {
                notify("Translation failed", { description: apiErr.message, tone: "error", dedupKey: "voice-error" });
            }
        }
        finally {
            setBusy(false);
        }
    };

    const handleSpeakText = async (textToSpeak, langCode, overrideTtsProvider = null) => {
        const cleaned = String(textToSpeak || "").trim();
        if (!cleaned)
            return;
        if (!externalProviderConsent) {
            notify("Consent required", {
                description: "Confirm external speech API selection before synthesizing speech.",
                tone: "warning",
                dedupKey: "voice-consent",
            });
            return;
        }
        const activeTts = overrideTtsProvider || selectedTtsProvider;
        setBusy(true);
        dismissByKey("voice-error");
        dismissByKey("voice-tts-fallback");
        try {
            const res = await voiceService.synthesize({
                text: cleaned,
                language: langCode || targetLang,
                tts_provider: activeTts,
                voice_id: overrideTtsProvider ? undefined : (selectedVoiceId || undefined),
                speech_rate: speechRate,
                allow_external_provider: externalProviderConsent,
            });
            if (overrideTtsProvider)
                setSelectedTtsProvider(overrideTtsProvider);
            await attachPlaybackFromTts(res);
            await loadVoiceData();
            if (res?.fallback_triggered) {
                notify(`Speech generated via ${res.provider} (Fallback)`, {
                    description: res.fallback_reason || undefined,
                    tone: "warning",
                    dedupKey: "voice-tts-fallback",
                });
            }
            else {
                notify(`Speech generated via ${res.provider}`, { tone: "success" });
            }
        }
        catch (err) {
            const apiErr = normalizeApiError(err);
            const details = apiErr.details || {};
            if (details.can_offer_alternative && details.alternative_provider) {
                const altProv = details.alternative_provider;
                notify(`${activeTts.toUpperCase()} TTS failed due to a temporary outage or timeout.`, {
                    description: `Retry synthesis using ${altProv.toUpperCase()}?`,
                    tone: "warning",
                    dedupKey: "voice-tts-fallback",
                    action: {
                        label: `Retry TTS with ${altProv}`,
                        onClick: () => void handleSpeakText(cleaned, langCode || targetLang, altProv),
                    },
                });
            }
            else {
                notify("TTS synthesis failed", { description: apiErr.message, tone: "error", dedupKey: "voice-error" });
            }
        }
        finally {
            setBusy(false);
        }
    };

    const handleSynthesizeCustom = async (e) => {
        e.preventDefault();
        await handleSpeakText(ttsInput, targetLang);
    };

    const handleTranscribeStoredAudio = async (audioId) => {
        if (!externalProviderConsent) {
            notify("Consent required", {
                description: "Confirm external speech API selection before transcribing stored audio.",
                tone: "warning",
                dedupKey: "voice-consent",
            });
            return;
        }
        setBusy(true);
        dismissByKey("voice-error");
        dismissByKey("voice-stt-fallback");
        try {
            const res = await voiceService.transcribe({
                audio_id: audioId,
                document_id: selectedDocId || undefined,
                requested_language: sourceAudioLang,
                preferred_response_language: targetLang,
                confirm_before_submit: true,
                stt_provider: selectedSttProvider,
                stt_mode: selectedSttMode,
                allow_external_provider: externalProviderConsent,
            });
            setActiveTranscript(res);
            setTranscriptText(res.effective_text);
            setTranslationResult(null);
            await loadVoiceData();
            notify(`Transcribed via ${res.stt_provider}`, { tone: "success" });
        }
        catch (err) {
            const apiErr = normalizeApiError(err);
            notify("Transcription failed", { description: apiErr.message, tone: "error", dedupKey: "voice-error" });
        }
        finally {
            setBusy(false);
        }
    };

    const handleConfirmAndSubmit = async () => {
        if (!activeTranscript)
            return;
        setBusy(true);
        dismissByKey("voice-error");
        dismissByKey("voice-granite-notice");
        try {
            const confirmed = await voiceService.confirmTranscription(activeTranscript.transcription_id, {
                corrected_text: transcriptText.trim(),
                approve_sensitive_transmission: approveSensitive,
            });
            setActiveTranscript(confirmed);
            const submitted = await voiceService.submitTranscription(confirmed.transcription_id, {
                document_id: selectedDocId || undefined,
                preferred_response_language: targetLang,
                synthesize_audio: true,
                tts_provider: selectedTtsProvider,
                voice_id: selectedVoiceId || undefined,
                speech_rate: speechRate,
                approve_sensitive_transmission: approveSensitive,
                allow_external_provider: externalProviderConsent,
            });
            setInteractionResult(submitted);
            await attachPlaybackFromTts(submitted.tts);
            await loadVoiceData();
            notify("Voice question answered", { tone: "success" });
        }
        catch (err) {
            const apiErr = normalizeApiError(err);
            if (isGraniteUnavailableError(apiErr)) {
                notify("IBM Granite Unavailable", {
                    description: "Your speech was recorded and transcribed, but generating a Learning Assistant answer requires IBM Granite credentials or quota.",
                    tone: "warning",
                    dedupKey: "voice-granite-notice",
                });
            }
            else {
                notify("Voice submission failed", { description: apiErr.message, tone: "error", dedupKey: "voice-error" });
            }
        }
        finally {
            setBusy(false);
        }
    };

    const playPlayback = () => {
        const el = audioPlayerRef.current;
        if (!el)
            return;
        void el.play().catch((err) => {
            notify("Playback failed", {
                description: `Browser audio playback failed: ${err?.message || "unsupported stream"}`,
                tone: "error",
                dedupKey: "voice-error",
            });
        });
    };
    const pausePlayback = () => {
        audioPlayerRef.current?.pause();
    };
    const stopPlayback = () => {
        const el = audioPlayerRef.current;
        if (!el)
            return;
        el.pause();
        el.currentTime = 0;
        setPlaybackState("stopped");
    };
    const replayPlayback = () => {
        const el = audioPlayerRef.current;
        if (!el)
            return;
        el.currentTime = 0;
        void el.play().catch(() => { });
    };

    if (loading)
        return <LoadingState label="Loading multilingual voice studio..."/>;

    const sttUnsupportedForSource =
        sourceAudioLang !== "auto" &&
        selectedSttInfo?.supported_languages?.length > 0 &&
        !selectedSttInfo.supported_languages.includes(sourceAudioLang);
    const ttsUnsupportedForTarget =
        selectedTtsInfo?.supported_languages?.length > 0 &&
        !selectedTtsInfo.supported_languages.includes(targetLang);

    return (<div className="space-y-5">
      <div>
        <h1 className="font-editorial text-2xl font-semibold text-[var(--text-primary)] sm:text-3xl">
          Multilingual Voice Studio
        </h1>
        <p className="text-xs text-[var(--text-secondary)]">
          Separate Speech-to-Text (Sarvam / Groq), Text Translation, and Text-to-Speech (Sarvam Bulbul / ElevenLabs) with controlled fallback
        </p>
      </div>

      <div className="grid gap-5 xl:grid-cols-12">
        {/* Left: Capture + Provider Selectors + Language + Direct TTS */}
        <section className="obsidian-card space-y-4 p-5 xl:col-span-5">
          <h2 className="text-base font-semibold text-[var(--text-primary)]">1. Speech Providers &amp; Capture</h2>

          <div className="rounded-md border border-[var(--border-subtle)] bg-[var(--bg-input)] p-3 text-xs">
            <label className="flex cursor-pointer items-start gap-2.5 text-[var(--text-primary)]">
              <input type="checkbox" checked={externalProviderConsent} onChange={(e) => setExternalProviderConsent(e.target.checked)} className="mt-0.5 accent-[var(--accent-primary)]"/>
              <span>
                <span className="font-semibold">Confirm selected cloud voice provider usage</span>
                <span className="mt-0.5 block text-[11px] text-[var(--text-secondary)]">
                  No unconfigured provider or automatic paid cross-provider retry will run without your explicit selection.
                </span>
              </span>
            </label>
          </div>

          <div className="space-y-3">
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
              <div>
                <label htmlFor="voice-stt-provider" className="mb-1 block text-xs text-[var(--text-secondary)]">
                  STT Provider
                </label>
                <select id="voice-stt-provider" value={selectedSttProvider} onChange={(e) => setSelectedSttProvider(e.target.value)} className="min-h-10 w-full rounded-md border border-[var(--border-subtle)] bg-[var(--bg-input)] px-3 text-xs text-[var(--text-primary)]">
                  <option value="auto">Auto (Primary → Compatible Fallback)</option>
                  {sttProviders.map((p) => (<option key={p.provider_id} value={p.provider_id}>
                      {p.display_name} ({p.model_id}) {p.configured ? "" : "[No Key]"}
                    </option>))}
                </select>
              </div>
              <div>
                <label htmlFor="voice-stt-mode" className="mb-1 block text-xs text-[var(--text-secondary)]">
                  STT Mode
                </label>
                <select id="voice-stt-mode" value={selectedSttMode} onChange={(e) => setSelectedSttMode(e.target.value)} className="min-h-10 w-full rounded-md border border-[var(--border-subtle)] bg-[var(--bg-input)] px-3 text-xs text-[var(--text-primary)]">
                  {allowedSttModes.map((m) => (<option key={m} value={m}>
                      {m}
                    </option>))}
                </select>
              </div>
            </div>

            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
              <div>
                <label htmlFor="voice-source-lang" className="mb-1 block text-xs text-[var(--text-secondary)]">
                  Source Audio Language
                </label>
                <select id="voice-source-lang" value={sourceAudioLang} onChange={(e) => setSourceAudioLang(e.target.value)} className="min-h-10 w-full rounded-md border border-[var(--border-subtle)] bg-[var(--bg-input)] px-3 text-xs text-[var(--text-primary)]">
                  <option value="auto">Auto-detect spoken language</option>
                  {languages.map((l) => (<option key={l.code} value={l.code}>
                      {l.name} ({l.code})
                    </option>))}
                </select>
              </div>
              <div>
                <label htmlFor="voice-target-lang" className="mb-1 block text-xs text-[var(--text-secondary)]">
                  Target Translation &amp; TTS Language
                </label>
                <select id="voice-target-lang" value={targetLang} onChange={(e) => setTargetLang(e.target.value)} className="min-h-10 w-full rounded-md border border-[var(--border-subtle)] bg-[var(--bg-input)] px-3 text-xs text-[var(--text-primary)]">
                  {languages.map((l) => (<option key={l.code} value={l.code}>
                      {l.name} ({l.code})
                    </option>))}
                </select>
              </div>
            </div>

            {sttUnsupportedForSource ? (<p className="flex items-center gap-1.5 text-[11px] text-[var(--status-warning)]">
                <AlertTriangle className="h-3.5 w-3.5 shrink-0" aria-hidden="true"/>
                {selectedSttInfo.display_name} does not support &apos;{sourceAudioLang}&apos;; select Groq or Auto-detect.
              </p>) : null}

            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
              <div>
                <label htmlFor="voice-tts-provider" className="mb-1 block text-xs text-[var(--text-secondary)]">
                  TTS Provider
                </label>
                <select id="voice-tts-provider" value={selectedTtsProvider} onChange={(e) => setSelectedTtsProvider(e.target.value)} className="min-h-10 w-full rounded-md border border-[var(--border-subtle)] bg-[var(--bg-input)] px-3 text-xs text-[var(--text-primary)]">
                  <option value="auto">Auto (Primary → Compatible Fallback)</option>
                  {ttsProviders.map((p) => (<option key={p.provider_id} value={p.provider_id}>
                      {p.display_name} ({p.model_id}) {p.configured ? "" : "[No Key]"}
                    </option>))}
                </select>
              </div>
              <div>
                <label htmlFor="voice-tts" className="mb-1 block text-xs text-[var(--text-secondary)]">
                  TTS Voice ({targetLang})
                </label>
                <select id="voice-tts" value={selectedVoiceId} onChange={(e) => setSelectedVoiceId(e.target.value)} className="min-h-10 w-full rounded-md border border-[var(--border-subtle)] bg-[var(--bg-input)] px-3 text-xs text-[var(--text-primary)]">
                  <option value="">
                    {voicesForTargetLang.length > 0
                        ? `Auto-select (${voicesForTargetLang[0].display_name})`
                        : `Default provider voice (${targetLang})`}
                  </option>
                  {voicesForTargetLang.map((v) => (<option key={v.voice_id} value={v.voice_id}>
                      {v.display_name} ({v.locale || v.language_code})
                    </option>))}
                </select>
              </div>
            </div>

            {ttsQuota && typeof ttsQuota.remaining_characters === "number" ? (<p className="text-[11px] text-[var(--text-secondary)]">
                ElevenLabs Quota: <strong className="text-[var(--text-primary)]">{ttsQuota.remaining_characters.toLocaleString()}</strong> /{" "}
                {Number(ttsQuota.character_limit).toLocaleString()} characters remaining
              </p>) : null}

            {ttsUnsupportedForTarget ? (<p className="flex items-center gap-1.5 text-[11px] text-[var(--status-warning)]">
                <AlertTriangle className="h-3.5 w-3.5 shrink-0" aria-hidden="true"/>
                {selectedTtsInfo.display_name} does not support &apos;{targetLang}&apos;; switch TTS provider to ElevenLabs.
              </p>) : null}

            <div>
              <label htmlFor="voice-doc" className="mb-1 block text-xs text-[var(--text-secondary)]">
                Course Document (optional — only for Learning Assistant Q&amp;A)
              </label>
              <select id="voice-doc" value={selectedDocId} onChange={(e) => setSelectedDocId(e.target.value)} className="min-h-10 w-full min-w-0 max-w-full rounded-md border border-[var(--border-subtle)] bg-[var(--bg-input)] px-3 text-xs text-[var(--text-primary)]">
                <option value="">Standalone voice transcription / translation</option>
                {docs.map((d) => (<option key={d.document_id} value={d.document_id}>
                    {d.title || d.filename}
                  </option>))}
              </select>
            </div>

            <div>
              <label htmlFor="voice-rate" className="mb-1 flex justify-between text-xs text-[var(--text-secondary)]">
                <span>Playback / Pace</span>
                <span className="tabular-nums font-semibold text-[var(--text-primary)]">
                  {speechRate.toFixed(2)}x
                </span>
              </label>
              <input id="voice-rate" type="range" min={0.5} max={2.0} step={0.05} value={speechRate} onChange={(e) => setSpeechRate(Number(e.target.value))} className="w-full accent-[var(--accent-primary)]"/>
            </div>

            <div className="grid grid-cols-1 gap-3 pt-1 sm:grid-cols-2">
              <button type="button" onClick={toggleRecording} disabled={busy} className={`min-h-11 inline-flex items-center justify-center gap-2 rounded-md px-4 text-xs font-semibold uppercase tracking-[0.14em] ${recording
            ? "bg-[#9e2a2b] text-white hover:bg-[#7d2021]"
            : "cobalt-cta"}`}>
                {recording ? (<>
                    <Square className="h-4 w-4" aria-hidden="true"/>
                    <span>Stop Recording</span>
                  </>) : (<>
                    <Mic className="h-4 w-4" aria-hidden="true"/>
                    <span>Record Question</span>
                  </>)}
              </button>

              <label className="min-h-11 inline-flex cursor-pointer items-center justify-center gap-2 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-card-elevated)] px-4 text-xs font-semibold text-[var(--text-primary)] hover:border-[var(--border-accent)]">
                <Upload className="h-4 w-4" aria-hidden="true"/>
                <span>Upload Audio</span>
                <input type="file" accept=".wav,.mp3,.m4a,.flac,.webm,audio/wav,audio/mpeg,audio/mp4,audio/flac,audio/webm" className="visually-hidden" onChange={(e) => {
            const file = e.target.files?.[0];
            if (file)
                void processAudioFile(file, file.name);
            e.target.value = "";
        }}/>
              </label>
            </div>
          </div>

          <form onSubmit={handleSynthesizeCustom} className="space-y-2.5 border-t border-[var(--border-subtle)] pt-4">
            <label htmlFor="tts-custom-text" className="block text-xs font-semibold text-[var(--text-primary)]">
              Direct Text-to-Speech Synthesis ({selectedTtsInfo.display_name})
            </label>
            <textarea id="tts-custom-text" rows={2} value={ttsInput} onChange={(e) => setTtsInput(e.target.value)} placeholder="Enter text in Odia, Hindi, English, or other supported languages to synthesize..." className="w-full rounded-md border border-[var(--border-subtle)] bg-[var(--bg-input)] p-2.5 text-xs text-[var(--text-primary)]"/>
            <button type="submit" disabled={busy || !ttsInput.trim()} className="min-h-9 inline-flex items-center gap-1.5 rounded-md border border-[var(--border-accent)] bg-[var(--bg-card-elevated)] px-3.5 text-xs font-semibold text-[var(--text-primary)] disabled:opacity-50">
              <Volume2 className="h-3.5 w-3.5 text-[var(--accent-primary)]" aria-hidden="true"/>
              <span>Synthesize Audio</span>
            </button>
          </form>
        </section>

        {/* Right: Transcript Review/Edit, Separate Translation, Audio Playback, History */}
        <section className="space-y-4 xl:col-span-7">
          {activeTranscript ? (<div className="obsidian-card-active space-y-3 p-5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h2 className="text-base font-semibold text-[var(--text-primary)]">
                    2. Review, Edit &amp; Confirm Transcript
                  </h2>
                  <p className="text-[11px] text-[var(--text-secondary)]">
                    Processed by: <strong className="text-[var(--text-primary)]">{activeTranscript.stt_provider}</strong> ({activeTranscript.model_id}) · Mode: {activeTranscript.stt_mode || "transcribe"} · Detected Language:{" "}
                    <strong className="text-[var(--text-primary)]">{activeTranscript.detected_language || activeTranscript.transcription_language}</strong>
                    {typeof activeTranscript.detected_language_probability === "number"
                        ? ` (${Math.round(activeTranscript.detected_language_probability * 100)}%)`
                        : ""}
                  </p>
                </div>
                <StatusBadge status={activeTranscript.status}/>
              </div>

              {activeTranscript.warnings?.length > 0 ? (<div className="rounded-md border border-[var(--border-subtle)] bg-[var(--bg-input)] px-3 py-2 text-[11px] text-[var(--text-secondary)]">
                  {activeTranscript.warnings.join(" ")}
                </div>) : null}

              {activeTranscript.is_corrected && activeTranscript.original_text !== activeTranscript.effective_text ? (<p className="rounded-md bg-[var(--bg-input)] px-3 py-2 text-[11px] text-[var(--text-secondary)]">
                  <span className="font-semibold text-[var(--text-primary)]">Original STT:</span>{" "}
                  {activeTranscript.original_text}
                </p>) : null}

              {activeTranscript.privacy?.has_sensitive_entities ? (<div className="rounded-md border border-[var(--status-warning)]/40 bg-[var(--status-warning-bg)] p-3 text-xs text-[var(--text-primary)]">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <p className="font-semibold">
                      Privacy gate: detected {activeTranscript.privacy.entity_types.join(", ")}
                    </p>
                    <button type="button" onClick={() => void handleSaveCorrection(true)} disabled={busy} className="inline-flex items-center gap-1 rounded border border-[var(--border-subtle)] bg-[var(--bg-card)] px-2.5 py-1 text-[11px] font-semibold text-[var(--text-primary)]">
                      <ShieldCheck className="h-3.5 w-3.5" aria-hidden="true"/>
                      <span>Mask Sensitive Info</span>
                    </button>
                  </div>
                  <label className="mt-2 inline-flex items-center gap-2">
                    <input type="checkbox" checked={approveSensitive} onChange={(e) => setApproveSensitive(e.target.checked)} className="accent-[var(--accent-primary)]"/>
                    <span>I approve transmitting this edited transcript</span>
                  </label>
                </div>) : null}

              <label htmlFor="voice-transcript-edit" className="visually-hidden">
                Edit transcript before translating or submitting
              </label>
              <textarea id="voice-transcript-edit" rows={3} value={transcriptText} onChange={(e) => setTranscriptText(e.target.value)} className="w-full rounded-md border border-[var(--border-subtle)] bg-[var(--bg-input)] p-3 text-sm text-[var(--text-primary)]"/>

              <div className="flex flex-wrap items-center justify-end gap-2">
                <button type="button" onClick={() => void handleSaveCorrection(false)} disabled={busy || !transcriptText.trim()} className="min-h-9 inline-flex items-center gap-1.5 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-card-elevated)] px-3 text-xs font-semibold text-[var(--text-primary)] disabled:opacity-50">
                  <Save className="h-3.5 w-3.5" aria-hidden="true"/>
                  <span>Save Correction</span>
                </button>
                <button type="button" onClick={() => void handleConfirmTranscriptOnly()} disabled={busy || !transcriptText.trim()} className="min-h-9 inline-flex items-center gap-1.5 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-card-elevated)] px-3 text-xs font-semibold text-[var(--text-primary)] disabled:opacity-50">
                  <Check className="h-3.5 w-3.5" aria-hidden="true"/>
                  <span>Confirm Transcript</span>
                </button>
                <button type="button" onClick={() => void handleTranslateConfirmedTranscript()} disabled={busy || !transcriptText.trim()} className="min-h-9 inline-flex items-center gap-1.5 rounded-md border border-[var(--border-accent)] bg-[var(--bg-card-elevated)] px-3 text-xs font-semibold text-[var(--text-primary)] disabled:opacity-50">
                  <Languages className="h-3.5 w-3.5 text-[var(--accent-primary)]" aria-hidden="true"/>
                  <span>Translate Transcript ({targetLang})</span>
                </button>
                <button type="button" onClick={() => void handleSpeakText(transcriptText, activeTranscript.transcription_language || targetLang)} disabled={busy || !transcriptText.trim()} className="min-h-9 inline-flex items-center gap-1.5 rounded-md border border-[var(--border-accent)] bg-[var(--bg-card-elevated)] px-3 text-xs font-semibold text-[var(--text-primary)] disabled:opacity-50">
                  <Volume2 className="h-3.5 w-3.5 text-[var(--accent-primary)]" aria-hidden="true"/>
                  <span>Speak Transcript</span>
                </button>
                <button type="button" onClick={handleConfirmAndSubmit} disabled={busy || !transcriptText.trim()} className="cobalt-cta min-h-9 inline-flex items-center gap-1.5 rounded-md px-3.5 text-xs font-semibold disabled:opacity-60">
                  <Check className="h-3.5 w-3.5" aria-hidden="true"/>
                  <span>Confirm &amp; Ask Assistant</span>
                  <Send className="h-3.5 w-3.5" aria-hidden="true"/>
                </button>
              </div>
            </div>) : null}

          {translationResult ? (<div className="obsidian-card space-y-3 p-5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h2 className="text-base font-semibold text-[var(--text-primary)]">
                  3. Translated Output ({translationResult.source_language} → {translationResult.target_language})
                </h2>
                <span className="text-[11px] text-[var(--text-secondary)]">
                  {formatTranslationProviderLabel(translationResult)
                    ? `${formatTranslationProviderLabel(translationResult)} · Model: ${translationResult.model_id}`
                    : `Model: ${translationResult.model_id}`}
                </span>
              </div>
              <p className="whitespace-pre-wrap rounded-md border border-[var(--border-subtle)] bg-[var(--bg-input)] p-3 text-sm leading-relaxed text-[var(--text-primary)]">
                {translationResult.translated_text}
              </p>
              <div className="flex justify-end">
                <button type="button" onClick={() => void handleSpeakText(translationResult.translated_text, translationResult.target_language)} disabled={busy} className="cobalt-cta min-h-9 inline-flex items-center gap-1.5 rounded-md px-4 text-xs font-semibold disabled:opacity-60">
                  <Volume2 className="h-3.5 w-3.5" aria-hidden="true"/>
                  <span>Synthesize Translated Speech ({selectedTtsInfo.display_name})</span>
                </button>
              </div>
            </div>) : null}

          {audioPlaybackUrl || interactionResult?.assistant_message ? (<div className="obsidian-card space-y-3 p-5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h2 className="text-base font-semibold text-[var(--text-primary)]">
                  {interactionResult?.assistant_message ? "Spoken Assistant Response" : "4. Speech Synthesis Playback"}
                </h2>
                {audioPlaybackUrl ? (<span className="rounded-md bg-[var(--bg-input)] px-2.5 py-1 text-[11px] font-medium text-[var(--text-secondary)]">
                    Provider: <strong className="text-[var(--text-primary)]">{lastTtsMeta?.provider || selectedTtsProvider}</strong> · Status: {playbackState}
                    {lastTtsMeta?.voice_id ? ` · Voice: ${lastTtsMeta.voice_id}` : ""}
                  </span>) : null}
              </div>
              {interactionResult?.assistant_message ? (<p className="whitespace-pre-wrap text-sm leading-relaxed text-[var(--text-primary)]">
                  {interactionResult.assistant_message.content}
                </p>) : null}
              {audioPlaybackUrl ? (<div className="space-y-2.5">
                  <audio ref={audioPlayerRef} controls src={audioPlaybackUrl} onPlay={() => setPlaybackState("playing")} onPause={() => {
                const el = audioPlayerRef.current;
                if (el && el.currentTime === 0)
                    setPlaybackState("stopped");
                else
                    setPlaybackState("paused");
            }} onEnded={() => setPlaybackState("ended")} className="w-full"/>
                  <div className="flex flex-wrap items-center gap-2">
                    <button type="button" onClick={playPlayback} className="min-h-8 inline-flex items-center gap-1.5 rounded-md border border-[var(--border-accent)] bg-[var(--bg-card-elevated)] px-3 text-xs font-semibold text-[var(--text-primary)]">
                      <Play className="h-3.5 w-3.5 text-[var(--accent-primary)]" aria-hidden="true"/>
                      <span>{playbackState === "paused" ? "Resume" : "Play"}</span>
                    </button>
                    <button type="button" onClick={pausePlayback} disabled={playbackState !== "playing"} className="min-h-8 inline-flex items-center gap-1.5 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-card-elevated)] px-3 text-xs font-semibold text-[var(--text-primary)] disabled:opacity-50">
                      <Pause className="h-3.5 w-3.5" aria-hidden="true"/>
                      <span>Pause</span>
                    </button>
                    <button type="button" onClick={replayPlayback} className="min-h-8 inline-flex items-center gap-1.5 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-card-elevated)] px-3 text-xs font-semibold text-[var(--text-primary)]">
                      <RotateCcw className="h-3.5 w-3.5" aria-hidden="true"/>
                      <span>Replay</span>
                    </button>
                    <button type="button" onClick={stopPlayback} className="min-h-8 inline-flex items-center gap-1.5 rounded-md bg-[var(--status-danger-bg)] px-3 text-xs font-semibold text-[var(--status-danger)]">
                      <VolumeX className="h-3.5 w-3.5" aria-hidden="true"/>
                      <span>Stop Playback</span>
                    </button>
                  </div>
                </div>) : null}
            </div>) : null}

          <div className="obsidian-card space-y-3 p-5">
            <h2 className="text-base font-semibold text-[var(--text-primary)]">
              Voice History &amp; Audio Retention ({transcriptions.length} transcripts · {audioAssets.length} audio clips)
            </h2>
            {transcriptions.length === 0 && audioAssets.length === 0 ? (<p className="text-xs text-[var(--text-secondary)]">
                No voice transcriptions or retained audio clips recorded yet.
              </p>) : (<div className="space-y-4">
                {transcriptions.length > 0 ? (<div className="matlp-scroll max-h-56 space-y-2 overflow-y-auto pr-1">
                    {transcriptions.slice(0, 10).map((tr) => (<div key={tr.transcription_id} className="flex items-center justify-between gap-3 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-input)] p-3 text-xs">
                        <button type="button" onClick={() => {
                        setActiveTranscript(tr);
                        setTranscriptText(tr.effective_text);
                    }} className="min-w-0 flex-1 text-left">
                          <p className="truncate font-medium text-[var(--text-primary)]">
                            {tr.effective_text}
                          </p>
                          <p className="mt-0.5 text-[11px] text-[var(--text-muted)]">
                            {tr.transcription_language} · {tr.stt_provider} · {new Date(tr.created_at).toLocaleString()}
                          </p>
                        </button>
                        <StatusBadge status={tr.status}/>
                        <button type="button" onClick={async () => {
                        await voiceService.deleteTranscription(tr.transcription_id);
                        if (activeTranscript?.transcription_id === tr.transcription_id) {
                            setActiveTranscript(null);
                            setTranscriptText("");
                        }
                        await loadVoiceData();
                        notify("Voice record deleted", { tone: "success" });
                    }} aria-label={`Delete transcription ${tr.transcription_id}`} className="rounded-md p-1 text-[var(--text-muted)] hover:text-[var(--status-danger)]">
                          <Trash2 className="h-3.5 w-3.5" aria-hidden="true"/>
                        </button>
                      </div>))}
                  </div>) : null}

                {audioAssets.length > 0 ? (<div className="border-t border-[var(--border-subtle)] pt-3">
                    <h3 className="mb-2 text-xs font-semibold text-[var(--text-primary)]">
                      Stored Audio Clips
                    </h3>
                    <div className="matlp-scroll max-h-48 space-y-2 overflow-y-auto pr-1">
                      {audioAssets.slice(0, 10).map((aud) => (<div key={aud.audio_id} className="flex flex-wrap items-center justify-between gap-2 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-input)] px-3 py-2 text-xs">
                          <div className="min-w-0 flex-1">
                            <p className="truncate font-medium text-[var(--text-primary)]" title={aud.filename}>
                              {aud.filename}
                            </p>
                            <p className="text-[11px] text-[var(--text-muted)]">
                              {aud.role} · {aud.audio_format} · {Number(aud.duration_seconds).toFixed(1)}s · {aud.retained ? "retained" : "purged"}
                            </p>
                          </div>
                          <div className="flex items-center gap-1.5">
                            {aud.retained ? (<button type="button" onClick={() => void loadAudioIntoPlayer(aud.audio_id)} aria-label={`Play audio ${aud.audio_id}`} className="rounded border border-[var(--border-subtle)] bg-[var(--bg-card)] px-2 py-1 text-[11px] font-semibold text-[var(--text-primary)]">
                                Play
                              </button>) : null}
                            {aud.retained && aud.role === "user_input" ? (<button type="button" onClick={() => void handleTranscribeStoredAudio(aud.audio_id)} disabled={busy} aria-label={`Transcribe audio ${aud.audio_id}`} className="rounded border border-[var(--border-subtle)] bg-[var(--bg-card)] px-2 py-1 text-[11px] font-semibold text-[var(--text-primary)]">
                                Transcribe
                              </button>) : null}
                            <button type="button" onClick={async () => {
                            await voiceService.deleteAudio(aud.audio_id);
                            if (playingAudioId === aud.audio_id) {
                                stopPlayback();
                                setAudioPlaybackUrl(null);
                                setPlayingAudioId(null);
                            }
                            await loadVoiceData();
                            notify("Audio clip deleted", { tone: "success" });
                        }} aria-label={`Delete audio ${aud.audio_id}`} className="rounded-md p-1 text-[var(--text-muted)] hover:text-[var(--status-danger)]">
                              <Trash2 className="h-3.5 w-3.5" aria-hidden="true"/>
                            </button>
                          </div>
                        </div>))}
                    </div>
                  </div>) : null}
              </div>)}
          </div>
        </section>
      </div>
    </div>);
}
