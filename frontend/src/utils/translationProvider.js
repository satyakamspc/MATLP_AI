export function resolveActualTranslationProvider(meta) {
    if (!meta)
        return null;
    if (meta.provider)
        return meta.provider;
    const modelId = String(meta.model_id || "").toLowerCase();
    if (!modelId || ["preserved_equation", "identity_same_language", "unconfigured"].includes(modelId)) {
        return null;
    }
    if (modelId.includes("sarvam"))
        return "sarvam";
    if (modelId.includes("granite") || modelId.includes("ibm"))
        return "granite";
    return null;
}

export function formatTranslationProviderLabel(meta) {
    const provider = resolveActualTranslationProvider(meta);
    if (provider === "sarvam")
        return "Translated using Sarvam AI";
    if (provider === "granite")
        return "Translated using IBM Granite";
    if (provider === "mixed")
        return "Translated using IBM Granite & Sarvam AI";
    return "";
}

export function getTranslationFallbackNotice(meta) {
    if (!meta?.fallback_triggered)
        return null;
    return meta.fallback_reason || "IBM quota exhausted. Automatically switched to Sarvam AI.";
}

export function formatQuizProviderLabel(quiz) {
    if (!quiz)
        return "";
    const prov = String(quiz.provider || "").toLowerCase();
    const modelId = String(quiz.model_id || "").toLowerCase();
    if (prov === "groq" || modelId.includes("gpt-oss") || modelId.includes("qwen") || modelId.includes("groq")) {
        return "Quiz generated using Groq";
    }
    if (prov === "granite" || modelId.includes("granite") || modelId.includes("ibm")) {
        return "Quiz generated using IBM Granite";
    }
    return "";
}

export function getQuizFallbackNotice(quiz) {
    if (!quiz?.fallback_triggered)
        return null;
    return quiz.fallback_reason || "IBM quota exhausted. Automatically switched to Groq.";
}

export function formatAssistantProviderLabel(meta) {
    if (!meta)
        return "";
    const prov = String(meta.provider || "").toLowerCase();
    const modelId = String(meta.model_id || "").toLowerCase();
    if (prov === "groq" || modelId.includes("gpt-oss") || modelId.includes("qwen") || modelId.includes("groq")) {
        return "Generated using Groq";
    }
    if (prov === "granite" || modelId.includes("granite") || modelId.includes("ibm")) {
        return "Generated using IBM Granite";
    }
    return "";
}

export function formatSpeechProviderLabel(provider, fallbackTriggered = false) {
    const p = String(provider || "").toLowerCase();
    if (p === "elevenlabs")
        return fallbackTriggered ? "Speech generated using ElevenLabs (Fallback)" : "Speech generated using ElevenLabs";
    if (p === "groq")
        return fallbackTriggered ? "Transcribed using Groq Whisper (Fallback)" : "Transcribed using Groq Whisper";
    if (p === "sarvam")
        return "Processed using Sarvam AI";
    return provider ? `Processed using ${provider}` : "";
}
