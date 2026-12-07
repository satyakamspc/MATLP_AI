import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { AppRoutes } from "../App";
import * as clientModule from "../api/client";
import { documentService, voiceService } from "../api/services";
import { AuthProvider } from "../contexts/AuthContext";
import { ToastProvider } from "../contexts/ToastContext";

const MOCK_USER = {
    id: "usr_4p",
    email: "voice4@example.com",
    username: "voice4",
    full_name: "Voice Four",
    role: "user",
    is_active: true,
    is_verified: true,
    preferences: { target_language: "or", tts_speed: 1.0, audio_retention: true },
    created_at: "2026-01-01T00:00:00Z",
    last_login_at: null,
};

function renderVoiceRoute() {
    return render(
        <ToastProvider>
            <AuthProvider>
                <MemoryRouter initialEntries={["/voice"]}>
                    <AppRoutes />
                </MemoryRouter>
            </AuthProvider>
        </ToastProvider>,
    );
}

describe("VoicePage Four-Provider UI & Controlled Fallback", () => {
    beforeEach(() => {
        vi.restoreAllMocks();
        window.URL.createObjectURL = vi.fn(() => "blob:audio-url");
        window.URL.revokeObjectURL = vi.fn();
        vi.spyOn(clientModule, "refreshAccessToken").mockResolvedValue({
            access_token: "token-4p",
            refresh_token: "cookie",
            token_type: "bearer",
            expires_in_seconds: 900,
            user: MOCK_USER,
        });
        vi.spyOn(documentService, "list").mockResolvedValue({ documents: [], total: 0 });
        vi.spyOn(voiceService, "languages").mockResolvedValue({
            stt_provider: "sarvam",
            stt_model: "saaras:v4",
            stt_available: true,
            tts_provider: "sarvam",
            tts_available: true,
            granite_configured: false,
            stt_providers: [
                {
                    provider_id: "sarvam",
                    display_name: "Sarvam AI",
                    role: "primary",
                    model_id: "saaras:v4",
                    configured: true,
                    supported_languages: ["en", "hi", "or"],
                    supported_modes: ["transcribe", "translate", "verbatim", "translit", "codemix"],
                },
                {
                    provider_id: "groq",
                    display_name: "Groq Whisper",
                    role: "fallback",
                    model_id: "whisper-large-v3",
                    configured: true,
                    supported_languages: ["en", "hi", "or", "es"],
                    supported_modes: ["transcribe", "translate"],
                },
            ],
            tts_providers: [
                {
                    provider_id: "sarvam",
                    display_name: "Sarvam Bulbul",
                    role: "primary",
                    model_id: "bulbul:v4-flash",
                    configured: true,
                    supported_languages: ["en", "hi", "or"],
                },
                {
                    provider_id: "elevenlabs",
                    display_name: "ElevenLabs",
                    role: "fallback",
                    model_id: "eleven_v4",
                    configured: true,
                    supported_languages: ["en", "hi", "or", "es"],
                },
            ],
            languages: [
                { language_code: "en", language_name: "English", stt_support_status: "supported", tts_support_status: "available", known_limitations: [] },
                { language_code: "or", language_name: "Odia", stt_support_status: "supported", tts_support_status: "available", known_limitations: [] },
            ],
            local_hardware_note: "",
        });
        vi.spyOn(voiceService, "voices").mockImplementation(async (_lang, provider) => {
            if (provider === "elevenlabs") {
                return {
                    provider: "elevenlabs",
                    provider_available: true,
                    quota: { character_count: 250, character_limit: 10000, remaining_characters: 9750 },
                    voices: [{ voice_id: "el_v1", display_name: "Rachel", language_code: "or", provider: "elevenlabs" }],
                    total: 1,
                };
            }
            return {
                provider: "sarvam",
                provider_available: true,
                voices: [{ voice_id: "shubh_enhi_ads", display_name: "Shubh", language_code: "or", locale: "od-IN", provider: "sarvam" }],
                total: 1,
            };
        });
        vi.spyOn(voiceService, "listTranscriptions").mockResolvedValue({
            total: 1,
            transcriptions: [
                {
                    transcription_id: "tr_odia_1",
                    audio_id: "aud_1",
                    original_text: "Entrophy measures disorder.",
                    corrected_text: null,
                    effective_text: "Entrophy measures disorder.",
                    is_corrected: false,
                    detected_language: "en",
                    transcription_language: "en",
                    stt_provider: "sarvam",
                    stt_mode: "transcribe",
                    model_id: "saaras:v4",
                    status: "awaiting_confirmation",
                    privacy: { has_sensitive_entities: false, entity_types: [], requires_user_review: false },
                    warnings: [],
                    created_at: "2026-01-01T00:00:00Z",
                },
            ],
        });
        vi.spyOn(voiceService, "listAudio").mockResolvedValue({ total: 0, audio_assets: [] });
    });

    it("supports STT/TTS provider selectors, ElevenLabs quota display, controlled fallback, and separate translation", async () => {
        const translateSpy = vi.spyOn(voiceService, "translateTranscription").mockResolvedValue({
            transcription: {
                transcription_id: "tr_odia_1",
                effective_text: "Entropy measures disorder.",
                stt_provider: "sarvam",
                stt_mode: "transcribe",
                model_id: "saaras:v4",
                status: "confirmed",
                privacy: { has_sensitive_entities: false, entity_types: [], requires_user_review: false },
                warnings: [],
                created_at: "2026-01-01T00:00:00Z",
            },
            source_language: "en",
            target_language: "or",
            original_text: "Entropy measures disorder.",
            translated_text: "ଏଣ୍ଟ୍ରୋପି ବିଶୃଙ୍ଖଳା ମାପେ।",
            model_id: "ibm/granite-3-8b-instruct",
            needs_review: false,
            issues: [],
            warnings: [],
        });

        let synthCalls = 0;
        vi.spyOn(voiceService, "synthesize").mockImplementation(async (payload) => {
            synthCalls += 1;
            if (payload.tts_provider === "sarvam") {
                throw new clientModule.ApiClientError("Sarvam TTS temporary outage", {
                    status: 502,
                    code: "tts_synthesis_error",
                    details: { can_offer_alternative: true, alternative_provider: "elevenlabs" },
                });
            }
            return {
                tts_status: "generated",
                audio: { audio_id: "aud_el_out" },
                download_url: "/api/v1/voice/audio/aud_el_out/download",
                language: "or",
                voice_id: "el_v1",
                provider: "elevenlabs",
            };
        });
        vi.spyOn(voiceService, "fetchAudioBlobUrl").mockResolvedValue("blob:el-audio");

        const user = userEvent.setup();
        renderVoiceRoute();

        expect(await screen.findByLabelText("STT Provider")).toBeInTheDocument();
        expect(screen.getByLabelText("TTS Provider")).toBeInTheDocument();

        // Switch TTS provider to ElevenLabs and verify quota appears
        await user.selectOptions(screen.getByLabelText("TTS Provider"), "elevenlabs");
        expect(await screen.findByText(/9,750/i)).toBeInTheDocument();
        await user.selectOptions(screen.getByLabelText("TTS Provider"), "sarvam");

        // Open transcript, edit, and run separate translation step
        await user.click(screen.getByText("Entrophy measures disorder."));
        const editor = screen.getByLabelText(/Edit transcript before translating or submitting/i);
        await user.clear(editor);
        await user.type(editor, "Entropy measures disorder.");
        await user.click(screen.getByRole("button", { name: /Translate Transcript \(or\)/i }));

        await waitFor(() => expect(translateSpy).toHaveBeenCalled());
        expect(await screen.findByText("ଏଣ୍ଟ୍ରୋପି ବିଶୃଙ୍ଖଳା ମାପେ।")).toBeInTheDocument();

        // Trigger Sarvam TTS -> fails with outage -> offers explicit ElevenLabs fallback button -> user clicks it
        await user.click(screen.getByRole("button", { name: /Synthesize Translated Speech/i }));
        expect(await screen.findByText(/SARVAM TTS failed due to a temporary outage/i)).toBeInTheDocument();
        await user.click(screen.getByRole("button", { name: /Retry TTS with elevenlabs/i }));

        expect(await screen.findByText(/4\. Speech Synthesis Playback/i)).toBeInTheDocument();
        expect(synthCalls).toBe(2);
    });
});
