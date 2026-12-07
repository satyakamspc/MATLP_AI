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
    id: "usr_voice",
    email: "voice@example.com",
    username: "voiceuser",
    full_name: "Voice Tester",
    role: "user",
    is_active: true,
    is_verified: true,
    preferences: { target_language: "en", tts_speed: 1.0, audio_retention: true },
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

describe("VoicePage Independent Speech Operations (No IBM Granite)", () => {
    beforeEach(() => {
        vi.restoreAllMocks();
        window.URL.createObjectURL = vi.fn(() => "blob:local-audio-1");
        window.URL.revokeObjectURL = vi.fn();
        vi.spyOn(clientModule, "refreshAccessToken").mockResolvedValue({
            access_token: "token-voice",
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
                {
                    language_code: "en",
                    language_name: "English",
                    native_name: "English",
                    script: "Latin",
                    stt_support_status: "supported",
                    tts_support_status: "available",
                    available_voices: [],
                    known_limitations: [],
                },
                {
                    language_code: "es",
                    language_name: "Spanish",
                    native_name: "Español",
                    script: "Latin",
                    stt_support_status: "supported (groq)",
                    tts_support_status: "available",
                    available_voices: [],
                    known_limitations: [],
                },
            ],
        });
        vi.spyOn(voiceService, "voices").mockResolvedValue({
            provider: "sarvam",
            provider_available: true,
            voices: [
                { voice_id: "simran_en_customer", display_name: "Simran (English)", language_code: "en", locale: "en-IN", provider: "sarvam" },
                { voice_id: "kavya_hi_conversational", display_name: "Kavya (Hindi)", language_code: "hi", locale: "hi-IN", provider: "sarvam" },
            ],
            total: 2,
        });
        vi.spyOn(voiceService, "listTranscriptions").mockResolvedValue({
            total: 1,
            transcriptions: [
                {
                    transcription_id: "tr_local_1",
                    audio_id: "aud_in_1",
                    original_text: "What is entrophy? Email me at a@b.edu",
                    corrected_text: null,
                    effective_text: "What is entrophy? Email me at a@b.edu",
                    is_corrected: false,
                    detected_language: "en",
                    detected_language_probability: 0.92,
                    transcription_language: "en",
                    stt_provider: "sarvam",
                    stt_mode: "transcribe",
                    model_id: "saaras:v4",
                    status: "awaiting_confirmation",
                    privacy: {
                        scanned: true,
                        has_sensitive_entities: true,
                        detection_count: 1,
                        entity_types: ["EMAIL_ADDRESS"],
                        requires_user_review: true,
                        masked_applied: false,
                    },
                    warnings: [],
                    created_at: "2026-01-01T00:00:00Z",
                },
            ],
        });
        vi.spyOn(voiceService, "listAudio").mockResolvedValue({
            total: 1,
            audio_assets: [
                {
                    audio_id: "aud_in_1",
                    role: "user_input",
                    filename: "question.wav",
                    audio_format: "wav",
                    mime_type: "audio/wav",
                    file_size_bytes: 32000,
                    duration_seconds: 2.3,
                    channels: 1,
                    sample_rate: 16000,
                    sha256: "abc",
                    retained: true,
                },
            ],
        });
    });

    it("handles transcript editing, language warnings, TTS playback, and missing Granite gracefully", async () => {
        const editSpy = vi.spyOn(voiceService, "editTranscription").mockResolvedValue({
            transcription_id: "tr_local_1",
            audio_id: "aud_in_1",
            original_text: "What is entrophy? Email me at a@b.edu",
            corrected_text: "What is entropy? Email me at a@b.edu",
            effective_text: "What is entropy? Email me at a@b.edu",
            is_corrected: true,
            detected_language: "en",
            transcription_language: "en",
            stt_provider: "sarvam",
            stt_mode: "transcribe",
            model_id: "saaras:v4",
            status: "awaiting_confirmation",
            privacy: {
                scanned: true,
                has_sensitive_entities: true,
                detection_count: 1,
                entity_types: ["EMAIL_ADDRESS"],
                requires_user_review: true,
                masked_applied: false,
            },
            warnings: [],
            created_at: "2026-01-01T00:00:00Z",
        });
        const synthSpy = vi.spyOn(voiceService, "synthesize").mockResolvedValue({
            tts_status: "generated",
            audio: { audio_id: "aud_tts_1" },
            download_url: "/api/v1/voice/audio/aud_tts_1/download",
            language: "en",
            voice_id: "simran_en_customer",
            provider: "sarvam",
            normalized: {
                original_text: "What is entropy?",
                spoken_text: "What is entropy?",
                language_code: "en",
                applied_rules: [],
            },
            warnings: [],
        });
        vi.spyOn(voiceService, "fetchAudioBlobUrl").mockResolvedValue("blob:local-tts");
        vi.spyOn(voiceService, "confirmTranscription").mockResolvedValue({
            transcription_id: "tr_local_1",
            status: "confirmed",
            effective_text: "What is entropy?",
            privacy: { has_sensitive_entities: false, entity_types: [], requires_user_review: false },
        });
        vi.spyOn(voiceService, "submitTranscription").mockRejectedValue(
            new clientModule.ApiClientError("IBM watsonx.ai credentials are not configured.", {
                status: 503,
                code: "watsonx_not_configured",
            }),
        );

        const user = userEvent.setup();
        renderVoiceRoute();

        expect(await screen.findByLabelText("STT Provider")).toBeInTheDocument();
        expect(screen.getAllByRole("option", { name: "English (en)" }).length).toBeGreaterThanOrEqual(1);
        expect(screen.getAllByRole("option", { name: "Spanish (es)" }).length).toBeGreaterThanOrEqual(1);
        expect(screen.getByRole("option", { name: /^Simran \(English\) \(en-IN\)$/i })).toBeInTheDocument();
        expect(screen.queryByRole("option", { name: /Kavya \(Hindi\)/i })).not.toBeInTheDocument();

        // Switch target to Spanish while Sarvam TTS is selected -> warns to switch to ElevenLabs
        await user.selectOptions(screen.getByLabelText(/Target Translation & TTS Language/i), "es");
        expect(screen.getByText(/switch TTS provider to ElevenLabs/i)).toBeInTheDocument();
        await user.selectOptions(screen.getByLabelText(/Target Translation & TTS Language/i), "en");

        // Open transcription, edit without Granite, and speak
        await user.click(screen.getByText("What is entrophy? Email me at a@b.edu"));
        const editor = screen.getByLabelText(/Edit transcript before translating or submitting/i);
        await user.clear(editor);
        await user.type(editor, "What is entropy?");
        await user.click(screen.getByRole("button", { name: /Save Correction/i }));
        await waitFor(() => expect(editSpy).toHaveBeenCalled());

        await user.click(screen.getByRole("button", { name: /Speak Transcript/i }));
        await waitFor(() => expect(synthSpy).toHaveBeenCalled());
        expect(await screen.findByText(/4\. Speech Synthesis Playback/i)).toBeInTheDocument();
        expect(screen.getByRole("button", { name: /^Play$/i })).toBeInTheDocument();
        expect(screen.getByRole("button", { name: /^Pause$/i })).toBeInTheDocument();
        expect(screen.getByRole("button", { name: /Stop Playback/i })).toBeInTheDocument();

        // Confirm & Ask Assistant hits unconfigured Granite -> warning shown, transcript preserved
        await user.click(screen.getByRole("button", { name: /Confirm & Ask Assistant/i }));
        expect(await screen.findByText(/IBM Granite Unavailable/i)).toBeInTheDocument();
    });

    it("enforces external provider consent toggle and surfaces clear mic permission denied feedback", async () => {
        const user = userEvent.setup();
        renderVoiceRoute();
        expect(await screen.findByText(/1\. Speech Providers & Capture/i)).toBeInTheDocument();

        const consentBox = screen.getByRole("checkbox", { name: /Confirm selected cloud voice provider usage/i });
        await user.click(consentBox);
        await user.click(screen.getByRole("button", { name: /Record Question/i }));
        expect(await screen.findByText(/Confirm external speech API selection/i)).toBeInTheDocument();

        await user.click(consentBox);
        Object.defineProperty(window, "MediaRecorder", {
            writable: true,
            configurable: true,
            value: vi.fn(),
        });
        Object.defineProperty(navigator, "mediaDevices", {
            writable: true,
            configurable: true,
            value: {
                getUserMedia: vi.fn().mockRejectedValue(Object.assign(new Error("Denied"), { name: "NotAllowedError" })),
            },
        });
        await user.click(screen.getByRole("button", { name: /Record Question/i }));
        expect(await screen.findByText(/Microphone permission was denied/i)).toBeInTheDocument();
    });
});
