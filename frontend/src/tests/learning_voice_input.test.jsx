import { act, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { LearningVoiceInput } from "../components/LearningVoiceInput";
import { voiceService } from "../api/services";
import { ToastProvider } from "../contexts/ToastContext";

let mediaDevicesDescriptor;

describe("Learning AI voice questions", () => {
    beforeEach(() => {
        vi.restoreAllMocks();
        mediaDevicesDescriptor = Object.getOwnPropertyDescriptor(navigator, "mediaDevices");
    });

    afterEach(() => {
        if (mediaDevicesDescriptor) Object.defineProperty(navigator, "mediaDevices", mediaDevicesDescriptor);
        else delete navigator.mediaDevices;
        vi.unstubAllGlobals();
    });

    it("transcribes, reviews, and adds a voice question to the active study chat", async () => {
        const transcript = {
            transcription_id: "tr_1",
            effective_text: "Explain entropy in simple terms",
            stt_provider: "groq",
            privacy: { requires_user_review: false },
        };
        const result = { conversation_id: "conv_1", transcription: transcript };
        vi.spyOn(voiceService, "languages").mockResolvedValue({
            stt_provider: "groq",
            stt_providers: [{ provider_id: "groq", display_name: "Groq Whisper", configured: true }],
        });
        vi.spyOn(voiceService, "interact").mockResolvedValue({ transcription: transcript });
        vi.spyOn(voiceService, "confirmTranscription").mockResolvedValue(transcript);
        vi.spyOn(voiceService, "submitTranscription").mockResolvedValue(result);
        const onAnswered = vi.fn();
        const user = userEvent.setup();

        render(<ToastProvider><LearningVoiceInput
          documentId="doc_1"
          conversationId="conv_existing"
          learningMode="explain"
          answerLanguage="en"
          onAnswered={onAnswered}
        /></ToastProvider>);

        await user.click(screen.getByRole("button", { name: /ask by voice/i }));
        await user.click(screen.getByLabelText(/allow selected speech provider/i));
        const audio = new File([new Uint8Array([1, 2, 3])], "question.wav", { type: "audio/wav" });
        await user.upload(screen.getByLabelText("Upload a voice question"), audio);

        await screen.findByLabelText("What I heard");
        expect(voiceService.interact).toHaveBeenCalledOnce();
        const form = voiceService.interact.mock.calls[0][0];
        expect(form.get("document_id")).toBe("doc_1");
        expect(form.get("conversation_id")).toBe("conv_existing");
        expect(form.get("allow_external_provider")).toBe("true");

        await user.clear(screen.getByLabelText("What I heard"));
        await user.type(screen.getByLabelText("What I heard"), "Explain entropy simply");
        expect(screen.getByText(/Here’s what I heard\. Is this right\?/)).toBeInTheDocument();
        await user.click(screen.getByRole("button", { name: "Send to chat" }));

        await waitFor(() => expect(voiceService.submitTranscription).toHaveBeenCalledOnce());
        expect(voiceService.confirmTranscription).toHaveBeenCalledWith("tr_1", {
            corrected_text: "Explain entropy simply",
            approve_sensitive_transmission: false,
        });
        expect(voiceService.submitTranscription).toHaveBeenCalledWith("tr_1", expect.objectContaining({
            document_id: "doc_1",
            conversation_id: "conv_existing",
            preferred_response_language: "en",
            synthesize_audio: false,
        }));
        expect(onAnswered).toHaveBeenCalledWith(result);
        expect(await screen.findByText("Sent to chat")).toBeTruthy();
        expect(screen.getByRole("button", { name: "Send to chat" })).toBeDisabled();
    });

    it("shows a live waveform while the microphone is recording", async () => {
        const stopTrack = vi.fn();
        const stream = { getTracks: () => [{ stop: stopTrack }] };
        let meterCallback;
        Object.defineProperty(navigator, "mediaDevices", {
            configurable: true,
            value: { getUserMedia: vi.fn().mockResolvedValue(stream) },
        });
        vi.stubGlobal("requestAnimationFrame", vi.fn((callback) => { meterCallback = callback; return 1; }));
        vi.stubGlobal("cancelAnimationFrame", vi.fn());
        vi.stubGlobal("MediaRecorder", class {
            state = "inactive";
            mimeType = "audio/webm";
            start() { this.state = "recording"; }
            stop() { this.state = "inactive"; }
        });
        vi.stubGlobal("AudioContext", class {
            state = "running";
            createAnalyser() {
                return {
                    fftSize: 0,
                    getByteTimeDomainData(samples) { samples.fill(140); },
                };
            }
            createMediaStreamSource() { return { connect: vi.fn() }; }
            close() { this.state = "closed"; }
        });
        vi.spyOn(voiceService, "languages").mockResolvedValue({
            stt_provider: "groq",
            stt_providers: [{ provider_id: "groq", display_name: "Groq Whisper", configured: true }],
        });
        const user = userEvent.setup();
        const view = render(<ToastProvider><LearningVoiceInput documentId="doc_1" answerLanguage="en"/></ToastProvider>);

        await user.click(screen.getByRole("button", { name: /ask by voice/i }));
        await user.click(screen.getByLabelText(/allow selected speech provider/i));
        await user.click(screen.getByRole("button", { name: "Record question" }));

        const waveform = await screen.findByRole("img", { name: /live microphone waveform/i });
        expect(screen.getByText("Listening")).toBeInTheDocument();
        expect(screen.getByRole("button", { name: "Stop recording" })).toBeInTheDocument();
        act(() => meterCallback(100));
        expect(Array.from(waveform.querySelectorAll("span[style]")).some((bar) => parseFloat(bar.style.height) > 4)).toBe(true);
        view.unmount();
        expect(stopTrack).toHaveBeenCalled();
    });
});
