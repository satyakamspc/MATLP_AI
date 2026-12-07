/**
 * Browser-side audio helpers for encoding microphone recordings into 16-bit PCM WAV.
 * Producing WAV avoids container mismatches across Chrome/Safari/Firefox and allows
 * backend WAV chunking (`MATLP_STT_CHUNK_SECONDS`) without requiring external FFmpeg.
 */

function writeAscii(view, offset, text) {
    for (let i = 0; i < text.length; i += 1) {
        view.setUint8(offset + i, text.charCodeAt(i));
    }
}

export function encodeMonoPcmWav(samples, sampleRate) {
    const numSamples = samples.length;
    const buffer = new ArrayBuffer(44 + numSamples * 2);
    const view = new DataView(buffer);

    writeAscii(view, 0, "RIFF");
    view.setUint32(4, 36 + numSamples * 2, true);
    writeAscii(view, 8, "WAVE");
    writeAscii(view, 12, "fmt ");
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true); // PCM
    view.setUint16(22, 1, true); // mono
    view.setUint32(24, sampleRate, true);
    view.setUint32(28, sampleRate * 2, true);
    view.setUint16(32, 2, true);
    view.setUint16(34, 16, true);
    writeAscii(view, 36, "data");
    view.setUint32(40, numSamples * 2, true);

    let offset = 44;
    for (let i = 0; i < numSamples; i += 1) {
        const clamped = Math.max(-1, Math.min(1, samples[i]));
        view.setInt16(offset, clamped < 0 ? clamped * 0x8000 : clamped * 0x7fff, true);
        offset += 2;
    }

    return new Blob([buffer], { type: "audio/wav" });
}

export function inferAudioFilenameFromMime(mimeType, baseName = "mic-recording") {
    const norm = String(mimeType || "").split(";")[0].trim().toLowerCase();
    if (norm.includes("wav"))
        return `${baseName}.wav`;
    if (norm.includes("mp4") || norm.includes("m4a") || norm.includes("aac"))
        return `${baseName}.m4a`;
    if (norm.includes("mpeg") || norm.includes("mp3"))
        return `${baseName}.mp3`;
    if (norm.includes("flac"))
        return `${baseName}.flac`;
    return `${baseName}.webm`;
}

export async function normalizeRecordedBlobToUpload(blob, mimeType) {
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (AudioCtx && typeof blob?.arrayBuffer === "function") {
        let ctx = null;
        try {
            ctx = new AudioCtx();
            const rawBuf = await blob.arrayBuffer();
            const decoded = await ctx.decodeAudioData(rawBuf.slice(0));
            const channelCount = Math.max(1, decoded.numberOfChannels);
            const length = decoded.length;
            const mono = new Float32Array(length);
            for (let ch = 0; ch < channelCount; ch += 1) {
                const chData = decoded.getChannelData(ch);
                for (let i = 0; i < length; i += 1) {
                    mono[i] += chData[i] / channelCount;
                }
            }
            const wavBlob = encodeMonoPcmWav(mono, decoded.sampleRate || 16000);
            return { blob: wavBlob, filename: "mic-recording.wav" };
        }
        catch {
            // Fall through to raw MediaRecorder container if browser decodeAudioData is unavailable
        }
        finally {
            if (ctx && typeof ctx.close === "function") {
                void ctx.close().catch(() => { });
            }
        }
    }
    return {
        blob,
        filename: inferAudioFilenameFromMime(mimeType || blob?.type),
    };
}
