# Multilingual Voice Processing & Speech-Integrated Learning Assistant (Module 8)

## Architecture Overview

Module 8 adds local-first speech-to-text (STT), transcription review and technical terminology correction, academic speech normalization, text-to-speech (TTS) playback, audio validation/storage, and voice job tracking directly on top of the Phase 4 **Learning Assistant**, Phase 3 **Privacy Engine**, and shared **ProcessingJob** schema.

- **No duplicate RAG/chatbot**: All voice questions route through `LearningAssistantService` (`send_message`, `explain_selection`, `summarize_section`, `compare_concepts`, `generate_quiz`), preserving document scope, learning mode, conversation history, and verified block citations.
- **No always-on listening**: Recording and audio upload must be explicitly initiated by the user (`push_to_talk`, `confirm_before_submit`, `direct_question`, `listen_to_answer`, `follow_up`).

## Local Speech Providers & Hardware Footprint (16 GB MacBook Target)

### Speech-to-Text (`SpeechToTextProtocol`)
- **Primary Adapter**: `FasterWhisperSttProvider` (`faster-whisper` using CPU + `int8` quantization via `ctranslate2`).
- **Model Sizing Guidance**:
  - `tiny`: ~75 MB download, ~400 MB RAM — fastest, lower technical/Indian-language accuracy.
  - `base` (default): ~145 MB download (`int8`), ~650 MB RAM — balanced speed and accuracy for English and common multilingual phrases.
  - `small`: ~480 MB download, ~1.5 GB RAM — stronger multilingual accuracy while fitting comfortably in 16 GB RAM.
- **Safety Controls**: Lazy model loading, cached in-process reuse, explicit `unload_models()`, long WAV segment chunking (`MATLP_STT_CHUNK_SECONDS=30`), timeout guard (`MATLP_STT_TIMEOUT_SECONDS=120`), and `MATLP_STT_ALLOW_MODEL_DOWNLOAD=false` by default so large weights are never downloaded silently without user awareness.

### Text-to-Speech (`TextToSpeechProtocol`)
- **`MacOsSayTtsProvider`** (default on macOS): Local `/usr/bin/say` synthesis producing validated 22.05 kHz 16-bit PCM WAV (and M4A via `afconvert` where needed). Uses only voices actually installed on the host. Note: in headless/restricted sandboxes without access to macOS CoreAudio speech services, `say` may produce zero-frame audio which `TextToSpeechService` rejects cleanly rather than serving empty audio.
- **`PiperTtsProvider`** (`MATLP_TTS_PROVIDER=piper`): Cross-platform local neural ONNX adapter reading `.onnx` voice files from `MATLP_TTS_MODEL_DIR` without automatic archive downloads.

## Language & Voice Capability Matrix

Queries `GET /api/v1/voice/languages` and `GET /api/v1/voice/voices` report live installed capabilities via `VoiceLanguageRegistry`:

- **STT Support (`Faster-Whisper` CPU)**:
  - Strong: `en`, `es`, `fr`, `de`
  - Good / Moderate: `hi`, `bn`, `mr`, `gu`, `ta`, `te`, `kn`, `ml`, `pa`, `ja`
  - Experimental / Limited: `or` (Odia), `as` (Assamese) — automatically flagged with `language_uncertain=true` for user confirmation/editing.
- **TTS Support (checked dynamically at runtime)**:
  - Preinstalled macOS voices typically include `en` (`Rishi`, `Samantha`, `Daniel`), `hi` (`Lekha`), `bn` (`Piya`), `ta` (`Vani`), `te` (`Geeta`), `kn` (`Soumya`), plus `es`, `fr`, `de`, `ja`.
  - Languages without an installed local voice (such as `or`, `as`, `mr`, `gu`, `ml`, `pa` unless custom Piper `.onnx` voices are provided) return `tts_status="unavailable"` while **still delivering the assistant's full text answer and citations**. Silent wrong-language substitution is strictly disabled.

## Supported Audio Formats & Local Decoders

`AudioValidator` validates file extensions, MIME consistency, size limits, duration limits, sample rate, channel count, and **actual binary headers** (never trusting file extensions alone):
- `wav`: Validated via stdlib `wave` (`RIFF`/`WAVE`). Supports automatic time-offset chunking for long recordings.
- `flac`: `fLaC` + `STREAMINFO` inspection.
- `mp3`: Optional `ID3v2` + MPEG audio frame sync header inspection.
- `m4a`: ISO-BMFF `ftyp` + `moov`/`mvhd` container inspection.
- `webm`: EBML header + `webm` DocType verification.

*Note on FFmpeg*: Compressed formats (`mp3`, `m4a`, `flac`, `webm`) rely on FFmpeg (`brew install ffmpeg`) or PyAV (`pip install av`) when transcoding or running compressed audio through Faster-Whisper locally.

## Privacy, Logs & Audio Retention

- **No raw audio/transcripts in logs**: Logs only emit IDs, duration, language codes, counts, and status codes.
- **Phase 3 Privacy Scan**: Every transcription is scanned with `PrivacyDetectionEngine`. If sensitive PII entities are detected, submission to the Learning Assistant pauses at `awaiting_confirmation` until the user edits, masks (`apply_privacy_masking=true`), or explicitly authorizes submission (`approve_sensitive_transmission=true`).
- **Retention**: Controlled via `MATLP_AUDIO_RETENTION_ENABLED`. When `false`, raw uploaded user audio bytes are purged immediately after STT completes while keeping sanitized metadata and deleting any temporary files deterministically.
- **External Providers**: Disabled by default (`MATLP_ALLOW_EXTERNAL_SPEECH_PROVIDERS=false`).

## Configuration Reference

| Variable | Default | Description |
| --- | --- | --- |
| `MATLP_STT_PROVIDER` | `faster_whisper` | STT backend (`faster_whisper`) |
| `MATLP_STT_MODEL` | `base` | Whisper size (`tiny`, `base`, `small`, `medium`) |
| `MATLP_STT_COMPUTE_TYPE` | `int8` | CPU quantization mode |
| `MATLP_STT_CHUNK_SECONDS` | `30` | Chunk window for long WAV audio |
| `MATLP_STT_TIMEOUT_SECONDS` | `120.0` | STT execution timeout |
| `MATLP_STT_ALLOW_MODEL_DOWNLOAD` | `false` | Allow downloading missing HuggingFace Whisper weights |
| `MATLP_TTS_PROVIDER` | `macos_say` | TTS backend (`macos_say` or `piper`) |
| `MATLP_TTS_VOICE` | *(unset)* | Optional default voice override |
| `MATLP_TTS_MODEL_DIR` | `./data/models/tts` | Local directory for Piper `.onnx` voice models |
| `MATLP_AUDIO_MAX_SIZE_MB` | `25` | Max audio upload size (MB) |
| `MATLP_AUDIO_MAX_DURATION_SECONDS` | `600` | Max audio duration (seconds) |
| `MATLP_AUDIO_RETENTION_ENABLED` | `true` | Retain uploaded input audio binaries after processing |
| `MATLP_AUDIO_STORAGE_PATH` | `voice/audio` | Relative storage key prefix for voice audio |
| `MATLP_ALLOW_EXTERNAL_SPEECH_PROVIDERS` | `false` | Explicit opt-in before non-local speech APIs can run |

## Frontend Integration Contract (Phase 8 Readiness)

UI clients should track clear interactive states aligned with backend `JobStatus`:
1. **Recording** (browser MediaRecorder, explicit user start/stop only — no passive listener)
2. **Uploading** (`POST /api/v1/voice/audio/upload` or multipart `/api/v1/voice/interact`)
3. **Transcribing** (`transcribing` via `GET /api/v1/voice/jobs/{job_id}`)
4. **Awaiting Confirmation** (`awaiting_confirmation` -> preview segments/timestamps + privacy warnings + edit via `PATCH /api/v1/voice/transcriptions/{transcription_id}`)
5. **Generating Answer** (`POST /api/v1/voice/transcriptions/{transcription_id}/submit` -> renders grounded assistant answer + page/block citations)
6. **Generating Audio & Playback** (`synthesizing_audio` -> `GET /api/v1/voice/audio/{audio_id}/download` with play/pause/stop controls; falls back cleanly to text-only if `tts_status="unavailable"`).

## Troubleshooting

- **`stt_engine_unavailable`**: Install optional Faster-Whisper locally (`pip install faster-whisper`) and pre-download a small/base model or set `MATLP_STT_ALLOW_MODEL_DOWNLOAD=true`.
- **Zero-frame `macos_say` audio in headless terminals**: macOS SpeechSynthesisServer may be unreachable in restricted sandboxes; run FastAPI in a standard desktop user session or switch `MATLP_TTS_PROVIDER=piper` with local `.onnx` models.
- **Compressed audio warning**: Install FFmpeg (`brew install ffmpeg`) for local MP3/M4A/FLAC/WebM decoding.
