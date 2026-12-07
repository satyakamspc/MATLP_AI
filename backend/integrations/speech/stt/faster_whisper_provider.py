"""Local Faster-Whisper STT adapter optimized for 16 GB CPU / Apple Silicon execution."""

from __future__ import annotations

import importlib.util
import math
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from pathlib import Path
from threading import Lock
from typing import Any

from backend.core.logging import get_logger
from backend.integrations.speech.stt.base import (
    SttInferenceError,
    SttModelLoadError,
    SttSegmentResult,
    SttTimeoutError,
    SttUnavailableError,
)

logger = get_logger(__name__)

_WHISPER_MODEL_REQUIREMENTS: dict[str, dict[str, str]] = {
    "tiny": {"approx_download_mb": "75", "approx_ram_mb": "400"},
    "base": {"approx_download_mb": "145", "approx_ram_mb": "650"},
    "small": {"approx_download_mb": "480", "approx_ram_mb": "1500"},
    "medium": {"approx_download_mb": "1500", "approx_ram_mb": "3500"},
}


class FasterWhisperSttProvider:
    """CPU-compatible Faster-Whisper provider with lazy model loading and cache reuse.

    Implements ``SpeechToTextProtocol`` (``transcribe(audio_bytes, language=...)``).
    Never downloads large models unless ``allow_model_download=True``.
    """

    provider_name = "faster_whisper"
    _model_cache: dict[tuple[str, str, str], Any] = {}
    _cache_lock: Lock = Lock()

    def __init__(
        self,
        *,
        model_size: str = "base",
        compute_type: str = "int8",
        device: str = "cpu",
        allow_model_download: bool = False,
        timeout_seconds: float = 120.0,
    ) -> None:
        self.model_size = model_size
        self.compute_type = compute_type
        self.device = device
        self.allow_model_download = allow_model_download
        self.timeout_seconds = timeout_seconds
        self.model_id = f"faster-whisper/{model_size}"

    def is_available(self) -> bool:
        """Return True if the optional faster_whisper library is installed."""
        return importlib.util.find_spec("faster_whisper") is not None

    def is_model_cached(self) -> bool:
        """Return True if the configured Whisper model exists locally without downloading."""
        if Path(self.model_size).is_dir():
            return True
        if self.is_available():
            try:
                from faster_whisper.utils import download_model  # type: ignore[import-not-found]

                download_model(self.model_size, local_files_only=True)
                return True
            except Exception:
                return False
        if importlib.util.find_spec("huggingface_hub") is not None and "/" not in self.model_size:
            try:
                from huggingface_hub import snapshot_download

                snapshot_download(
                    repo_id=f"Systran/faster-whisper-{self.model_size}",
                    local_files_only=True,
                )
                return True
            except Exception:
                return False
        return False

    def model_requirements(self) -> dict[str, str]:
        """Return approximate download and RAM footprint for the configured model."""
        return _WHISPER_MODEL_REQUIREMENTS.get(
            self.model_size,
            {"approx_download_mb": "unknown", "approx_ram_mb": "unknown"},
        )

    def _get_or_load_model(self) -> Any:
        if not self.is_available():
            req = self.model_requirements()
            install_hint = "uv pip install faster-whisper"
            raise SttUnavailableError(
                "Local STT dependency 'faster-whisper' is not installed. "
                f"Install it locally (`{install_hint}`) or configure an available STT provider "
                f"(model '{self.model_size}' ~{req['approx_download_mb']} MB download, "
                f"~{req['approx_ram_mb']} MB RAM).",
                code="stt_engine_unavailable",
                details={
                    "provider": self.provider_name,
                    "model_size": self.model_size,
                    "requirements": req,
                    "install_hint": install_hint,
                },
            )

        cache_key = (self.model_size, self.compute_type, self.device)
        with self._cache_lock:
            if cache_key in self._model_cache:
                return self._model_cache[cache_key]

            try:
                from faster_whisper import WhisperModel  # type: ignore[import-not-found]
            except ImportError as exc:
                raise SttUnavailableError(
                    f"Unable to import faster_whisper: {exc}",
                    code="stt_engine_unavailable",
                ) from exc

            try:
                model = WhisperModel(
                    self.model_size,
                    device=self.device,
                    compute_type=self.compute_type,
                    local_files_only=not self.allow_model_download,
                )
            except Exception as exc:
                req = self.model_requirements()
                download_hint = (
                    f"Set MATLP_STT_ALLOW_MODEL_DOWNLOAD=true once or run "
                    f"`huggingface-cli download Systran/faster-whisper-{self.model_size}`."
                )
                raise SttModelLoadError(
                    f"Failed to load Whisper model '{self.model_size}' locally: {exc}. "
                    f"Automatic large downloads are {'enabled' if self.allow_model_download else 'disabled'} "
                    f"(~{req['approx_download_mb']} MB). {download_hint}",
                    details={
                        "provider": self.provider_name,
                        "model_size": self.model_size,
                        "allow_model_download": self.allow_model_download,
                        "requirements": req,
                        "download_hint": download_hint,
                    },
                ) from exc

            self._model_cache[cache_key] = model
            return model

    @classmethod
    def unload_models(cls) -> int:
        """Release cached STT models from memory (helps on 16 GB machines)."""
        with cls._cache_lock:
            count = len(cls._model_cache)
            cls._model_cache.clear()
            return count

    def transcribe(
        self,
        audio_bytes: bytes,
        *,
        language: str | None = None,
        audio_format: str = "wav",
    ) -> dict[str, Any]:
        """Recognize speech from audio bytes with timeout guard and temp-file cleanup."""
        model = self._get_or_load_model()
        suffix = f".{audio_format.lower().lstrip('.') or 'wav'}"
        tmp_path: str | None = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(audio_bytes)
                tmp_path = tmp.name

            def _decode_audio_compat(path: str) -> Any:
                """Decode audio via PyAV without `metadata_errors` for PyAV >= 19 compatibility."""
                import io
                import av  # type: ignore[import-not-found]
                import numpy as np  # type: ignore[import-not-found]

                resampler = av.audio.resampler.AudioResampler(format="s16", layout="mono", rate=16000)
                raw = io.BytesIO()
                with av.open(path, mode="r") as container:
                    for frame in container.decode(audio=0):
                        for resampled in resampler.resample(frame):
                            raw.write(resampled.to_ndarray().tobytes())
                    for resampled in resampler.resample(None):
                        raw.write(resampled.to_ndarray().tobytes())
                return np.frombuffer(raw.getvalue(), dtype=np.int16).astype(np.float32) / 32768.0

            def _run() -> dict[str, Any]:
                whisper_lang = None if not language or language == "auto" else language
                try:
                    segments_iter, info = model.transcribe(
                        tmp_path,
                        language=whisper_lang,
                        vad_filter=True,
                        beam_size=3,
                    )
                except TypeError as exc:
                    if "metadata_errors" not in str(exc):
                        raise
                    audio_array = _decode_audio_compat(tmp_path)
                    segments_iter, info = model.transcribe(
                        audio_array,
                        language=whisper_lang,
                        vad_filter=True,
                        beam_size=3,
                    )
                segments: list[dict[str, Any]] = []
                text_parts: list[str] = []
                for idx, seg in enumerate(segments_iter):
                    seg_text = str(getattr(seg, "text", "") or "").strip()
                    avg_logprob = getattr(seg, "avg_logprob", None)
                    conf: float | None = None
                    if isinstance(avg_logprob, (int, float)) and not math.isnan(avg_logprob):
                        # Convert log-probability in [-5, 0] monotonically without fabricating
                        conf = round(max(0.0, min(1.0, math.exp(float(avg_logprob)))), 4)
                    segments.append(
                        {
                            "index": idx,
                            "start_seconds": round(float(getattr(seg, "start", 0.0)), 3),
                            "end_seconds": round(float(getattr(seg, "end", 0.0)), 3),
                            "text": seg_text,
                            "confidence": conf,
                        }
                    )
                    if seg_text:
                        text_parts.append(seg_text)

                detected = getattr(info, "language", None)
                prob = getattr(info, "language_probability", None)
                prob_clean = (
                    round(max(0.0, min(1.0, float(prob))), 4)
                    if isinstance(prob, (int, float))
                    else None
                )
                return {
                    "text": " ".join(text_parts).strip(),
                    "language": detected,
                    "language_probability": prob_clean,
                    "segments": segments,
                    "provider": self.provider_name,
                    "model_id": self.model_id,
                }

            executor = ThreadPoolExecutor(max_workers=1)
            future = executor.submit(_run)
            try:
                return future.result(timeout=self.timeout_seconds)
            except FutureTimeout as exc:
                raise SttTimeoutError(
                    f"STT transcription timed out after {self.timeout_seconds:.1f}s.",
                    details={"provider": self.provider_name, "timeout_seconds": self.timeout_seconds},
                ) from exc
            except (SttUnavailableError, SttModelLoadError, SttTimeoutError):
                raise
            except Exception as exc:
                raise SttInferenceError(
                    f"STT inference failed: {exc}",
                    details={"provider": self.provider_name, "model_id": self.model_id},
                ) from exc
            finally:
                executor.shutdown(wait=False)
        finally:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.unlink(Path(tmp_path))
                except OSError:
                    logger.warning("Failed to remove temporary STT audio file")
