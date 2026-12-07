"""Sarvam Text Translation API client (`sarvam-translate:v1`).

Official endpoint specification:
- Endpoint: POST https://api.sarvam.ai/translate
- Auth header: api-subscription-key
- Model: sarvam-translate:v1 (2,000-character limit per request)
"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any

import httpx

from backend.core.config import Settings
from backend.core.exceptions import (
    ExternalModelConfigurationError,
    ExternalModelInferenceError,
    ValidationError,
)
from backend.core.logging import redact_secrets
from backend.integrations.speech.http_utils import (
    execute_with_bounded_retry,
    extract_safe_error_message,
    is_quota_error_payload,
)

logger = logging.getLogger(__name__)

SARVAM_MAX_INPUT_CHARS = 2000
SARVAM_SAFE_CHUNK_CHARS = 1800

# All 23 languages officially supported by sarvam-translate:v1
_LANGUAGE_TO_SARVAM: dict[str, str] = {
    "en": "en-IN",
    "en-in": "en-IN",
    "english": "en-IN",
    "hi": "hi-IN",
    "hi-in": "hi-IN",
    "hindi": "hi-IN",
    "or": "od-IN",
    "od": "od-IN",
    "od-in": "od-IN",
    "or-in": "od-IN",
    "odia": "od-IN",
    "oriya": "od-IN",
    "bn": "bn-IN",
    "bn-in": "bn-IN",
    "bengali": "bn-IN",
    "as": "as-IN",
    "as-in": "as-IN",
    "assamese": "as-IN",
    "mr": "mr-IN",
    "mr-in": "mr-IN",
    "marathi": "mr-IN",
    "gu": "gu-IN",
    "gu-in": "gu-IN",
    "gujarati": "gu-IN",
    "ta": "ta-IN",
    "ta-in": "ta-IN",
    "tamil": "ta-IN",
    "te": "te-IN",
    "te-in": "te-IN",
    "telugu": "te-IN",
    "kn": "kn-IN",
    "kn-in": "kn-IN",
    "kannada": "kn-IN",
    "ml": "ml-IN",
    "ml-in": "ml-IN",
    "malayalam": "ml-IN",
    "pa": "pa-IN",
    "pa-in": "pa-IN",
    "punjabi": "pa-IN",
    "brx": "brx-IN",
    "brx-in": "brx-IN",
    "bodo": "brx-IN",
    "doi": "doi-IN",
    "doi-in": "doi-IN",
    "dogri": "doi-IN",
    "kok": "kok-IN",
    "kok-in": "kok-IN",
    "konkani": "kok-IN",
    "ks": "ks-IN",
    "ks-in": "ks-IN",
    "kashmiri": "ks-IN",
    "mai": "mai-IN",
    "mai-in": "mai-IN",
    "maithili": "mai-IN",
    "mni": "mni-IN",
    "mni-in": "mni-IN",
    "manipuri": "mni-IN",
    "ne": "ne-IN",
    "ne-in": "ne-IN",
    "nepali": "ne-IN",
    "sa": "sa-IN",
    "sa-in": "sa-IN",
    "sanskrit": "sa-IN",
    "sat": "sat-IN",
    "sat-in": "sat-IN",
    "santali": "sat-IN",
    "sd": "sd-IN",
    "sd-in": "sd-IN",
    "sindhi": "sd-IN",
    "ur": "ur-IN",
    "ur-in": "ur-IN",
    "urdu": "ur-IN",
}

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?।॥])\s+")
_WORD_SPLIT_RE = re.compile(r"\s+")


@dataclass(slots=True)
class TextChunk:
    """Single safe translation chunk with its trailing whitespace separator."""

    text: str
    trailing_separator: str = ""


@dataclass(slots=True)
class SarvamTranslationResult:
    """Structured result returned by SarvamTranslateClient."""

    translated_text: str
    source_language_code: str
    target_language_code: str
    model: str
    request_ids: list[str] = field(default_factory=list)
    chunk_count: int = 1
    latency_ms: int = 0
    provider: str = "sarvam"


def to_sarvam_language_code(code: str) -> str:
    """Convert an application language code or name to a Sarvam BCP-47 language code.

    Raises ValidationError with code `unsupported_language_pair` when unsupported.
    """
    normalized = (code or "").strip().lower().replace("_", "-")
    mapped = _LANGUAGE_TO_SARVAM.get(normalized)
    if not mapped:
        raise ValidationError(
            f"Sarvam Translate ({'sarvam-translate:v1'}) does not support language '{code}'. "
            "Supported codes include en-IN, od-IN (or), hi-IN, bn-IN, as-IN, mr-IN, gu-IN, ta-IN, te-IN, kn-IN, ml-IN, pa-IN.",
            code="unsupported_language_pair",
            details={"provider": "sarvam", "language": code},
        )
    return mapped


def is_language_supported_by_sarvam(code: str) -> bool:
    """Return True if the given language code/name is supported by sarvam-translate:v1."""
    normalized = (code or "").strip().lower().replace("_", "-")
    return normalized in _LANGUAGE_TO_SARVAM


def _split_with_separators(text: str, pattern: str | re.Pattern[str]) -> list[tuple[str, str]]:
    """Split text into `(segment, following_separator)` pairs without losing delimiters."""
    regex = re.compile(pattern) if isinstance(pattern, str) else pattern
    parts: list[tuple[str, str]] = []
    pos = 0
    for match in regex.finditer(text):
        seg = text[pos:match.start()]
        sep = match.group(0)
        parts.append((seg, sep))
        pos = match.end()
    if pos < len(text):
        parts.append((text[pos:], ""))
    elif parts and pos == len(text):
        pass
    return [(seg, sep) for seg, sep in parts if seg or sep]


def _pack_units(
    units: list[tuple[str, str]],
    max_chars: int,
    overflow_splitter: Any | None = None,
) -> list[TextChunk]:
    """Pack `(unit_text, trailing_separator)` tuples greedily up to `max_chars`."""
    chunks: list[TextChunk] = []
    current_parts: list[str] = []
    current_len = 0

    def flush() -> None:
        nonlocal current_parts, current_len
        if not current_parts:
            return
        # Exclude trailing separator from the chunk sent for translation; carry it on TextChunk
        combined = "".join(current_parts)
        chunks.append(TextChunk(text=combined, trailing_separator=""))
        current_parts = []
        current_len = 0

    for idx, (unit_text, sep) in enumerate(units):
        if len(unit_text) > max_chars:
            flush()
            if overflow_splitter is not None:
                sub_chunks = overflow_splitter(unit_text)
                if sub_chunks:
                    sub_chunks[-1].trailing_separator = sep
                chunks.extend(sub_chunks)
            else:
                # Last-resort hard split for unbroken tokens longer than max_chars
                for start in range(0, len(unit_text), max_chars):
                    piece = unit_text[start : start + max_chars]
                    trailing = sep if start + max_chars >= len(unit_text) else ""
                    chunks.append(TextChunk(text=piece, trailing_separator=trailing))
            continue

        join_prefix = ""
        if current_parts:
            # Separator from previous chunk was already appended unless we attach it on flush.
            pass

        candidate_addition_len = len(unit_text)
        if current_parts and current_len + candidate_addition_len > max_chars:
            # Attach previous unit's separator to the finalized chunk
            flush()

        current_parts.append(unit_text)
        current_len += len(unit_text)
        is_last = idx == len(units) - 1
        if sep:
            if not is_last and current_len + len(sep) <= max_chars:
                current_parts.append(sep)
                current_len += len(sep)
            else:
                # Attach separator outside API text boundary
                chunks.append(TextChunk(text="".join(current_parts), trailing_separator=sep))
                current_parts = []
                current_len = 0

    flush()
    return chunks


def _split_by_words(text: str, max_chars: int) -> list[TextChunk]:
    units = _split_with_separators(text, _WORD_SPLIT_RE)
    return _pack_units(units, max_chars, overflow_splitter=None)


def _split_by_sentences(text: str, max_chars: int) -> list[TextChunk]:
    units = _split_with_separators(text, _SENTENCE_SPLIT_RE)
    return _pack_units(units, max_chars, overflow_splitter=lambda seg: _split_by_words(seg, max_chars))


def _split_by_newlines(text: str, max_chars: int) -> list[TextChunk]:
    units = _split_with_separators(text, r"\n")
    return _pack_units(units, max_chars, overflow_splitter=lambda seg: _split_by_sentences(seg, max_chars))


def chunk_text_for_translation(
    text: str,
    *,
    max_chars: int = SARVAM_SAFE_CHUNK_CHARS,
) -> list[TextChunk]:
    """Split text cleanly along paragraph -> line -> sentence -> word boundaries under `max_chars`."""
    if max_chars <= 0 or max_chars > SARVAM_MAX_INPUT_CHARS:
        raise ValueError(f"max_chars must be between 1 and {SARVAM_MAX_INPUT_CHARS}, got {max_chars}")
    if not text:
        return []
    if len(text) <= max_chars:
        return [TextChunk(text=text, trailing_separator="")]

    paragraphs = _split_with_separators(text, r"\n{2,}")
    return _pack_units(
        paragraphs,
        max_chars,
        overflow_splitter=lambda seg: _split_by_newlines(seg, max_chars),
    )


class SarvamTranslateClient:
    """Official REST client for Sarvam Text Translation (`POST /translate`)."""

    def __init__(
        self,
        settings: Settings,
        *,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.settings = settings
        self.http_client = http_client

    @property
    def base_url(self) -> str:
        return self.settings.sarvam_base_url.rstrip("/")

    @property
    def model_id(self) -> str:
        return self.settings.sarvam_translate_model

    @property
    def timeout_seconds(self) -> float:
        return float(self.settings.sarvam_translate_timeout_seconds)

    @property
    def max_retries(self) -> int:
        return int(self.settings.speech_http_max_retries)

    @property
    def max_chunk_chars(self) -> int:
        return SARVAM_SAFE_CHUNK_CHARS

    def _raw_api_key(self) -> str:
        raw = self.settings.sarvam_api_key
        if raw is None:
            return ""
        if hasattr(raw, "get_secret_value"):
            return raw.get_secret_value().strip()
        return str(raw).strip()

    def is_configured(self) -> bool:
        """Return True when SARVAM_API_KEY is configured."""
        return bool(self._raw_api_key())

    def _require_api_key(self) -> str:
        key = self._raw_api_key()
        if not key:
            raise ExternalModelConfigurationError(
                "Sarvam Translate requires SARVAM_API_KEY in backend .env or environment variables.",
                code="sarvam_not_configured",
                details={"provider": "sarvam"},
            )
        return key

    def translate_text(
        self,
        *,
        text: str,
        source_language: str,
        target_language: str,
        mode: str = "formal",
        enable_preprocessing: bool = False,
        speaker_gender: str | None = None,
    ) -> SarvamTranslationResult:
        """Translate text via Sarvam Translate, enforcing the 2,000-character limit safely."""
        api_key = self._require_api_key()
        src_bcp47 = to_sarvam_language_code(source_language)
        tgt_bcp47 = to_sarvam_language_code(target_language)

        if not text or not text.strip():
            return SarvamTranslationResult(
                translated_text=text,
                source_language_code=src_bcp47,
                target_language_code=tgt_bcp47,
                model=self.model_id,
                request_ids=[],
                chunk_count=0,
                latency_ms=0,
            )

        if src_bcp47 == tgt_bcp47:
            return SarvamTranslationResult(
                translated_text=text,
                source_language_code=src_bcp47,
                target_language_code=tgt_bcp47,
                model=self.model_id,
                request_ids=[],
                chunk_count=0,
                latency_ms=0,
            )

        chunks = chunk_text_for_translation(text, max_chars=self.max_chunk_chars)
        translated_pieces: list[str] = []
        request_ids: list[str] = []
        start_time = time.perf_counter()

        for chunk in chunks:
            raw_chunk = chunk.text
            if not raw_chunk.strip():
                translated_pieces.append(raw_chunk + chunk.trailing_separator)
                continue

            leading_ws_len = len(raw_chunk) - len(raw_chunk.lstrip())
            trailing_ws_len = len(raw_chunk) - len(raw_chunk.rstrip())
            leading_ws = raw_chunk[:leading_ws_len]
            trailing_ws = raw_chunk[len(raw_chunk) - trailing_ws_len :] if trailing_ws_len else ""
            core_text = raw_chunk.strip()

            chunk_translated, req_id = self._translate_single_chunk(
                api_key=api_key,
                text=core_text,
                source_language_code=src_bcp47,
                target_language_code=tgt_bcp47,
                mode=mode,
                enable_preprocessing=enable_preprocessing,
                speaker_gender=speaker_gender,
            )
            if req_id:
                request_ids.append(req_id)
            translated_pieces.append(f"{leading_ws}{chunk_translated}{trailing_ws}{chunk.trailing_separator}")

        elapsed_ms = int((time.perf_counter() - start_time) * 1000)
        return SarvamTranslationResult(
            translated_text="".join(translated_pieces),
            source_language_code=src_bcp47,
            target_language_code=tgt_bcp47,
            model=self.model_id,
            request_ids=request_ids,
            chunk_count=len(chunks),
            latency_ms=elapsed_ms,
        )

    def _translate_single_chunk(
        self,
        *,
        api_key: str,
        text: str,
        source_language_code: str,
        target_language_code: str,
        mode: str = "formal",
        enable_preprocessing: bool = False,
        speaker_gender: str | None = None,
    ) -> tuple[str, str | None]:
        if len(text) > SARVAM_MAX_INPUT_CHARS:
            raise ValidationError(
                f"Sarvam Translate chunk exceeded {SARVAM_MAX_INPUT_CHARS} characters ({len(text)}).",
                code="sarvam_input_too_long",
                details={"provider": "sarvam", "length": len(text), "max_chars": SARVAM_MAX_INPUT_CHARS},
            )

        url = f"{self.base_url}/translate"
        headers = {
            "api-subscription-key": api_key,
            "Content-Type": "application/json",
        }
        payload: dict[str, Any] = {
            "input": text,
            "source_language_code": source_language_code,
            "target_language_code": target_language_code,
            "model": self.model_id,
            "mode": mode,
            "enable_preprocessing": enable_preprocessing,
        }
        if speaker_gender:
            payload["speaker_gender"] = speaker_gender

        try:
            response = execute_with_bounded_retry(
                method="POST",
                url=url,
                headers=headers,
                timeout_seconds=self.timeout_seconds,
                max_retries=self.max_retries,
                http_client=self.http_client,
                json=payload,
            )
        except httpx.TimeoutException as exc:
            raise ExternalModelInferenceError(
                "Sarvam Translate request timed out before returning a translation.",
                code="sarvam_timeout",
                status_code=504,
                details={
                    "provider": "sarvam",
                    "failure_category": "timeout",
                    "timeout_seconds": self.timeout_seconds,
                },
            ) from exc
        except httpx.RequestError as exc:
            err_msg = self._scrub_secret(redact_secrets(str(exc)), api_key)
            raise ExternalModelInferenceError(
                f"Sarvam Translate network error: {err_msg}",
                code="sarvam_transport_error",
                status_code=502,
                details={"provider": "sarvam", "failure_category": "temporary_outage"},
            ) from exc

        if response.status_code != 200:
            self._raise_for_error_response(response, api_key=api_key)

        try:
            data = response.json()
        except ValueError as exc:
            raise ExternalModelInferenceError(
                "Sarvam Translate returned non-JSON output.",
                code="sarvam_malformed_response",
                status_code=502,
                details={"provider": "sarvam", "failure_category": "malformed_response"},
            ) from exc

        if not isinstance(data, dict):
            raise ExternalModelInferenceError(
                "Sarvam Translate returned an unexpected JSON payload.",
                code="sarvam_malformed_response",
                status_code=502,
                details={"provider": "sarvam", "failure_category": "malformed_response"},
            )

        translated = data.get("translated_text")
        if not isinstance(translated, str) or not translated.strip():
            raise ExternalModelInferenceError(
                "Sarvam Translate returned an empty translation output.",
                code="sarvam_malformed_response",
                status_code=502,
                details={"provider": "sarvam", "failure_category": "malformed_response"},
            )

        request_id = data.get("request_id")
        return translated.strip(), str(request_id) if request_id else None

    @staticmethod
    def _scrub_secret(text: str, api_key: str) -> str:
        if api_key and api_key in text:
            return text.replace(api_key, "[REDACTED]")
        return text

    def _raise_for_error_response(self, response: httpx.Response, *, api_key: str = "") -> None:
        status = response.status_code
        msg = self._scrub_secret(
            extract_safe_error_message(response, fallback=f"Sarvam Translate failed with HTTP {status}."),
            api_key,
        )

        if status in {401, 403}:
            raise ExternalModelInferenceError(
                f"Sarvam Translate authentication failed: {msg}",
                code="sarvam_auth_error",
                status_code=status,
                details={"provider": "sarvam", "failure_category": "auth_error", "http_status": status},
            )

        if status == 402 or is_quota_error_payload(response, msg):
            raise ExternalModelInferenceError(
                f"Sarvam Translate quota or credits exhausted: {msg}",
                code="sarvam_quota_exhausted",
                status_code=429 if status == 429 else 402,
                details={"provider": "sarvam", "failure_category": "quota_exhausted", "http_status": status},
            )

        if status == 429:
            raise ExternalModelInferenceError(
                f"Sarvam Translate rate limit exceeded: {msg}",
                code="sarvam_rate_limited",
                status_code=429,
                details={"provider": "sarvam", "failure_category": "rate_limited", "http_status": 429},
            )

        if status in {400, 404, 422}:
            raise ValidationError(
                f"Sarvam Translate rejected request: {msg}",
                code="sarvam_bad_request",
                details={"provider": "sarvam", "http_status": status},
            )

        if status >= 500:
            raise ExternalModelInferenceError(
                f"Sarvam Translate service is temporarily unavailable (HTTP {status}): {msg}",
                code="sarvam_outage",
                status_code=502,
                details={"provider": "sarvam", "failure_category": "temporary_outage", "http_status": status},
            )

        raise ExternalModelInferenceError(
            f"Sarvam Translate unexpected failure (HTTP {status}): {msg}",
            code="sarvam_api_error",
            status_code=502,
            details={"provider": "sarvam", "failure_category": "api_error", "http_status": status},
        )
