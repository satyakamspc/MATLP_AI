"""Centralized website-wide AI provider health, quota cooldown, and recovery state manager."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import threading
import time
from typing import Any

from backend.core.logging import redact_secrets


@dataclass
class ProviderHealthRecord:
    """Mutable per-provider runtime health, quota cooldown, and audit counters."""

    provider_id: str
    display_name: str
    configured: bool = False
    quota_exhausted_until_monotonic: float | None = None
    cooldown_seconds: float = 300.0
    last_failure_at: datetime | None = None
    last_failure_category: str | None = None
    last_failure_reason: str | None = None
    last_success_at: datetime | None = None
    total_successes: int = 0
    total_failures: int = 0

    def is_in_quota_cooldown(self) -> bool:
        if self.quota_exhausted_until_monotonic is None:
            return False
        if time.monotonic() >= self.quota_exhausted_until_monotonic:
            self.quota_exhausted_until_monotonic = None
            return False
        return True

    def remaining_cooldown_seconds(self) -> int:
        if self.quota_exhausted_until_monotonic is None:
            return 0
        now = time.monotonic()
        if now >= self.quota_exhausted_until_monotonic:
            self.quota_exhausted_until_monotonic = None
            return 0
        return max(0, int(round(self.quota_exhausted_until_monotonic - now)))

    def to_snapshot(self) -> dict[str, Any]:
        exhausted = self.is_in_quota_cooldown()
        remaining = self.remaining_cooldown_seconds()
        available = self.configured and not exhausted
        return {
            "provider_id": self.provider_id,
            "display_name": self.display_name,
            "configured": self.configured,
            "available": available,
            "quota_exhausted": exhausted,
            "cooldown_remaining_seconds": remaining,
            "last_failure_at": self.last_failure_at.isoformat() if self.last_failure_at else None,
            "last_failure_category": self.last_failure_category,
            "last_failure_reason": self.last_failure_reason,
            "last_success_at": self.last_success_at.isoformat() if self.last_success_at else None,
            "total_successes": self.total_successes,
            "total_failures": self.total_failures,
        }


class AIProviderHealthManager:
    """Tracks availability, quota exhaustion cooldowns, and recovery across every AI provider."""

    _DISPLAY_NAMES: dict[str, str] = {
        "granite": "IBM watsonx.ai Granite",
        "groq_llm": "Groq LLM",
        "sarvam_translate": "Sarvam AI Translate",
        "sarvam_stt": "Sarvam AI STT",
        "groq_stt": "Groq Whisper STT",
        "sarvam_tts": "Sarvam Bulbul TTS",
        "elevenlabs_tts": "ElevenLabs TTS",
    }

    def __init__(self, *, quota_cooldown_seconds: float = 300.0) -> None:
        self.quota_cooldown_seconds = max(10.0, float(quota_cooldown_seconds))
        self._lock = threading.Lock()
        self._records: dict[str, ProviderHealthRecord] = {
            pid: ProviderHealthRecord(
                provider_id=pid,
                display_name=label,
                cooldown_seconds=self.quota_cooldown_seconds,
            )
            for pid, label in self._DISPLAY_NAMES.items()
        }

    def _get_or_create_unlocked(self, provider_id: str) -> ProviderHealthRecord:
        norm = provider_id.strip().lower()
        if norm not in self._records:
            self._records[norm] = ProviderHealthRecord(
                provider_id=norm,
                display_name=self._DISPLAY_NAMES.get(norm, norm),
                cooldown_seconds=self.quota_cooldown_seconds,
            )
        return self._records[norm]

    def set_configured(self, provider_id: str, configured: bool) -> None:
        with self._lock:
            rec = self._get_or_create_unlocked(provider_id)
            rec.configured = bool(configured)

    def record_success(self, provider_id: str) -> None:
        now = datetime.now(timezone.utc)
        with self._lock:
            rec = self._get_or_create_unlocked(provider_id)
            rec.configured = True
            rec.quota_exhausted_until_monotonic = None
            rec.last_success_at = now
            rec.total_successes += 1

    def record_failure(
        self,
        provider_id: str,
        *,
        category: str,
        reason: str,
        mark_quota_exhausted: bool = False,
        cooldown_seconds: float | None = None,
    ) -> None:
        now = datetime.now(timezone.utc)
        safe_reason = redact_secrets(reason or "")[:240]
        duration = max(10.0, float(cooldown_seconds if cooldown_seconds is not None else self.quota_cooldown_seconds))
        with self._lock:
            rec = self._get_or_create_unlocked(provider_id)
            rec.last_failure_at = now
            rec.last_failure_category = category
            rec.last_failure_reason = safe_reason
            rec.total_failures += 1
            if mark_quota_exhausted:
                rec.quota_exhausted_until_monotonic = time.monotonic() + duration

    def is_quota_exhausted(self, provider_id: str) -> bool:
        with self._lock:
            return self._get_or_create_unlocked(provider_id).is_in_quota_cooldown()

    def quota_snapshot(self, provider_id: str) -> tuple[bool, int, str | None]:
        with self._lock:
            rec = self._get_or_create_unlocked(provider_id)
            exhausted = rec.is_in_quota_cooldown()
            return exhausted, rec.remaining_cooldown_seconds(), (rec.last_failure_reason if exhausted else None)

    def reset_quota(self, provider_id: str | None = None) -> None:
        with self._lock:
            targets = [self._get_or_create_unlocked(provider_id)] if provider_id else list(self._records.values())
            for rec in targets:
                rec.quota_exhausted_until_monotonic = None

    def snapshot_all(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            return {pid: rec.to_snapshot() for pid, rec in self._records.items()}
