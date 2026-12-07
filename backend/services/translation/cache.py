"""User-isolated, context- & glossary-aware local translation cache."""

import hashlib
import json
from typing import Any

from backend.schemas.translation import TranslationPreferences
from backend.storage.base import StorageBackend


class TranslationCache:
    """Stores translation entries keyed by content, languages, context, glossary, model, and owner."""

    def __init__(self, *, storage: StorageBackend) -> None:
        self.storage = storage

    @staticmethod
    def build_key(
        *,
        owner_id: str | None,
        source_text: str,
        source_language: str,
        target_language: str,
        context_digest: str,
        glossary_version: str,
        model_id: str,
        prompt_version: str,
        preferences: TranslationPreferences,
    ) -> str:
        payload = {
            "owner_scope": owner_id or "anonymous",
            "source_text": source_text,
            "source_language": source_language,
            "target_language": target_language,
            "context_digest": context_digest,
            "glossary_version": glossary_version,
            "model_id": model_id,
            "prompt_version": prompt_version,
            "preferences": preferences.model_dump(mode="json"),
        }
        digest = hashlib.sha256(
            json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()
        owner_prefix = owner_id or "anonymous"
        return f"translation_cache/{owner_prefix}/{digest}.json"

    def get(self, cache_key: str) -> dict[str, Any] | None:
        if not self.storage.exists(cache_key):
            return None
        return self.storage.read_json(cache_key)

    def put(
        self,
        cache_key: str,
        *,
        translated_content: str,
        model_id: str,
        prompt_version: str,
        glossary_version: str,
        token_usage: dict[str, Any],
        allow_cache: bool,
        provider: str | None = None,
        fallback_triggered: bool = False,
        fallback_reason: str | None = None,
        primary_provider_attempted: str | None = None,
    ) -> None:
        """Persist translation cache entry only when privacy/safety guarantees permit caching."""
        if not allow_cache:
            return
        payload = {
            "translated_content": translated_content,
            "model_id": model_id,
            "prompt_version": prompt_version,
            "glossary_version": glossary_version,
            "token_usage": token_usage,
            "provider": provider,
            "fallback_triggered": fallback_triggered,
            "fallback_reason": fallback_reason,
            "primary_provider_attempted": primary_provider_attempted,
        }
        self.storage.save_json(cache_key, payload)
