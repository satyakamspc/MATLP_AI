"""Replaceable external academic resource lookup interface (no paid APIs enabled)."""

from typing import Any


class NullExternalKnowledgeProvider:
    """Default local provider returning no external results unless a provider is configured."""

    provider_name = "none"

    def search(self, query: str, *, limit: int = 3) -> list[dict[str, Any]]:
        return []
