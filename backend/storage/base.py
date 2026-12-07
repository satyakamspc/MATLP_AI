"""Abstract storage backend interface to support local dev and future IBM COS."""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any


class StorageBackend(ABC):
    """Port for persisting original documents, extracted assets, and normalized metadata."""

    @abstractmethod
    def save_bytes(self, key: str, data: bytes) -> str:
        """Persist raw bytes under a relative storage key and return the canonical key."""

    @abstractmethod
    def read_bytes(self, key: str) -> bytes:
        """Read raw bytes from a relative storage key."""

    @abstractmethod
    def save_json(self, key: str, payload: str | dict[str, Any]) -> str:
        """Persist UTF-8 JSON content under a relative storage key."""

    @abstractmethod
    def read_json(self, key: str) -> dict[str, Any]:
        """Read and parse JSON content from a relative storage key."""

    @abstractmethod
    def exists(self, key: str) -> bool:
        """Check whether a storage key exists."""

    @abstractmethod
    def list_keys(self, prefix: str = "") -> list[str]:
        """List storage keys matching an optional prefix."""

    @abstractmethod
    def delete_prefix(self, prefix: str) -> int:
        """Delete all objects under a prefix and return deleted count."""

    @abstractmethod
    def resolve_local_path(self, key: str) -> Path | None:
        """Return local filesystem Path if backed by local disk, otherwise None."""
