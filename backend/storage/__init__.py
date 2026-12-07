"""Storage abstractions and local filesystem backend."""

from backend.storage.base import StorageBackend
from backend.storage.local import LocalFilesystemStorage

__all__ = ["LocalFilesystemStorage", "StorageBackend"]
