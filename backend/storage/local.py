"""Local filesystem implementation of StorageBackend."""

import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

from backend.core.exceptions import ResourceNotFoundError, StorageError
from backend.storage.base import StorageBackend


class LocalFilesystemStorage(StorageBackend):
    """Stores documents, assets, and normalized JSON inside a sandboxed root directory."""

    def __init__(self, base_dir: Path | str) -> None:
        self.base_dir = Path(base_dir).resolve()
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def _safe_path(self, key: str) -> Path:
        clean_key = key.lstrip("/")
        if not clean_key:
            raise StorageError("Storage key cannot be empty")
        candidate = (self.base_dir / clean_key).resolve()
        if candidate != self.base_dir and not candidate.is_relative_to(self.base_dir):
            raise StorageError("Invalid storage key escapes storage root", details={"key": key})
        return candidate

    def save_bytes(self, key: str, data: bytes) -> str:
        target = self._safe_path(key)
        tmp_path: Path | None = None
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                dir=target.parent,
                prefix=f".{target.name}.",
                suffix=".tmp",
                delete=False,
            ) as tmp_file:
                tmp_path = Path(tmp_file.name)
                tmp_file.write(data)
                tmp_file.flush()
                os.fsync(tmp_file.fileno())
            os.replace(tmp_path, target)
            return target.relative_to(self.base_dir).as_posix()
        except OSError as exc:
            if tmp_path is not None and tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise StorageError(f"Failed to write bytes for key '{key}': {exc}") from exc

    def read_bytes(self, key: str) -> bytes:
        target = self._safe_path(key)
        if not target.is_file():
            raise ResourceNotFoundError(f"Stored object not found: {key}", details={"key": key})
        try:
            return target.read_bytes()
        except OSError as exc:
            raise StorageError(f"Failed to read bytes for key '{key}': {exc}") from exc

    def save_json(self, key: str, payload: str | dict[str, Any]) -> str:
        serialized = payload if isinstance(payload, str) else json.dumps(payload, indent=2, ensure_ascii=False)
        return self.save_bytes(key, serialized.encode("utf-8"))

    def read_json(self, key: str) -> dict[str, Any]:
        raw = self.read_bytes(key)
        try:
            parsed = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise StorageError(f"Corrupted JSON at key '{key}': {exc}") from exc
        if not isinstance(parsed, dict):
            raise StorageError(f"Expected JSON object at key '{key}'")
        return parsed

    def exists(self, key: str) -> bool:
        target = self._safe_path(key)
        return target.exists()

    def list_keys(self, prefix: str = "") -> list[str]:
        if prefix:
            root = self._safe_path(prefix)
            if not root.exists():
                return []
            if root.is_file():
                return [root.relative_to(self.base_dir).as_posix()]
        else:
            root = self.base_dir

        keys = [
            path.relative_to(self.base_dir).as_posix()
            for path in root.rglob("*")
            if path.is_file()
        ]
        return sorted(keys)

    def delete_prefix(self, prefix: str) -> int:
        target = self._safe_path(prefix)
        if not target.exists():
            return 0
        if target.is_file():
            target.unlink()
            return 1
        count = sum(1 for p in target.rglob("*") if p.is_file())
        shutil.rmtree(target)
        return count

    def resolve_local_path(self, key: str) -> Path | None:
        return self._safe_path(key)
