"""Unit tests for LocalFilesystemStorage."""

import pytest

from backend.core.exceptions import ResourceNotFoundError, StorageError
from backend.storage.local import LocalFilesystemStorage


def test_save_read_list_and_delete(tmp_storage: LocalFilesystemStorage) -> None:
    key = tmp_storage.save_bytes("documents/doc_1/original/sample.pdf", b"%PDF-1.4 test")
    assert key == "documents/doc_1/original/sample.pdf"
    assert tmp_storage.exists(key)
    assert tmp_storage.read_bytes(key) == b"%PDF-1.4 test"

    json_key = tmp_storage.save_json("documents/doc_1/normalized/document.json", {"id": "doc_1"})
    assert tmp_storage.read_json(json_key) == {"id": "doc_1"}
    assert len(tmp_storage.list_keys("documents/doc_1")) == 2

    deleted = tmp_storage.delete_prefix("documents/doc_1")
    assert deleted == 2
    assert not tmp_storage.exists(key)


def test_missing_key_raises_not_found(tmp_storage: LocalFilesystemStorage) -> None:
    with pytest.raises(ResourceNotFoundError):
        tmp_storage.read_bytes("documents/missing/file.pdf")


def test_path_traversal_is_blocked(tmp_storage: LocalFilesystemStorage) -> None:
    with pytest.raises(StorageError):
        tmp_storage.save_bytes("../../etc/passwd", b"nope")
