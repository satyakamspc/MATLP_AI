"""Unit tests for uploaded file validation."""

import pytest

from backend.core.exceptions import (
    CorruptedDocumentError,
    EncryptedDocumentError,
    FileTooLargeError,
    UnsupportedFormatError,
    ValidationError,
)
from backend.schemas.common import DocumentFormat
from backend.services.document_processing.validator import FileValidator
from tests.conftest import (
    build_academic_docx_bytes,
    build_academic_pdf_bytes,
    build_academic_pptx_bytes,
    build_encrypted_pdf_bytes,
)


def test_valid_pdf_passes_validation() -> None:
    validator = FileValidator(max_upload_size_bytes=5 * 1024 * 1024)
    pdf_bytes = build_academic_pdf_bytes()
    result = validator.validate(filename="../notes/Lecture 01.pdf", content_type="application/pdf", data=pdf_bytes)

    assert result.file_format == DocumentFormat.PDF
    assert result.safe_filename == "Lecture_01.pdf"
    assert result.page_count == 2
    assert result.byte_size == len(pdf_bytes)


def test_empty_and_missing_filename_fail() -> None:
    validator = FileValidator(max_upload_size_bytes=1024)
    with pytest.raises(ValidationError):
        validator.validate(filename="", content_type="application/pdf", data=b"%PDF-1.4")
    with pytest.raises(ValidationError):
        validator.validate(filename="empty.pdf", content_type="application/pdf", data=b"")


def test_oversized_file_fails() -> None:
    validator = FileValidator(max_upload_size_bytes=10)
    with pytest.raises(FileTooLargeError):
        validator.validate(filename="big.pdf", content_type="application/pdf", data=b"%PDF-1.4" + b"0" * 20)


def test_valid_docx_and_pptx_pass_validation() -> None:
    validator = FileValidator(max_upload_size_bytes=5 * 1024 * 1024)
    docx_res = validator.validate(
        filename="chapter1.docx",
        content_type=None,
        data=build_academic_docx_bytes(),
    )
    assert docx_res.file_format == DocumentFormat.DOCX
    assert docx_res.safe_filename == "chapter1.docx"

    pptx_res = validator.validate(
        filename="deck.pptx",
        content_type=None,
        data=build_academic_pptx_bytes(),
    )
    assert pptx_res.file_format == DocumentFormat.PPTX
    assert pptx_res.page_count == 2


def test_corrupt_zip_and_unsupported_txt_fail() -> None:
    validator = FileValidator(max_upload_size_bytes=1024)
    with pytest.raises(CorruptedDocumentError):
        validator.validate(filename="slides.pptx", content_type="application/octet-stream", data=b"PK\x03\x04dummy")
    with pytest.raises(CorruptedDocumentError):
        validator.validate(filename="notes.docx", content_type="application/octet-stream", data=b"PK\x03\x04dummy")
    with pytest.raises(UnsupportedFormatError):
        validator.validate(filename="notes.txt", content_type="text/plain", data=b"hello")


def test_fake_pdf_and_corrupted_pdf_fail() -> None:
    validator = FileValidator(max_upload_size_bytes=1024)
    with pytest.raises(CorruptedDocumentError):
        validator.validate(filename="fake.pdf", content_type="application/pdf", data=b"not a pdf")
    with pytest.raises(CorruptedDocumentError):
        validator.validate(filename="broken.pdf", content_type="application/pdf", data=b"%PDF-1.7\ngarbage")


def test_encrypted_pdf_fails() -> None:
    validator = FileValidator(max_upload_size_bytes=5 * 1024 * 1024)
    encrypted = build_encrypted_pdf_bytes()
    with pytest.raises(EncryptedDocumentError):
        validator.validate(filename="locked.pdf", content_type="application/pdf", data=encrypted)
