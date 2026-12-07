"""File upload validation: filename safety, size limits, magic bytes, and PDF integrity."""

import hashlib
import re
import zipfile
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import docx
import pptx
import pymupdf

from backend.core.exceptions import (
    CorruptedDocumentError,
    EncryptedDocumentError,
    FileTooLargeError,
    UnsupportedFormatError,
    ValidationError,
)
from backend.schemas.common import DocumentFormat

_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")
_ZIP_MAGIC = b"PK\x03\x04"
_PDF_MAGIC = b"%PDF-"
_CONTENT_TYPES = {
    DocumentFormat.PDF: "application/pdf",
    DocumentFormat.DOCX: "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    DocumentFormat.PPTX: "application/vnd.openxmlformats-officedocument.presentationml.presentation",
}


@dataclass(frozen=True)
class ValidatedFile:
    """Metadata produced after validating an uploaded document."""

    original_filename: str
    safe_filename: str
    file_format: DocumentFormat
    content_type: str
    byte_size: int
    sha256: str
    page_count: int


def sanitize_filename(filename: str, expected_ext: str | None = None) -> str:
    """Strip path segments and normalize unsafe characters while keeping extension."""
    basename = Path(filename).name.strip()
    fallback_ext = expected_ext or ".pdf"
    if not basename:
        return f"document{fallback_ext}"
    cleaned = _SAFE_FILENAME_RE.sub("_", basename).strip("._")
    if not cleaned:
        return f"document{fallback_ext}"
    if expected_ext and not cleaned.lower().endswith(expected_ext):
        return f"{cleaned}{expected_ext}"
    return cleaned


class FileValidator:
    """Validates uploaded files before extraction."""

    def __init__(self, max_upload_size_bytes: int) -> None:
        self.max_upload_size_bytes = max_upload_size_bytes

    def validate(
        self,
        *,
        filename: str | None,
        content_type: str | None,
        data: bytes,
    ) -> ValidatedFile:
        """Validate file presence, size, magic signature, and PDF readability."""
        if not filename or not filename.strip():
            raise ValidationError("Uploaded file must have a non-empty filename", code="missing_filename")

        byte_size = len(data)
        if byte_size == 0:
            raise ValidationError("Uploaded file is empty", code="empty_file")

        if byte_size > self.max_upload_size_bytes:
            raise FileTooLargeError(
                f"File size ({byte_size} bytes) exceeds limit ({self.max_upload_size_bytes} bytes)",
                details={"byte_size": byte_size, "max_bytes": self.max_upload_size_bytes},
            )

        ext = Path(filename).suffix.lower()
        detected_format = self._detect_format(ext=ext, data=data)
        page_count = self._verify_integrity(file_format=detected_format, data=data)
        sha256 = hashlib.sha256(data).hexdigest()

        return ValidatedFile(
            original_filename=Path(filename).name,
            safe_filename=sanitize_filename(filename, expected_ext=f".{detected_format.value}"),
            file_format=detected_format,
            content_type=content_type or _CONTENT_TYPES[detected_format],
            byte_size=byte_size,
            sha256=sha256,
            page_count=page_count,
        )

    @staticmethod
    def _detect_format(*, ext: str, data: bytes) -> DocumentFormat:
        header = data[:1024]
        has_pdf_magic = _PDF_MAGIC in header
        has_zip_magic = data[:4] == _ZIP_MAGIC

        if ext == ".docx":
            if not has_zip_magic:
                raise CorruptedDocumentError(
                    "File has .docx extension but lacks a valid ZIP/OOXML signature.",
                    details={"extension": ext},
                )
            return DocumentFormat.DOCX

        if ext == ".pptx":
            if not has_zip_magic:
                raise CorruptedDocumentError(
                    "File has .pptx extension but lacks a valid ZIP/OOXML signature.",
                    details={"extension": ext},
                )
            return DocumentFormat.PPTX

        if ext != ".pdf":
            raise UnsupportedFormatError(
                f"Unsupported file extension '{ext or '<none>'}'. Supported formats: PDF, DOCX, PPTX.",
                details={"extension": ext},
            )

        if not has_pdf_magic:
            raise CorruptedDocumentError(
                "File has .pdf extension but lacks a valid %PDF- header signature.",
                details={"extension": ext},
            )

        return DocumentFormat.PDF

    @staticmethod
    def _verify_integrity(*, file_format: DocumentFormat, data: bytes) -> int:
        if file_format == DocumentFormat.PDF:
            return FileValidator._verify_pdf_integrity(data)
        if file_format == DocumentFormat.DOCX:
            return FileValidator._verify_docx_integrity(data)
        return FileValidator._verify_pptx_integrity(data)

    @staticmethod
    def _verify_pdf_integrity(data: bytes) -> int:
        try:
            with pymupdf.open(stream=data, filetype="pdf") as pdf_doc:
                if pdf_doc.needs_pass or pdf_doc.is_encrypted:
                    raise EncryptedDocumentError(
                        "Encrypted or password-protected PDFs cannot be processed without decryption."
                    )
                if pdf_doc.page_count < 1:
                    raise CorruptedDocumentError("PDF contains zero pages.")
                return pdf_doc.page_count
        except (EncryptedDocumentError, CorruptedDocumentError):
            raise
        except Exception as exc:
            raise CorruptedDocumentError(
                f"Failed to parse PDF structure: {exc}",
                details={"reason": str(exc)},
            ) from exc

    @staticmethod
    def _verify_docx_integrity(data: bytes) -> int:
        try:
            with zipfile.ZipFile(BytesIO(data)) as zf:
                if "word/document.xml" not in zf.namelist():
                    raise CorruptedDocumentError("DOCX archive is missing word/document.xml.")
            docx.Document(BytesIO(data))
            return 1
        except CorruptedDocumentError:
            raise
        except Exception as exc:
            raise CorruptedDocumentError(
                f"Failed to parse DOCX structure: {exc}",
                details={"reason": str(exc)},
            ) from exc

    @staticmethod
    def _verify_pptx_integrity(data: bytes) -> int:
        try:
            with zipfile.ZipFile(BytesIO(data)) as zf:
                if "ppt/presentation.xml" not in zf.namelist():
                    raise CorruptedDocumentError("PPTX archive is missing ppt/presentation.xml.")
            presentation = pptx.Presentation(BytesIO(data))
            slide_count = len(presentation.slides)
            if slide_count < 1:
                raise CorruptedDocumentError("PPTX presentation contains zero slides.")
            return slide_count
        except CorruptedDocumentError:
            raise
        except Exception as exc:
            raise CorruptedDocumentError(
                f"Failed to parse PPTX structure: {exc}",
                details={"reason": str(exc)},
            ) from exc
