"""Replaceable Tesseract OCR engine implementation via pytesseract."""

import shutil
from io import BytesIO
from typing import Any

import pytesseract
from PIL import Image

from backend.core.exceptions import AppError


class OcrEngineUnavailableError(AppError):
    """Raised when the OCR engine binary or requested language pack is unavailable."""

    def __init__(self, message: str, *, code: str = "ocr_engine_unavailable", details: dict[str, Any] | None = None) -> None:
        super().__init__(message, code=code, status_code=503, details=details)


class TesseractOcrEngine:
    """OCR engine backed by local Tesseract via pytesseract."""

    engine_name = "tesseract"

    def __init__(self, tesseract_cmd: str | None = None) -> None:
        self.tesseract_cmd = tesseract_cmd
        if tesseract_cmd:
            pytesseract.pytesseract.tesseract_cmd = tesseract_cmd

    def is_available(self) -> bool:
        """Return True if the tesseract executable is discoverable on the system."""
        if self.tesseract_cmd:
            return shutil.which(self.tesseract_cmd) is not None
        return shutil.which("tesseract") is not None

    def available_languages(self) -> list[str]:
        """Return installed Tesseract language packs, or empty list if engine unavailable."""
        if not self.is_available():
            return []
        try:
            return list(pytesseract.get_languages(config=""))
        except Exception:
            return []

    def recognize_image(self, image_bytes: bytes, *, language: str = "eng") -> dict[str, Any]:
        """Run word-level Tesseract OCR on preprocessed PNG/image bytes."""
        if not self.is_available():
            raise OcrEngineUnavailableError(
                "Tesseract OCR binary is not installed or not on PATH. Install it locally (e.g., `brew install tesseract`).",
                code="ocr_engine_unavailable",
                details={"engine": self.engine_name},
            )

        installed_langs = self.available_languages()
        requested_parts = [part.strip() for part in language.split("+") if part.strip()]
        if installed_langs:
            missing = [part for part in requested_parts if part not in installed_langs]
            if missing:
                raise OcrEngineUnavailableError(
                    f"Requested OCR language pack(s) not installed: {', '.join(missing)}.",
                    code="ocr_language_unavailable",
                    details={"requested": requested_parts, "missing": missing, "installed": installed_langs},
                )

        with Image.open(BytesIO(image_bytes)) as img:
            data = pytesseract.image_to_data(
                img,
                lang=language,
                output_type=pytesseract.Output.DICT,
            )

        words: list[dict[str, Any]] = []
        n_items = len(data.get("text", []))
        for idx in range(n_items):
            raw_text = str(data["text"][idx] or "").strip()
            if not raw_text:
                continue
            try:
                conf = float(data["conf"][idx])
            except (TypeError, ValueError):
                conf = -1.0
            if conf < 0:
                continue

            words.append(
                {
                    "text": raw_text,
                    "confidence": round(max(0.0, min(100.0, conf)), 2),
                    "left": int(data["left"][idx]),
                    "top": int(data["top"][idx]),
                    "width": int(data["width"][idx]),
                    "height": int(data["height"][idx]),
                    "block_num": int(data.get("block_num", [1] * n_items)[idx]),
                    "par_num": int(data.get("par_num", [1] * n_items)[idx]),
                    "line_num": int(data.get("line_num", [1] * n_items)[idx]),
                }
            )

        full_text = " ".join(w["text"] for w in words)
        mean_conf = round(sum(w["confidence"] for w in words) / len(words), 2) if words else 0.0
        return {
            "engine": self.engine_name,
            "language": language,
            "text": full_text,
            "confidence": mean_conf,
            "words": words,
        }
