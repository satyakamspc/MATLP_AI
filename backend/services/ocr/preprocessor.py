"""OpenCV image preprocessing pipeline for Module 2 OCR."""

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from backend.core.exceptions import ExtractionError
from backend.schemas.api import OcrPreprocessingOptions


@dataclass(frozen=True)
class PreprocessedImageResult:
    """Processed PNG bytes alongside OpenCV transformation provenance."""

    image_bytes: bytes
    width_px: int
    height_px: int
    scale_factor: float
    deskew_angle_deg: float
    metadata: dict[str, Any]


class OcrPreprocessor:
    """Applies configurable OpenCV normalization (grayscale, upscale, denoise, CLAHE, deskew, threshold)."""

    def preprocess(
        self,
        image_bytes: bytes,
        *,
        options: OcrPreprocessingOptions | None = None,
        source_dpi: int | None = None,
    ) -> PreprocessedImageResult:
        """Transform raw image bytes for OCR while recording every applied operation."""
        opts = options or OcrPreprocessingOptions()
        arr = np.frombuffer(image_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None or img.size == 0:
            raise ExtractionError("OpenCV failed to decode image for OCR preprocessing.")

        orig_h, orig_w = img.shape[:2]
        operations: list[str] = []
        working: np.ndarray = img

        if opts.grayscale:
            working = cv2.cvtColor(working, cv2.COLOR_BGR2GRAY)
            operations.append("grayscale")

        # Resolution normalization: upscale low-resolution inputs toward target_dpi or min width
        scale_factor = 1.0
        if source_dpi and source_dpi < opts.target_dpi:
            scale_factor = min(3.0, float(opts.target_dpi) / float(source_dpi))
        elif orig_w < 1000:
            scale_factor = min(2.5, 1200.0 / float(max(orig_w, 1)))

        if scale_factor > 1.05:
            new_w = max(1, int(round(working.shape[1] * scale_factor)))
            new_h = max(1, int(round(working.shape[0] * scale_factor)))
            working = cv2.resize(working, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
            operations.append("resolution_upscale")

        if opts.denoise:
            if working.ndim == 2:
                working = cv2.fastNlMeansDenoising(working, h=10, templateWindowSize=7, searchWindowSize=21)
            else:
                working = cv2.fastNlMeansDenoisingColored(working, h=10, hColor=10)
            operations.append("denoise")

        if opts.contrast_enhance:
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            if working.ndim == 2:
                working = clahe.apply(working)
            else:
                lab = cv2.cvtColor(working, cv2.COLOR_BGR2LAB)
                l_ch, a_ch, b_ch = cv2.split(lab)
                l_ch = clahe.apply(l_ch)
                working = cv2.cvtColor(cv2.merge((l_ch, a_ch, b_ch)), cv2.COLOR_LAB2BGR)
            operations.append("contrast_clahe")

        deskew_angle = 0.0
        if opts.deskew:
            working, deskew_angle = self._deskew(working)
            if abs(deskew_angle) > 0.0:
                operations.append("deskew")

        if opts.threshold:
            gray = working if working.ndim == 2 else cv2.cvtColor(working, cv2.COLOR_BGR2GRAY)
            working = cv2.adaptiveThreshold(
                gray,
                255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY,
                31,
                11,
            )
            operations.append("adaptive_threshold")

        ok, encoded = cv2.imencode(".png", working)
        if not ok:
            raise ExtractionError("OpenCV failed to encode preprocessed OCR image.")

        out_h, out_w = working.shape[:2]
        out_bytes = encoded.tobytes()
        meta = {
            "operations": operations,
            "input_dimensions_px": [int(orig_w), int(orig_h)],
            "output_dimensions_px": [int(out_w), int(out_h)],
            "scale_factor": round(scale_factor, 3),
            "deskew_angle_deg": round(deskew_angle, 3),
            "target_dpi": opts.target_dpi,
        }
        return PreprocessedImageResult(
            image_bytes=out_bytes,
            width_px=int(out_w),
            height_px=int(out_h),
            scale_factor=round(scale_factor, 3),
            deskew_angle_deg=round(deskew_angle, 3),
            metadata=meta,
        )

    @staticmethod
    def _deskew(image: np.ndarray) -> tuple[np.ndarray, float]:
        gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        inverted = cv2.bitwise_not(gray)
        _, thresh = cv2.threshold(inverted, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        coords = np.column_stack(np.where(thresh > 0))
        if len(coords) < 50:
            return image, 0.0

        rect = cv2.minAreaRect(coords)
        angle = float(rect[-1])
        if angle < -45.0:
            angle = -(90.0 + angle)
        else:
            angle = -angle

        # Only rotate mild realistic page skews (0.3 .. 15 degrees)
        if abs(angle) < 0.3 or abs(angle) > 15.0:
            return image, 0.0

        h, w = image.shape[:2]
        center = (w / 2.0, h / 2.0)
        matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        border_value = 255 if image.ndim == 2 else (255, 255, 255)
        rotated = cv2.warpAffine(
            image,
            matrix,
            (w, h),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=border_value,
        )
        return rotated, angle
