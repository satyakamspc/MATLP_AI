"""Configurable local font registry and PyMuPDF glyph-coverage inspector."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pymupdf


@dataclass(frozen=True)
class ResolvedFont:
    """Font file or PyMuPDF built-in font selected for rendering."""

    alias: str
    font_file: Path | None
    builtin_name: str
    script: str
    is_fallback: bool = False


_SCRIPT_CANDIDATES: dict[str, list[str]] = {
    "devanagari": [
        "Kohinoor.ttc",
        "Devanagari Sangam MN.ttc",
        "DevanagariMT.ttc",
        "ITFDevanagari.ttc",
        "NotoSansDevanagari-Regular.ttf",
        "Arial Unicode.ttf",
    ],
    "odia": [
        "NotoSansOriya.ttc",
        "Oriya MN.ttc",
        "Oriya Sangam MN.ttc",
        "NotoSansOriya-Regular.ttf",
        "Arial Unicode.ttf",
    ],
    "bengali": [
        "KohinoorBangla.ttc",
        "Bangla MN.ttc",
        "Bangla Sangam MN.ttc",
        "NotoSansBengali-Regular.ttf",
        "Arial Unicode.ttf",
    ],
    "gujarati": [
        "KohinoorGujarati.ttc",
        "Gujarati Sangam MN.ttc",
        "GujaratiMT.ttc",
        "NotoSansGujarati-Regular.ttf",
        "Arial Unicode.ttf",
    ],
    "tamil": [
        "Tamil MN.ttc",
        "Tamil Sangam MN.ttc",
        "NotoSansTamil-Regular.ttf",
        "Arial Unicode.ttf",
    ],
    "telugu": [
        "KohinoorTelugu.ttc",
        "Telugu MN.ttc",
        "Telugu Sangam MN.ttc",
        "NotoSansTelugu-Regular.ttf",
        "Arial Unicode.ttf",
    ],
    "kannada": [
        "NotoSansKannada.ttc",
        "Kannada MN.ttc",
        "Kannada Sangam MN.ttc",
        "NotoSansKannada-Regular.ttf",
        "Arial Unicode.ttf",
    ],
    "malayalam": [
        "Malayalam MN.ttc",
        "Malayalam Sangam MN.ttc",
        "NotoSansMalayalam-Regular.ttf",
        "Arial Unicode.ttf",
    ],
    "gurmukhi": [
        "Gurmukhi.ttf",
        "Gurmukhi MN.ttc",
        "Gurmukhi Sangam MN.ttc",
        "NotoSansGurmukhi-Regular.ttf",
        "Arial Unicode.ttf",
    ],
    "cjk": [
        "AppleGothic.ttf",
        "Arial Unicode.ttf",
        "NotoSansCJK-Regular.ttc",
    ],
    "latin": [
        "Arial.ttf",
        "Arial Unicode.ttf",
        "DejaVuSans.ttf",
        "LiberationSans-Regular.ttf",
    ],
    "latin_bold": [
        "Arial Bold.ttf",
        "DejaVuSans-Bold.ttf",
        "LiberationSans-Bold.ttf",
    ],
    "latin_italic": [
        "Arial Italic.ttf",
        "DejaVuSans-Oblique.ttf",
        "LiberationSans-Italic.ttf",
    ],
    "latin_bold_italic": [
        "Arial Bold Italic.ttf",
        "DejaVuSans-BoldOblique.ttf",
        "LiberationSans-BoldItalic.ttf",
    ],
}

_LANG_TO_SCRIPT: dict[str, str] = {
    "hi": "devanagari",
    "mr": "devanagari",
    "or": "odia",
    "bn": "bengali",
    "as": "bengali",
    "gu": "gujarati",
    "ta": "tamil",
    "te": "telugu",
    "kn": "kannada",
    "ml": "malayalam",
    "pa": "gurmukhi",
    "ja": "cjk",
    "en": "latin",
    "es": "latin",
    "fr": "latin",
    "de": "latin",
}


class FontRegistry:
    """Maps languages and Unicode scripts to local TTF/TTC fonts and checks glyph coverage."""

    def __init__(self, custom_fonts_dir: Path | None = None) -> None:
        self.search_dirs: list[Path] = []
        if custom_fonts_dir is not None:
            self.search_dirs.append(Path(custom_fonts_dir))
        self.search_dirs.extend(
            [
                Path.home() / "Library" / "Fonts",
                Path("/Library/Fonts"),
                Path("/System/Library/Fonts"),
                Path("/System/Library/Fonts/Supplemental"),
                Path("/usr/share/fonts/truetype/noto"),
                Path("/usr/share/fonts/truetype/dejavu"),
            ]
        )
        self._font_obj_cache: dict[str, pymupdf.Font] = {}

    def resolve_for_text(
        self,
        *,
        text: str,
        target_language: str | None = None,
        is_bold: bool = False,
        is_italic: bool = False,
        overrides: dict[str, str] | None = None,
    ) -> ResolvedFont:
        """Select the best available font for the text's script and styling."""
        detected_script = self.detect_script(text)
        lang_script = _LANG_TO_SCRIPT.get((target_language or "").strip().lower(), "latin")
        script = detected_script if detected_script != "latin" else lang_script

        # Check explicit user font overrides first
        if overrides:
            override_path = overrides.get(script) or overrides.get((target_language or "").lower())
            if override_path:
                p = Path(override_path)
                if p.is_file():
                    return ResolvedFont(
                        alias=f"ovr_{script}",
                        font_file=p,
                        builtin_name="helv",
                        script=script,
                        is_fallback=False,
                    )

        if script == "latin":
            if is_bold and is_italic:
                variant = "latin_bold_italic"
                builtin = "hebi"
            elif is_bold:
                variant = "latin_bold"
                builtin = "hebo"
            elif is_italic:
                variant = "latin_italic"
                builtin = "heit"
            else:
                variant = "latin"
                builtin = "helv"

            found = self._find_first_font(_SCRIPT_CANDIDATES[variant])
            if found is not None:
                return ResolvedFont(
                    alias=f"f_{variant}",
                    font_file=found,
                    builtin_name=builtin,
                    script="latin",
                )
            return ResolvedFont(
                alias=builtin,
                font_file=None,
                builtin_name=builtin,
                script="latin",
                is_fallback=True,
            )

        candidates = list(_SCRIPT_CANDIDATES.get(script, [])) + ["Arial Unicode.ttf", "DejaVuSans.ttf"]
        best_font: ResolvedFont | None = None
        best_missing_count: int | None = None
        for idx, fname in enumerate(candidates):
            found = self._find_font_by_name(fname)
            if found is None:
                continue
            cand = ResolvedFont(
                alias=f"f_{script}_{idx}",
                font_file=found,
                builtin_name="helv",
                script=script,
                is_fallback=(fname in {"Arial Unicode.ttf", "DejaVuSans.ttf"} and script != "latin"),
            )
            missing_count = len(self.inspect_missing_glyphs(text, cand))
            if missing_count == 0:
                return cand
            if best_missing_count is None or missing_count < best_missing_count:
                best_missing_count = missing_count
                best_font = cand

        if best_font is not None:
            return best_font

        return ResolvedFont(
            alias=f"fb_{script}",
            font_file=None,
            builtin_name="helv",
            script=script,
            is_fallback=True,
        )

    def inspect_missing_glyphs(self, text: str, font_spec: ResolvedFont) -> list[str]:
        """Return distinct non-whitespace characters missing a glyph in the resolved font."""
        if not text:
            return []

        cache_key = str(font_spec.font_file) if font_spec.font_file else font_spec.builtin_name
        font_obj = self._font_obj_cache.get(cache_key)
        if font_obj is None:
            try:
                if font_spec.font_file is not None:
                    font_obj = pymupdf.Font(fontfile=str(font_spec.font_file))
                else:
                    font_obj = pymupdf.Font(font_spec.builtin_name)
                self._font_obj_cache[cache_key] = font_obj
            except Exception:
                return []

        missing: list[str] = []
        seen: set[str] = set()
        for ch in text:
            if ch.isspace() or ch in seen:
                continue
            if ord(ch) < 32:
                continue
            try:
                if font_obj.has_glyph(ord(ch)) == 0:
                    seen.add(ch)
                    missing.append(ch)
            except Exception:
                continue
        return missing

    def describe_available_scripts(self) -> dict[str, dict[str, Any]]:
        """Report local availability of fonts per script without exposing arbitrary server paths."""
        report: dict[str, dict[str, Any]] = {}
        for script in ("latin", "devanagari", "odia", "bengali", "gujarati", "tamil", "telugu", "kannada", "malayalam", "gurmukhi", "cjk"):
            found = self._find_first_font(_SCRIPT_CANDIDATES[script])
            report[script] = {
                "available": found is not None,
                "font_name": found.name if found is not None else "builtin_fallback",
            }
        return report

    def _find_font_by_name(self, fname: str) -> Path | None:
        for directory in self.search_dirs:
            candidate = directory / fname
            if candidate.is_file():
                return candidate
        return None

    def _find_first_font(self, filenames: list[str]) -> Path | None:
        for fname in filenames:
            found = self._find_font_by_name(fname)
            if found is not None:
                return found
        return None

    @staticmethod
    def detect_script(text: str) -> str:
        """Detect primary non-Latin script in text so mixed/bilingual blocks select proper fonts."""
        for ch in text:
            cp = ord(ch)
            if 0x0900 <= cp <= 0x097F:
                return "devanagari"
            if 0x0B00 <= cp <= 0x0B7F:
                return "odia"
            if 0x0980 <= cp <= 0x09FF:
                return "bengali"
            if 0x0A80 <= cp <= 0x0AFF:
                return "gujarati"
            if 0x0B80 <= cp <= 0x0BFF:
                return "tamil"
            if 0x0C00 <= cp <= 0x0C7F:
                return "telugu"
            if 0x0C80 <= cp <= 0x0CFF:
                return "kannada"
            if 0x0D00 <= cp <= 0x0D7F:
                return "malayalam"
            if 0x0A00 <= cp <= 0x0A7F:
                return "gurmukhi"
            if (0x3040 <= cp <= 0x30FF) or (0x4E00 <= cp <= 0x9FFF):
                return "cjk"
        return "latin"
