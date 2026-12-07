"""Protects mathematical notation, chemical formulas, units, code, and citations during translation."""

import re
from dataclasses import dataclass

# Ordered from higher specificity to lower specificity
_PROTECTED_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("CODE", re.compile(r"`[^`]+`")),
    ("MATH", re.compile(r"\$\$[^$]+\$\$|\$[^$\n]+\$")),
    ("PRIV", re.compile(r"\[(?:PERSON|EMAIL_ADDRESS|PHONE_NUMBER|PHYSICAL_ADDRESS|DATE_OF_BIRTH|GOVERNMENT_ID|FINANCIAL_IDENTIFIER|REDACTED)(?:_\d+)?\]")),
    ("MATH", re.compile(r"(?<![A-Za-z0-9])[A-Za-z_][A-Za-z0-9_]*\s*=\s*[-+A-Za-z0-9_/*^().\s∑∫√≈≠≤≥α-ωΑ-Ω]{1,48}")),
    ("CHEM", re.compile(r"\b(?:[A-Z][a-z]?\d+)+(?:[A-Z][a-z]?\d*)*\b")),
    ("UNIT", re.compile(r"\b\d+(?:\.\d+)?\s*(?:m/s\^?2?|km/h|m/s|kg|mg|mol|kJ|MHz|GHz|Hz|nm|mm|cm|km|eV|Pa|kPa|K|°C|°F|V|mA|Ω)\b")),
    ("REF", re.compile(r"\[\d+(?:\s*[-–,]\s*\d+)*\]")),
]


@dataclass(frozen=True)
class ProtectedTextResult:
    """Text with protected spans replaced by numbered placeholders plus exact restoration map."""

    masked_text: str
    segments: dict[str, str]


class ProtectedSpanManager:
    """Replaces sensitive/technical expressions with stable placeholders before LLM translation."""

    def protect(self, text: str) -> ProtectedTextResult:
        """Identify protected spans without overlapping and replace them with [[KIND_i]] tokens."""
        if not text:
            return ProtectedTextResult(masked_text="", segments={})

        candidates: list[tuple[int, int, str, str]] = []
        for kind, pattern in _PROTECTED_PATTERNS:
            for m in pattern.finditer(text):
                if m.end() > m.start():
                    candidates.append((m.start(), m.end(), kind, m.group(0)))

        # Resolve overlaps keeping earliest/longest spans
        candidates.sort(key=lambda item: (item[0], -(item[1] - item[0])))
        chosen: list[tuple[int, int, str, str]] = []
        last_end = -1
        for start, end, kind, raw in candidates:
            if start >= last_end:
                chosen.append((start, end, kind, raw))
                last_end = end

        if not chosen:
            return ProtectedTextResult(masked_text=text, segments={})

        segments: dict[str, str] = {}
        out_parts: list[str] = []
        cursor = 0
        counters: dict[str, int] = {}

        for start, end, kind, raw in chosen:
            idx = counters.get(kind, 0)
            counters[kind] = idx + 1
            token = f"[[{kind}_{idx}]]"
            segments[token] = raw
            out_parts.append(text[cursor:start])
            out_parts.append(token)
            cursor = end
        out_parts.append(text[cursor:])

        return ProtectedTextResult(masked_text="".join(out_parts), segments=segments)

    @staticmethod
    def restore(translated_text: str, segments: dict[str, str]) -> tuple[str, list[str]]:
        """Restore protected placeholders into translated text and report any missing tokens."""
        if not segments:
            return translated_text, []

        restored = translated_text
        missing: list[str] = []
        for token, original_span in segments.items():
            if token in restored:
                restored = restored.replace(token, original_span)
            else:
                missing.append(token)
        return restored, missing
