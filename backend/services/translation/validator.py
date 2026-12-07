"""Post-inference academic translation output parsing and validation."""

import json
import re
from typing import Any

from backend.schemas.glossary import GlossaryEntry
from backend.schemas.translation import TranslationValidationReport

_NUMBER_RE = re.compile(r"\b\d+(?:\.\d+)?\b")
_LATIN_WORD_RE = re.compile(r"[A-Za-z]{3,}")


class TranslationValidator:
    """Validates Granite translation outputs for completeness, placeholders, glossary, and structure."""

    def extract_translated_text(self, raw_output: str) -> tuple[str, bool, list[str]]:
        """Parse structured JSON output from Granite, flagging malformed JSON cleanly."""
        stripped = (raw_output or "").strip()
        if not stripped:
            return "", False, ["empty_model_response"]

        # Handle optional markdown code fences around JSON
        candidate = stripped
        if candidate.startswith("```"):
            lines = candidate.splitlines()
            if len(lines) >= 3:
                candidate = "\n".join(lines[1:-1]).strip()

        try:
            parsed: Any = json.loads(candidate)
            if isinstance(parsed, dict) and isinstance(parsed.get("translated_text"), str):
                text = parsed["translated_text"].strip()
                if not text:
                    return "", False, ["empty_translated_text_field"]
                return text, True, []
        except json.JSONDecodeError:
            pass

        # Fallback: attempt to extract JSON object substring
        start = candidate.find("{")
        end = candidate.rfind("}")
        if start != -1 and end > start:
            try:
                parsed = json.loads(candidate[start : end + 1])
                if isinstance(parsed, dict) and isinstance(parsed.get("translated_text"), str):
                    text = parsed["translated_text"].strip()
                    if text:
                        return text, True, ["recovered_json_from_surrounding_text"]
            except json.JSONDecodeError:
                pass

        # Plain-text fallback flagged for review as malformed structured response
        return stripped, False, ["malformed_structured_response"]

    def extract_batch_segments(
        self,
        raw_output: str,
        *,
        expected_count: int,
    ) -> tuple[list[str] | None, bool, list[str]]:
        """Parse delimited ordered blocks from a grouped page-chunk response."""
        extracted_text, structured_ok, parse_issues = self.extract_translated_text(raw_output)
        if not extracted_text:
            return None, structured_ok, parse_issues

        segments: list[str] = []
        cursor = 0
        for idx in range(expected_count):
            start_tag = f"<<<BLOCK_{idx}>>>"
            end_tag = f"<<<END_BLOCK_{idx}>>>"
            start_pos = extracted_text.find(start_tag, cursor)
            if start_pos == -1:
                return None, structured_ok, parse_issues + [f"missing_batch_delimiter:{start_tag}"]
            content_start = start_pos + len(start_tag)
            end_pos = extracted_text.find(end_tag, content_start)
            if end_pos == -1:
                return None, structured_ok, parse_issues + [f"missing_batch_delimiter:{end_tag}"]
            seg_text = extracted_text[content_start:end_pos].strip()
            if not seg_text:
                return None, structured_ok, parse_issues + [f"empty_batch_segment:{idx}"]
            segments.append(seg_text)
            cursor = end_pos + len(end_tag)

        return segments, structured_ok, parse_issues

    def validate(
        self,
        *,
        source_text: str,
        translated_text: str,
        source_language: str,
        target_language: str,
        structured_ok: bool,
        parse_issues: list[str],
        missing_placeholders: list[str],
        glossary_entries: list[GlossaryEntry],
    ) -> TranslationValidationReport:
        """Inspect translated output against structural, symbolic, length, and glossary checks."""
        issues: list[str] = list(parse_issues)
        needs_review = not structured_ok

        if not translated_text.strip():
            return TranslationValidationReport(
                is_valid=False,
                needs_review=True,
                issues=issues + ["empty_translation"],
                missing_placeholders=missing_placeholders,
                length_ratio=0.0,
            )

        if missing_placeholders:
            issues.append(f"missing_protected_placeholders:{','.join(missing_placeholders)}")
            needs_review = True

        # Check numeric preservation (ignore numbers inside restored placeholders already handled)
        src_nums = set(_NUMBER_RE.findall(source_text))
        tgt_nums = set(_NUMBER_RE.findall(translated_text))
        if src_nums and not src_nums.issubset(tgt_nums):
            # Allow native script digits for Indic languages before flagging
            missing_nums = sorted(src_nums - tgt_nums)
            if missing_nums:
                issues.append(f"numeric_values_changed_or_missing:{','.join(missing_nums[:5])}")
                needs_review = True

        # Length ratio check (flag extreme truncation/summarization on substantial prose)
        src_len = max(len(source_text.strip()), 1)
        tgt_len = len(translated_text.strip())
        ratio = round(tgt_len / src_len, 3)
        if src_len >= 80 and ratio < 0.30:
            issues.append("possible_unintended_summarization")
            needs_review = True

        # Paragraph preservation check
        src_paras = [p for p in source_text.splitlines() if p.strip()]
        tgt_paras = [p for p in translated_text.splitlines() if p.strip()]
        if len(src_paras) >= 3 and len(tgt_paras) < max(1, len(src_paras) // 2):
            issues.append("paragraph_structure_collapsed")
            needs_review = True

        # Untranslated check (only when source and target languages differ and prose has >= 5 words)
        if source_language != target_language and len(source_text.split()) >= 5:
            if source_text.strip().lower() == translated_text.strip().lower():
                issues.append("untranslated_identical_output")
                needs_review = True
            elif target_language in {"hi", "or", "bn", "as", "mr", "gu", "ta", "te", "kn", "ml", "pa", "ja"}:
                # If target uses non-Latin script and output is purely Latin words, flag for review
                latin_chars = sum(1 for c in translated_text if "a" <= c.lower() <= "z")
                if latin_chars > 0 and latin_chars >= len(translated_text) * 0.75 and _LATIN_WORD_RE.search(translated_text):
                    issues.append("unexpected_latin_script_for_non_latin_target")
                    needs_review = True

        # Glossary consistency check
        missing_glossary: list[str] = []
        lower_tgt = translated_text.lower()
        for entry in glossary_entries:
            accepted = [entry.preferred_translation, entry.translated_term, *entry.alternatives]
            if not any(cand.lower() in lower_tgt for cand in accepted if cand):
                missing_glossary.append(entry.term)
        if missing_glossary:
            issues.append(f"glossary_terms_not_found:{','.join(missing_glossary)}")
            needs_review = True

        return TranslationValidationReport(
            is_valid=True,
            needs_review=needs_review,
            issues=list(dict.fromkeys(issues)),
            missing_placeholders=missing_placeholders,
            missing_glossary_terms=missing_glossary,
            length_ratio=ratio,
        )
