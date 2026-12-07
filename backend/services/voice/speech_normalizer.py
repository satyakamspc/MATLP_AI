"""Academic speech-normalization layer integrating structured Math-to-Speech for natural TTS."""

from dataclasses import dataclass
import re

from backend.schemas.voice import SpeechNormalizationResult
from backend.services.voice.math_to_speech import MathToSpeechPreprocessor

_UNIT_PHRASES: list[tuple[re.Pattern[str], str, str]] = [
    (re.compile(r"\bm/s²|\bm/s\^2\b"), "meters per second squared", "unit_ms2"),
    (re.compile(r"\bm/s\b"), "meters per second", "unit_ms"),
    (re.compile(r"\bkm/h\b"), "kilometers per hour", "unit_kmh"),
    (re.compile(r"\bkg/m³|\bkg/m\^3\b"), "kilograms per cubic meter", "unit_kgm3"),
    (re.compile(r"\bmol/L\b"), "moles per liter", "unit_mol_l"),
    (re.compile(r"\bkJ/mol\b"), "kilojoules per mole", "unit_kj_mol"),
    (re.compile(r"\bJ/K\b"), "joules per kelvin", "unit_jk"),
    (re.compile(r"s⁻¹|\bs\^-1\b"), "per second", "unit_per_sec"),
    (re.compile(r"m⁻¹|\bm\^-1\b"), "per meter", "unit_per_meter"),
    (re.compile(r"\bHz\b"), "hertz", "unit_hz"),
    (re.compile(r"\bkHz\b"), "kilohertz", "unit_khz"),
    (re.compile(r"\bMHz\b"), "megahertz", "unit_mhz"),
]

_CHEM_PHRASES: list[tuple[re.Pattern[str], str, str]] = [
    (re.compile(r"\bH₂SO₄\b|\bH2SO4\b"), "H 2 S O 4", "chem_h2so4"),
    (re.compile(r"\bH₂O\b|\bH2O\b"), "H 2 O", "chem_h2o"),
    (re.compile(r"\bCO₂\b|\bCO2\b"), "C O 2", "chem_co2"),
    (re.compile(r"\bO₂\b"), "O 2", "chem_o2"),
    (re.compile(r"\bN₂\b"), "N 2", "chem_n2"),
    (re.compile(r"\bCH₄\b|\bCH4\b"), "C H 4", "chem_ch4"),
]

_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_MARKDOWN_LINK_RE = re.compile(r"\[([^\]]+)\]\((https?://[^)]+)\)")
_CITATION_TAG_RE = re.compile(r"\[(?:C\d+|doc_[a-zA-Z0-9_]+|page\s+\d+,\s*block\s+[a-zA-Z0-9_]+)\]")
_CODE_FENCE_RE = re.compile(r"```(?:[a-zA-Z0-9_+-]+)?\n?(.*?)```", re.DOTALL)


@dataclass(frozen=True)
class CustomSpeechRule:
    """Extensible regex substitution rule for technical domain terms."""

    name: str
    pattern: re.Pattern[str]
    replacement: str
    languages: tuple[str, ...] | None = None


class AcademicSpeechNormalizer:
    """Normalizes LaTeX, equations, units, Greek letters, and citations without altering visual text."""

    def __init__(
        self,
        extra_rules: list[CustomSpeechRule] | None = None,
        *,
        math_preprocessor: MathToSpeechPreprocessor | None = None,
    ) -> None:
        self._custom_rules: list[CustomSpeechRule] = list(extra_rules or [])
        self._mts = math_preprocessor or MathToSpeechPreprocessor()

    def register_rule(
        self,
        *,
        name: str,
        pattern: str,
        replacement: str,
        languages: tuple[str, ...] | None = None,
    ) -> None:
        """Register an additional domain-specific speech rule."""
        self._custom_rules.append(
            CustomSpeechRule(
                name=name,
                pattern=re.compile(pattern),
                replacement=replacement,
                languages=languages,
            )
        )

    def normalize(self, text: str, *, language_code: str = "en") -> SpeechNormalizationResult:
        """Convert LaTeX, formulas, units, Greek letters, and citations cleanly while keeping semantics."""
        lang = (language_code or "en").strip().lower()
        applied: list[str] = []
        spoken = text or ""

        # 1. Simplify Markdown links and suppress noisy raw URLs & chunk citation brackets
        if _MARKDOWN_LINK_RE.search(spoken):
            spoken = _MARKDOWN_LINK_RE.sub(r"\1", spoken)
            applied.append("markdown_links")
        if _URL_RE.search(spoken):
            spoken = _URL_RE.sub("", spoken)
            applied.append("urls_omitted")
        if _CITATION_TAG_RE.search(spoken):
            spoken = _CITATION_TAG_RE.sub("", spoken)
            applied.append("citation_markers_stripped")

        # 2. Unwrap Markdown code fences and formatting markers cleanly (preserve LaTeX backslashes!)
        if "```" in spoken:
            spoken = _CODE_FENCE_RE.sub(lambda m: f" code snippet: {m.group(1).strip()} ", spoken)
            applied.append("code_fences")
        spoken = spoken.replace("`", "")
        spoken = re.sub(r"(?m)^\s{0,3}#{1,6}\s+", "", spoken)
        spoken = re.sub(r"\*\*(.+?)\*\*", r"\1", spoken)

        # 3. Chemical formulae & physical units BEFORE math AST parsing so m/s² stays "meters per second squared"
        for pat, repl, rule_name in _CHEM_PHRASES:
            if pat.search(spoken):
                spoken = pat.sub(repl, spoken)
                applied.append(rule_name)

        for pat, repl, rule_name in _UNIT_PHRASES:
            if pat.search(spoken):
                spoken = pat.sub(repl, spoken)
                applied.append(rule_name)

        # 4. Structured Math-to-Speech AST preprocessing (LaTeX + Unicode equations/operators/symbols)
        mts_out = self._mts.process(spoken, language_code=lang)
        spoken = mts_out.spoken_text
        applied.extend(mts_out.applied_rules)

        # 5. Common academic abbreviations (English-friendly without harming other scripts)
        if lang.startswith("en"):
            abbrevs = {
                r"\be\.g\.,?": "for example",
                r"\bi\.e\.,?": "that is",
                r"\betc\.": "et cetera",
                r"\bEq\.\s*(\d+)": r"Equation \1",
                r"\bFig\.\s*(\d+)": r"Figure \1",
            }
            for pat_str, repl in abbrevs.items():
                if re.search(pat_str, spoken):
                    spoken = re.sub(pat_str, repl, spoken)
                    applied.append("academic_abbreviations")

        # 6. Custom extensible domain rules
        for rule in self._custom_rules:
            if rule.languages and lang not in rule.languages:
                continue
            if rule.pattern.search(spoken):
                spoken = rule.pattern.sub(rule.replacement, spoken)
                applied.append(rule.name)

        # Collapse repeated whitespace cleanly and produce ordered segments for TTS
        spoken = re.sub(r"\s+([.,;:!?।])", r"\1", spoken)
        spoken = " ".join(spoken.split()).strip()
        segments = self._mts.segment_speech(spoken)
        return SpeechNormalizationResult(
            original_text=text,
            spoken_text=spoken,
            language_code=lang,
            speech_segments=segments,
            applied_rules=list(dict.fromkeys(applied)),
        )
