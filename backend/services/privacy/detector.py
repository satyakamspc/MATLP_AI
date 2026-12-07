"""Presidio + spaCy + custom regex privacy detection engine."""

import hashlib
import re
from dataclasses import dataclass, field
from typing import Any

from backend.core.logging import get_logger
from backend.schemas.privacy import CustomRegexRule

logger = get_logger(__name__)

_DEFAULT_REGEX_PATTERNS: list[tuple[str, str, float, str]] = [
    (
        "EMAIL_ADDRESS",
        r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
        0.95,
        "custom_email_regex",
    ),
    (
        "PHONE_NUMBER",
        r"(?:\+\d{1,3}[\s.-]?)?(?:\(?\d{3,5}\)?[\s.-]?)?\d{3,5}[\s.-]?\d{4,5}\b",
        0.75,
        "custom_phone_regex",
    ),
    (
        "GOVERNMENT_ID",
        r"\b(?:\d{4}[\s-]\d{4}[\s-]\d{4}|[A-Z]{5}\d{4}[A-Z]|\d{3}-\d{2}-\d{4})\b",
        0.85,
        "custom_gov_id_regex",
    ),
    (
        "DATE_OF_BIRTH",
        r"\b(?:dob|date\s+of\s+birth|d\.o\.b\.|born\s+on)\s*[:\-]?\s*(?:\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{4}[/-]\d{1,2}[/-]\d{1,2}|[A-Z][a-z]+\s+\d{1,2},?\s+\d{4})\b",
        0.90,
        "custom_dob_regex",
    ),
    (
        "PHYSICAL_ADDRESS",
        r"\b\d{1,5}\s+[A-Z][A-Za-z0-9.\s]{2,40}\s(?:Street|St|Avenue|Ave|Road|Rd|Boulevard|Blvd|Lane|Ln|Drive|Dr|Nagar|Colony|Marg)\b(?:,?\s+[A-Za-z\s]{2,30})?(?:,?\s*\d{5,6})?",
        0.78,
        "custom_address_regex",
    ),
    (
        "FINANCIAL_IDENTIFIER",
        r"\b(?:acct|account\s*(?:no|number|#)|ifsc|iban|card)\s*[:#\-]?\s*[A-Z0-9]{6,22}\b",
        0.82,
        "custom_financial_regex",
    ),
]

_CITATION_CONTEXT_RE = re.compile(
    r"\b(?:et\s+al\.?|doi:|isbn|arxiv|vol\.|pp\.|proceedings|journal|theorem|equation)\b",
    re.IGNORECASE,
)


def mask_preview(value: str) -> str:
    """Return a minimally recognizable masked preview without leaking raw sensitive strings."""
    cleaned = value.strip()
    if len(cleaned) <= 2:
        return "*" * len(cleaned)
    if "@" in cleaned:
        local, _, domain = cleaned.partition("@")
        prefix = local[0] if local else "*"
        return f"{prefix}***@{domain}"
    return f"{cleaned[0]}{'*' * min(6, max(1, len(cleaned) - 2))}{cleaned[-1]}"


def value_digest(document_id: str, value: str) -> str:
    """Compute document-scoped SHA-256 digest of a detected span."""
    payload = f"{document_id}::{value.strip()}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


@dataclass
class DetectedSpan:
    """Raw span produced by Presidio/spaCy/custom regex before persistence."""

    entity_type: str
    start_offset: int
    end_offset: int
    text: str
    confidence_score: float
    recognizer: str
    context_flag: str | None = None


@dataclass
class EngineStatus:
    """Availability status of Presidio and spaCy NLP components."""

    presidio_available: bool
    spacy_model_available: bool
    spacy_model: str
    warnings: list[str] = field(default_factory=list)


class PrivacyDetectionEngine:
    """Combines Microsoft Presidio Analyzer, spaCy NER, and custom regex recognizers."""

    def __init__(self, *, spacy_model: str = "en_core_web_sm") -> None:
        self.spacy_model = spacy_model
        self._analyzer: Any = None
        self._status: EngineStatus | None = None

    def get_status(self) -> EngineStatus:
        """Lazily initialize Presidio Analyzer and inspect spaCy model availability."""
        if self._status is not None:
            return self._status

        warnings: list[str] = []
        presidio_ok = False
        spacy_ok = False

        try:
            import spacy

            try:
                spacy.load(self.spacy_model)
                spacy_ok = True
            except OSError:
                warnings.append(
                    f"spaCy model '{self.spacy_model}' is not installed locally. "
                    f"Person/organization NER will be degraded until installed (`python -m spacy download {self.spacy_model}`)."
                )
        except Exception as exc:
            warnings.append(f"spaCy library is unavailable ({exc}); falling back to pattern-based detection.")

        try:
            from presidio_analyzer import AnalyzerEngine, Pattern, PatternRecognizer
            from presidio_analyzer.nlp_engine import NlpEngineProvider

            if spacy_ok:
                provider = NlpEngineProvider(
                    nlp_configuration={
                        "nlp_engine_name": "spacy",
                        "models": [{"lang_code": "en", "model_name": self.spacy_model}],
                    }
                )
                nlp_engine = provider.create_engine()
                analyzer = AnalyzerEngine(nlp_engine=nlp_engine, supported_languages=["en"])
            else:
                # Explicitly avoid silently downloading spaCy models or hiding missing NER
                analyzer = self._build_pattern_only_presidio(AnalyzerEngine, Pattern, PatternRecognizer)

            self._register_academic_recognizers(analyzer, Pattern, PatternRecognizer)
            self._analyzer = analyzer
            presidio_ok = True
        except Exception as exc:
            warnings.append(
                f"Microsoft Presidio Analyzer could not be initialized ({exc}); "
                "using deterministic regex fallback recognizers only."
            )
            self._analyzer = None

        self._status = EngineStatus(
            presidio_available=presidio_ok,
            spacy_model_available=spacy_ok,
            spacy_model=self.spacy_model,
            warnings=warnings,
        )
        return self._status

    @staticmethod
    def _build_pattern_only_presidio(AnalyzerEngine: Any, Pattern: Any, PatternRecognizer: Any) -> Any:
        """Construct a Presidio AnalyzerEngine without spaCy NER when the spaCy model is missing."""
        from presidio_analyzer.nlp_engine import NlpArtifacts, NlpEngine

        class MinimalNlpEngine(NlpEngine):
            def __init__(self) -> None:
                pass

            def is_loaded(self) -> bool:
                return True

            def load(self) -> None:
                return None

            def get_supported_entities(self) -> list[str]:
                return []

            def get_supported_languages(self) -> list[str]:
                return ["en"]

            def is_punct(self, word: str) -> bool:
                return bool(word) and all(not ch.isalnum() for ch in word)

            def is_stopword(self, word: str, language: str) -> bool:
                return False

            def process_text(self, text: str, language: str) -> NlpArtifacts:
                return NlpArtifacts(
                    entities=[],
                    tokens=[],
                    tokens_indices=[],
                    lemmas=[],
                    nlp_engine=self,
                    language=language,
                )

            def process_batch(self, texts: Any, language: str, **kwargs: Any) -> Any:
                for txt in texts:
                    yield self.process_text(txt, language)

        engine = MinimalNlpEngine()
        return AnalyzerEngine(nlp_engine=engine, supported_languages=["en"])

    @staticmethod
    def _register_academic_recognizers(analyzer: Any, Pattern: Any, PatternRecognizer: Any) -> None:
        """Register custom Indian/academic identity and address recognizers on Presidio."""
        aadhaar_rec = PatternRecognizer(
            supported_entity="GOVERNMENT_ID",
            name="IndianGovernmentIdRecognizer",
            patterns=[
                Pattern("aadhaar", r"\b\d{4}[\s-]\d{4}[\s-]\d{4}\b", 0.92),
                Pattern("pan", r"\b[A-Z]{5}\d{4}[A-Z]\b", 0.92),
            ],
        )
        dob_rec = PatternRecognizer(
            supported_entity="DATE_OF_BIRTH",
            name="DateOfBirthContextRecognizer",
            patterns=[
                Pattern(
                    "dob_labeled",
                    r"\b(?:dob|date\s+of\s+birth|d\.o\.b\.|born\s+on)\s*[:\-]?\s*(?:\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{4}[/-]\d{1,2}[/-]\d{1,2}|[A-Z][a-z]+\s+\d{1,2},?\s+\d{4})\b",
                    0.90,
                )
            ],
        )
        addr_rec = PatternRecognizer(
            supported_entity="PHYSICAL_ADDRESS",
            name="PhysicalAddressRecognizer",
            patterns=[
                Pattern(
                    "street_address",
                    r"\b\d{1,5}\s+[A-Z][A-Za-z0-9.\s]{2,40}\s(?:Street|St|Avenue|Ave|Road|Rd|Boulevard|Blvd|Lane|Ln|Drive|Dr|Nagar|Colony|Marg)\b(?:,?\s+[A-Za-z\s]{2,30})?(?:,?\s*\d{5,6})?",
                    0.78,
                )
            ],
        )
        fin_rec = PatternRecognizer(
            supported_entity="FINANCIAL_IDENTIFIER",
            name="FinancialAccountRecognizer",
            patterns=[
                Pattern(
                    "account_ifsc",
                    r"\b(?:acct|account\s*(?:no|number|#)|ifsc)\s*[:#\-]?\s*[A-Z0-9]{6,22}\b",
                    0.82,
                )
            ],
        )
        intl_phone_rec = PatternRecognizer(
            supported_entity="PHONE_NUMBER",
            name="InternationalPhonePatternRecognizer",
            patterns=[
                Pattern(
                    "intl_e164",
                    r"\+\d{1,3}[\s.-]?\(?\d{2,5}\)?[\s.-]?\d{3,5}[\s.-]?\d{3,5}\b",
                    1.0,
                )
            ],
        )
        for rec in (aadhaar_rec, dob_rec, addr_rec, fin_rec, intl_phone_rec):
            analyzer.registry.add_recognizer(rec)

    def scan_text(
        self,
        text: str,
        *,
        language: str = "en",
        entities: list[str] | None = None,
        min_confidence: float = 0.45,
        custom_rules: list[CustomRegexRule] | None = None,
    ) -> list[DetectedSpan]:
        """Run Presidio, spaCy NER, and custom regex rules, returning resolved non-overlapping spans."""
        if not text or not text.strip():
            return []

        status = self.get_status()
        candidates: list[DetectedSpan] = []

        if status.presidio_available and self._analyzer is not None:
            try:
                results = self._analyzer.analyze(
                    text=text,
                    language=language,
                    entities=entities,
                    score_threshold=min_confidence,
                )
                for res in results:
                    span_txt = text[res.start : res.end]
                    # Skip generic DATE_TIME unless explicit birth-date context (and never 12-digit dashed IDs)
                    if res.entity_type == "DATE_TIME":
                        if re.fullmatch(r"\d{4}[\s-]\d{4}[\s-]\d{4}", span_txt.strip()):
                            continue
                        if not self._has_dob_context(text, res.start):
                            continue
                    # Avoid flagging obvious phone numbers inside citation/equation strings with low score
                    if res.entity_type == "PHONE_NUMBER" and len(re.sub(r"\D", "", span_txt)) < 7:
                        continue
                    ctx_flag = self._assess_context_flag(text, res.entity_type, res.score)
                    candidates.append(
                        DetectedSpan(
                            entity_type=res.entity_type,
                            start_offset=int(res.start),
                            end_offset=int(res.end),
                            text=span_txt,
                            confidence_score=round(float(res.score), 3),
                            recognizer=self._resolve_recognizer_name(res),
                            context_flag=ctx_flag,
                        )
                    )
            except Exception as exc:
                logger.warning("Presidio analyze failed; using regex recognizers (%s)", exc)

        # Always run deterministic fallback/supplementary patterns when Presidio didn't cover or is missing
        if not status.presidio_available:
            for ent_type, pattern, score, rec_name in _DEFAULT_REGEX_PATTERNS:
                if entities and ent_type not in entities:
                    continue
                if score < min_confidence:
                    continue
                for match in re.finditer(pattern, text, flags=re.IGNORECASE):
                    if ent_type == "PHONE_NUMBER" and len(re.sub(r"\D", "", match.group(0))) < 7:
                        continue
                    candidates.append(
                        DetectedSpan(
                            entity_type=ent_type,
                            start_offset=match.start(),
                            end_offset=match.end(),
                            text=match.group(0),
                            confidence_score=score,
                            recognizer=rec_name,
                            context_flag=self._assess_context_flag(text, ent_type, score),
                        )
                    )

        # User-defined custom regex rules
        for rule in custom_rules or []:
            if not rule.enabled:
                continue
            if entities and rule.entity_type not in entities:
                continue
            if rule.confidence < min_confidence:
                continue
            try:
                compiled = re.compile(rule.pattern)
            except re.error as exc:
                logger.warning("Skipping invalid custom regex rule '%s': %s", rule.rule_id, exc)
                continue
            for match in compiled.finditer(text):
                if match.end() <= match.start():
                    continue
                candidates.append(
                    DetectedSpan(
                        entity_type=rule.entity_type,
                        start_offset=match.start(),
                        end_offset=match.end(),
                        text=match.group(0),
                        confidence_score=round(float(rule.confidence), 3),
                        recognizer=f"custom_regex:{rule.rule_id}",
                        context_flag=self._assess_context_flag(text, rule.entity_type, rule.confidence),
                    )
                )

        return self._resolve_overlaps(candidates)

    @staticmethod
    def _resolve_recognizer_name(res: Any) -> str:
        meta = getattr(res, "recognition_metadata", None) or {}
        rec_name = meta.get("recognizer_name")
        if rec_name:
            return str(rec_name)
        return "presidio"

    @staticmethod
    def _has_dob_context(text: str, start: int) -> bool:
        window = text[max(0, start - 28) : start].lower()
        return any(cue in window for cue in ("dob", "birth", "born", "d.o.b"))

    @staticmethod
    def _assess_context_flag(text: str, entity_type: str, score: float) -> str | None:
        if entity_type in {"PERSON", "ORG", "ORGANIZATION"}:
            if _CITATION_CONTEXT_RE.search(text):
                return "possible_academic_citation_review_recommended"
            if score < 0.70:
                return "low_confidence_entity_review_recommended"
        elif score < 0.65:
            return "low_confidence_entity_review_recommended"
        return None

    @staticmethod
    def _resolve_overlaps(spans: list[DetectedSpan]) -> list[DetectedSpan]:
        """Resolve overlapping detections deterministically keeping highest confidence & widest span."""
        if len(spans) <= 1:
            return spans

        ranked = sorted(
            spans,
            key=lambda s: (-s.confidence_score, -(s.end_offset - s.start_offset), s.start_offset),
        )
        accepted: list[DetectedSpan] = []
        for cand in ranked:
            overlaps = any(
                not (cand.end_offset <= kept.start_offset or cand.start_offset >= kept.end_offset)
                for kept in accepted
            )
            if not overlaps:
                accepted.append(cand)

        return sorted(accepted, key=lambda s: s.start_offset)
