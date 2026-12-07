"""Multi-provider quiz generation hierarchy (IBM Granite primary, Groq Chat Completions fallback)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import re
import time
from typing import Any

from backend.core.exceptions import (
    ExternalModelConfigurationError,
    ExternalModelInferenceError,
    ValidationError,
)
from backend.core.interfaces import TranslationModelProtocol
from backend.core.logging import get_logger
from backend.integrations.groq import GroqChatClient
from backend.integrations.watsonx.exceptions import WatsonxConfigurationError
from backend.schemas.learning import CitationItem, QuizQuestion
from backend.schemas.rag import RetrievalResultItem
from backend.services.ai import AIErrorClassifier, AIProviderHealthManager
from backend.services.learning_assistant.citation_verifier import CitationVerifier
from backend.services.learning_assistant.context_builder import LearningContext
from backend.services.translation.language_registry import LanguageCapabilityRegistry
from backend.services.translation.providers import GraniteQuotaTracker

logger = get_logger(__name__)

_OPT_PREFIX_RE = re.compile(r"^\s*([A-Za-z])[\)\.\:]\s*(.+)$")


@dataclass(slots=True)
class QuizGenerationRequestSpec:
    """Normalized parameters controlling document-grounded quiz generation."""

    num_questions: int = 3
    question_types: list[str] = field(default_factory=lambda: ["mcq", "short_answer"])
    difficulty: str = "mixed"
    topic: str | None = None
    allow_general_knowledge: bool = False


@dataclass(slots=True)
class ProviderRawQuizResponse:
    """Raw completion response and metadata from a quiz provider."""

    provider: str
    model_id: str
    raw_text: str
    token_usage: dict[str, Any] = field(default_factory=dict)
    is_truncated: bool = False
    fallback_triggered: bool = False
    fallback_reason: str | None = None


@dataclass(slots=True)
class ValidatedQuizOutput:
    """Schema-validated, citation-grounded quiz output."""

    questions: list[QuizQuestion]
    provider: str
    model_id: str
    fallback_triggered: bool = False
    fallback_reason: str | None = None
    insufficient_evidence: bool = False
    sufficiency_note: str | None = None
    token_usage: dict[str, Any] = field(default_factory=dict)
    repair_attempted: bool = False


class QuizPromptBuilder:
    """Constructs grounded, token-budgeted quiz prompts compatible with Granite and Groq."""

    @staticmethod
    def compute_max_tokens(num_questions: int) -> int:
        return min(3200, max(512, int(num_questions) * 280))

    @staticmethod
    def build_prompt(
        *,
        ctx: LearningContext,
        spec: QuizGenerationRequestSpec,
    ) -> str:
        ans_cap = LanguageCapabilityRegistry.get(ctx.answer_language)
        evidence_lines: list[str] = []
        for tag, hit in ctx.chunk_tag_map.items():
            sec = f" | Section: {hit.section_title}" if hit.section_title else ""
            evidence_lines.append(
                f"[{tag}] (doc={hit.source_document_id}, page={hit.page_number}, "
                f"block={hit.source_block_id}, lang={hit.content_language}{sec}):\n{hit.text}"
            )
        evidence_block = "\n\n".join(evidence_lines) if evidence_lines else "NO RETRIEVED EVIDENCE."

        glossary_block = (
            "\n".join(f"- {g.term} => {g.preferred_translation}" for g in ctx.glossary_entries)
            if ctx.glossary_entries
            else "None."
        )
        eq_block = "\n".join(f"- {e}" for e in ctx.related_equations) if ctx.related_equations else "None."
        sec_block = " | ".join(ctx.section_hierarchy) if ctx.section_hierarchy else "All Available Sections"
        types_str = ", ".join(spec.question_types or ["mcq", "short_answer"])
        topic_str = spec.topic.strip() if spec.topic and spec.topic.strip() else "Mixed topics across document evidence"

        grounding_rule = (
            "1. Every question MUST be grounded strictly in the retrieved evidence chunks [C1], [C2], ... below. "
            "Do NOT invent facts or introduce unrelated outside knowledge."
            if not spec.allow_general_knowledge
            else "1. Prioritize retrieved evidence chunks [C1], [C2], ... below and cite them whenever present."
        )

        json_contract = (
            '{\n'
            '  "answer": "<brief 1-sentence quiz overview>",\n'
            '  "insufficient_evidence": false,\n'
            '  "sufficiency_note": null,\n'
            '  "questions": [\n'
            '    {\n'
            f'      "question_type": "{spec.question_types[0] if spec.question_types else "mcq"}",\n'
            '      "difficulty": "easy" | "medium" | "hard",\n'
            '      "question_text": "<clear non-ambiguous question>",\n'
            '      "options": ["A) ...", "B) ...", "C) ...", "D) ..."],\n'
            '      "correct_answer": "<exact matching option text or concise answer>",\n'
            '      "correct_answers": ["<only when question_type is multiple_correct>"],\n'
            '      "explanation": "<why the correct answer matches the source>",\n'
            '      "chunk_refs": ["C1"],\n'
            '      "source_page": 1,\n'
            '      "source_section": "<section heading if available>"\n'
            '    }\n'
            '  ],\n'
            '  "document_grounded_claims": [{"claim": "...", "chunk_refs": ["C1"]}],\n'
            '  "general_context_notes": []\n'
            '}'
        )

        return (
            "You are an academic assessment generator.\n"
            f"Document: {ctx.document_title or 'Uploaded Academic Material'} | Subject: {ctx.subject}\n"
            f"Sections: {sec_block}\n"
            f"Target Language: {ans_cap.name} ({ans_cap.code}, script: {ans_cap.script})\n"
            f"Learning Mode: quiz — Generate up to {spec.num_questions} grounded questions.\n"
            f"Topic Focus: {topic_str}\n"
            f"Allowed Question Types: {types_str}\n"
            f"Difficulty Level: {spec.difficulty}\n\n"
            "STRICT QUIZ & VALIDATION RULES:\n"
            f"{grounding_rule}\n"
            "2. Attach exact valid chunk tag(s) in 'chunk_refs' (e.g. [\"C1\"]) and matching 'source_page' for each question.\n"
            "3. For 'mcq': supply 4 distinct options ('A) ...', 'B) ...', 'C) ...', 'D) ...') and make 'correct_answer' match ONE option unambiguously.\n"
            "4. For 'multiple_correct': supply 4 distinct options and list all correct options in 'correct_answers' (>= 2).\n"
            "5. For 'true_false': set 'options' to [\"True\", \"False\"] and 'correct_answer' to \"True\" or \"False\".\n"
            "6. For 'short_answer': set 'options' to [] and provide a concise factual 'correct_answer'.\n"
            "7. If retrieved evidence only supports fewer than the requested count, return only supported questions, set 'insufficient_evidence': true, and explain why in 'sufficiency_note'.\n"
            "8. Output ONLY valid JSON (no markdown fences, no commentary) matching:\n"
            f"{json_contract}\n\n"
            f"GLOSSARY:\n{glossary_block}\n\n"
            f"EQUATIONS:\n{eq_block}\n\n"
            f"RETRIEVED DOCUMENT EVIDENCE:\n{evidence_block}\n"
        )

    @staticmethod
    def build_repair_prompt(*, bad_output: str, validation_errors: list[str], spec: QuizGenerationRequestSpec) -> str:
        snippet = (bad_output or "")[:1400]
        errs = "; ".join(validation_errors[:5]) or "Malformed JSON or missing required fields"
        return (
            "Your previous quiz response failed schema validation.\n"
            f"Validation errors: {errs}\n"
            f"Requested question types: {', '.join(spec.question_types)} | Difficulty: {spec.difficulty}\n"
            "Return ONLY valid JSON matching the exact schema with 'questions' array containing "
            "'question_type', 'difficulty', 'question_text', 'options', 'correct_answer', 'explanation', 'chunk_refs'.\n\n"
            f"PREVIOUS OUTPUT TO FIX:\n{snippet}"
        )


class QuizSchemaValidator:
    """Validates and normalizes structured quiz JSON from any generative provider."""

    @staticmethod
    def _normalize_qtype(raw_type: Any) -> str | None:
        val = str(raw_type or "short_answer").strip().lower().replace("-", "_").replace(" ", "_")
        aliases = {
            "mcq": "mcq",
            "multiple_choice": "mcq",
            "single_choice": "mcq",
            "multiple_correct": "multiple_correct",
            "multi_select": "multiple_correct",
            "multiple_answers": "multiple_correct",
            "true_false": "true_false",
            "tf": "true_false",
            "boolean": "true_false",
            "short_answer": "short_answer",
            "short": "short_answer",
        }
        return aliases.get(val)

    @staticmethod
    def _match_option(candidate: str, options: list[str]) -> str | None:
        cand = candidate.strip()
        if not cand or not options:
            return None
        cand_lower = cand.lower()
        for opt in options:
            if opt.strip().lower() == cand_lower:
                return opt
        # Match by option prefix letter ("A", "A)", "a.") or body without prefix
        letter_only = cand_lower.rstrip(").:")
        for opt in options:
            m = _OPT_PREFIX_RE.match(opt)
            if m:
                prefix_letter = m.group(1).lower()
                opt_body = m.group(2).strip().lower()
                if len(letter_only) == 1 and letter_only == prefix_letter:
                    return opt
                if opt_body == cand_lower:
                    return opt
                m_cand = _OPT_PREFIX_RE.match(cand)
                if m_cand and m_cand.group(1).lower() == prefix_letter and m_cand.group(2).strip().lower() == opt_body:
                    return opt
        return None

    @classmethod
    def validate_response(
        cls,
        *,
        raw_output: str,
        chunk_tag_map: dict[str, RetrievalResultItem],
        spec: QuizGenerationRequestSpec,
    ) -> tuple[list[QuizQuestion], bool, str | None, list[str]]:
        """Validate quiz JSON payload and bind document citations strictly."""
        parsed = CitationVerifier._safe_parse_json(raw_output)
        if parsed is None:
            return [], False, None, ["invalid_or_non_json_output"]

        raw_questions = parsed.get("questions")
        if not isinstance(raw_questions, list):
            return [], bool(parsed.get("insufficient_evidence")), _clean_note(parsed), ["missing_questions_array"]

        insufficient = bool(parsed.get("insufficient_evidence", False))
        sufficiency_note = _clean_note(parsed)
        default_diff = spec.difficulty if spec.difficulty in {"easy", "medium", "hard"} else "medium"
        allowed_types = set(spec.question_types or ["mcq", "short_answer"])

        valid_questions: list[QuizQuestion] = []
        seen_prompts: set[str] = set()
        errors: list[str] = []

        for idx, item in enumerate(raw_questions, start=1):
            if not isinstance(item, dict):
                errors.append(f"q{idx}_not_an_object")
                continue

            prompt_txt = str(item.get("question_text") or item.get("prompt") or "").strip()
            if not prompt_txt:
                errors.append(f"q{idx}_missing_question_text")
                continue

            prompt_norm = " ".join(prompt_txt.lower().split())
            if prompt_norm in seen_prompts:
                errors.append(f"q{idx}_duplicate_question")
                continue

            q_type = cls._normalize_qtype(item.get("question_type"))
            if q_type is None:
                errors.append(f"q{idx}_invalid_question_type")
                continue
            if q_type not in allowed_types and len(allowed_types) == 1:
                # Enforce exact requested type when user asked for only one type
                errors.append(f"q{idx}_unexpected_question_type:{q_type}")
                continue

            explanation = str(item.get("explanation") or "").strip()
            if not explanation:
                errors.append(f"q{idx}_missing_explanation")
                continue

            raw_diff = str(item.get("difficulty") or default_diff).strip().lower()
            difficulty = raw_diff if raw_diff in {"easy", "medium", "hard"} else default_diff

            # Verify citations strictly against chunk_tag_map
            q_cites: list[CitationItem] = []
            for raw_ref in item.get("chunk_refs") or []:
                tag = str(raw_ref).strip().strip("[]").upper()
                hit = chunk_tag_map.get(tag)
                if hit is not None:
                    q_cites.append(CitationVerifier._to_citation(hit, claim_text=prompt_txt[:140]))

            if chunk_tag_map and not spec.allow_general_knowledge and not q_cites:
                errors.append(f"q{idx}_missing_verified_chunk_citation")
                continue

            raw_opts = [str(o).strip() for o in (item.get("options") or []) if str(o).strip()]
            dedup_opts: list[str] = []
            seen_opt_norms: set[str] = set()
            for opt in raw_opts:
                norm_o = opt.lower()
                if norm_o not in seen_opt_norms:
                    seen_opt_norms.add(norm_o)
                    dedup_opts.append(opt)

            correct_answer = str(item.get("correct_answer") or "").strip()
            correct_answers = [str(a).strip() for a in (item.get("correct_answers") or []) if str(a).strip()]

            if q_type == "mcq":
                if len(dedup_opts) < 2:
                    errors.append(f"q{idx}_mcq_requires_distinct_options")
                    continue
                matched = cls._match_option(correct_answer, dedup_opts)
                if matched is None:
                    errors.append(f"q{idx}_mcq_correct_answer_not_in_options")
                    continue
                correct_answer = matched
                correct_answers = [matched]
            elif q_type == "multiple_correct":
                if len(dedup_opts) < 3:
                    errors.append(f"q{idx}_multiple_correct_requires_options")
                    continue
                cands = correct_answers or [s.strip() for s in correct_answer.split(",") if s.strip()]
                resolved_multi: list[str] = []
                for c in cands:
                    m = cls._match_option(c, dedup_opts)
                    if m and m not in resolved_multi:
                        resolved_multi.append(m)
                if len(resolved_multi) < 2:
                    errors.append(f"q{idx}_multiple_correct_requires_two_valid_answers")
                    continue
                correct_answers = resolved_multi
                correct_answer = ", ".join(resolved_multi)
            elif q_type == "true_false":
                if len(dedup_opts) != 2:
                    dedup_opts = ["True", "False"]
                low = correct_answer.lower()
                if low in {"true", "t", "yes"} or cls._match_option(correct_answer, dedup_opts) == dedup_opts[0]:
                    correct_answer = dedup_opts[0]
                elif low in {"false", "f", "no"} or cls._match_option(correct_answer, dedup_opts) == dedup_opts[1]:
                    correct_answer = dedup_opts[1]
                else:
                    errors.append(f"q{idx}_true_false_invalid_answer")
                    continue
                correct_answers = [correct_answer]
            else:
                # short_answer
                if not correct_answer:
                    errors.append(f"q{idx}_short_answer_missing_correct_answer")
                    continue
                dedup_opts = []
                correct_answers = [correct_answer]

            src_page = q_cites[0].page_number if q_cites else _safe_int(item.get("source_page"))
            src_section = (
                (q_cites[0].section_heading or _clean_str(item.get("source_section")))
                if q_cites
                else _clean_str(item.get("source_section"))
            )
            src_doc_id = q_cites[0].document_id if q_cites else None

            seen_prompts.add(prompt_norm)
            valid_questions.append(
                QuizQuestion(
                    question_id=f"q_{len(valid_questions) + 1}",
                    question_type=q_type,
                    prompt=prompt_txt,
                    question_text=prompt_txt,
                    difficulty=difficulty,  # type: ignore[arg-type]
                    options=dedup_opts,
                    correct_answer=correct_answer,
                    correct_answers=correct_answers,
                    explanation=explanation,
                    source_page=src_page,
                    source_section=src_section,
                    source_document_id=src_doc_id,
                    citations=q_cites,
                )
            )

        if len(valid_questions) < spec.num_questions and not sufficiency_note and valid_questions:
            insufficient = True
            sufficiency_note = (
                f"Document evidence supported {len(valid_questions)} of {spec.num_questions} requested grounded question(s)."
            )

        return valid_questions[: spec.num_questions], insufficient, sufficiency_note, errors


def _clean_note(parsed: dict[str, Any]) -> str | None:
    note = parsed.get("sufficiency_note") or parsed.get("answer")
    if isinstance(note, str) and note.strip() and bool(parsed.get("insufficient_evidence")):
        return note.strip()
    if isinstance(parsed.get("sufficiency_note"), str) and parsed["sufficiency_note"].strip():
        return parsed["sufficiency_note"].strip()
    return None


def _clean_str(val: Any) -> str | None:
    if isinstance(val, str) and val.strip():
        return val.strip()
    return None


def _safe_int(val: Any) -> int | None:
    try:
        num = int(val)
        return num if num >= 1 else None
    except (TypeError, ValueError):
        return None


class QuizProvider(ABC):
    """Abstract base interface for academic quiz-generation providers."""

    provider_name: str

    @property
    @abstractmethod
    def model_id(self) -> str:
        """Return active model identifier."""

    @abstractmethod
    def is_configured(self) -> bool:
        """Return True if backend credentials are available."""

    @abstractmethod
    def generate_raw(
        self,
        *,
        prompt: str,
        max_tokens: int,
    ) -> ProviderRawQuizResponse:
        """Execute a bounded completion call returning raw JSON text + metadata."""


class IBMGraniteQuizProvider(QuizProvider):
    """Primary quiz generator backed by IBM watsonx.ai Granite (`ibm/granite-4-h-small`)."""

    provider_name = "granite"

    def __init__(self, *, model_client: TranslationModelProtocol | None) -> None:
        self.model_client = model_client

    @property
    def model_id(self) -> str:
        return getattr(self.model_client, "model_id", "ibm/granite-4-h-small")

    def is_configured(self) -> bool:
        return bool(self.model_client is not None and self.model_client.is_configured())

    def generate_raw(
        self,
        *,
        prompt: str,
        max_tokens: int,
    ) -> ProviderRawQuizResponse:
        if self.model_client is None or not self.model_client.is_configured():
            missing = (
                self.model_client.config.missing_fields()
                if self.model_client is not None and hasattr(self.model_client, "config")
                else ["IBM_CLOUD_API_KEY", "WATSONX_PROJECT_ID", "WATSONX_URL", "WATSONX_MODEL_ID"]
            )
            raise WatsonxConfigurationError(missing)

        params = {"max_tokens": max_tokens, "temperature": 0.15}
        if hasattr(self.model_client, "generate_with_metadata"):
            res = self.model_client.generate_with_metadata(prompt, parameters=params)
            tok_usage = dict(res.token_usage or {})
            truncated = bool(getattr(res, "is_truncated", False) or tok_usage.get("finish_reason") == "length")
            return ProviderRawQuizResponse(
                provider="granite",
                model_id=res.model_id,
                raw_text=res.text,
                token_usage={**tok_usage, "provider": "granite"},
                is_truncated=truncated,
            )

        try:
            raw_text = self.model_client.generate(prompt, parameters=params)  # type: ignore[call-arg]
        except TypeError:
            raw_text = self.model_client.generate(prompt)
        return ProviderRawQuizResponse(
            provider="granite",
            model_id=self.model_id,
            raw_text=raw_text,
            token_usage={"provider": "granite"},
            is_truncated=False,
        )


class GroqQuizProvider(QuizProvider):
    """Fallback quiz generator backed by Groq Chat Completions API."""

    provider_name = "groq"

    def __init__(self, *, client: GroqChatClient) -> None:
        self.client = client

    @property
    def model_id(self) -> str:
        return self.client.model_id

    def is_configured(self) -> bool:
        return self.client.is_configured()

    def generate_raw(
        self,
        *,
        prompt: str,
        max_tokens: int,
    ) -> ProviderRawQuizResponse:
        res = self.client.generate_chat(
            prompt=prompt,
            system_prompt="You are a precise academic quiz generator. Always respond with strict valid JSON grounded only in provided document passages.",
            max_tokens=max_tokens,
            temperature=0.2,
            json_mode=True,
        )
        return ProviderRawQuizResponse(
            provider="groq",
            model_id=res.model_id,
            raw_text=res.text,
            token_usage=dict(res.token_usage),
            is_truncated=(res.finish_reason == "length"),
        )


class QuizProviderManager:
    """Selects IBM Granite first for quiz generation, switching to Groq on quota exhaustion or eligible outage."""

    def __init__(
        self,
        *,
        granite_provider: IBMGraniteQuizProvider,
        groq_provider: GroqQuizProvider,
        default_provider: str = "granite",
        quota_cooldown_seconds: float = 300.0,
        quota_tracker: GraniteQuotaTracker | None = None,
        health_manager: AIProviderHealthManager | None = None,
    ) -> None:
        self.granite = granite_provider
        self.groq = groq_provider
        self.default_provider = (default_provider or "granite").strip().lower()
        self.quota_cooldown_seconds = max(10.0, float(quota_cooldown_seconds))
        resolved_hm = health_manager or (quota_tracker.health_manager if quota_tracker is not None else None)
        self.health_manager = resolved_hm or AIProviderHealthManager(quota_cooldown_seconds=self.quota_cooldown_seconds)
        self.quota_tracker = quota_tracker or GraniteQuotaTracker(
            cooldown_seconds=self.quota_cooldown_seconds,
            health_manager=self.health_manager,
        )
        self.health_manager.set_configured("granite", self.granite.is_configured())
        self.health_manager.set_configured("groq_llm", self.groq.is_configured())

    def resolve_requested_mode(self, requested_provider: str | None) -> tuple[str, bool]:
        if requested_provider is None or not requested_provider.strip():
            if self.default_provider == "groq":
                return "groq", False
            return "granite", True
        norm = requested_provider.strip().lower()
        if norm == "auto":
            return ("groq", False) if self.default_provider == "groq" else ("granite", True)
        if norm == "groq":
            return "groq", False
        if norm in {"granite", "watsonx", "ibm"}:
            return "granite", False
        raise ValidationError(
            f"Unsupported quiz provider '{requested_provider}'. Allowed values: 'granite', 'groq', 'auto'.",
            code="unsupported_quiz_provider",
            details={"provider": requested_provider, "allowed_providers": ["granite", "groq", "auto"]},
        )

    def status_snapshot(self) -> dict[str, Any]:
        exhausted, remaining, last_reason = self.quota_tracker.snapshot()
        active = "groq" if (self.default_provider == "groq" or exhausted) else "granite"
        return {
            "primary_provider": "granite",
            "fallback_provider": "groq",
            "configured_default": self.default_provider,
            "active_provider": active,
            "granite_model_id": self.granite.model_id,
            "groq_model_id": self.groq.model_id,
            "granite_configured": self.granite.is_configured(),
            "groq_configured": self.groq.is_configured(),
            "granite_quota_exhausted": exhausted,
            "cooldown_remaining_seconds": remaining,
            "last_quota_reason": last_reason,
        }

    def generate_verified_quiz(
        self,
        *,
        ctx: LearningContext,
        spec: QuizGenerationRequestSpec,
        requested_provider: str | None = None,
    ) -> ValidatedQuizOutput:
        """Run Granite-first quiz generation with confirmed-quota Groq fallback and 1 controlled repair retry."""
        target_provider, allow_fallback = self.resolve_requested_mode(requested_provider)
        prompt = QuizPromptBuilder.build_prompt(ctx=ctx, spec=spec)
        max_tokens = QuizPromptBuilder.compute_max_tokens(spec.num_questions)

        if target_provider == "groq":
            return self._run_and_validate_single_provider(
                provider=self.groq,
                prompt=prompt,
                max_tokens=max_tokens,
                ctx=ctx,
                spec=spec,
                fallback_triggered=False,
                fallback_reason=None,
            )

        if allow_fallback and self.quota_tracker.is_exhausted():
            _, _, reason = self.quota_tracker.snapshot()
            return self._execute_groq_fallback(
                prompt=prompt,
                max_tokens=max_tokens,
                ctx=ctx,
                spec=spec,
                quota_reason=reason or "IBM watsonx.ai inference token quota exhausted.",
            )

        try:
            out = self._run_and_validate_single_provider(
                provider=self.granite,
                prompt=prompt,
                max_tokens=max_tokens,
                ctx=ctx,
                spec=spec,
                fallback_triggered=False,
                fallback_reason=None,
            )
            self.health_manager.record_success("granite")
            return out
        except Exception as exc:
            classified = AIErrorClassifier.classify(
                exc,
                provider="granite",
                allow_unavailable_fallback=False,
                allow_rate_limit_fallback=True,
            )
            self.health_manager.record_failure(
                "granite",
                category=classified.category.value,
                reason=classified.message,
                mark_quota_exhausted=classified.marks_quota_exhausted,
                cooldown_seconds=self.quota_cooldown_seconds,
            )
            if allow_fallback and classified.fallback_eligible:
                logger.warning(
                    "IBM Granite quiz generation failed (%s); switching automatically to Groq",
                    classified.category.value,
                    extra={"extra_fields": {"primary_provider": "granite", "fallback_provider": "groq"}},
                )
                return self._execute_groq_fallback(
                    prompt=prompt,
                    max_tokens=max_tokens,
                    ctx=ctx,
                    spec=spec,
                    quota_reason=classified.message,
                    custom_fallback_reason=(
                        None
                        if classified.marks_quota_exhausted
                        else f"IBM Granite unavailable ({classified.code}). Automatically switched to Groq."
                    ),
                )
            raise

    def _execute_groq_fallback(
        self,
        *,
        prompt: str,
        max_tokens: int,
        ctx: LearningContext,
        spec: QuizGenerationRequestSpec,
        quota_reason: str,
        custom_fallback_reason: str | None = None,
    ) -> ValidatedQuizOutput:
        if not self.groq.is_configured():
            raise ExternalModelConfigurationError(
                "IBM Granite quota is exhausted and Groq fallback requires GROQ_API_KEY in backend .env.",
                code="groq_fallback_not_configured",
                details={
                    "primary_provider": "granite",
                    "fallback_provider": "groq",
                    "quota_reason": quota_reason[:200],
                },
            )
        try:
            out = self._run_and_validate_single_provider(
                provider=self.groq,
                prompt=prompt,
                max_tokens=max_tokens,
                ctx=ctx,
                spec=spec,
                fallback_triggered=True,
                fallback_reason=custom_fallback_reason or "IBM quota exhausted. Automatically switched to Groq.",
            )
            self.health_manager.record_success("groq_llm")
            return out
        except Exception as groq_exc:
            classified_fb = AIErrorClassifier.classify(groq_exc, provider="groq_llm")
            self.health_manager.record_failure(
                "groq_llm",
                category=classified_fb.category.value,
                reason=classified_fb.message,
                mark_quota_exhausted=classified_fb.marks_quota_exhausted,
            )
            groq_msg = classified_fb.message
            raise ExternalModelInferenceError(
                f"IBM Granite quota exhausted and Groq quiz fallback failed: {groq_msg}",
                code=getattr(groq_exc, "code", "quiz_both_providers_failed"),
                status_code=getattr(groq_exc, "status_code", 502),
                details={
                    "primary_provider": "granite",
                    "fallback_provider": "groq",
                    "quota_reason": quota_reason[:200],
                    "fallback_error": groq_msg[:200],
                },
            ) from groq_exc

    def _run_and_validate_single_provider(
        self,
        *,
        provider: QuizProvider,
        prompt: str,
        max_tokens: int,
        ctx: LearningContext,
        spec: QuizGenerationRequestSpec,
        fallback_triggered: bool,
        fallback_reason: str | None,
    ) -> ValidatedQuizOutput:
        t0 = time.perf_counter()
        raw_res = provider.generate_raw(prompt=prompt, max_tokens=max_tokens)
        questions, insufficient, note, errors = QuizSchemaValidator.validate_response(
            raw_output=raw_res.raw_text,
            chunk_tag_map=ctx.chunk_tag_map,
            spec=spec,
        )
        repair_attempted = False

        # One controlled repair retry if JSON or questions failed validation cleanly
        if not questions and not insufficient:
            repair_attempted = True
            repair_prompt = QuizPromptBuilder.build_repair_prompt(
                bad_output=raw_res.raw_text,
                validation_errors=errors,
                spec=spec,
            )
            raw_res_2 = provider.generate_raw(prompt=repair_prompt, max_tokens=max_tokens)
            questions, insufficient, note, errors2 = QuizSchemaValidator.validate_response(
                raw_output=raw_res_2.raw_text,
                chunk_tag_map=ctx.chunk_tag_map,
                spec=spec,
            )
            raw_res = raw_res_2
            errors = errors2

        if not questions and not insufficient:
            raise ExternalModelInferenceError(
                f"{provider.provider_name} returned invalid quiz output: {', '.join(errors[:4]) or 'no valid questions produced'}.",
                code="quiz_malformed_output",
                status_code=502,
                details={
                    "provider": provider.provider_name,
                    "model_id": raw_res.model_id,
                    "validation_errors": errors[:5],
                    "repair_attempted": repair_attempted,
                },
            )

        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        logger.info(
            "Grounded quiz generation completed",
            extra={
                "extra_fields": {
                    "provider": raw_res.provider,
                    "model_id": raw_res.model_id,
                    "fallback_triggered": fallback_triggered,
                    "question_count": len(questions),
                    "insufficient_evidence": insufficient,
                    "repair_attempted": repair_attempted,
                    "duration_ms": elapsed_ms,
                }
            },
        )
        return ValidatedQuizOutput(
            questions=questions,
            provider=raw_res.provider,
            model_id=raw_res.model_id,
            fallback_triggered=fallback_triggered,
            fallback_reason=fallback_reason,
            insufficient_evidence=insufficient,
            sufficiency_note=note,
            token_usage={**raw_res.token_usage, "fallback_triggered": fallback_triggered},
            repair_attempted=repair_attempted,
        )
