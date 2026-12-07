"""Unified AI provider interfaces, text-generation adapters, and feature routing registry."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from backend.core.exceptions import ExternalModelConfigurationError
from backend.core.interfaces import TranslationModelProtocol
from backend.integrations.groq import GroqChatClient
from backend.integrations.watsonx.exceptions import WatsonxConfigurationError


@dataclass(frozen=True, slots=True)
class FeatureRoutingSpec:
    """Authoritative routing rule for an AI or deterministic feature."""

    feature_key: str
    display_name: str
    primary_provider: str
    fallback_provider: str | None
    supports_fallback: bool
    category: str
    reason_if_no_fallback: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature_key": self.feature_key,
            "display_name": self.display_name,
            "primary_provider": self.primary_provider,
            "fallback_provider": self.fallback_provider,
            "supports_fallback": self.supports_fallback,
            "category": self.category,
            "reason_if_no_fallback": self.reason_if_no_fallback,
        }


@dataclass(slots=True)
class ProviderTextOutput:
    """Normalized raw generation output from any text/chat LLM provider."""

    provider: str
    model_id: str
    text: str
    token_usage: dict[str, Any] = field(default_factory=dict)
    is_truncated: bool = False


class AIProviderInterface(ABC):
    """Base contract implemented by all centralized AI provider adapters."""

    provider_id: str
    display_name: str

    @property
    @abstractmethod
    def model_id(self) -> str:
        """Return active model identifier for attribution and diagnostics."""

    @abstractmethod
    def is_configured(self) -> bool:
        """Return True when required backend credentials/resources exist."""


class AITextProviderInterface(AIProviderInterface):
    """Contract for generative text/reasoning LLM adapters."""

    @abstractmethod
    def generate_text(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        max_tokens: int = 1200,
        temperature: float = 0.1,
        json_mode: bool = False,
    ) -> ProviderTextOutput:
        """Execute a single prompt generation call."""


class IBMGraniteLLMProvider(AITextProviderInterface):
    """Primary text-generation adapter backed by IBM watsonx.ai Granite (`ibm/granite-4-h-small`)."""

    provider_id = "granite"
    display_name = "IBM Granite"

    def __init__(self, *, model_client: TranslationModelProtocol | None) -> None:
        self.model_client = model_client

    @property
    def model_id(self) -> str:
        return getattr(self.model_client, "model_id", "ibm/granite-4-h-small")

    def is_configured(self) -> bool:
        return bool(self.model_client is not None and self.model_client.is_configured())

    def _require_configured(self) -> TranslationModelProtocol:
        if self.model_client is None or not self.model_client.is_configured():
            missing = (
                self.model_client.config.missing_fields()
                if self.model_client is not None and hasattr(self.model_client, "config")
                else ["IBM_CLOUD_API_KEY", "WATSONX_PROJECT_ID", "WATSONX_URL", "WATSONX_MODEL_ID"]
            )
            raise WatsonxConfigurationError(missing)
        return self.model_client

    def generate_text(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        max_tokens: int = 1200,
        temperature: float = 0.1,
        json_mode: bool = False,
    ) -> ProviderTextOutput:
        client = self._require_configured()
        full_prompt = f"{system_prompt}\n\n{prompt}" if system_prompt else prompt
        params: dict[str, Any] = {
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if hasattr(client, "generate_with_metadata"):
            try:
                res = client.generate_with_metadata(full_prompt, parameters=params)
            except TypeError:
                res = client.generate_with_metadata(full_prompt)
            tok_usage = dict(getattr(res, "token_usage", {}) or {})
            truncated = bool(
                getattr(res, "is_truncated", False)
                or tok_usage.get("finish_reason") == "length"
            )
            return ProviderTextOutput(
                provider="granite",
                model_id=getattr(res, "model_id", self.model_id),
                text=res.text,
                token_usage={**tok_usage, "provider": "granite"},
                is_truncated=truncated,
            )

        try:
            text = client.generate(full_prompt, parameters=params)
        except TypeError:
            text = client.generate(full_prompt)
        return ProviderTextOutput(
            provider="granite",
            model_id=self.model_id,
            text=text,
            token_usage={"provider": "granite"},
            is_truncated=False,
        )


class GroqLLMProvider(AITextProviderInterface):
    """Fallback generative LLM adapter backed by Groq Chat Completions (`openai/gpt-oss-120b`)."""

    provider_id = "groq"
    display_name = "Groq"

    def __init__(self, *, client: GroqChatClient | None) -> None:
        self.client = client

    @property
    def model_id(self) -> str:
        return self.client.model_id if self.client is not None else "openai/gpt-oss-120b"

    def is_configured(self) -> bool:
        return bool(self.client is not None and self.client.is_configured())

    def generate_text(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        max_tokens: int = 1200,
        temperature: float = 0.1,
        json_mode: bool = False,
    ) -> ProviderTextOutput:
        if self.client is None or not self.client.is_configured():
            raise ExternalModelConfigurationError(
                "Groq fallback requires GROQ_API_KEY in backend .env.",
                code="groq_not_configured",
                details={"provider": "groq"},
            )
        sys_msg = system_prompt or (
            "You are a precise academic AI assistant. Follow all grounding, language, citation, "
            "equation-preservation, and output schema instructions strictly."
        )
        res = self.client.generate_chat(
            prompt=prompt,
            system_prompt=sys_msg,
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=json_mode,
        )
        truncated = res.finish_reason == "length"
        return ProviderTextOutput(
            provider="groq",
            model_id=res.model_id,
            text=res.text,
            token_usage={**dict(res.token_usage), "provider": "groq"},
            is_truncated=truncated,
        )


class FeatureProviderRegistry:
    """Authoritative website-wide feature-to-provider fallback mapping."""

    _SPECS: tuple[FeatureRoutingSpec, ...] = (
        FeatureRoutingSpec(
            feature_key="academic_translation",
            display_name="Academic Text & Document Translation",
            primary_provider="granite",
            fallback_provider="sarvam_translate",
            supports_fallback=True,
            category="translation",
        ),
        FeatureRoutingSpec(
            feature_key="pdf_translation",
            display_name="Multi-Page PDF Translation & Layout Reconstruction",
            primary_provider="granite",
            fallback_provider="sarvam_translate",
            supports_fallback=True,
            category="translation",
        ),
        FeatureRoutingSpec(
            feature_key="document_summarization",
            display_name="Document & Section Summarization",
            primary_provider="granite",
            fallback_provider="groq_llm",
            supports_fallback=True,
            category="learning_llm",
        ),
        FeatureRoutingSpec(
            feature_key="document_qa",
            display_name="Document Q&A & Concept Comparison",
            primary_provider="granite",
            fallback_provider="groq_llm",
            supports_fallback=True,
            category="learning_llm",
        ),
        FeatureRoutingSpec(
            feature_key="learning_assistant",
            display_name="Document-Aware Learning Assistant",
            primary_provider="granite",
            fallback_provider="groq_llm",
            supports_fallback=True,
            category="learning_llm",
        ),
        FeatureRoutingSpec(
            feature_key="rag_answer_generation",
            display_name="Cited RAG Answer Generation",
            primary_provider="granite",
            fallback_provider="groq_llm",
            supports_fallback=True,
            category="learning_llm",
        ),
        FeatureRoutingSpec(
            feature_key="quiz_generation",
            display_name="Grounded Quiz Generation",
            primary_provider="granite",
            fallback_provider="groq_llm",
            supports_fallback=True,
            category="learning_llm",
        ),
        FeatureRoutingSpec(
            feature_key="question_generation",
            display_name="Question Generation",
            primary_provider="granite",
            fallback_provider="groq_llm",
            supports_fallback=True,
            category="learning_llm",
        ),
        FeatureRoutingSpec(
            feature_key="academic_explanations",
            display_name="Academic Explanations, Analogies, Prerequisites & Worked Examples",
            primary_provider="granite",
            fallback_provider="groq_llm",
            supports_fallback=True,
            category="learning_llm",
        ),
        FeatureRoutingSpec(
            feature_key="glossary_generation",
            display_name="AI Glossary Generation & Terminology Extraction",
            primary_provider="granite",
            fallback_provider="groq_llm",
            supports_fallback=True,
            category="glossary_llm",
        ),
        FeatureRoutingSpec(
            feature_key="subject_identification",
            display_name="Academic Subject & Domain Identification",
            primary_provider="granite",
            fallback_provider="groq_llm",
            supports_fallback=True,
            category="glossary_llm",
        ),
        FeatureRoutingSpec(
            feature_key="terminology_extraction",
            display_name="Technical Terminology Extraction",
            primary_provider="granite",
            fallback_provider="groq_llm",
            supports_fallback=True,
            category="glossary_llm",
        ),
        FeatureRoutingSpec(
            feature_key="translation_quality_review",
            display_name="AI Translation Quality Review",
            primary_provider="granite",
            fallback_provider="groq_llm",
            supports_fallback=True,
            category="translation_llm",
        ),
        FeatureRoutingSpec(
            feature_key="answer_evaluation",
            display_name="Quiz Short-Answer Evaluation & Rationale Feedback",
            primary_provider="granite",
            fallback_provider="groq_llm",
            supports_fallback=True,
            category="learning_llm",
        ),
        FeatureRoutingSpec(
            feature_key="speech_to_text",
            display_name="Speech-to-Text (STT)",
            primary_provider="sarvam_stt",
            fallback_provider="groq_stt",
            supports_fallback=True,
            category="speech_stt",
        ),
        FeatureRoutingSpec(
            feature_key="text_to_speech",
            display_name="Text-to-Speech (TTS)",
            primary_provider="sarvam_tts",
            fallback_provider="elevenlabs_tts",
            supports_fallback=True,
            category="speech_tts",
        ),
        FeatureRoutingSpec(
            feature_key="rag_embeddings",
            display_name="Vector Embeddings & Hybrid RAG Indexing",
            primary_provider="sentence_transformers_local",
            fallback_provider=None,
            supports_fallback=False,
            category="local_embeddings",
            reason_if_no_fallback="Requires fixed 384-d SentenceTransformer vector space compatible with stored ChromaDB embeddings; BM25 lexical matching remains active alongside vectors.",
        ),
        FeatureRoutingSpec(
            feature_key="ocr_extraction",
            display_name="OCR Scanned Page Extraction",
            primary_provider="tesseract_local",
            fallback_provider=None,
            supports_fallback=False,
            category="local_ocr",
            reason_if_no_fallback="Runs locally via Tesseract OCR binary; none of Groq, Sarvam Translate, or ElevenLabs provides document OCR vision endpoints in this configuration.",
        ),
        FeatureRoutingSpec(
            feature_key="privacy_pii_detection",
            display_name="Privacy PII Detection & Masking",
            primary_provider="presidio_spacy_local",
            fallback_provider="regex_local",
            supports_fallback=True,
            category="local_privacy",
            reason_if_no_fallback="Presidio/spaCy degrades locally to regex PII rules only; raw unscanned documents must never be sent to external LLMs.",
        ),
    )

    @classmethod
    def get(cls, feature_key: str) -> FeatureRoutingSpec | None:
        norm = (feature_key or "").strip().lower()
        return next((s for s in cls._SPECS if s.feature_key == norm), None)

    @classmethod
    def list_all(cls) -> list[FeatureRoutingSpec]:
        return list(cls._SPECS)
