"""Shared typed service and integration protocols across MATLP_AI modules."""

from typing import Any, Protocol

from backend.schemas.document import Document, SourceReference


class OcrEngineProtocol(Protocol):
    """Port for replaceable OCR engines (Module 2)."""

    engine_name: str

    def is_available(self) -> bool:
        """Return True if the underlying OCR binary/model is ready locally."""
        ...

    def recognize_image(self, image_bytes: bytes, *, language: str = "eng") -> dict[str, Any]:
        """Recognize text, word coordinates, and confidence from a preprocessed image."""
        ...


class PrivacyDetectorProtocol(Protocol):
    """Port for PII detection and masking before external LLM inference (Module 3)."""

    def scan_text(self, text: str, *, language: str = "en") -> list[dict[str, Any]]:
        """Detect sensitive spans in text."""
        ...

    def mask_text(self, text: str, detections: list[dict[str, Any]]) -> str:
        """Return masked text preserving placeholder reversibility where configured."""
        ...


class TranslationModelProtocol(Protocol):
    """Port for LLM translation providers such as IBM Granite via watsonx.ai (Module 4)."""

    def is_configured(self) -> bool:
        """Return True when live model credentials and endpoint configuration are present."""
        ...

    def generate(self, prompt: str, *, parameters: dict[str, Any] | None = None) -> str:
        """Generate text from a structured academic translation or explanation prompt."""
        ...


class EmbeddingProviderProtocol(Protocol):
    """Port for multilingual sentence embedding models (Module 5)."""

    model_name: str

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Compute dense vector embeddings for a batch of texts."""
        ...


class VectorStoreProtocol(Protocol):
    """Port for vector indexing and metadata-filtered semantic retrieval (Module 5)."""

    def index_document(self, document: Document, *, user_id: str | None = None) -> int:
        """Index normalized blocks and return number of indexed chunks."""
        ...

    def query(
        self,
        query_text: str,
        *,
        document_id: str | None = None,
        user_id: str | None = None,
        top_k: int = 5,
    ) -> list[SourceReference]:
        """Retrieve ranked passage references filtered by document/user."""
        ...


class DocumentReconstructorProtocol(Protocol):
    """Port for generating translated PDF/DOCX/PPTX exports (Module 7)."""

    def reconstruct(self, document: Document, *, translations_by_block: dict[str, str]) -> bytes:
        """Build translated output document bytes from normalized blocks and translations."""
        ...


class SpeechToTextProtocol(Protocol):
    """Port for speech-to-text providers (Module 8)."""

    def transcribe(self, audio_bytes: bytes, *, language: str | None = None) -> dict[str, Any]:
        """Convert audio bytes into a validated transcript and detected language."""
        ...


class TextToSpeechProtocol(Protocol):
    """Port for text-to-speech providers (Module 8)."""

    def synthesize(self, text: str, *, language: str) -> tuple[bytes, str]:
        """Convert explanation text into audio bytes and MIME type."""
        ...


class ExternalKnowledgeProviderProtocol(Protocol):
    """Port for optional external academic resource lookup (Module 6)."""

    def search(self, query: str, *, limit: int = 3) -> list[dict[str, Any]]:
        """Retrieve external academic snippets clearly tagged as external knowledge."""
        ...
