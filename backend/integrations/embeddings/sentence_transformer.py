"""Compatibility exports for the previous embedding provider module."""

from backend.integrations.embeddings.fastembed import (
    DeterministicTestEmbeddingProvider,
    EmbeddingModelUnavailableError,
    FastEmbedEmbeddingProvider,
)


class SentenceTransformerEmbeddingProvider(FastEmbedEmbeddingProvider):
    """Backward-compatible constructor; production now uses quantized FastEmbed."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        *,
        batch_size: int = 32,
        local_files_only: bool = False,
    ) -> None:
        super().__init__(model_name=model_name, batch_size=batch_size)


__all__ = [
    "DeterministicTestEmbeddingProvider",
    "EmbeddingModelUnavailableError",
    "SentenceTransformerEmbeddingProvider",
]
