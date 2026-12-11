"""Quantized multilingual FastEmbed provider with a deterministic test double."""

import hashlib
import math
import os
import re
from pathlib import Path
from threading import Lock
from typing import Any

from backend.core.exceptions import AppError
from backend.core.logging import get_logger

logger = get_logger(__name__)

_MODEL_CACHE: dict[str, Any] = {}
_CACHE_LOCK = Lock()

_CAPABILITY_CATALOG: dict[str, dict[str, Any]] = {
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2": {
        "dimension": 384,
        "approx_size_mb": 220,
        "supported_languages": [
            "en", "hi", "bn", "mr", "gu", "pa", "ta", "te", "kn", "ml",
            "es", "fr", "de", "ja",
        ],
        "limited_or_uncovered_languages": ["or", "as"],
        "notes": (
            "50+ language MiniLM model using quantized ONNX inference via FastEmbed. "
            "Odia (or) and Assamese (as) are outside primary pretraining coverage; "
            "hybrid keyword retrieval + translated English/Hindi chunks mitigate gaps."
        ),
    },
    "intfloat/multilingual-e5-small": {
        "dimension": 384,
        "approx_size_mb": 470,
        "supported_languages": ["en", "hi", "bn", "mr", "gu", "ta", "te", "kn", "ml", "es", "fr", "de", "ja"],
        "limited_or_uncovered_languages": ["or", "as", "pa"],
        "notes": "Requires 'query: ' / 'passage: ' prefixes when configured.",
    },
}


class EmbeddingModelUnavailableError(AppError):
    """Raised when FastEmbed or its model weights cannot be loaded."""

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message, code="embedding_model_unavailable", status_code=503, details=details)


class FastEmbedEmbeddingProvider:
    """Cached quantized ONNX multilingual embedding provider."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        *,
        batch_size: int = 8,
        cache_dir: Path | str | None = None,
    ) -> None:
        self.source_model_name = model_name.removeprefix("fastembed-int8::")
        # Include the inference backend/quantization in persisted RAG metadata so
        # old float32 SentenceTransformer vectors are automatically re-indexed.
        self.model_name = f"fastembed-int8::{self.source_model_name}"
        self.batch_size = batch_size
        configured_cache = cache_dir or os.environ.get("FASTEMBED_CACHE_PATH") or "./data/fastembed"
        self.cache_dir = str(configured_cache)

    def is_available(self) -> bool:
        """Check whether FastEmbed can be imported without loading the model."""
        try:
            import fastembed  # noqa: F401
            return True
        except Exception:
            return False

    def capability_info(self) -> dict[str, Any]:
        info = _CAPABILITY_CATALOG.get(self.source_model_name)
        if info:
            return {"model_name": self.model_name, **info}
        return {
            "model_name": self.model_name,
            "dimension": None,
            "supported_languages": [],
            "limited_or_uncovered_languages": [],
            "notes": "Custom embedding model configured; evaluate language coverage locally.",
        }

    def _get_model(self) -> Any:
        with _CACHE_LOCK:
            if self.model_name in _MODEL_CACHE:
                return _MODEL_CACHE[self.model_name]
            try:
                from fastembed import TextEmbedding

                model = TextEmbedding(
                    model_name=self.source_model_name,
                    cache_dir=self.cache_dir,
                    threads=1,
                )
                _MODEL_CACHE[self.model_name] = model
                logger.info("Loaded quantized FastEmbed model '%s' into process cache", self.source_model_name)
                return model
            except Exception as exc:
                raise EmbeddingModelUnavailableError(
                    f"Failed to load FastEmbed model '{self.source_model_name}': {exc}",
                    details={"model_name": self.source_model_name, "reason": str(exc)},
                ) from exc

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Batch-embed input texts into normalized float vectors."""
        if not texts:
            return []
        model = self._get_model()
        try:
            vectors = model.embed(texts, batch_size=self.batch_size)
            return [[float(x) for x in vec] for vec in vectors]
        except Exception as exc:
            raise EmbeddingModelUnavailableError(
                f"FastEmbed inference failed for '{self.source_model_name}': {exc}",
                details={"model_name": self.source_model_name},
            ) from exc


class DeterministicTestEmbeddingProvider:
    """Fast deterministic embedding provider for unit/integration tests without network downloads."""

    def __init__(self, *, dimension: int = 128, model_name: str = "test/multilingual-hash-128") -> None:
        self.model_name = model_name
        self.dimension = dimension

    # Shared cross-lingual concept aliases so cross-lingual RAG retrieval tests work deterministically
    _CONCEPT_GROUPS: tuple[tuple[str, ...], ...] = (
        ("entropy", "एन्ट्रॉपी", "disorder", "thermodynamics", "ऊष्मागतिकी", "ds = dq / t"),
        ("gradient", "descent", "प्रवणता", "loss", "optimization", "learning rate"),
        ("bayes", "probability", "posterior", "prior", "प्रायिकता", "conditional"),
        ("neural", "encoder", "decoder", "attention", "तंत्रिका", "translation"),
        ("photosynthesis", "chlorophyll", "प्रकाश संश्लेषण", "glucose", "sunlight"),
    )

    def is_available(self) -> bool:
        return True

    def capability_info(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "dimension": self.dimension,
            "notes": "Deterministic test embedding provider (not for production retrieval).",
        }

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self.dimension
        lower = text.lower()

        # Project shared semantic concept clusters into dedicated early dimensions
        for idx, aliases in enumerate(self._CONCEPT_GROUPS):
            if any(alias in lower for alias in aliases):
                vec[idx * 2] += 3.0
                vec[idx * 2 + 1] += 2.0

        # Add character 3-gram + token projections for lexical specificity
        tokens = re.findall(r"\w+", lower)
        for tok in tokens:
            h = int(hashlib.sha256(tok.encode("utf-8")).hexdigest()[:8], 16)
            vec[16 + (h % (self.dimension - 16))] += 1.0
            for i in range(max(0, len(tok) - 2)):
                tri = tok[i : i + 3]
                ht = int(hashlib.md5(tri.encode("utf-8")).hexdigest()[:8], 16)
                vec[16 + (ht % (self.dimension - 16))] += 0.35

        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [round(v / norm, 6) for v in vec]
