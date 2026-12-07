"""Centralized website-wide AI provider management, health tracking, and fallback orchestration."""

from backend.services.ai.error_classifier import (
    AIErrorCategory,
    AIErrorClassifier,
    ClassifiedAIError,
)
from backend.services.ai.health_manager import (
    AIProviderHealthManager,
    ProviderHealthRecord,
)
from backend.services.ai.orchestrator import (
    AIExecutionResult,
    AIRequestOrchestrator,
)
from backend.services.ai.registry import (
    AIProviderInterface,
    AITextProviderInterface,
    FeatureProviderRegistry,
    FeatureRoutingSpec,
    GroqLLMProvider,
    IBMGraniteLLMProvider,
    ProviderTextOutput,
)

__all__ = [
    "AIErrorCategory",
    "AIErrorClassifier",
    "AIExecutionResult",
    "AIProviderHealthManager",
    "AIProviderInterface",
    "AIRequestOrchestrator",
    "AITextProviderInterface",
    "ClassifiedAIError",
    "FeatureProviderRegistry",
    "FeatureRoutingSpec",
    "GroqLLMProvider",
    "IBMGraniteLLMProvider",
    "ProviderHealthRecord",
    "ProviderTextOutput",
]
