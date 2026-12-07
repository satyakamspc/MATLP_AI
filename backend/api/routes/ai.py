"""Centralized AI provider health, quota cooldown, and feature-routing endpoints."""

from typing import Any

from fastapi import APIRouter, Depends, Query

from backend.api.dependencies import get_ai_orchestrator, get_current_user_id
from backend.services.ai import AIRequestOrchestrator

router = APIRouter(prefix="/api/v1/ai", tags=["ai"])


@router.get("/providers/status")
def get_ai_providers_status(
    orchestrator: AIRequestOrchestrator = Depends(get_ai_orchestrator),
) -> dict[str, Any]:
    """Return safe website-wide AI provider health, quota cooldowns, and feature fallback routing."""
    return orchestrator.status_snapshot()


@router.post("/providers/reset-cooldown")
def reset_ai_provider_cooldown(
    provider: str | None = Query(default=None),
    _user_id: str | None = Depends(get_current_user_id),
    orchestrator: AIRequestOrchestrator = Depends(get_ai_orchestrator),
) -> dict[str, Any]:
    """Clear temporary quota cooldown so primary providers can resume recovery checks."""
    orchestrator.health.reset_quota(provider)
    return orchestrator.status_snapshot()
