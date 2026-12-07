"""Healthcheck endpoint reporting application and sanitized database connectivity."""

from fastapi import APIRouter, Depends

from backend.api.dependencies import get_app_settings, get_db_manager
from backend.core.config import Settings
from backend.db.session import DatabaseManager
from backend.schemas.api import HealthResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def health_check(
    settings: Settings = Depends(get_app_settings),
    db: DatabaseManager = Depends(get_db_manager),
) -> HealthResponse:
    """Return service liveness and database health without exposing secrets or DB URLs."""
    db_ok, _ = db.check_health()
    return HealthResponse(
        status="ok" if db_ok else "degraded",
        app_name=settings.app_name,
        environment=settings.app_env,
        version=settings.app_version,
    )
