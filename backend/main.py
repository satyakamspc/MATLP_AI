"""FastAPI application factory, security middleware, CORS, and hardened exception handlers."""

import re
import time
from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

from backend.api.dependencies import get_app_settings
from backend.api.routes.admin import router as admin_router
from backend.api.routes.ai import router as ai_router
from backend.api.routes.auth import router as auth_router
from backend.api.routes.documents import router as documents_router
from backend.api.routes.glossary import router as glossary_router
from backend.api.routes.health import router as health_router
from backend.api.routes.learning import router as learning_router
from backend.api.routes.ocr import router as ocr_router
from backend.api.routes.privacy import router as privacy_router
from backend.api.routes.rag import router as rag_router
from backend.api.routes.reconstruction import router as reconstruction_router
from backend.api.routes.translation import router as translation_router
from backend.api.routes.voice import router as voice_router
from backend.core.config import Settings, get_settings
from backend.core.exceptions import AppError
from backend.core.logging import (
    configure_logging,
    get_logger,
    reset_correlation_id,
    set_correlation_id,
)
from backend.core.security_middleware import SecurityHeadersMiddleware
from backend.schemas.api import ErrorResponse

logger = get_logger(__name__)


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the FastAPI modular monolith application."""
    resolved_settings = settings or get_settings()
    configure_logging(resolved_settings.log_level)

    app = FastAPI(
        title=resolved_settings.app_name,
        version=resolved_settings.app_version,
        description="AI-powered Multilingual Course Content Translator Agent (Modular Monolith Backend)",
    )

    if settings is not None:
        app.dependency_overrides[get_app_settings] = lambda: settings
        app.dependency_overrides[get_settings] = lambda: settings

    app.add_middleware(SecurityHeadersMiddleware, settings=resolved_settings)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(resolved_settings.cors_allowed_origins),
        allow_credentials=True,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", "X-User-Id", "X-Correlation-ID", "X-Request-ID"],
        expose_headers=["X-Correlation-ID"],
    )

    @app.middleware("http")
    async def correlation_and_timing_middleware(request: Request, call_next):
        raw_cid = request.headers.get("X-Correlation-ID") or request.headers.get("X-Request-ID") or ""
        clean_cid = re.sub(r"[^a-zA-Z0-9_.-]", "", raw_cid.strip())[:64]
        correlation_id = clean_cid or f"req_{uuid4().hex[:12]}"
        token = set_correlation_id(correlation_id)
        t_start = time.perf_counter()
        try:
            response = await call_next(request)
            duration_ms = round((time.perf_counter() - t_start) * 1000, 1)
            response.headers["X-Correlation-ID"] = correlation_id
            logger.info(
                "HTTP request completed",
                extra={
                    "extra_fields": {
                        "correlation_id": correlation_id,
                        "method": request.method,
                        "path": request.url.path,
                        "status_code": response.status_code,
                        "duration_ms": duration_ms,
                    }
                },
            )
            return response
        finally:
            reset_correlation_id(token)

    @app.exception_handler(AppError)
    async def app_error_handler(_: Request, exc: AppError) -> JSONResponse:
        payload = ErrorResponse(
            error_code=exc.code,
            message=exc.message,
            details=exc.details,
        )
        headers: dict[str, str] = {}
        if exc.status_code == 429 and "retry_after_seconds" in exc.details:
            headers["Retry-After"] = str(exc.details["retry_after_seconds"])
        return JSONResponse(status_code=exc.status_code, content=payload.model_dump(), headers=headers)

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(_: Request, exc: Exception) -> JSONResponse:
        # Never expose stack traces, DB URLs, or local filesystem paths in API responses
        logger.exception("Unhandled application error: %s", type(exc).__name__)
        payload = ErrorResponse(
            error_code="internal_error",
            message="An unexpected internal error occurred.",
            details={},
        )
        return JSONResponse(status_code=500, content=payload.model_dump())

    app.include_router(health_router)
    app.include_router(ai_router)
    app.include_router(auth_router)
    app.include_router(admin_router)
    app.include_router(documents_router)
    app.include_router(ocr_router)
    app.include_router(privacy_router)
    app.include_router(glossary_router)
    app.include_router(translation_router)
    app.include_router(rag_router)
    app.include_router(learning_router)
    app.include_router(reconstruction_router)
    app.include_router(voice_router)

    # In container deployments, serve the built SPA from the same origin as the API.
    frontend_dist = Path(__file__).resolve().parents[1] / "frontend" / "dist"
    frontend_index = frontend_dist / "index.html"
    if frontend_index.is_file():
        @app.get("/{frontend_path:path}", include_in_schema=False)
        async def serve_frontend(frontend_path: str):
            if frontend_path == "health" or frontend_path.startswith("api/"):
                return JSONResponse(status_code=404, content={"detail": "Not Found"})
            root = frontend_dist.resolve()
            candidate = (root / frontend_path).resolve()
            if candidate.is_relative_to(root) and candidate.is_file():
                return FileResponse(candidate)
            return FileResponse(frontend_index)

    return app


app = create_app()
