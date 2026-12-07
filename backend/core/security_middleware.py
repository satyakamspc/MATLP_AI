"""Process-local rate limiting, security headers middleware, and identifier validation."""

from collections import deque
from threading import Lock
import re
import time

from fastapi import Request
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import Response

from backend.core.config import Settings
from backend.core.exceptions import RateLimitExceededError, ValidationError

_SAFE_ID_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{1,95}$")


def validate_identifier(value: str, *, field_name: str = "id") -> str:
    """Reject path-traversal or malformed resource identifiers."""
    clean = (value or "").strip()
    if not clean or ".." in clean or "/" in clean or "\\" in clean or not _SAFE_ID_RE.match(clean):
        raise ValidationError(
            f"Malformed identifier for '{field_name}'.",
            code="invalid_identifier",
            details={"field": field_name},
        )
    return clean


def parse_rate_limit(spec: str) -> tuple[int, int]:
    """Parse '<count>/<unit>' rate limit specs (e.g., '10/minute')."""
    raw = (spec or "60/minute").strip().lower()
    count_str, _, unit = raw.partition("/")
    count = max(1, int(count_str.strip()))
    unit_map = {"second": 1, "sec": 1, "minute": 60, "min": 60, "hour": 3600}
    window = unit_map.get(unit.strip(), 60)
    return count, window


class InMemoryRateLimiter:
    """Thread-safe process-local sliding-window rate limiter (not distributed across workers)."""

    def __init__(self) -> None:
        self._buckets: dict[str, deque[float]] = {}
        self._lock = Lock()

    def check_and_record(self, key: str, *, spec: str) -> None:
        limit, window_seconds = parse_rate_limit(spec)
        now = time.monotonic()
        cutoff = now - float(window_seconds)
        with self._lock:
            dq = self._buckets.setdefault(key, deque())
            while dq and dq[0] <= cutoff:
                dq.popleft()
            if len(dq) >= limit:
                retry_after = max(1, int(dq[0] + window_seconds - now) + 1)
                raise RateLimitExceededError(
                    "Rate limit exceeded. Please try again shortly.",
                    retry_after_seconds=retry_after,
                )
            dq.append(now)

    def clear(self) -> None:
        with self._lock:
            self._buckets.clear()


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    """Attach baseline API security headers without injecting inappropriate HTML-only headers."""

    def __init__(self, app, *, settings: Settings) -> None:  # type: ignore[no-untyped-def]
        super().__init__(app)
        self.settings = settings

    async def dispatch(self, request: Request, call_next) -> Response:  # type: ignore[no-untyped-def]
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        response.headers.setdefault("Cache-Control", "no-store")
        if self.settings.refresh_cookie_secure:
            response.headers.setdefault("Strict-Transport-Security", "max-age=31536000; includeSubDomains")
        return response
