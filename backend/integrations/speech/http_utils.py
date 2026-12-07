"""Shared HTTP transport, bounded retry, and safe error classification for external speech APIs."""

from __future__ import annotations

import time
from typing import Any

import httpx

from backend.core.logging import redact_secrets

_TRANSIENT_STATUS_CODES = {500, 502, 503, 504}


def extract_safe_error_message(response: httpx.Response, *, fallback: str) -> str:
    """Extract a concise, secret-redacted error message from an external API HTTP response."""
    raw_msg = ""
    try:
        payload = response.json()
        if isinstance(payload, dict):
            err = payload.get("error")
            detail = payload.get("detail")
            if isinstance(err, dict):
                raw_msg = str(err.get("message") or err.get("detail") or err.get("code") or "")
            elif isinstance(err, str):
                raw_msg = err
            elif isinstance(detail, dict):
                raw_msg = str(detail.get("message") or detail.get("status") or detail.get("code") or "")
            elif isinstance(detail, str):
                raw_msg = detail
            else:
                raw_msg = str(payload.get("message") or payload.get("msg") or "")
    except Exception:
        raw_msg = ""

    cleaned = redact_secrets(raw_msg).strip()
    if len(cleaned) > 240:
        cleaned = cleaned[:237] + "..."
    return cleaned or fallback


def is_quota_error_payload(response: httpx.Response, message: str) -> bool:
    """Detect exhausted credit/quota errors inside HTTP 402/403/429 payloads."""
    haystack = message.lower()
    if response.status_code == 402:
        return True
    if any(tok in haystack for tok in ("quota", "credit", "insufficient_balance", "insufficient_quota", "exhausted", "billing")):
        return True
    try:
        txt = response.text[:500].lower()
        return any(tok in txt for tok in ("quota_exceeded", "insufficient_quota", "credit_balance", "exceeded your current quota"))
    except Exception:
        return False


def build_fallback_details(
    *,
    provider: str,
    failure_category: str,
    alternative_provider: str | None,
    alternative_configured: bool = False,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build structured non-sensitive failure & controlled fallback metadata."""
    transient = failure_category in {"temporary_outage", "timeout"}
    details: dict[str, Any] = {
        "provider": provider,
        "failure_category": failure_category,
        "alternative_provider": alternative_provider,
        "alternative_configured": alternative_configured,
        "can_offer_alternative": bool(transient and alternative_provider and alternative_configured),
    }
    if extra:
        details.update(extra)
    return details


def execute_with_bounded_retry(
    *,
    method: str,
    url: str,
    headers: dict[str, str],
    timeout_seconds: float,
    max_retries: int = 1,
    http_client: httpx.Client | None = None,
    **request_kwargs: Any,
) -> httpx.Response:
    """Execute an HTTP call retrying ONLY transient transport errors and 5xx outages."""
    attempts = max(1, 1 + max(0, max_retries))
    owns_client = http_client is None
    client = http_client or httpx.Client(timeout=timeout_seconds)
    try:
        last_exc: Exception | None = None
        for attempt in range(attempts):
            try:
                resp = client.request(
                    method=method,
                    url=url,
                    headers=headers,
                    timeout=timeout_seconds,
                    **request_kwargs,
                )
            except httpx.TimeoutException:
                raise
            except httpx.RequestError as exc:
                last_exc = exc
                if attempt + 1 < attempts:
                    time.sleep(0.35 * (2**attempt))
                    continue
                raise

            if resp.status_code in _TRANSIENT_STATUS_CODES and attempt + 1 < attempts:
                time.sleep(0.35 * (2**attempt))
                continue
            return resp
        assert last_exc is not None
        raise last_exc
    finally:
        if owns_client:
            client.close()
