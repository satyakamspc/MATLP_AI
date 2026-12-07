"""Structured logging setup with automatic credential redaction and correlation IDs."""

from contextvars import ContextVar, Token
import json
import logging
import re
import sys
from datetime import datetime, timezone
from typing import Any

_correlation_id_var: ContextVar[str | None] = ContextVar("matlp_correlation_id", default=None)

_URL_CRED_RE = re.compile(r"([a-zA-Z][a-zA-Z0-9+.-]*://[^:\s/@]+:)([^@\s]+)(@)")
_BEARER_RE = re.compile(r"(Bearer\s+)[A-Za-z0-9\-._~+/]+=*", re.IGNORECASE)
_KV_SECRET_RE = re.compile(
    r"(?i)(jwt_secret_key|ibm_cloud_api_key|watsonx_api_key|sarvam_api_key|groq_api_key|elevenlabs_api_key|api-subscription-key|xi-api-key|api_key|password)\s*[:=]\s*(['\"]?)([^\s,'\"}{]+)\2"
)


def get_correlation_id() -> str | None:
    """Return the active request correlation ID for the current context."""
    return _correlation_id_var.get()


def set_correlation_id(correlation_id: str | None) -> Token[str | None]:
    """Bind a correlation ID into the current async/thread execution context."""
    return _correlation_id_var.set(correlation_id)


def reset_correlation_id(token: Token[str | None]) -> None:
    """Restore previous correlation ID context."""
    _correlation_id_var.reset(token)


def redact_secrets(value: str) -> str:
    """Mask URL passwords, Bearer tokens, and key-value secrets before writing logs."""
    masked = _URL_CRED_RE.sub(r"\1***\3", value)
    masked = _BEARER_RE.sub(r"\1***", masked)
    masked = _KV_SECRET_RE.sub(r"\1=\2***\2", masked)
    return masked


class StructuredFormatter(logging.Formatter):
    """Formats log records as single-line structured JSON without exposing secrets."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": redact_secrets(record.getMessage()),
        }
        cid = _correlation_id_var.get()
        if cid:
            payload["correlation_id"] = cid
        extra = getattr(record, "extra_fields", None)
        if isinstance(extra, dict):
            payload.update(
                {
                    k: redact_secrets(v) if isinstance(v, str) else v
                    for k, v in extra.items()
                }
            )
        if record.exc_info:
            payload["exception"] = redact_secrets(self.formatException(record.exc_info))
        return json.dumps(payload, default=str)


def configure_logging(level: str = "INFO") -> None:
    """Configure root logger with structured JSON output."""
    root_logger = logging.getLogger()
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    root_logger.setLevel(numeric_level)

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(StructuredFormatter())
    root_logger.handlers.clear()
    root_logger.addHandler(handler)


def get_logger(name: str) -> logging.Logger:
    """Get a module-scoped logger."""
    return logging.getLogger(name)
