"""Structured JSON audit logging for governance events."""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from typing import Any


class JsonFormatter(logging.Formatter):
    """Formats log records as single-line JSON for machine-parseable audit trails."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        event_data = getattr(record, "event_data", None)
        if isinstance(event_data, dict):
            payload["event"] = event_data
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


def configure_logging(level: str = "INFO", json_output: bool = True) -> None:
    """Configure root logger for the middleware."""
    root = logging.getLogger("tool_governance")
    root.setLevel(getattr(logging, level.upper(), logging.INFO))
    root.handlers.clear()

    handler = logging.StreamHandler()
    if json_output:
        handler.setFormatter(JsonFormatter())
    else:
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    root.addHandler(handler)
    root.propagate = False


class AuditLogger:
    """Thin wrapper for emitting structured governance audit events."""

    def __init__(self, logger: logging.Logger) -> None:
        self._logger = logger

    def emit(self, event_type: str, **fields: Any) -> None:
        self._logger.info(
            event_type,
            extra={"event_data": {"type": event_type, **fields}},
        )


def get_audit_logger(name: str = "tool_governance.audit") -> AuditLogger:
    return AuditLogger(logging.getLogger(name))
