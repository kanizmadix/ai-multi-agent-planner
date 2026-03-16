"""
Structured JSON logging with run_id correlation.

Usage:
    from logger import get_logger, bind_run_id

    log = get_logger(__name__)
    bind_run_id("abc-123")
    log.info("planner started", extra={"agent": "planner"})

Every record is emitted as a single line of JSON so it can be ingested by
any standard log pipeline (ELK, Loki, CloudWatch, etc.).
"""

from __future__ import annotations

import json
import logging
import sys
from contextvars import ContextVar
from datetime import datetime, timezone
from typing import Any, Optional

from config import settings

_run_id_ctx: ContextVar[Optional[str]] = ContextVar("run_id", default=None)
_agent_ctx: ContextVar[Optional[str]] = ContextVar("agent", default=None)


def bind_run_id(run_id: Optional[str]) -> None:
    """Attach a run_id to the current async/thread context."""
    _run_id_ctx.set(run_id)


def bind_agent(agent: Optional[str]) -> None:
    """Attach an agent name to the current async/thread context."""
    _agent_ctx.set(agent)


class JsonFormatter(logging.Formatter):
    """Render every log record as a single-line JSON document."""

    def format(self, record: logging.LogRecord) -> str:  # noqa: D401
        payload: dict[str, Any] = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        run_id = _run_id_ctx.get()
        if run_id:
            payload["run_id"] = run_id
        agent = _agent_ctx.get()
        if agent:
            payload["agent"] = agent

        # Allow callers to attach arbitrary extras
        for key, value in record.__dict__.items():
            if key in {
                "name", "msg", "args", "levelname", "levelno", "pathname",
                "filename", "module", "exc_info", "exc_text", "stack_info",
                "lineno", "funcName", "created", "msecs", "relativeCreated",
                "thread", "threadName", "processName", "process", "message",
                "taskName",
            }:
                continue
            try:
                json.dumps(value)
                payload[key] = value
            except (TypeError, ValueError):
                payload[key] = repr(value)

        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)

        return json.dumps(payload, default=str)


_configured = False


def configure_logging() -> None:
    """Install the JSON formatter on the root logger (idempotent)."""
    global _configured
    if _configured:
        return

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())

    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(settings.LOG_LEVEL.upper())

    # Tame noisy third-party loggers
    for noisy in ("httpx", "httpcore", "anthropic"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    _configured = True


def get_logger(name: str) -> logging.Logger:
    """Return a configured logger by name."""
    configure_logging()
    return logging.getLogger(name)
