"""
Retry helpers with exponential backoff for transient Anthropic errors.

Wraps a callable so that 429/5xx responses and ``RateLimitError`` /
``APIStatusError`` exceptions trigger backoff retries up to ``max_retries``
attempts.  All retries are logged with their attempt number and the delay.
"""

from __future__ import annotations

import functools
import random
import time
from collections.abc import Callable
from typing import Any

import anthropic

from config import settings
from exceptions import MaxRetriesExceeded
from logger import get_logger

log = get_logger(__name__)


_DEFAULT_RETRYABLE: tuple[type[BaseException], ...] = (
    anthropic.RateLimitError,
    anthropic.APIConnectionError,
    anthropic.APITimeoutError,
)


def _is_retryable(exc: BaseException) -> bool:
    if isinstance(exc, _DEFAULT_RETRYABLE):
        return True
    if isinstance(exc, anthropic.APIStatusError):
        status = getattr(exc, "status_code", None)
        return status is not None and 500 <= status < 600
    return False


def with_retry(
    fn: Callable[..., Any] | None = None,
    *,
    max_retries: int | None = None,
    base_delay: float | None = None,
    op_name: str | None = None,
) -> Callable[..., Any]:
    """
    Decorator (and direct-call wrapper) adding exponential backoff with jitter.

    Usage as decorator::

        @with_retry(max_retries=3)
        def call_api(...): ...

    Usage as wrapper::

        with_retry(call_api, max_retries=3)(...)
    """

    def decorator(target: Callable[..., Any]) -> Callable[..., Any]:
        retries = max_retries if max_retries is not None else settings.MAX_RETRIES
        delay = base_delay if base_delay is not None else settings.RETRY_BASE_DELAY
        name = op_name or getattr(target, "__name__", "anonymous")

        @functools.wraps(target)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            attempt = 0
            while True:
                try:
                    return target(*args, **kwargs)
                except Exception as exc:  # noqa: BLE001
                    if not _is_retryable(exc) or attempt >= retries:
                        if attempt >= retries and _is_retryable(exc):
                            raise MaxRetriesExceeded(name, attempt + 1) from exc
                        raise
                    sleep_for = delay * (2 ** attempt) + random.uniform(0, delay)
                    log.warning(
                        "retryable error",
                        extra={
                            "op": name,
                            "attempt": attempt + 1,
                            "max_retries": retries,
                            "sleep_for": round(sleep_for, 3),
                            "error_type": type(exc).__name__,
                        },
                    )
                    time.sleep(sleep_for)
                    attempt += 1

        return wrapper

    if fn is not None:
        return decorator(fn)
    return decorator
