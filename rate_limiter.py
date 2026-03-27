"""
Simple in-memory token-bucket rate limiter for FastAPI.

Limits each client (by ``X-Forwarded-For`` or peer IP) to
``settings.RATE_LIMIT_PER_MINUTE`` requests per 60-second sliding window.
Sufficient for single-instance deployments; for HA, swap in Redis.
"""

from __future__ import annotations

import threading
import time
from collections import defaultdict, deque
from typing import Deque, Dict

from fastapi import Request
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

from config import settings
from logger import get_logger

log = get_logger(__name__)

_LOCK = threading.Lock()
_HISTORY: Dict[str, Deque[float]] = defaultdict(deque)
_WINDOW_S = 60.0


def _client_key(request: Request) -> str:
    fwd = request.headers.get("x-forwarded-for")
    if fwd:
        return fwd.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def _allow(key: str, limit: int) -> bool:
    now = time.monotonic()
    with _LOCK:
        dq = _HISTORY[key]
        while dq and now - dq[0] > _WINDOW_S:
            dq.popleft()
        if len(dq) >= limit:
            return False
        dq.append(now)
        return True


class RateLimiterMiddleware(BaseHTTPMiddleware):
    """Per-IP rate limiter."""

    EXEMPT_PATHS = ("/health", "/", "/static")

    async def dispatch(self, request: Request, call_next):
        path = request.url.path
        if any(path.startswith(p) for p in self.EXEMPT_PATHS):
            return await call_next(request)
        key = _client_key(request)
        limit = settings.RATE_LIMIT_PER_MINUTE
        if not _allow(key, limit):
            log.warning("rate limit hit", extra={"ip": key, "path": path})
            return JSONResponse(
                status_code=429,
                content={
                    "error": "RateLimited",
                    "detail": f"max {limit} requests per minute",
                },
            )
        return await call_next(request)
