"""
Domain-specific exceptions and FastAPI exception handlers.
"""

from __future__ import annotations

from fastapi import Request
from fastapi.responses import JSONResponse


class PlannerError(Exception):
    """Base class for all application errors."""

    status_code: int = 500


class RunNotFound(PlannerError):
    status_code = 404

    def __init__(self, run_id: str) -> None:
        super().__init__(f"run_id not found: {run_id}")
        self.run_id = run_id


class AgentFailure(PlannerError):
    status_code = 502

    def __init__(self, agent: str, message: str) -> None:
        super().__init__(f"{agent} failed: {message}")
        self.agent = agent


class ToolError(PlannerError):
    status_code = 500

    def __init__(self, tool: str, message: str) -> None:
        super().__init__(f"tool {tool} error: {message}")
        self.tool = tool


class CostBudgetExceeded(PlannerError):
    status_code = 402

    def __init__(self, run_id: str, spent: float, budget: float) -> None:
        super().__init__(
            f"run {run_id} exceeded cost budget (spent ${spent:.4f}, budget ${budget:.4f})"
        )
        self.run_id = run_id
        self.spent = spent
        self.budget = budget


class MaxRetriesExceeded(PlannerError):
    status_code = 504

    def __init__(self, op: str, attempts: int) -> None:
        super().__init__(f"{op} failed after {attempts} attempts")
        self.op = op
        self.attempts = attempts


class RateLimited(PlannerError):
    status_code = 429

    def __init__(self, key: str) -> None:
        super().__init__(f"rate limit exceeded for {key}")
        self.key = key


# ---------------------------------------------------------------------------
# FastAPI handlers
# ---------------------------------------------------------------------------

async def planner_error_handler(request: Request, exc: PlannerError) -> JSONResponse:
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": exc.__class__.__name__,
            "detail": str(exc),
        },
    )


def install_exception_handlers(app) -> None:
    """Wire all custom exceptions into a FastAPI app."""
    for cls in (
        RunNotFound,
        AgentFailure,
        ToolError,
        CostBudgetExceeded,
        MaxRetriesExceeded,
        RateLimited,
        PlannerError,
    ):
        app.add_exception_handler(cls, planner_error_handler)
