"""
Pydantic models for the Multi-Agent Task Planner system.
All agent communication is via structured JSON using these models.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, List, Optional
from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Agent I/O models
# ---------------------------------------------------------------------------

class Step(BaseModel):
    id: int
    task: str
    description: str


class PlannerInput(BaseModel):
    goal: str


class PlannerOutput(BaseModel):
    steps: List[Step]


class ExecutorInput(BaseModel):
    step: Step
    goal: str


class ExecutorOutput(BaseModel):
    step_id: int
    result: str
    status: str = "done"


class ValidatorInput(BaseModel):
    goal: str
    results: List[ExecutorOutput]


class ValidatorOutput(BaseModel):
    passed: bool
    score: float = Field(ge=0, le=10)
    feedback: str


# ---------------------------------------------------------------------------
# Run-state model (stored in memory)
# ---------------------------------------------------------------------------

class RunState(BaseModel):
    run_id: str
    goal: str
    status: str = "pending"          # pending | planning | executing | validating | done | error
    steps: List[Step] = []
    results: List[ExecutorOutput] = []
    validation: Optional[ValidatorOutput] = None
    error: Optional[str] = None
    created_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: datetime = Field(default_factory=datetime.utcnow)

    def touch(self) -> None:
        self.updated_at = datetime.utcnow()


# ---------------------------------------------------------------------------
# API request/response models
# ---------------------------------------------------------------------------

class RunRequest(BaseModel):
    goal: str


class RunResponse(BaseModel):
    run_id: str
    status: str


class SSEEvent(BaseModel):
    """A single Server-Sent Event payload serialised as JSON."""
    event: str          # e.g. "status", "steps", "step_result", "validation", "done", "error"
    data: Any
