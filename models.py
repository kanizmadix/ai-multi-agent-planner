"""
Pydantic models for the Multi-Agent Task Planner system.

All inter-agent communication is via structured JSON validated through these
models.  This file contains both the original 3-agent demo models and the
extended models that power the enterprise pipeline (researcher, critic,
reviser, tools, costs, parallel execution, message bus, etc.).
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Core agent I/O models (planner / executor / validator)
# ---------------------------------------------------------------------------

class Step(BaseModel):
    id: int
    task: str
    description: str
    depends_on: list[int] = Field(
        default_factory=list,
        description="IDs of steps this step depends on; empty = no deps.",
    )


class PlannerInput(BaseModel):
    goal: str
    research: ResearchOutput | None = None


class PlannerOutput(BaseModel):
    steps: list[Step]


class ExecutorInput(BaseModel):
    step: Step
    goal: str
    dependency_results: dict[int, str] = Field(default_factory=dict)


class ExecutorOutput(BaseModel):
    step_id: int
    result: str
    status: str = "done"
    tool_calls: list[ToolCall] = Field(default_factory=list)


class ValidatorInput(BaseModel):
    goal: str
    results: list[ExecutorOutput]


class ValidatorOutput(BaseModel):
    passed: bool
    score: float = Field(ge=0, le=10)
    feedback: str


# ---------------------------------------------------------------------------
# Researcher agent
# ---------------------------------------------------------------------------

class ResearchFinding(BaseModel):
    question: str
    answer: str
    source: str | None = None


class ResearchOutput(BaseModel):
    summary: str
    findings: list[ResearchFinding] = Field(default_factory=list)
    open_questions: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Critic / Reviser agents
# ---------------------------------------------------------------------------

class CritiqueOutput(BaseModel):
    score: float = Field(ge=0, le=10)
    strengths: list[str] = Field(default_factory=list)
    weaknesses: list[str] = Field(default_factory=list)
    missing_steps: list[str] = Field(default_factory=list)
    redundant_steps: list[int] = Field(default_factory=list)
    risks: list[str] = Field(default_factory=list)
    needs_revision: bool


class RevisionOutput(BaseModel):
    steps: list[Step]
    rationale: str


# ---------------------------------------------------------------------------
# Tool-use
# ---------------------------------------------------------------------------

class ToolCall(BaseModel):
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    call_id: str | None = None
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class ToolResult(BaseModel):
    tool_name: str
    call_id: str | None = None
    ok: bool
    output: Any = None
    error: str | None = None
    duration_ms: float = 0.0
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class ToolDefinition(BaseModel):
    """Schema describing a tool exposed to the executor / researcher."""

    name: str
    description: str
    parameters: dict[str, Any]   # JSON-schema dict

    def to_anthropic(self) -> dict[str, Any]:
        """Convert to the Anthropic SDK tools= format."""
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.parameters,
        }


# ---------------------------------------------------------------------------
# Inter-agent messaging (message bus + memory)
# ---------------------------------------------------------------------------

class AgentMessage(BaseModel):
    run_id: str
    sender: str
    receiver: str
    content: Any
    kind: str = "text"  # text | tool_call | tool_result | error | meta
    timestamp: datetime = Field(default_factory=datetime.utcnow)


# ---------------------------------------------------------------------------
# Cost tracking
# ---------------------------------------------------------------------------

class CostBreakdown(BaseModel):
    run_id: str
    total_usd: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_creation_input_tokens: int = 0
    cache_read_input_tokens: int = 0
    by_agent: dict[str, float] = Field(default_factory=dict)


class RunMetrics(BaseModel):
    run_id: str
    duration_seconds: float = 0.0
    n_steps: int = 0
    n_tool_calls: int = 0
    n_retries: int = 0
    cost: CostBreakdown | None = None


# ---------------------------------------------------------------------------
# Parallel execution
# ---------------------------------------------------------------------------

class Dependency(BaseModel):
    step_id: int
    depends_on: list[int] = Field(default_factory=list)


class ParallelGroup(BaseModel):
    """A wave of steps that can be executed concurrently."""

    level: int
    step_ids: list[int]


# ---------------------------------------------------------------------------
# Run-state model
# ---------------------------------------------------------------------------

RunStatus = Literal[
    "pending",
    "researching",
    "planning",
    "critiquing",
    "revising",
    "executing",
    "validating",
    "done",
    "error",
    "cancelled",
]


class RunState(BaseModel):
    run_id: str
    goal: str
    status: str = "pending"
    mode: str = "fast"   # "fast" | "full"
    steps: list[Step] = []
    results: list[ExecutorOutput] = []
    research: ResearchOutput | None = None
    critique: CritiqueOutput | None = None
    revision: RevisionOutput | None = None
    validation: ValidatorOutput | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_results: list[ToolResult] = Field(default_factory=list)
    cost: CostBreakdown = Field(default_factory=lambda: CostBreakdown(run_id=""))
    error: str | None = None
    cancelled: bool = False
    created_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: datetime = Field(default_factory=datetime.utcnow)

    def touch(self) -> None:
        self.updated_at = datetime.utcnow()


# ---------------------------------------------------------------------------
# API request/response models
# ---------------------------------------------------------------------------

class RunRequest(BaseModel):
    goal: str
    mode: Literal["fast", "full"] = "fast"
    tools_enabled: list[str] | None = None


class RunResponse(BaseModel):
    run_id: str
    status: str


class SSEEvent(BaseModel):
    """A single Server-Sent Event payload serialised as JSON."""
    event: str
    data: Any


# Resolve forward references
PlannerInput.model_rebuild()
ExecutorOutput.model_rebuild()
