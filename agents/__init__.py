"""Agent package for the Multi-Agent Task Planner."""

from .critic import CriticAgent
from .executor import ExecutorAgent
from .planner import PlannerAgent
from .researcher import ResearcherAgent
from .reviser import ReviserAgent
from .validator import ValidatorAgent

__all__ = [
    "PlannerAgent",
    "ExecutorAgent",
    "ValidatorAgent",
    "ResearcherAgent",
    "CriticAgent",
    "ReviserAgent",
]


# Lightweight metadata used by the /agents endpoint.
AGENT_DESCRIPTIONS: dict[str, str] = {
    "researcher": "Gathers facts and answers open questions before planning. Uses tools (web_fetch).",
    "planner":    "Decomposes the goal into a DAG of 3-8 concrete steps with depends_on edges.",
    "critic":     "Reviews the plan, scores it, surfaces missing/redundant steps and risks.",
    "reviser":    "Produces an improved plan from critic or validator feedback.",
    "executor":   "Executes one step at a time, optionally calling tools (parallel-safe).",
    "validator":  "Reviews all step results against the original goal and emits a pass/fail verdict.",
}
