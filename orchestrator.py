"""
Orchestrator — coordinates agents end-to-end.

Two pipelines are supported via ``RunRequest.mode``:

  fast (default, backward-compat):
      Planner -> Executor x N (sequential) -> Validator

  full (enterprise):
      Researcher -> Planner -> Critic [-> Reviser if needed]
        -> Parallel Executor (with tools, retries) -> Validator
        -> Reviser + re-execute if validator failed (one extra round).

Every state change is persisted, every Claude call is cost-tracked, and every
agent input/output is logged on the message bus.
"""

from __future__ import annotations

import asyncio
import uuid

from agents import (
    CriticAgent,
    ExecutorAgent,
    PlannerAgent,
    ResearcherAgent,
    ReviserAgent,
    ValidatorAgent,
)
from config import settings
from cost_tracker import get_breakdown
from exceptions import CostBudgetExceeded
from logger import bind_run_id, get_logger
from memory import add_fact, set_note
from message_bus import emit
from models import (
    CritiqueOutput,
    ExecutorOutput,
    ResearchOutput,
    RevisionOutput,
    RunState,
    Step,
    ToolCall,
    ToolResult,
    ValidatorOutput,
)
from parallel import execute_dag
from storage import persist_run, save_tool_use

logger = get_logger(__name__)

# Shared in-memory store. Kept for backward compatibility with the SSE endpoint.
RUN_STORE: dict[str, RunState] = {}


class Orchestrator:
    """Drives a single planning run end-to-end."""

    def __init__(self) -> None:
        self._planner = PlannerAgent()
        self._executor = ExecutorAgent()
        self._validator = ValidatorAgent()
        self._researcher = ResearcherAgent()
        self._critic = CriticAgent()
        self._reviser = ReviserAgent()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def create_run(self, goal: str, mode: str = "fast", tools_enabled: list[str] | None = None) -> str:
        run_id = str(uuid.uuid4())
        state = RunState(run_id=run_id, goal=goal, status="pending", mode=mode)
        state.cost.run_id = run_id
        RUN_STORE[run_id] = state
        # Stash tools-enabled list as a memory note so agents can read it.
        if tools_enabled is not None:
            set_note(run_id, "tools_enabled", tools_enabled)
        try:
            persist_run(state)
        except Exception:  # noqa: BLE001
            logger.exception("persist_run failed (init)")
        emit(run_id, "user", "orchestrator", {"goal": goal, "mode": mode})
        logger.info("created run", extra={"run_id": run_id, "mode": mode})
        return run_id

    async def execute(self, run_id: str) -> None:
        state = RUN_STORE.get(run_id)
        if state is None:
            logger.error("execute: unknown run", extra={"run_id": run_id})
            return
        bind_run_id(run_id)

        try:
            if state.mode == "full":
                await self._execute_full(state)
            else:
                await self._execute_fast(state)
        except CostBudgetExceeded as exc:
            logger.error("budget exceeded", extra={"run_id": run_id})
            state.error = str(exc)
            self._update(state, status="error")
        except Exception as exc:  # noqa: BLE001
            logger.exception("pipeline failed", extra={"run_id": run_id})
            state.error = str(exc)
            self._update(state, status="error")

    # ------------------------------------------------------------------
    # Fast pipeline (backward-compat)
    # ------------------------------------------------------------------

    async def _execute_fast(self, state: RunState) -> None:
        run_id = state.run_id
        loop = asyncio.get_event_loop()

        # Plan
        self._update(state, status="planning")
        emit(run_id, "orchestrator", "planner", {"goal": state.goal})
        planner_output = await loop.run_in_executor(
            None, self._planner.run, {"goal": state.goal}
        )
        steps = [Step(**s) for s in planner_output["steps"]]
        state.steps = steps
        self._touch(state)
        emit(run_id, "planner", "orchestrator", {"steps": [s.model_dump() for s in steps]})

        # Execute (sequential)
        self._update(state, status="executing")
        for step in steps:
            self._check_budget(state)
            if state.cancelled:
                self._update(state, status="cancelled")
                return
            emit(run_id, "orchestrator", "executor", {"step": step.model_dump()})
            out = await loop.run_in_executor(
                None,
                self._executor.run,
                {"step": step.model_dump(), "goal": state.goal},
            )
            result = ExecutorOutput(**out)
            state.results.append(result)
            self._touch(state)
            emit(run_id, "executor", "orchestrator", result.model_dump())

        # Validate
        self._update(state, status="validating")
        emit(run_id, "orchestrator", "validator", {"goal": state.goal, "n_results": len(state.results)})
        v_out = await loop.run_in_executor(
            None,
            self._validator.run,
            {"goal": state.goal, "results": [r.model_dump() for r in state.results]},
        )
        state.validation = ValidatorOutput(**v_out)
        emit(run_id, "validator", "orchestrator", state.validation.model_dump())
        self._touch(state)
        self._update(state, status="done")

    # ------------------------------------------------------------------
    # Full pipeline
    # ------------------------------------------------------------------

    async def _execute_full(self, state: RunState) -> None:
        run_id = state.run_id
        loop = asyncio.get_event_loop()

        # 1. Research
        self._update(state, status="researching")
        emit(run_id, "orchestrator", "researcher", {"goal": state.goal})

        def _on_tool(call: ToolCall, result: ToolResult, step_id: int | None = None) -> None:
            state.tool_calls.append(call)
            state.tool_results.append(result)
            try:
                save_tool_use(run_id, step_id, call, result)
            except Exception:  # noqa: BLE001
                logger.exception("save_tool_use failed")
            emit(run_id, "tool", "orchestrator", {
                "tool": call.tool_name,
                "args": call.arguments,
                "ok": result.ok,
                "error": result.error,
            }, kind="tool_call")

        research: ResearchOutput = await loop.run_in_executor(
            None,
            lambda: self._researcher.run(
                state.goal,
                run_id=run_id,
                on_tool_call=lambda c, r: _on_tool(c, r, None),
            ),
        )
        state.research = research
        for f in research.findings:
            add_fact(run_id, f"{f.question}: {f.answer}", source=f.source)
        emit(run_id, "researcher", "orchestrator", research.model_dump())
        self._touch(state)
        self._check_budget(state)

        # 2. Plan
        self._update(state, status="planning")
        emit(run_id, "orchestrator", "planner", {"goal": state.goal, "research": research.summary})
        planner_output = await loop.run_in_executor(
            None,
            self._planner.run,
            {"goal": state.goal, "research": research.model_dump()},
        )
        steps = [Step(**s) for s in planner_output["steps"]]
        state.steps = steps
        emit(run_id, "planner", "orchestrator", {"steps": [s.model_dump() for s in steps]})
        self._touch(state)
        self._check_budget(state)

        # 3. Critique (and revise once if needed)
        self._update(state, status="critiquing")
        critique: CritiqueOutput = await loop.run_in_executor(
            None,
            lambda: self._critic.run(state.goal, state.steps, run_id=run_id),
        )
        state.critique = critique
        emit(run_id, "critic", "orchestrator", critique.model_dump())
        self._touch(state)
        self._check_budget(state)

        if critique.needs_revision:
            self._update(state, status="revising")
            revision: RevisionOutput = await loop.run_in_executor(
                None,
                lambda: self._reviser.run(
                    state.goal, state.steps, run_id=run_id, critique=critique
                ),
            )
            state.revision = revision
            state.steps = revision.steps
            emit(run_id, "reviser", "orchestrator", revision.model_dump())
            self._touch(state)
            self._check_budget(state)

        # 4. Parallel execute (with tools)
        self._update(state, status="executing")

        completed: dict[int, str] = {}

        async def _runner(step: Step) -> ExecutorOutput:
            self._check_budget(state)
            if state.cancelled:
                return ExecutorOutput(step_id=step.id, result="cancelled", status="cancelled")

            for dep in step.depends_on:
                if dep not in completed:
                    return ExecutorOutput(
                        step_id=step.id, status="error",
                        result=f"Blocked: dependency {dep} did not complete successfully.",
                    )
            inputs = {dep: completed[dep] for dep in step.depends_on}

            def _wrap_tool(c: ToolCall, r: ToolResult) -> None:
                _on_tool(c, r, step.id)

            emit(run_id, "orchestrator", "executor", {"step": step.model_dump()}, kind="meta")
            data = await loop.run_in_executor(
                None,
                lambda: self._executor.run_with_tools(
                    {"step": step.model_dump(), "goal": state.goal, "dependency_results": inputs},
                    run_id=run_id,
                    on_tool_call=_wrap_tool,
                ),
            )
            out = ExecutorOutput(**data)
            if out.step_id != step.id:
                return ExecutorOutput(step_id=step.id, status="error", result="Executor returned wrong step ID")
            if out.status == "done":
                completed[step.id] = out.result
            emit(run_id, "executor", "orchestrator", out.model_dump())
            return out

        results = await execute_dag(run_id, state.steps, _runner)
        state.results = results
        self._touch(state)
        self._check_budget(state)

        # 5. Validate (with one revise+re-run round if it fails)
        self._update(state, status="validating")
        v_out = await loop.run_in_executor(
            None,
            self._validator.run,
            {"goal": state.goal, "results": [r.model_dump() for r in state.results]},
        )
        validation = ValidatorOutput(**v_out)
        state.validation = validation
        emit(run_id, "validator", "orchestrator", validation.model_dump())
        self._touch(state)

        if not validation.passed and not state.cancelled:
            self._update(state, status="revising")
            revision = await loop.run_in_executor(
                None,
                lambda: self._reviser.run(
                    state.goal, state.steps, run_id=run_id, validator=validation,
                ),
            )
            state.revision = revision
            state.steps = revision.steps
            emit(run_id, "reviser", "orchestrator", revision.model_dump())
            self._touch(state)
            self._check_budget(state)

            self._update(state, status="executing")
            completed.clear()  # Revisions may reuse step IDs for different work.
            results = await execute_dag(run_id, state.steps, _runner)
            state.results = results

            self._update(state, status="validating")
            v_out2 = await loop.run_in_executor(
                None,
                self._validator.run,
                {"goal": state.goal, "results": [r.model_dump() for r in state.results]},
            )
            state.validation = ValidatorOutput(**v_out2)
            emit(run_id, "validator", "orchestrator", state.validation.model_dump())

        self._update(state, status="done")

    # ------------------------------------------------------------------
    # Cancellation / replay
    # ------------------------------------------------------------------

    def cancel(self, run_id: str) -> bool:
        state = RUN_STORE.get(run_id)
        if state is None:
            return False
        state.cancelled = True
        self._touch(state)
        return True

    def replay(self, run_id: str) -> str | None:
        state = RUN_STORE.get(run_id)
        if state is None:
            return None
        return self.create_run(state.goal, mode=state.mode)

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _check_budget(self, state: RunState) -> None:
        try:
            cb = get_breakdown(state.run_id)
            state.cost = cb
            if cb.total_usd > settings.COST_BUDGET_USD:
                raise CostBudgetExceeded(state.run_id, cb.total_usd, settings.COST_BUDGET_USD)
        except CostBudgetExceeded:
            raise
        except Exception:  # noqa: BLE001
            logger.exception("budget check failed")

    def _update(self, state: RunState, *, status: str) -> None:
        state.status = status
        self._touch(state)
        emit(state.run_id, "orchestrator", "ui", {"status": status}, kind="meta")

    def _touch(self, state: RunState) -> None:
        state.touch()
        try:
            persist_run(state)
        except Exception:  # noqa: BLE001
            logger.exception("persist_run failed")
