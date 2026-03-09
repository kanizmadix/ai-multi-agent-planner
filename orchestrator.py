"""
Orchestrator — coordinates the three agents in sequence:

    PlannerAgent (1 call)
        └─▶ ExecutorAgent × N  (one call per step)
                └─▶ ValidatorAgent (1 call)

All inter-agent communication is via structured JSON dicts.
Run state is stored in a shared in-memory dict so the SSE endpoint
can stream progress to the browser.
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from datetime import datetime
from typing import Dict

from agents import ExecutorAgent, PlannerAgent, ValidatorAgent
from models import ExecutorOutput, RunState, Step, ValidatorOutput

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Shared in-memory store — keyed by run_id
# ---------------------------------------------------------------------------
# This dict is the single source of truth for all active and completed runs.
# In a production system you would replace this with Redis / a database.
RUN_STORE: Dict[str, RunState] = {}


class Orchestrator:
    """
    Drives a single planning run end-to-end.

    Usage
    -----
    orch = Orchestrator()
    run_id = orch.create_run(goal)
    await orch.execute(run_id)   # can be launched as a background task
    """

    def __init__(self) -> None:
        self._planner = PlannerAgent()
        self._executor = ExecutorAgent()
        self._validator = ValidatorAgent()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def create_run(self, goal: str) -> str:
        """Allocate a new RunState, persist it, and return the run_id."""
        run_id = str(uuid.uuid4())
        state = RunState(run_id=run_id, goal=goal, status="pending")
        RUN_STORE[run_id] = state
        logger.info("Orchestrator: created run %s", run_id)
        return run_id

    async def execute(self, run_id: str) -> None:
        """
        Run the full pipeline for *run_id*.

        This coroutine is meant to be scheduled as a background task so
        the HTTP response can be returned immediately while work proceeds.
        """
        state = RUN_STORE.get(run_id)
        if state is None:
            logger.error("Orchestrator.execute: unknown run_id=%s", run_id)
            return

        try:
            # ------------------------------------------------------------------
            # 1. Planning phase
            # ------------------------------------------------------------------
            self._update_state(state, status="planning")
            logger.info("Run %s: starting planning phase", run_id)

            planner_output = await asyncio.get_event_loop().run_in_executor(
                None,
                self._planner.run,
                {"goal": state.goal},
            )

            steps = [Step(**s) for s in planner_output["steps"]]
            state.steps = steps
            state.touch()
            logger.info("Run %s: plan has %d steps", run_id, len(steps))

            # ------------------------------------------------------------------
            # 2. Execution phase — one step at a time
            # ------------------------------------------------------------------
            self._update_state(state, status="executing")

            for step in steps:
                logger.info(
                    "Run %s: executing step %d/%d — %s",
                    run_id,
                    step.id,
                    len(steps),
                    step.task,
                )
                executor_output = await asyncio.get_event_loop().run_in_executor(
                    None,
                    self._executor.run,
                    {"step": step.model_dump(), "goal": state.goal},
                )
                result = ExecutorOutput(**executor_output)
                state.results.append(result)
                state.touch()

            # ------------------------------------------------------------------
            # 3. Validation phase
            # ------------------------------------------------------------------
            self._update_state(state, status="validating")
            logger.info("Run %s: starting validation phase", run_id)

            validator_output = await asyncio.get_event_loop().run_in_executor(
                None,
                self._validator.run,
                {
                    "goal": state.goal,
                    "results": [r.model_dump() for r in state.results],
                },
            )
            state.validation = ValidatorOutput(**validator_output)
            state.touch()

            # ------------------------------------------------------------------
            # 4. Done
            # ------------------------------------------------------------------
            self._update_state(state, status="done")
            logger.info("Run %s: completed successfully", run_id)

        except Exception as exc:  # noqa: BLE001
            logger.exception("Run %s: pipeline failed", run_id)
            state.error = str(exc)
            self._update_state(state, status="error")

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _update_state(state: RunState, *, status: str) -> None:
        state.status = status
        state.touch()
        logger.debug("Run %s: status → %s", state.run_id, status)
