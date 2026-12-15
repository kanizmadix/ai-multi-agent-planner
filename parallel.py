"""
Parallel step execution via dependency DAG.

Steps may declare ``depends_on: [step_ids]``. We compute a topological
levelling (Kahn's algorithm) so that all steps in the same wave can be run
concurrently. Each wave is awaited via ``asyncio.gather`` with a semaphore
bounding concurrency to ``settings.MAX_PARALLEL_STEPS``.

Blocking SDK calls are dispatched onto the default executor so the event
loop stays responsive.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable

from config import settings
from exceptions import AgentFailure
from logger import get_logger
from models import ExecutorOutput, ParallelGroup, Step

log = get_logger(__name__)


# ---------------------------------------------------------------------------
# DAG construction
# ---------------------------------------------------------------------------

def build_dag(steps: list[Step]) -> list[ParallelGroup]:
    """Return a list of waves; each wave is a set of step ids that can run concurrently."""
    pending: dict[int, set[int]] = {s.id: set(s.depends_on) for s in steps}
    by_id: dict[int, Step] = {s.id: s for s in steps}

    # Validate dependencies
    valid_ids = set(by_id.keys())
    for s in steps:
        for d in s.depends_on:
            if d not in valid_ids:
                raise AgentFailure("planner", f"step {s.id} depends on unknown step {d}")

    waves: list[ParallelGroup] = []
    level = 0
    while pending:
        ready = sorted([sid for sid, deps in pending.items() if not deps])
        if not ready:
            raise AgentFailure("planner", f"cycle detected in DAG: remaining={list(pending.keys())}")
        waves.append(ParallelGroup(level=level, step_ids=ready))
        for sid in ready:
            pending.pop(sid)
        for deps in pending.values():
            deps.difference_update(ready)
        level += 1

    log.info(
        "dag built",
        extra={"n_steps": len(steps), "n_waves": len(waves)},
    )
    return waves


# ---------------------------------------------------------------------------
# Execution
# ---------------------------------------------------------------------------

async def execute_dag(
    run_id: str,
    steps: list[Step],
    runner: Callable[[Step], Awaitable[ExecutorOutput]],
    *,
    max_parallel: int | None = None,
) -> list[ExecutorOutput]:
    """Execute every step honouring the DAG; returns results in step.id order."""
    waves = build_dag(steps)
    sem = asyncio.Semaphore(max_parallel or settings.MAX_PARALLEL_STEPS)
    by_id: dict[int, Step] = {s.id: s for s in steps}
    results: dict[int, ExecutorOutput] = {}

    async def _run_one(step: Step) -> ExecutorOutput:
        async with sem:
            log.info(
                "step start",
                extra={"run_id": run_id, "step_id": step.id, "task": step.task},
            )
            out = await runner(step)
            log.info(
                "step done",
                extra={"run_id": run_id, "step_id": step.id, "status": out.status},
            )
            return out

    for wave in waves:
        log.info(
            "wave start",
            extra={"run_id": run_id, "level": wave.level, "step_ids": wave.step_ids},
        )
        wave_steps = [by_id[sid] for sid in wave.step_ids]
        wave_out = await asyncio.gather(
            *[_run_one(s) for s in wave_steps],
            return_exceptions=True,
        )
        for step, out in zip(wave_steps, wave_out, strict=True):
            if isinstance(out, Exception):
                log.error(
                    "step failed",
                    extra={"run_id": run_id, "step_id": step.id, "err": str(out)},
                )
                results[step.id] = ExecutorOutput(
                    step_id=step.id,
                    result=f"ERROR: {out}",
                    status="error",
                )
            else:
                results[step.id] = out

    return [results[s.id] for s in steps]
