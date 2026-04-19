"""Tests for the parallel DAG executor."""

from __future__ import annotations

import asyncio

import pytest


@pytest.mark.asyncio
async def test_dag_levels_simple():
    from models import Step
    from parallel import build_dag

    steps = [
        Step(id=1, task="a", description="d"),
        Step(id=2, task="b", description="d", depends_on=[1]),
        Step(id=3, task="c", description="d", depends_on=[1]),
        Step(id=4, task="d", description="d", depends_on=[2, 3]),
    ]
    waves = build_dag(steps)
    assert [w.step_ids for w in waves] == [[1], [2, 3], [4]]


@pytest.mark.asyncio
async def test_dag_cycle_detected():
    from exceptions import AgentFailure
    from models import Step
    from parallel import build_dag

    steps = [
        Step(id=1, task="a", description="d", depends_on=[2]),
        Step(id=2, task="b", description="d", depends_on=[1]),
    ]
    with pytest.raises(AgentFailure):
        build_dag(steps)


@pytest.mark.asyncio
async def test_execute_dag_runs_in_parallel():
    from models import ExecutorOutput, Step
    from parallel import execute_dag

    started: list[int] = []

    async def runner(step: Step) -> ExecutorOutput:
        started.append(step.id)
        await asyncio.sleep(0.05)
        return ExecutorOutput(step_id=step.id, result=f"r{step.id}", status="done")

    steps = [
        Step(id=1, task="a", description="d"),
        Step(id=2, task="b", description="d"),
        Step(id=3, task="c", description="d", depends_on=[1, 2]),
    ]
    out = await execute_dag("rid", steps, runner, max_parallel=4)
    assert [o.step_id for o in out] == [1, 2, 3]
    # 1 and 2 should be started before 3
    assert started.index(3) > max(started.index(1), started.index(2))


@pytest.mark.asyncio
async def test_execute_dag_handles_runner_exception():
    from models import ExecutorOutput, Step
    from parallel import execute_dag

    async def runner(step):
        if step.id == 2:
            raise RuntimeError("boom")
        return ExecutorOutput(step_id=step.id, result="ok", status="done")

    steps = [Step(id=1, task="a", description="d"), Step(id=2, task="b", description="d")]
    out = await execute_dag("rid", steps, runner)
    statuses = {o.step_id: o.status for o in out}
    assert statuses == {1: "done", 2: "error"}
