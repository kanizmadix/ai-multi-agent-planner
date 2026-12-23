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


@pytest.mark.asyncio
async def test_full_executor_receives_only_current_successful_dependencies(monkeypatch, mock_anthropic_response):
    from unittest.mock import Mock

    import orchestrator
    from agents.executor import ExecutorAgent
    from models import CritiqueOutput, ResearchOutput, RevisionOutput, RunState, Step

    steps = [
        Step(id=1, task="Ledger", description="Count"),
        Step(id=2, task="Report", description="Group"),
        Step(id=3, task="Compare", description="Check", depends_on=[1, 2]),
        Step(id=4, task="Other", description="Unrelated"),
    ]
    prompts = []
    attempts = 0

    def reply(**kwargs):
        nonlocal attempts
        prompt = kwargs["messages"][0]["content"]
        step_id = int(prompt.split("Step #")[1].split(":")[0])
        if step_id == 3:
            prompts.append(prompt)
        if step_id == 1:
            attempts += 1
            if attempts == 2:
                return mock_anthropic_response('{"step_id":1,"result":"failed","status":"error"}')
        result = {1: "715", 2: "714", 3: "hold", 4: "unrelated"}[step_id]
        return mock_anthropic_response(f'{{"step_id":{step_id},"result":"{result}"}}')

    monkeypatch.setattr(orchestrator, "emit", Mock())
    monkeypatch.setattr("agents.executor.record_call", Mock())
    app = Mock()
    app._researcher.run.return_value = ResearchOutput(summary="fixture")
    app._planner.run.return_value = {"steps": [s.model_dump() for s in steps]}
    app._critic.run.return_value = CritiqueOutput(score=9, needs_revision=False)
    app._reviser.run.return_value = RevisionOutput(steps=steps, rationale="retry")
    app._validator.run.return_value = {"passed": False, "score": 4, "feedback": "check"}
    app._executor = ExecutorAgent()
    app._executor._client = Mock()
    app._executor._client.messages.create.side_effect = reply
    state = RunState(run_id="test", goal="Check report", mode="full")
    await orchestrator.Orchestrator._execute_full(app, state)
    assert len(prompts) == 1
    assert '{"1": "715", "2": "714"}' in prompts[0]
    assert "unrelated" not in prompts[0]
    assert state.results[2].status == "error"
    assert "dependency 1" in state.results[2].result
