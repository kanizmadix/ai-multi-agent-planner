"""Tests for the SQLite storage layer."""

from __future__ import annotations

import importlib


def _fresh():
    import config
    import storage

    importlib.reload(config)
    importlib.reload(storage)
    return storage


def test_persist_and_load_run():
    storage = _fresh()
    from models import RunState, Step
    state = RunState(run_id="r1", goal="hello", status="planning", mode="full")
    state.steps = [Step(id=1, task="t", description="d")]
    storage.persist_run(state)

    loaded = storage.load_run("r1")
    assert loaded is not None
    assert loaded.goal == "hello"
    assert loaded.steps[0].task == "t"


def test_list_runs_filters():
    storage = _fresh()
    from models import RunState
    storage.persist_run(RunState(run_id="a", goal="g1", status="done"))
    storage.persist_run(RunState(run_id="b", goal="g2", status="error"))
    only_done = storage.list_runs(status="done")
    assert len(only_done) == 1 and only_done[0]["run_id"] == "a"


def test_delete_run():
    storage = _fresh()
    from models import RunState
    storage.persist_run(RunState(run_id="x", goal="g", status="done"))
    assert storage.delete_run("x") is True
    assert storage.load_run("x") is None
    assert storage.delete_run("x") is False


def test_messages_roundtrip():
    storage = _fresh()
    from models import AgentMessage, RunState
    storage.persist_run(RunState(run_id="m1", goal="g", status="done"))
    storage.save_message(AgentMessage(run_id="m1", sender="a", receiver="b", content={"x": 1}))
    storage.save_message(AgentMessage(run_id="m1", sender="b", receiver="a", content="hi"))
    msgs = storage.get_run_messages("m1")
    assert len(msgs) == 2
    assert msgs[0]["sender"] == "a"


def test_costs_aggregate():
    storage = _fresh()
    from models import RunState
    storage.persist_run(RunState(run_id="c1", goal="g", status="done"))
    storage.save_cost("c1", "planner", 100, 50, 0, 0, 0.001)
    storage.save_cost("c1", "executor", 200, 100, 0, 0, 0.003)
    cb = storage.get_run_costs("c1")
    assert abs(cb.total_usd - 0.004) < 1e-9
    assert cb.input_tokens == 300
    assert "planner" in cb.by_agent and "executor" in cb.by_agent
