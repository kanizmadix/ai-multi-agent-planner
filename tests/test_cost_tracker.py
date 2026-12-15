"""Tests for cost tracker."""

from __future__ import annotations

import importlib


def _fresh():
    import config
    import cost_tracker
    import storage

    importlib.reload(config)
    importlib.reload(storage)
    importlib.reload(cost_tracker)
    return cost_tracker, storage


def test_usd_calculation():
    ct, _ = _fresh()
    u = ct.Usage(input_tokens=1_000_000, output_tokens=0)
    assert ct.usd_for(u) == ct.PRICE_INPUT_PER_MTOK


def test_record_call_persists(mock_anthropic_response):
    ct, storage = _fresh()
    from models import RunState
    storage.persist_run(RunState(run_id="r", goal="g", status="done"))
    resp = mock_anthropic_response(usage={"input_tokens": 1_000_000, "output_tokens": 0})
    cost = ct.record_call("r", "planner", resp)
    assert cost == ct.PRICE_INPUT_PER_MTOK
    assert ct.get_run_total("r") == cost


def test_breakdown_by_agent(mock_anthropic_response):
    ct, storage = _fresh()
    from models import RunState
    storage.persist_run(RunState(run_id="r2", goal="g", status="done"))
    ct.record_call("r2", "planner", mock_anthropic_response(usage={"input_tokens": 1_000_000}))
    ct.record_call("r2", "executor", mock_anthropic_response(usage={"output_tokens": 1_000_000}))
    bd = ct.get_breakdown_by_agent("r2")
    assert "planner" in bd and "executor" in bd
