"""
Cost tracking for Anthropic API calls.

Pricing constants are for ``claude-sonnet-4-6`` and were chosen to mirror the
public Anthropic price card: input/output, plus prompt-cache read and write
adjustments. Adjust the constants here if/when pricing changes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict

from logger import get_logger
from models import CostBreakdown
from storage import get_run_costs, save_cost

log = get_logger(__name__)


# USD per 1M tokens — Sonnet 4.6 family.
PRICE_INPUT_PER_MTOK = 3.00
PRICE_OUTPUT_PER_MTOK = 15.00
PRICE_CACHE_WRITE_PER_MTOK = 3.75
PRICE_CACHE_READ_PER_MTOK = 0.30


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_creation_input_tokens: int = 0
    cache_read_input_tokens: int = 0


def usage_from_response(response: Any) -> Usage:
    """Extract token usage from an anthropic.types.Message response."""
    u = getattr(response, "usage", None)
    if u is None:
        return Usage()
    return Usage(
        input_tokens=getattr(u, "input_tokens", 0) or 0,
        output_tokens=getattr(u, "output_tokens", 0) or 0,
        cache_creation_input_tokens=getattr(u, "cache_creation_input_tokens", 0) or 0,
        cache_read_input_tokens=getattr(u, "cache_read_input_tokens", 0) or 0,
    )


def usd_for(usage: Usage) -> float:
    """Compute the dollar cost for a given Usage tuple."""
    return (
        usage.input_tokens * PRICE_INPUT_PER_MTOK
        + usage.output_tokens * PRICE_OUTPUT_PER_MTOK
        + usage.cache_creation_input_tokens * PRICE_CACHE_WRITE_PER_MTOK
        + usage.cache_read_input_tokens * PRICE_CACHE_READ_PER_MTOK
    ) / 1_000_000.0


def record_call(run_id: str, agent: str, response: Any) -> float:
    """Record an Anthropic call's usage. Returns the dollar cost of the call."""
    usage = usage_from_response(response)
    cost = usd_for(usage)
    save_cost(
        run_id=run_id,
        agent=agent,
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        cache_creation=usage.cache_creation_input_tokens,
        cache_read=usage.cache_read_input_tokens,
        usd=cost,
    )
    log.info(
        "cost recorded",
        extra={
            "run_id": run_id,
            "agent": agent,
            "in_tok": usage.input_tokens,
            "out_tok": usage.output_tokens,
            "cache_w": usage.cache_creation_input_tokens,
            "cache_r": usage.cache_read_input_tokens,
            "usd": round(cost, 6),
        },
    )
    return cost


def get_run_total(run_id: str) -> float:
    return get_run_costs(run_id).total_usd


def get_breakdown_by_agent(run_id: str) -> Dict[str, float]:
    return get_run_costs(run_id).by_agent


def get_breakdown(run_id: str) -> CostBreakdown:
    return get_run_costs(run_id)
