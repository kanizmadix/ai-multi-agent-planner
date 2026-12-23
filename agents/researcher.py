"""
ResearcherAgent — runs BEFORE the planner.

Given a user goal, identifies open questions, optionally fetches web pages
and other tool data, and returns a structured ResearchOutput. Uses the
Anthropic SDK tool-use loop with the cached system prompt.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from typing import Any

import anthropic

from config import settings
from cost_tracker import record_call
from models import ResearchOutput, ToolCall, ToolResult
from prompts import load_prompt
from retry import with_retry
from tools import TOOLS, anthropic_tools, invoke_tool

logger = logging.getLogger(__name__)


class ResearcherAgent:
    MODEL = settings.MODEL
    MAX_TOOL_HOPS = 5

    # Tools the researcher may use; web_fetch is the most important.
    DEFAULT_TOOLS = ["web_fetch", "calculator", "current_time"]

    def __init__(self) -> None:
        self._client = anthropic.Anthropic()

    def run(
        self,
        goal: str,
        *,
        run_id: str,
        tools_enabled: list[str] | None = None,
        on_tool_call: Callable[[ToolCall, ToolResult], None] | None = None,
    ) -> ResearchOutput:
        system_prompt = load_prompt("researcher")
        names = tools_enabled or [t for t in self.DEFAULT_TOOLS if t in TOOLS]
        tool_specs = anthropic_tools(names)

        messages: list[dict[str, Any]] = [{
            "role": "user",
            "content": f"Goal: {goal}\n\nResearch any open questions before producing the JSON.",
        }]

        for _ in range(self.MAX_TOOL_HOPS):
            response = with_retry(self._client.messages.create, op_name="researcher")(
                model=self.MODEL,
                max_tokens=2048,
                tools=tool_specs,
                system=[{
                    "type": "text",
                    "text": system_prompt,
                    "cache_control": {"type": "ephemeral"},
                }],
                messages=messages,
            )
            try:
                record_call(run_id, "researcher", response)
            except Exception:  # noqa: BLE001
                logger.exception("cost record failed")

            if response.stop_reason != "tool_use":
                text = "".join(
                    b.text for b in response.content if getattr(b, "type", None) == "text"
                ).strip()
                try:
                    parsed = json.loads(text)
                    return ResearchOutput(**parsed)
                except (json.JSONDecodeError, ValueError):
                    logger.warning("researcher returned non-JSON; wrapping as summary")
                    return ResearchOutput(
                        summary=text[:1000],
                        findings=[],
                        open_questions=[],
                    )

            messages.append({"role": "assistant", "content": response.content})

            tool_results_blocks = []
            for block in response.content:
                if getattr(block, "type", None) != "tool_use":
                    continue
                call = ToolCall(tool_name=block.name, arguments=dict(block.input or {}), call_id=block.id)
                result = invoke_tool(block.name, call.arguments)
                result.call_id = block.id
                if on_tool_call is not None:
                    try:
                        on_tool_call(call, result)
                    except Exception:  # noqa: BLE001
                        logger.exception("researcher on_tool_call hook failed")
                tool_results_blocks.append({
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": json.dumps(result.output if result.ok else {"error": result.error}),
                    "is_error": (not result.ok),
                })
            messages.append({"role": "user", "content": tool_results_blocks})

        return ResearchOutput(
            summary="Research hop budget exhausted.",
            findings=[],
            open_questions=[],
        )
