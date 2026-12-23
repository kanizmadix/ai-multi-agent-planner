"""
ExecutorAgent — carries out a single step from the plan.

Two modes:
  * **JSON-only** (legacy):     no tools, single Claude call returning JSON.
  * **Tool-use** (new):         Anthropic tool-use loop that lets the model
                                call any tool from ``tools.TOOLS``.

The orchestrator selects the mode based on ``RunRequest.mode``. Both paths
keep the cached system prompt and the same JSON output schema.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from typing import Any

import anthropic

from config import settings
from cost_tracker import record_call
from models import ExecutorInput, ExecutorOutput, ToolCall, ToolResult
from prompts import load_prompt
from retry import with_retry
from tools import TOOLS, anthropic_tools, invoke_tool

logger = logging.getLogger(__name__)

# Legacy system prompt kept for back-compat with the original /run flow.
_LEGACY_SYSTEM_PROMPT = """\
You are a meticulous task-execution agent.  You receive a single step from
a larger plan and you must simulate performing that step, then report the
outcome.

Rules you must follow:
1. Return ONLY valid JSON — no markdown fences, no prose before or after.
2. The JSON must match this exact schema:
   {
     "step_id": <integer matching the step id you were given>,
     "result": "<detailed description of what was accomplished>",
     "status": "done"
   }
3. "result" should be a rich, realistic description (2–4 sentences) of what
   was actually done to complete this step, including any key findings,
   decisions, or artefacts produced.
4. Always set "status" to "done" unless you explicitly cannot perform the
   step, in which case set it to "failed" and explain why in "result".
5. Keep the overall goal in mind — your execution should be coherent with
   the broader objective.
"""


class ExecutorAgent:
    """Executes one step. Defaults to JSON-only mode."""

    MODEL = settings.MODEL
    MAX_TOOL_HOPS = 6

    def __init__(self) -> None:
        self._client = anthropic.Anthropic()

    # ---------------- legacy JSON-only path ----------------

    def run(self, input_data: dict[str, Any]) -> dict[str, Any]:
        executor_input = ExecutorInput(**input_data)
        step = executor_input.step

        user_message = (
            f"Overall goal: {executor_input.goal}\n\n"
            f"Your current step:\n"
            f"  ID         : {step.id}\n"
            f"  Task       : {step.task}\n"
            f"  Description: {step.description}\n\n"
            "Execute this step and return the result as JSON."
        )

        logger.info("ExecutorAgent: executing step %d — %s", step.id, step.task)

        response = with_retry(self._client.messages.create, op_name="executor.create")(
            model=self.MODEL,
            max_tokens=1024,
            system=[{
                "type": "text",
                "text": _LEGACY_SYSTEM_PROMPT,
                "cache_control": {"type": "ephemeral"},
            }],
            messages=[{"role": "user", "content": user_message}],
        )

        raw_text = response.content[0].text.strip()
        parsed = json.loads(raw_text)
        return ExecutorOutput(**parsed).model_dump()

    # ---------------- tool-use path ----------------

    def run_with_tools(
        self,
        input_data: dict[str, Any],
        *,
        run_id: str,
        tools_enabled: list[str] | None = None,
        on_tool_call: Callable[[ToolCall, ToolResult], None] | None = None,
    ) -> dict[str, Any]:
        """Run with the Anthropic tool-use loop, allowing the model to call tools."""
        executor_input = ExecutorInput(**input_data)
        step = executor_input.step
        system_prompt = load_prompt("executor")

        tool_specs = anthropic_tools(tools_enabled or list(TOOLS.keys()))
        tool_calls_made: list[ToolCall] = []

        messages: list[dict[str, Any]] = [{
            "role": "user",
            "content": (
                f"Overall goal: {executor_input.goal}\n\n"
                f"Step #{step.id}: {step.task}\n"
                f"Description: {step.description}\n\n"
                f"Direct dependency results by step ID: {json.dumps(executor_input.dependency_results)}\n\n"
                "Execute this step. Use tools if helpful, then return your final JSON."
            ),
        }]

        for _ in range(self.MAX_TOOL_HOPS):
            response = with_retry(self._client.messages.create, op_name="executor.tools")(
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
                record_call(run_id, "executor", response)
            except Exception:  # noqa: BLE001
                logger.exception("cost record failed")

            if response.stop_reason != "tool_use":
                # Final assistant text — parse JSON.
                text = "".join(
                    b.text for b in response.content if getattr(b, "type", None) == "text"
                ).strip()
                try:
                    parsed = json.loads(text)
                except json.JSONDecodeError:
                    # graceful fallback
                    parsed = {"step_id": step.id, "result": text, "status": "done"}
                out = ExecutorOutput(**parsed)
                out.tool_calls = tool_calls_made
                return out.model_dump()

            # Process each tool_use block
            assistant_blocks = response.content
            messages.append({"role": "assistant", "content": assistant_blocks})

            tool_results_blocks = []
            for block in assistant_blocks:
                if getattr(block, "type", None) != "tool_use":
                    continue
                call = ToolCall(
                    tool_name=block.name,
                    arguments=dict(block.input or {}),
                    call_id=block.id,
                )
                tool_calls_made.append(call)
                result = invoke_tool(block.name, call.arguments)
                result.call_id = block.id
                if on_tool_call is not None:
                    try:
                        on_tool_call(call, result)
                    except Exception:  # noqa: BLE001
                        logger.exception("on_tool_call hook failed")
                tool_results_blocks.append({
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": json.dumps(result.output if result.ok else {"error": result.error}),
                    "is_error": (not result.ok),
                })

            messages.append({"role": "user", "content": tool_results_blocks})

        # Hop budget exhausted
        return ExecutorOutput(
            step_id=step.id,
            result="Tool-use hop budget exhausted before producing a final answer.",
            status="error",
            tool_calls=tool_calls_made,
        ).model_dump()
