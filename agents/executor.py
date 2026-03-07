"""
ExecutorAgent — carries out a single step from the plan.

Each step gets its own Claude call.  The system prompt is cached with
cache_control={"type": "ephemeral"}.
"""

from __future__ import annotations

import json
import logging
from typing import Any

import anthropic

from models import ExecutorInput, ExecutorOutput

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = """\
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
    """Calls Claude once per step to simulate execution and return results."""

    MODEL = "claude-sonnet-4-6"

    def __init__(self) -> None:
        self._client = anthropic.Anthropic()

    def run(self, input_data: dict[str, Any]) -> dict[str, Any]:
        """
        Parameters
        ----------
        input_data : dict
            Must contain:
              - "step"  : dict with keys id, task, description
              - "goal"  : str  (the original top-level goal for context)

        Returns
        -------
        dict
            {"step_id": int, "result": str, "status": str}
        """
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

        logger.info(
            "ExecutorAgent: executing step %d — %s", step.id, step.task
        )

        response = self._client.messages.create(
            model=self.MODEL,
            max_tokens=1024,
            system=[
                {
                    "type": "text",
                    "text": _SYSTEM_PROMPT,
                    "cache_control": {"type": "ephemeral"},
                }
            ],
            messages=[
                {"role": "user", "content": user_message}
            ],
        )

        raw_text = response.content[0].text.strip()
        logger.debug("ExecutorAgent step %d raw response: %s", step.id, raw_text)

        parsed = json.loads(raw_text)
        output = ExecutorOutput(**parsed)

        logger.info(
            "ExecutorAgent: step %d completed with status=%s",
            output.step_id,
            output.status,
        )
        return output.model_dump()
