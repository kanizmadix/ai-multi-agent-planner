"""
PlannerAgent — breaks a user goal into discrete, actionable steps.

Each call is a fresh Claude API request.  The system prompt is sent with
cache_control={"type": "ephemeral"} so it is cached on the Anthropic side
for the duration of the ephemeral TTL, minimising input-token costs on
repeated calls.
"""

from __future__ import annotations

import json
import logging
from typing import Any

import anthropic

from config import settings
from models import PlannerInput, PlannerOutput

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = """\
You are a precise task-planning agent.  Your sole responsibility is to
decompose a high-level user goal into a clear, ordered sequence of concrete
steps that can be executed independently.

Rules you must follow:
1. Return ONLY valid JSON — no markdown fences, no prose before or after.
2. The JSON must match this exact schema:
   {
     "steps": [
       {"id": 1, "task": "<short action verb phrase>", "description": "<one-sentence detail>"},
       ...
     ]
   }
3. Produce between 3 and 8 steps.  Each step must be concrete and
   actionable — avoid vague steps like "Do research".
4. Steps must be ordered so that each one builds logically on the previous.
5. "task" is a short imperative phrase (≤10 words).
6. "description" is one sentence explaining exactly what to do.
"""


class PlannerAgent:
    """Calls Claude once to produce a structured plan for a given goal."""

    MODEL = settings.MODEL

    def __init__(self) -> None:
        self._client = anthropic.Anthropic()

    def run(self, input_data: dict[str, Any]) -> dict[str, Any]:
        """
        Parameters
        ----------
        input_data : dict
            Must contain "goal" (str).

        Returns
        -------
        dict
            {"steps": [{"id": int, "task": str, "description": str}, ...]}
        """
        planner_input = PlannerInput(**input_data)

        user_message = (
            f"Goal: {planner_input.goal}\n\n"
            "Produce the step-by-step plan as JSON."
        )

        logger.info("PlannerAgent: calling Claude for goal=%r", planner_input.goal)

        response = self._client.messages.create(
            model=self.MODEL,
            max_tokens=2048,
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
        logger.debug("PlannerAgent raw response: %s", raw_text)

        # Parse and validate through Pydantic
        parsed = json.loads(raw_text)
        output = PlannerOutput(**parsed)

        logger.info("PlannerAgent: produced %d steps", len(output.steps))
        return output.model_dump()
