"""
ValidatorAgent — assesses the quality of all step results against the
original goal and returns a structured verdict.

The system prompt is cached with cache_control={"type": "ephemeral"}.
"""

from __future__ import annotations

import json
import logging
from typing import Any

import anthropic

from config import settings
from models import ValidatorInput, ValidatorOutput

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = """\
You are a rigorous quality-assurance agent.  You receive the original user
goal and the results of every execution step.  Your job is to evaluate
whether the combined results fully, accurately, and coherently achieve the
goal.

Rules you must follow:
1. Return ONLY valid JSON — no markdown fences, no prose before or after.
2. The JSON must match this exact schema:
   {
     "passed": <true | false>,
     "score": <float between 0 and 10, one decimal place>,
     "feedback": "<2–4 sentence evaluation explaining the score>"
   }
3. Score rubric:
   9–10 : Goal fully achieved, results are complete and high quality.
   7–8  : Goal substantially achieved with minor gaps or imperfections.
   4–6  : Partial achievement; important parts are missing or weak.
   1–3  : Goal largely unmet; critical failures present.
   0    : Nothing useful was accomplished.
4. "passed" is true when score >= 7, false otherwise.
5. "feedback" must reference specific steps and explain what was done well
   and what, if anything, fell short.
"""


class ValidatorAgent:
    """Calls Claude once to validate all results against the original goal."""

    MODEL = settings.MODEL

    def __init__(self) -> None:
        self._client = anthropic.Anthropic()

    def run(self, input_data: dict[str, Any]) -> dict[str, Any]:
        """
        Parameters
        ----------
        input_data : dict
            Must contain:
              - "goal"    : str
              - "results" : list of dicts with keys step_id, result, status

        Returns
        -------
        dict
            {"passed": bool, "score": float, "feedback": str}
        """
        validator_input = ValidatorInput(**input_data)

        # Format step results for the prompt
        results_block = "\n\n".join(
            f"Step {r.step_id}:\n  Status: {r.status}\n  Result: {r.result}"
            for r in validator_input.results
        )

        user_message = (
            f"Original goal: {validator_input.goal}\n\n"
            f"Execution results:\n{results_block}\n\n"
            "Evaluate these results and return your assessment as JSON."
        )

        logger.info(
            "ValidatorAgent: validating %d results for goal=%r",
            len(validator_input.results),
            validator_input.goal,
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
        logger.debug("ValidatorAgent raw response: %s", raw_text)

        parsed = json.loads(raw_text)
        output = ValidatorOutput(**parsed)

        logger.info(
            "ValidatorAgent: passed=%s score=%.1f", output.passed, output.score
        )
        return output.model_dump()
