"""
ReviserAgent — produces an improved plan based on critic / validator feedback.
"""

from __future__ import annotations

import json
import logging
from typing import List, Optional

import anthropic

from cost_tracker import record_call
from models import CritiqueOutput, RevisionOutput, Step, ValidatorOutput
from prompts import load_prompt
from retry import with_retry

logger = logging.getLogger(__name__)


class ReviserAgent:
    MODEL = "claude-sonnet-4-6"

    def __init__(self) -> None:
        self._client = anthropic.Anthropic()

    def run(
        self,
        goal: str,
        previous_steps: List[Step],
        *,
        run_id: str,
        critique: Optional[CritiqueOutput] = None,
        validator: Optional[ValidatorOutput] = None,
    ) -> RevisionOutput:
        system_prompt = load_prompt("reviser")
        plan_json = json.dumps([s.model_dump() for s in previous_steps], indent=2)

        feedback_blocks: list[str] = []
        if critique is not None:
            feedback_blocks.append("Critic feedback:\n" + critique.model_dump_json(indent=2))
        if validator is not None:
            feedback_blocks.append("Validator feedback:\n" + validator.model_dump_json(indent=2))
        feedback = "\n\n".join(feedback_blocks) or "(no feedback provided — improve the plan)"

        user_message = (
            f"Goal:\n{goal}\n\n"
            f"Previous plan:\n{plan_json}\n\n"
            f"{feedback}\n\n"
            "Return the revised plan as JSON."
        )

        response = with_retry(self._client.messages.create, op_name="reviser")(
            model=self.MODEL,
            max_tokens=2048,
            system=[{
                "type": "text",
                "text": system_prompt,
                "cache_control": {"type": "ephemeral"},
            }],
            messages=[{"role": "user", "content": user_message}],
        )
        try:
            record_call(run_id, "reviser", response)
        except Exception:  # noqa: BLE001
            logger.exception("cost record failed")

        text = response.content[0].text.strip()
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            logger.warning("reviser returned non-JSON; falling back to previous plan")
            return RevisionOutput(
                steps=previous_steps,
                rationale="Reviser returned malformed JSON; keeping previous plan.",
            )
        return RevisionOutput(**parsed)
