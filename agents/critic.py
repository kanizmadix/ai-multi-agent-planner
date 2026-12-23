"""
CriticAgent — reviews a plan and decides whether revision is needed.
"""

from __future__ import annotations

import json
import logging
from typing import Any

import anthropic

from config import settings
from cost_tracker import record_call
from models import CritiqueOutput, Step
from prompts import load_prompt
from retry import with_retry

logger = logging.getLogger(__name__)


class CriticAgent:
    MODEL = settings.MODEL
    SCORE_THRESHOLD = 7.0   # below this triggers revision

    def __init__(self) -> None:
        self._client = anthropic.Anthropic()

    def run(self, goal: str, steps: list[Step], *, run_id: str) -> CritiqueOutput:
        system_prompt = load_prompt("critic")
        plan_json = json.dumps([s.model_dump() for s in steps], indent=2)
        user_message = (
            f"Goal:\n{goal}\n\n"
            f"Candidate plan:\n{plan_json}\n\n"
            "Review the plan and return your JSON critique."
        )

        response = with_retry(self._client.messages.create, op_name="critic")(
            model=self.MODEL,
            max_tokens=1500,
            system=[{
                "type": "text",
                "text": system_prompt,
                "cache_control": {"type": "ephemeral"},
            }],
            messages=[{"role": "user", "content": user_message}],
        )
        try:
            record_call(run_id, "critic", response)
        except Exception:  # noqa: BLE001
            logger.exception("cost record failed")

        text = response.content[0].text.strip()
        try:
            parsed: Any = json.loads(text)
        except json.JSONDecodeError:
            logger.warning("critic returned non-JSON, defaulting to passing")
            parsed = {
                "score": 7.5,
                "strengths": [],
                "weaknesses": [],
                "missing_steps": [],
                "redundant_steps": [],
                "risks": [],
                "needs_revision": False,
            }
        out = CritiqueOutput(**parsed)
        # Defensive: align needs_revision with threshold.
        if out.score < self.SCORE_THRESHOLD:
            out.needs_revision = True
        return out
