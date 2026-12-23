"""Verify the model setting at import time without creating API clients."""

import os
import subprocess
import sys


def test_all_agents_honor_model_setting():
    code = """
from agents.critic import CriticAgent
from agents.executor import ExecutorAgent
from agents.planner import PlannerAgent
from agents.researcher import ResearcherAgent
from agents.reviser import ReviserAgent
from agents.validator import ValidatorAgent

for agent in (CriticAgent, ExecutorAgent, PlannerAgent, ResearcherAgent, ReviserAgent, ValidatorAgent):
    assert agent.MODEL == "offline-test-model", agent.__name__
"""
    subprocess.run([sys.executable, "-c", code], env={**os.environ, "MODEL": "offline-test-model"}, check=True)
