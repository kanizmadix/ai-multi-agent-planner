"""Shared pytest fixtures."""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import MagicMock

import pytest

# Ensure project root is importable
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


@pytest.fixture(autouse=True)
def _isolate_db(monkeypatch, tmp_path):
    """Force every test to use a fresh, isolated SQLite database."""
    db_path = tmp_path / "test.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_path}")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setenv("WORKSPACE_DIR", str(tmp_path / "workspace"))

    # Reset cached modules so settings + storage pick up the new env.
    for mod in ["config", "storage", "cost_tracker", "memory", "message_bus"]:
        sys.modules.pop(mod, None)

    yield


@pytest.fixture
def mock_anthropic_response():
    """A mock Anthropic Message-like response with usage and content."""
    def _make(text="{}", usage=None):
        m = MagicMock()
        block = MagicMock()
        block.type = "text"
        block.text = text
        m.content = [block]
        m.stop_reason = "end_turn"
        u = MagicMock()
        u.input_tokens = (usage or {}).get("input_tokens", 100)
        u.output_tokens = (usage or {}).get("output_tokens", 50)
        u.cache_creation_input_tokens = (usage or {}).get("cache_creation_input_tokens", 0)
        u.cache_read_input_tokens = (usage or {}).get("cache_read_input_tokens", 0)
        m.usage = u
        return m
    return _make


@pytest.fixture
def mock_anthropic_client(mock_anthropic_response):
    client = MagicMock()
    client.messages.create.return_value = mock_anthropic_response()
    return client
