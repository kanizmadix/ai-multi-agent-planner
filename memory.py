"""
Inter-agent shared scratchpad / memory.

Each run gets a small key-value store that any agent can write to or read
from.  Researcher writes facts → Planner reads them → Executor reads them.
The contents are JSON-serialisable so they can be persisted via the message
bus / storage layer.
"""

from __future__ import annotations

import threading
from typing import Any, Dict, List, Optional

from logger import get_logger

log = get_logger(__name__)

_LOCK = threading.RLock()
_STORE: Dict[str, Dict[str, Any]] = {}


def get_memory(run_id: str) -> Dict[str, Any]:
    """Return (and lazily create) the scratchpad dict for a run."""
    with _LOCK:
        if run_id not in _STORE:
            _STORE[run_id] = {"_facts": [], "_notes": {}}
        return _STORE[run_id]


def add_fact(run_id: str, fact: str, source: Optional[str] = None) -> None:
    mem = get_memory(run_id)
    mem["_facts"].append({"fact": fact, "source": source})
    log.debug("memory:add_fact", extra={"run_id": run_id, "n_facts": len(mem["_facts"])})


def get_facts(run_id: str) -> List[Dict[str, Any]]:
    return list(get_memory(run_id)["_facts"])


def set_note(run_id: str, key: str, value: Any) -> None:
    mem = get_memory(run_id)
    mem["_notes"][key] = value


def get_note(run_id: str, key: str, default: Any = None) -> Any:
    return get_memory(run_id)["_notes"].get(key, default)


def render_for_prompt(run_id: str, max_chars: int = 2000) -> str:
    """Pretty-print the scratchpad as a string suitable for injection into a prompt."""
    mem = get_memory(run_id)
    lines: List[str] = []
    facts = mem.get("_facts", [])
    if facts:
        lines.append("Known facts:")
        for f in facts:
            src = f" [src: {f['source']}]" if f.get("source") else ""
            lines.append(f"- {f['fact']}{src}")
    notes = mem.get("_notes", {})
    if notes:
        lines.append("\nNotes:")
        for k, v in notes.items():
            lines.append(f"- {k}: {v}")
    out = "\n".join(lines)
    return out[:max_chars] if out else "(memory is empty)"


def clear(run_id: str) -> None:
    with _LOCK:
        _STORE.pop(run_id, None)
