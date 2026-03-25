"""
Lightweight in-process message bus for agent communication logs.

Every emit is persisted to the run_messages table and added to an
in-memory queue per run_id so the SSE endpoint (or a websocket) can
broadcast the conversation to the UI in real time.
"""

from __future__ import annotations

import threading
from collections import defaultdict
from typing import Any, Dict, List, Optional

from logger import get_logger
from models import AgentMessage
from storage import get_run_messages, save_message

log = get_logger(__name__)

_LOCK = threading.RLock()
_QUEUES: Dict[str, List[AgentMessage]] = defaultdict(list)


def emit(
    run_id: str,
    sender: str,
    receiver: str,
    content: Any,
    kind: str = "text",
) -> AgentMessage:
    """Record a message: persist it AND keep it in the in-memory queue."""
    msg = AgentMessage(
        run_id=run_id,
        sender=sender,
        receiver=receiver,
        content=content,
        kind=kind,
    )
    with _LOCK:
        _QUEUES[run_id].append(msg)
    try:
        save_message(msg)
    except Exception:  # noqa: BLE001
        log.exception("failed to persist message", extra={"run_id": run_id})
    log.info(
        "msg",
        extra={"run_id": run_id, "sender": sender, "receiver": receiver, "kind": kind},
    )
    return msg


def history(run_id: str, *, persisted: bool = True) -> List[Dict[str, Any]]:
    """Return the conversation history for a run.

    If ``persisted`` is True (default), reads from SQLite so the response
    survives process restarts. Otherwise returns the in-memory queue.
    """
    if persisted:
        return get_run_messages(run_id)
    with _LOCK:
        return [m.model_dump() for m in _QUEUES.get(run_id, [])]


def drain(run_id: str, after_index: int = 0) -> List[AgentMessage]:
    """Return messages emitted after the given index (cursor)."""
    with _LOCK:
        q = _QUEUES.get(run_id, [])
        return list(q[after_index:])


def clear(run_id: Optional[str] = None) -> None:
    with _LOCK:
        if run_id is None:
            _QUEUES.clear()
        else:
            _QUEUES.pop(run_id, None)
