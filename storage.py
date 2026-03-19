"""
SQLite persistence layer for the planner.

This module is intentionally dependency-light: it uses the standard library
``sqlite3`` driver so the rest of the codebase doesn't need SQLAlchemy.
All schema creation is idempotent (CREATE IF NOT EXISTS) and the connection
is opened with ``check_same_thread=False`` so the FastAPI background tasks
can write from a worker thread.

Tables
------
- runs                 : one row per run (status, goal, mode, costs).
- run_steps            : the planned steps for a run.
- run_results          : executor outputs (one row per step).
- run_validations      : validator output (one row per run).
- run_messages         : full agent conversation log (powers the UI replay).
- run_costs            : per-API-call usage / dollar amounts.
- run_tools_used       : tool invocations during executor steps.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from config import settings
from logger import get_logger
from models import (
    AgentMessage,
    CostBreakdown,
    ExecutorOutput,
    RunState,
    Step,
    ToolCall,
    ToolResult,
    ValidatorOutput,
)

log = get_logger(__name__)

# ---------------------------------------------------------------------------
# Connection management
# ---------------------------------------------------------------------------

_lock = threading.Lock()
_conn: Optional[sqlite3.Connection] = None


def _db_path() -> str:
    url = settings.DATABASE_URL
    if url.startswith("sqlite:///"):
        return url.replace("sqlite:///", "", 1)
    if url.startswith("sqlite://"):
        return url.replace("sqlite://", "", 1)
    return url


def get_conn() -> sqlite3.Connection:
    global _conn
    if _conn is None:
        path = _db_path()
        Path(path).parent.mkdir(parents=True, exist_ok=True) if "/" in path else None
        _conn = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        _conn.row_factory = sqlite3.Row
        _conn.execute("PRAGMA journal_mode=WAL")
        _conn.execute("PRAGMA foreign_keys=ON")
        _init_schema(_conn)
    return _conn


def _init_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS runs (
            run_id      TEXT PRIMARY KEY,
            goal        TEXT NOT NULL,
            mode        TEXT NOT NULL DEFAULT 'fast',
            status      TEXT NOT NULL,
            error       TEXT,
            created_at  TEXT NOT NULL,
            updated_at  TEXT NOT NULL,
            state_json  TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS run_steps (
            run_id      TEXT NOT NULL,
            step_id     INTEGER NOT NULL,
            task        TEXT,
            description TEXT,
            depends_on  TEXT,
            PRIMARY KEY (run_id, step_id),
            FOREIGN KEY (run_id) REFERENCES runs(run_id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS run_results (
            run_id      TEXT NOT NULL,
            step_id     INTEGER NOT NULL,
            result      TEXT,
            status      TEXT,
            PRIMARY KEY (run_id, step_id),
            FOREIGN KEY (run_id) REFERENCES runs(run_id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS run_validations (
            run_id      TEXT PRIMARY KEY,
            passed      INTEGER NOT NULL,
            score       REAL NOT NULL,
            feedback    TEXT,
            FOREIGN KEY (run_id) REFERENCES runs(run_id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS run_messages (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id      TEXT NOT NULL,
            sender      TEXT NOT NULL,
            receiver    TEXT NOT NULL,
            kind        TEXT NOT NULL,
            content     TEXT NOT NULL,
            ts          TEXT NOT NULL,
            FOREIGN KEY (run_id) REFERENCES runs(run_id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS run_costs (
            id                              INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id                          TEXT NOT NULL,
            agent                           TEXT,
            input_tokens                    INTEGER DEFAULT 0,
            output_tokens                   INTEGER DEFAULT 0,
            cache_creation_input_tokens     INTEGER DEFAULT 0,
            cache_read_input_tokens         INTEGER DEFAULT 0,
            usd                             REAL DEFAULT 0,
            ts                              TEXT NOT NULL,
            FOREIGN KEY (run_id) REFERENCES runs(run_id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS run_tools_used (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id      TEXT NOT NULL,
            step_id     INTEGER,
            tool_name   TEXT NOT NULL,
            arguments   TEXT,
            output      TEXT,
            ok          INTEGER,
            error       TEXT,
            duration_ms REAL,
            ts          TEXT NOT NULL,
            FOREIGN KEY (run_id) REFERENCES runs(run_id) ON DELETE CASCADE
        );

        CREATE INDEX IF NOT EXISTS idx_runs_status ON runs(status);
        CREATE INDEX IF NOT EXISTS idx_runs_created_at ON runs(created_at);
        CREATE INDEX IF NOT EXISTS idx_messages_run_id ON run_messages(run_id);
        CREATE INDEX IF NOT EXISTS idx_costs_run_id ON run_costs(run_id);
        CREATE INDEX IF NOT EXISTS idx_tools_run_id ON run_tools_used(run_id);
        """
    )


# ---------------------------------------------------------------------------
# Public API — runs
# ---------------------------------------------------------------------------

def persist_run(state: RunState) -> None:
    """Upsert the full run state."""
    conn = get_conn()
    with _lock:
        conn.execute(
            """
            INSERT INTO runs (run_id, goal, mode, status, error, created_at, updated_at, state_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(run_id) DO UPDATE SET
                status      = excluded.status,
                error       = excluded.error,
                updated_at  = excluded.updated_at,
                state_json  = excluded.state_json
            """,
            (
                state.run_id,
                state.goal,
                state.mode,
                state.status,
                state.error,
                state.created_at.isoformat(),
                state.updated_at.isoformat(),
                state.model_dump_json(),
            ),
        )
        # mirror steps + results for ad-hoc querying
        for step in state.steps:
            conn.execute(
                """
                INSERT INTO run_steps (run_id, step_id, task, description, depends_on)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(run_id, step_id) DO UPDATE SET
                    task = excluded.task,
                    description = excluded.description,
                    depends_on = excluded.depends_on
                """,
                (
                    state.run_id,
                    step.id,
                    step.task,
                    step.description,
                    json.dumps(step.depends_on),
                ),
            )
        for r in state.results:
            conn.execute(
                """
                INSERT INTO run_results (run_id, step_id, result, status)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(run_id, step_id) DO UPDATE SET
                    result = excluded.result,
                    status = excluded.status
                """,
                (state.run_id, r.step_id, r.result, r.status),
            )
        if state.validation:
            conn.execute(
                """
                INSERT INTO run_validations (run_id, passed, score, feedback)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(run_id) DO UPDATE SET
                    passed = excluded.passed,
                    score = excluded.score,
                    feedback = excluded.feedback
                """,
                (
                    state.run_id,
                    int(state.validation.passed),
                    state.validation.score,
                    state.validation.feedback,
                ),
            )


def load_run(run_id: str) -> Optional[RunState]:
    conn = get_conn()
    row = conn.execute(
        "SELECT state_json FROM runs WHERE run_id = ?", (run_id,)
    ).fetchone()
    if not row:
        return None
    return RunState.model_validate_json(row["state_json"])


def list_runs(
    status: Optional[str] = None,
    since: Optional[str] = None,
    limit: int = 50,
    offset: int = 0,
) -> List[Dict[str, Any]]:
    conn = get_conn()
    q = "SELECT run_id, goal, mode, status, created_at, updated_at FROM runs WHERE 1=1"
    args: List[Any] = []
    if status:
        q += " AND status = ?"
        args.append(status)
    if since:
        q += " AND created_at >= ?"
        args.append(since)
    q += " ORDER BY created_at DESC LIMIT ? OFFSET ?"
    args.extend([limit, offset])
    return [dict(r) for r in conn.execute(q, args).fetchall()]


def delete_run(run_id: str) -> bool:
    conn = get_conn()
    with _lock:
        cur = conn.execute("DELETE FROM runs WHERE run_id = ?", (run_id,))
        return cur.rowcount > 0


# ---------------------------------------------------------------------------
# Public API — messages
# ---------------------------------------------------------------------------

def save_message(msg: AgentMessage) -> None:
    conn = get_conn()
    with _lock:
        conn.execute(
            """
            INSERT INTO run_messages (run_id, sender, receiver, kind, content, ts)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                msg.run_id,
                msg.sender,
                msg.receiver,
                msg.kind,
                json.dumps(msg.content, default=str),
                msg.timestamp.isoformat(),
            ),
        )


def get_run_messages(run_id: str) -> List[Dict[str, Any]]:
    conn = get_conn()
    rows = conn.execute(
        "SELECT sender, receiver, kind, content, ts FROM run_messages "
        "WHERE run_id = ? ORDER BY id ASC",
        (run_id,),
    ).fetchall()
    out: List[Dict[str, Any]] = []
    for r in rows:
        d = dict(r)
        try:
            d["content"] = json.loads(d["content"])
        except (TypeError, ValueError):
            pass
        out.append(d)
    return out


# ---------------------------------------------------------------------------
# Public API — costs
# ---------------------------------------------------------------------------

def save_cost(
    run_id: str,
    agent: str,
    input_tokens: int,
    output_tokens: int,
    cache_creation: int,
    cache_read: int,
    usd: float,
) -> None:
    conn = get_conn()
    with _lock:
        conn.execute(
            """
            INSERT INTO run_costs (
                run_id, agent, input_tokens, output_tokens,
                cache_creation_input_tokens, cache_read_input_tokens, usd, ts
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                agent,
                input_tokens,
                output_tokens,
                cache_creation,
                cache_read,
                usd,
                datetime.utcnow().isoformat(),
            ),
        )


def get_run_costs(run_id: str) -> CostBreakdown:
    conn = get_conn()
    rows = conn.execute(
        "SELECT agent, input_tokens, output_tokens, "
        "cache_creation_input_tokens, cache_read_input_tokens, usd "
        "FROM run_costs WHERE run_id = ?",
        (run_id,),
    ).fetchall()

    cb = CostBreakdown(run_id=run_id)
    for r in rows:
        cb.input_tokens += r["input_tokens"] or 0
        cb.output_tokens += r["output_tokens"] or 0
        cb.cache_creation_input_tokens += r["cache_creation_input_tokens"] or 0
        cb.cache_read_input_tokens += r["cache_read_input_tokens"] or 0
        cb.total_usd += r["usd"] or 0.0
        agent = r["agent"] or "unknown"
        cb.by_agent[agent] = cb.by_agent.get(agent, 0.0) + (r["usd"] or 0.0)
    return cb


# ---------------------------------------------------------------------------
# Public API — tool usage
# ---------------------------------------------------------------------------

def save_tool_use(
    run_id: str,
    step_id: Optional[int],
    call: ToolCall,
    result: ToolResult,
) -> None:
    conn = get_conn()
    with _lock:
        conn.execute(
            """
            INSERT INTO run_tools_used
                (run_id, step_id, tool_name, arguments, output, ok, error, duration_ms, ts)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                step_id,
                call.tool_name,
                json.dumps(call.arguments, default=str),
                json.dumps(result.output, default=str),
                int(result.ok),
                result.error,
                result.duration_ms,
                result.timestamp.isoformat(),
            ),
        )


def get_run_tool_uses(run_id: str) -> List[Dict[str, Any]]:
    conn = get_conn()
    rows = conn.execute(
        "SELECT step_id, tool_name, arguments, output, ok, error, duration_ms, ts "
        "FROM run_tools_used WHERE run_id = ? ORDER BY id ASC",
        (run_id,),
    ).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        for k in ("arguments", "output"):
            try:
                d[k] = json.loads(d[k]) if d[k] else None
            except (TypeError, ValueError):
                pass
        out.append(d)
    return out
