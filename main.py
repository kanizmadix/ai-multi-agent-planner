"""
FastAPI application for the Multi-Agent Task Planner.

Backwards-compatible: POST /run with just {"goal": "..."} still works (mode
defaults to "fast"). New endpoints expose the full enterprise pipeline.
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from pathlib import Path
from typing import Any, Optional

from fastapi import BackgroundTasks, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse

from agents import AGENT_DESCRIPTIONS
from cost_tracker import get_breakdown
from exceptions import RunNotFound, install_exception_handlers
from logger import bind_run_id, configure_logging, get_logger
from message_bus import history as msg_history
from models import RunRequest, RunResponse
from orchestrator import RUN_STORE, Orchestrator
from rate_limiter import RateLimiterMiddleware
from storage import delete_run, list_runs, load_run
from tools import list_tools

configure_logging()
log = get_logger(__name__)

app = FastAPI(title="Multi-Agent Task Planner", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(RateLimiterMiddleware)
install_exception_handlers(app)

_orchestrator = Orchestrator()
TEMPLATES_DIR = Path(__file__).parent / "templates"


# ---------------------------------------------------------------------------
# Request logging
# ---------------------------------------------------------------------------

@app.middleware("http")
async def log_requests(request: Request, call_next):
    started = time.perf_counter()
    response = await call_next(request)
    dur_ms = (time.perf_counter() - started) * 1000.0
    log.info(
        "http",
        extra={
            "method": request.method,
            "path": request.url.path,
            "status": response.status_code,
            "duration_ms": round(dur_ms, 2),
        },
    )
    return response


# ---------------------------------------------------------------------------
# Frontend
# ---------------------------------------------------------------------------

@app.get("/", response_class=HTMLResponse)
async def serve_ui() -> HTMLResponse:
    index = TEMPLATES_DIR / "index.html"
    if not index.exists():
        raise HTTPException(status_code=404, detail="index.html not found")
    return HTMLResponse(content=index.read_text(encoding="utf-8"))


@app.get("/health")
async def health() -> dict[str, Any]:
    return {"status": "ok", "version": app.version, "active_runs": len(RUN_STORE)}


# ---------------------------------------------------------------------------
# Run lifecycle
# ---------------------------------------------------------------------------

@app.post("/run", response_model=RunResponse)
async def start_run(
    request: RunRequest,
    background_tasks: BackgroundTasks,
) -> RunResponse:
    if not request.goal.strip():
        raise HTTPException(status_code=422, detail="goal must not be empty")

    run_id = _orchestrator.create_run(
        request.goal, mode=request.mode, tools_enabled=request.tools_enabled
    )
    background_tasks.add_task(_orchestrator.execute, run_id)
    bind_run_id(run_id)
    log.info("run started", extra={"run_id": run_id, "mode": request.mode})
    return RunResponse(run_id=run_id, status="started")


@app.get("/status/{run_id}")
async def stream_status(run_id: str) -> StreamingResponse:
    if run_id not in RUN_STORE and load_run(run_id) is None:
        raise RunNotFound(run_id)
    return StreamingResponse(
        _event_generator(run_id),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ---------------------------------------------------------------------------
# Run management
# ---------------------------------------------------------------------------

@app.get("/runs")
async def runs_index(
    status: Optional[str] = None,
    since: Optional[str] = None,
    limit: int = 50,
    offset: int = 0,
) -> list[dict[str, Any]]:
    return list_runs(status=status, since=since, limit=limit, offset=offset)


@app.get("/runs/{run_id}")
async def run_detail(run_id: str) -> dict[str, Any]:
    state = RUN_STORE.get(run_id) or load_run(run_id)
    if state is None:
        raise RunNotFound(run_id)
    return state.model_dump()


@app.delete("/runs/{run_id}")
async def remove_run(run_id: str) -> dict[str, Any]:
    RUN_STORE.pop(run_id, None)
    ok = delete_run(run_id)
    if not ok:
        raise RunNotFound(run_id)
    return {"deleted": run_id}


@app.get("/runs/{run_id}/messages")
async def run_messages(run_id: str) -> list[dict[str, Any]]:
    state = RUN_STORE.get(run_id) or load_run(run_id)
    if state is None:
        raise RunNotFound(run_id)
    return msg_history(run_id)


@app.get("/runs/{run_id}/cost")
async def run_cost(run_id: str) -> dict[str, Any]:
    state = RUN_STORE.get(run_id) or load_run(run_id)
    if state is None:
        raise RunNotFound(run_id)
    return get_breakdown(run_id).model_dump()


@app.post("/runs/{run_id}/cancel")
async def cancel_run(run_id: str) -> dict[str, Any]:
    if not _orchestrator.cancel(run_id):
        raise RunNotFound(run_id)
    return {"cancelled": run_id}


@app.post("/runs/{run_id}/replay")
async def replay_run(run_id: str, background_tasks: BackgroundTasks) -> RunResponse:
    new_id = _orchestrator.replay(run_id)
    if new_id is None:
        raise RunNotFound(run_id)
    background_tasks.add_task(_orchestrator.execute, new_id)
    return RunResponse(run_id=new_id, status="started")


# ---------------------------------------------------------------------------
# Discovery
# ---------------------------------------------------------------------------

@app.get("/tools")
async def tools_index() -> list[dict[str, Any]]:
    return [t.model_dump() for t in list_tools()]


@app.get("/agents")
async def agents_index() -> list[dict[str, str]]:
    return [{"name": k, "description": v} for k, v in AGENT_DESCRIPTIONS.items()]


# ---------------------------------------------------------------------------
# SSE generator
# ---------------------------------------------------------------------------

def _sse(event: str, data: object) -> str:
    payload = json.dumps(data, default=str)
    return f"event: {event}\ndata: {payload}\n\n"


async def _event_generator(run_id: str):
    POLL = 0.25
    TIMEOUT = 600

    last_status: str | None = None
    sent_steps_n = 0
    sent_result_ids: set[int] = set()
    sent_validation = False
    sent_research = False
    sent_critique = False
    sent_revision_v = 0
    sent_tool_idx = 0
    last_cost = -1.0
    elapsed = 0.0

    while elapsed < TIMEOUT:
        state = RUN_STORE.get(run_id) or load_run(run_id)
        if state is None:
            yield _sse("error", {"message": "run not found"})
            return

        if state.status != last_status:
            last_status = state.status
            yield _sse("status", {"run_id": run_id, "status": state.status, "goal": state.goal, "mode": state.mode})

        if not sent_research and state.research is not None:
            sent_research = True
            yield _sse("research_done", {"run_id": run_id, **state.research.model_dump()})

        if state.steps and sent_steps_n != len(state.steps):
            sent_steps_n = len(state.steps)
            yield _sse("steps", {"run_id": run_id, "steps": [s.model_dump() for s in state.steps]})

        if not sent_critique and state.critique is not None:
            sent_critique = True
            yield _sse("critique_done", {"run_id": run_id, **state.critique.model_dump()})

        if state.revision is not None and sent_revision_v == 0:
            sent_revision_v = 1
            yield _sse("revision_done", {"run_id": run_id, **state.revision.model_dump()})

        # Stream tool events
        while sent_tool_idx < len(state.tool_results):
            tr = state.tool_results[sent_tool_idx]
            tc = state.tool_calls[sent_tool_idx] if sent_tool_idx < len(state.tool_calls) else None
            yield _sse("tool_call", {
                "run_id": run_id,
                "tool": tr.tool_name,
                "args": tc.arguments if tc else None,
                "ok": tr.ok,
                "output": tr.output,
                "error": tr.error,
                "duration_ms": tr.duration_ms,
            })
            sent_tool_idx += 1

        for result in state.results:
            if result.step_id not in sent_result_ids:
                sent_result_ids.add(result.step_id)
                step_info = next((s for s in state.steps if s.id == result.step_id), None)
                yield _sse("step_result", {
                    "run_id": run_id,
                    "step_id": result.step_id,
                    "task": step_info.task if step_info else "",
                    "result": result.result,
                    "status": result.status,
                })

        if not sent_validation and state.validation is not None:
            sent_validation = True
            yield _sse("validation", {"run_id": run_id, **state.validation.model_dump()})

        # Cost updates
        try:
            cb = get_breakdown(run_id)
            if cb.total_usd != last_cost:
                last_cost = cb.total_usd
                yield _sse("cost_update", cb.model_dump())
        except Exception:  # noqa: BLE001
            pass

        if state.status == "done":
            yield _sse("done", {"run_id": run_id})
            return
        if state.status == "error":
            yield _sse("error", {"run_id": run_id, "message": state.error or "unknown error"})
            return
        if state.status == "cancelled":
            yield _sse("error", {"run_id": run_id, "message": "cancelled"})
            return

        await asyncio.sleep(POLL)
        elapsed += POLL

    yield _sse("error", {"run_id": run_id, "message": "timeout waiting for run to complete"})


# ---------------------------------------------------------------------------
# Dev entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import uvicorn

    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        raise SystemExit("ANTHROPIC_API_KEY environment variable is not set.")

    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
