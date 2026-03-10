"""
FastAPI application for the Multi-Agent Task Planner.

Endpoints
---------
GET  /                  — Serves the frontend UI (templates/index.html)
POST /run               — Starts a new planning run; returns run_id immediately
GET  /status/{run_id}   — SSE stream; pushes progress events until done/error
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from pathlib import Path

from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse

from models import RunRequest, RunResponse
from orchestrator import RUN_STORE, Orchestrator

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# App & orchestrator
# ---------------------------------------------------------------------------
app = FastAPI(title="Multi-Agent Task Planner", version="1.0.0")
_orchestrator = Orchestrator()

TEMPLATES_DIR = Path(__file__).parent / "templates"


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/", response_class=HTMLResponse)
async def serve_ui() -> HTMLResponse:
    """Serve the single-page frontend."""
    index = TEMPLATES_DIR / "index.html"
    if not index.exists():
        raise HTTPException(status_code=404, detail="index.html not found")
    return HTMLResponse(content=index.read_text(encoding="utf-8"))


@app.post("/run", response_model=RunResponse)
async def start_run(
    request: RunRequest,
    background_tasks: BackgroundTasks,
) -> RunResponse:
    """
    Accept a goal, create a run, launch orchestration in the background,
    and return the run_id immediately so the client can open the SSE stream.
    """
    if not request.goal.strip():
        raise HTTPException(status_code=422, detail="goal must not be empty")

    run_id = _orchestrator.create_run(request.goal)
    background_tasks.add_task(_orchestrator.execute, run_id)

    logger.info("POST /run — created run %s for goal=%r", run_id, request.goal)
    return RunResponse(run_id=run_id, status="started")


@app.get("/status/{run_id}")
async def stream_status(run_id: str) -> StreamingResponse:
    """
    SSE endpoint.  Polls the in-memory run state and emits events:

    event: status        — whenever run status changes
    event: steps         — once the plan is ready
    event: step_result   — after each step finishes
    event: validation    — once the validator finishes
    event: done          — terminal success event
    event: error         — terminal failure event
    """
    if run_id not in RUN_STORE:
        raise HTTPException(status_code=404, detail="run_id not found")

    return StreamingResponse(
        _event_generator(run_id),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",   # disable nginx buffering
        },
    )


# ---------------------------------------------------------------------------
# SSE generator
# ---------------------------------------------------------------------------

def _sse(event: str, data: object) -> str:
    """Format a single SSE message."""
    payload = json.dumps(data, default=str)
    return f"event: {event}\ndata: {payload}\n\n"


async def _event_generator(run_id: str):
    """
    Yield SSE messages as the run progresses.

    We track which information has already been sent so we only push deltas.
    Polling interval is 250 ms; we give up after 5 minutes without a
    terminal state (safety valve).
    """
    POLL_INTERVAL = 0.25   # seconds
    TIMEOUT = 300          # seconds

    last_status: str | None = None
    sent_steps = False
    sent_result_ids: set[int] = set()
    sent_validation = False

    elapsed = 0.0

    while elapsed < TIMEOUT:
        state = RUN_STORE.get(run_id)
        if state is None:
            yield _sse("error", {"message": "run not found"})
            return

        # ---- status change -----------------------------------------------
        if state.status != last_status:
            last_status = state.status
            yield _sse(
                "status",
                {
                    "run_id": run_id,
                    "status": state.status,
                    "goal": state.goal,
                },
            )

        # ---- plan ready ------------------------------------------------------
        if not sent_steps and state.steps:
            sent_steps = True
            yield _sse(
                "steps",
                {
                    "run_id": run_id,
                    "steps": [s.model_dump() for s in state.steps],
                },
            )

        # ---- new step results ------------------------------------------------
        for result in state.results:
            if result.step_id not in sent_result_ids:
                sent_result_ids.add(result.step_id)
                # Find the matching step to include the task name
                step_info = next(
                    (s for s in state.steps if s.id == result.step_id), None
                )
                yield _sse(
                    "step_result",
                    {
                        "run_id": run_id,
                        "step_id": result.step_id,
                        "task": step_info.task if step_info else "",
                        "result": result.result,
                        "status": result.status,
                    },
                )

        # ---- validation ready ------------------------------------------------
        if not sent_validation and state.validation is not None:
            sent_validation = True
            yield _sse(
                "validation",
                {
                    "run_id": run_id,
                    **state.validation.model_dump(),
                },
            )

        # ---- terminal states ------------------------------------------------
        if state.status == "done":
            yield _sse("done", {"run_id": run_id})
            return

        if state.status == "error":
            yield _sse("error", {"run_id": run_id, "message": state.error or "unknown error"})
            return

        await asyncio.sleep(POLL_INTERVAL)
        elapsed += POLL_INTERVAL

    # Safety valve — should never reach here in normal operation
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
