# AI Multi-Agent Task Planner

Enter any goal → **3 AI agents** run in sequence → live progress streams to your browser via SSE. Each agent communicates through structured JSON. Powered by **Claude claude-sonnet-4-6**.

## Agents

| Agent | Role | Claude Calls |
|-------|------|-------------|
| **Planner** | Decomposes goal into 3–8 ordered steps | 1 |
| **Executor** | Executes each step, returns result + status | N (one per step) |
| **Validator** | Reviews all results, gives score + feedback | 1 |

## Features
- SSE live streaming — watch the pipeline run in real time
- Agents communicate exclusively via structured JSON (Pydantic models)
- Prompt caching on all agent system prompts
- Async orchestration via FastAPI background tasks
- Pass/fail validation with 0–100 quality score

## Project Structure
```
ai-multi-agent-planner/
├── main.py              # FastAPI — POST /run, GET /status/{run_id} (SSE)
├── orchestrator.py      # Orchestrator — sequences agents, manages RunState
├── models.py            # Pydantic models for inter-agent communication
├── requirements.txt
├── agents/
│   ├── __init__.py
│   ├── planner.py       # PlannerAgent — goal → JSON steps
│   ├── executor.py      # ExecutorAgent — executes each step
│   └── validator.py     # ValidatorAgent — reviews all results
└── templates/
    └── index.html       # Dark live-streaming UI with agent timeline
```

## Setup & Run
```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY=sk-ant-...
uvicorn main:app --reload --port 8000
# Open http://localhost:8000
```

## API
| Method | Endpoint | Body | Returns |
|--------|----------|------|---------|
| GET | `/` | — | HTML UI |
| POST | `/run` | `{goal: string}` | `{run_id, status: "started"}` |
| GET | `/status/{run_id}` | — | SSE stream |

## SSE Events
```
event: status      → {run_id, status, goal}
event: steps       → {run_id, steps: [{id, task, description}]}
event: step_result → {run_id, step_id, task, result, status}
event: validation  → {run_id, passed, score, feedback, issues}
event: done        → {run_id}
event: error       → {run_id, message}
```

## Agent Pipeline
```
POST /run (goal)
  → Orchestrator.create_run() → run_id
  → background: Orchestrator.execute(run_id)
       PlannerAgent   → steps JSON
       ExecutorAgent  × N → results JSON
       ValidatorAgent → validation JSON
  
GET /status/{run_id}   (SSE)
  → polls RUN_STORE every 250ms
  → emits events as state changes
  → terminates on done/error or 5-min timeout
```

## Tech Stack
- **Backend:** FastAPI + Python 3.11+ (async, SSE)
- **AI:** Anthropic Claude claude-sonnet-4-6 with prompt caching
- **Validation:** Pydantic v2
- **Frontend:** Vanilla HTML/CSS/JS with EventSource API
