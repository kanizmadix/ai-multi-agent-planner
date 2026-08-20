# AI Multi-Agent Task Planner

Enterprise-grade multi-agent system for goal decomposition, parallel execution, validation and replay — powered by **Claude Sonnet 4.6** with prompt caching, tool use, retries and cost tracking.

## Architecture

```
                ┌──────────────┐
   user goal →  │  Researcher  │ ── tools: web_fetch, calculator, current_time
                └──────┬───────┘
                       ▼
                ┌──────────────┐         ┌──────────────┐
                │   Planner    │ ──────▶ │    Critic    │
                └──────┬───────┘   plan  └──────┬───────┘
                       │                          │ score < 7
                       │                          ▼
                       │                  ┌──────────────┐
                       │     ◀────────────│   Reviser    │
                       │   revised plan   └──────────────┘
                       ▼
                ┌──────────────────────────────┐
                │  Parallel DAG Executor       │ ── tools: web_fetch, calculator,
                │  (asyncio.gather + retries)  │           file_*, list_dir,
                └──────┬───────────────────────┘           current_time, python_eval
                       ▼
                ┌──────────────┐    fail    ┌──────────────┐
                │  Validator   │ ─────────▶ │   Reviser    │ → re-run executor
                └──────┬───────┘            └──────────────┘
                       │ pass
                       ▼
                     done
```

## Modes

| Mode  | Pipeline                                                                                  |
|-------|--------------------------------------------------------------------------------------------|
| fast  | Planner → Executor (sequential) → Validator. Backwards-compatible with the original demo. |
| full  | Researcher → Planner → Critic [→ Reviser] → Parallel Executor → Validator [→ Reviser]     |

Toggle the mode in the UI or via `POST /run {"mode": "full"}`.

## Agents

- **Researcher** — uses `web_fetch` (and friends) to gather facts before planning.
- **Planner** — produces a 3-8 step DAG with `depends_on` edges.
- **Critic** — scores the plan 0-10 and triggers revision when score < 7.
- **Reviser** — rewrites plans from critic or validator feedback.
- **Executor** — runs each step; can call any tool from the registry mid-step.
- **Validator** — final QA over the combined results.

## Tools

| Name           | Description                                                       |
|----------------|-------------------------------------------------------------------|
| `web_fetch`    | HTTP GET, strips HTML to clean text via BeautifulSoup.            |
| `calculator`   | Safe math evaluation via Python `ast`.                            |
| `file_read`    | Read text files inside the sandboxed `WORKSPACE_DIR`.             |
| `file_write`   | Write text files inside the sandboxed `WORKSPACE_DIR`.            |
| `list_dir`     | List a directory inside the sandbox.                              |
| `current_time` | Return the current UTC timestamp (ISO-8601).                      |
| `python_eval`  | Run a short Python snippet in an isolated subprocess with timeout.|

## Endpoints

| Method | Path                       | Purpose                                       |
|--------|----------------------------|-----------------------------------------------|
| GET    | `/`                        | Single-page UI                                |
| GET    | `/health`                  | Health probe                                  |
| POST   | `/run`                     | Start a run (`goal`, `mode`, `tools_enabled`) |
| GET    | `/status/{run_id}`         | SSE stream of run events                      |
| GET    | `/runs`                    | List runs (filterable)                        |
| GET    | `/runs/{id}`               | Run detail                                    |
| DELETE | `/runs/{id}`               | Delete a run                                  |
| GET    | `/runs/{id}/messages`      | Full agent conversation                       |
| GET    | `/runs/{id}/cost`          | Cost breakdown                                |
| POST   | `/runs/{id}/cancel`        | Cancel an in-flight run                       |
| POST   | `/runs/{id}/replay`        | Replay (new run_id, same goal)                |
| GET    | `/tools`                   | List available tools                          |
| GET    | `/agents`                  | List available agents + descriptions          |

### SSE events

`status`, `research_done`, `steps`, `critique_done`, `revision_done`, `step_result`, `tool_call`, `validation`, `cost_update`, `done`, `error`.

## Persistence

SQLite-backed by default (`DATABASE_URL=sqlite:///./planner.db`). Tables:

- `runs`, `run_steps`, `run_results`, `run_validations`
- `run_messages` — full agent conversation log
- `run_costs` — per-call usage and dollar amounts
- `run_tools_used` — every tool invocation

## Cost tracking

Sonnet 4.6 pricing constants in `cost_tracker.py`. Each Claude call records
`input_tokens`, `output_tokens`, `cache_creation_input_tokens` and
`cache_read_input_tokens`. The orchestrator aborts if `COST_BUDGET_USD` is
exceeded mid-run.

## Setup

```bash
cp .env.example .env
# add your ANTHROPIC_API_KEY
make install
make run
```

Or with Docker:

```bash
docker compose up --build
```

## Tests

```bash
make test
```

27+ tests cover tools, storage, parallel DAG, cost tracker and retry.

## Project layout

```
agents/         planner, executor, validator, researcher, critic, reviser
prompts/        per-agent system prompt .txt files
tests/          pytest suite
templates/      dark-theme single-page UI
config.py       pydantic-settings configuration
logger.py       JSON logging with run_id correlation
storage.py      SQLite persistence
tools.py        tool registry
parallel.py     DAG executor
retry.py        exponential backoff
cost_tracker.py token counting + USD
memory.py       inter-agent scratchpad
message_bus.py  agent conversation log
exceptions.py   domain errors + FastAPI handlers
rate_limiter.py per-IP rate limiter middleware
orchestrator.py end-to-end pipeline (fast + full modes)
main.py         FastAPI application
```

## Live Project Guide

Explore the agent pipeline, DAG execution model, tools, endpoints, cost controls and verified local setup steps at **https://kanizmadix.github.io/ai-multi-agent-planner/**.

The hosted page is a static project overview. To execute agent runs, clone this repository and run the FastAPI application with your own `ANTHROPIC_API_KEY`; no private key is embedded in the hosted page.