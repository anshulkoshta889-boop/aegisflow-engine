# AegisFlow

**Multi-Worker Autonomous AI & Risk Orchestration Engine**

A guardrail-first orchestration control plane: a swarm of self-healing workers streams signals into a **deterministic guardrail engine** that approves or rejects every event in milliseconds, while a **4-agent AI Council** audits the decision ledger and tunes per-agent risk weights inside hard, code-enforced bounds. Everything runs on **100% synthetic data** and comes with a live **Mission Control** dashboard, one `docker compose up`, and a full pytest suite.

> The AI is advisory. The guardrails are law: the council can only nudge risk multipliers between **0.25x and 1.25x**, and a scaled-up trade is re-capped by the same single-trade and portfolio limits the guardrail engine enforces.

---

## Mission Control (live dashboard)

Open **http://localhost:8000** after starting the server. It is pure HTML5 + Tailwind CDN + vanilla JS, with **no Node, no npm and no build step**.

| Area | What you see |
| --- | --- |
| Connection badge | `LIVE` / `RECONNECTING`, fed by `WS /ws/telemetry` every second, with automatic REST polling fallback and exponential-backoff reconnect |
| 4 KPI cards | Portfolio exposure vs the 3.0% cap, realized daily PnL, guardrail / circuit-breaker state (`ACTIVE` / `TRIPPED` / `GLOBAL PAUSE`), AI Council mode and risk multiplier (0.25x to 1.25x) |
| Demo bar | **Inject Oversized 5.0% Risk Trade** (watch it turn red), **Inject Valid 0.5% Trade** (green), **Run AI Council Audit Now** (debate transcript and live `weights.json`), **Global Pause / Resume**, **Release Breakers**, **Reset Demo** |
| Worker health grid | Status badge, uptime, processed and error counts, restarts, PID, heartbeat age, tuned weight, per-worker Pause and Chaos Crash buttons |
| Guardrail audit ledger | Real-time approved / rejected stream with exact `reason_code`, risk before and after, and latency in ms, filterable by verdict |

**60-second recruiter demo:** click *Inject Oversized 5.0% Risk Trade*, see the red rejection, click *Inject Valid 0.5% Trade*, see the green approval, click *Run AI Council Audit Now* and watch the weights move, then hit **Crash** on `execution_router` and watch it go `DEGRADED` and self-heal with exponential backoff.

For the most predictable demo, start without the random synthetic feed (`python run.py --no-feed`) so only your injected trades hit the ledger.

---

## Architecture

```mermaid
flowchart LR
    subgraph Clients
        UI["Mission Control UI<br/>GET /"]
        SW["Swagger<br/>/docs"]
        TG["Telegram ChatOps<br/>(optional)"]
    end

    subgraph API["FastAPI control plane"]
        REST["REST /api/v1/*"]
        WS["WebSocket<br/>/ws/telemetry"]
    end

    subgraph SUP["WorkerSupervisor"]
        FEED["market_feed<br/>synthetic signals"]
        Q[("event queue")]
        ROUTER["execution_router"]
        COUNCIL["council worker<br/>scheduled audits"]
        WD["watchdog<br/>heartbeats, restarts, drawdown"]
    end

    GR{{"Deterministic<br/>GuardrailEngine"}}
    DB[("SQLite ledger<br/>WAL mode")]
    WJ[("weights.json<br/>0.25x - 1.25x")]

    subgraph AI["AI Council (3-tier failover)"]
        T1["Tier 1: Gemini"]
        T2["Tier 2: OpenRouter"]
        T3["Tier 3: deterministic heuristic"]
    end

    UI --> REST
    UI <--> WS
    SW --> REST
    TG --> SUP
    REST --> SUP
    WS --> SUP
    FEED --> Q --> ROUTER --> GR
    GR -->|"approved / rejected + reason_code"| DB
    WJ -->|"scales approved risk, re-capped by guardrails"| ROUTER
    COUNCIL --> AI
    DB -->|"ledger snapshot"| AI
    AI -->|"clamped weights"| WJ
    WD -.->|"monitors and restarts"| FEED
    WD -.-> ROUTER
    WD -.-> COUNCIL
    WD -->|"drawdown breaker"| GR
```

## Key engineering highlights

- **Deterministic guardrails first.** Every event is judged by a pure rules engine (single-trade risk cap, portfolio exposure cap, correlation checks, circuit breakers, global and per-worker pause). Verdicts are reproducible, auditable and independent of any AI provider. An oversized 5.0% trade is rejected with `RISK_CAP_EXCEEDED`.
- **3-tier AI failover.** The AI Council tries Gemini, then OpenRouter, then a deterministic heuristic, so an audit always completes. With no API keys it runs the offline `simulated_council` debate. Output is always clamped to the 0.25x to 1.25x weight bounds.
- **PID-verified, self-healing workers.** Each worker thread reports a heartbeat with its PID, uptime and counters. A watchdog detects stalls, restarts dead threads, and enforces drawdown breakers. Crashes are isolated per worker and retried with exponential backoff (1s, 2s, 4s, 8s, 16s cap).
- **SQLite in WAL mode.** The ledger gives concurrent readers (API, UI, council) alongside the router's writer, with a complete audit trail of every approved and rejected event, reason code and latency.
- **Closed-loop risk tuning.** `weights.json` feeds back into the execution router, but a weight can never push a position past a guardrail limit.
- **Operator-grade controls.** Global and per-worker pause, breaker release, chaos fault injection, demo reset, live telemetry, and optional Telegram ChatOps.
- **Tested.** The suite covers the guardrail engine, workers, AI Council, API and the Milestone 3 dashboard, packaging and regression checks.

---

## Quickstart

### Option 1: Docker (one command)

```bash
mkdir -p aegisflow_data
docker compose up --build
```

Open **http://localhost:8000**. The ledger, config and `weights.json` persist in `./aegisflow_data`. On Linux, if the data folder is not writable, run `AEGISFLOW_UID=$(id -u) AEGISFLOW_GID=$(id -g) docker compose up --build`.

The image is `python:3.11-slim`, runs as a non-root user, and has a built-in `HEALTHCHECK` on `/health`.

### Option 2: Windows (PowerShell)

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python run.py
```

### Option 3: Linux / macOS

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python run.py
```

Then open **http://127.0.0.1:8000** (dashboard), **http://127.0.0.1:8000/docs** (Swagger) or `ws://127.0.0.1:8000/ws/telemetry` (telemetry).

### CLI flags

| Flag | Default | Purpose |
| --- | --- | --- |
| `--host` / `--port` | `127.0.0.1` / `8000` | Bind address and port |
| `--data-dir` | `aegisflow_data` | Ledger DB, config and weights JSON, PAUSE files |
| `--feed-interval` | `1.0` | Average seconds between synthetic events |
| `--seed` | none | RNG seed for a reproducible synthetic feed |
| `--no-feed` | off | Disable the synthetic feed (inject events manually) |
| `--fresh` | off | Wipe the ledger and seed the demo state on start |
| `--no-council` | off | Disable the periodic AI Council worker |
| `--council-interval` | `300` | Seconds between scheduled council audits |
| `--no-chatops` | off | Never start the Telegram bot |
| `--log-level` | `info` | `critical`, `error`, `warning`, `info` or `debug` |

To pass flags in Docker, override the command, for example `command: ["python", "run.py", "--host", "0.0.0.0", "--no-feed", "--fresh"]` in `docker-compose.yml`.

### Run the tests

```bash
pytest -q
```

---

## API reference

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/` | Mission Control dashboard (HTML) |
| `GET` | `/health` | Uptime, database status and journal mode, live worker count (`503` if the database is down) |
| `GET` | `/api/v1/workers` | Live status, uptime, processed and error counts for every worker |
| `GET` | `/api/v1/guardrails/status` | Portfolio exposure, daily PnL, active circuit breakers, config thresholds |
| `GET` | `/api/v1/audit` | Approved and rejected events with reason codes and latency. Query: `limit` (1-500), `offset`, `approved` |
| `POST` | `/api/v1/control/pause` | Pause everything (no body) or one worker (`{"worker": "agent_fx"}`) |
| `POST` | `/api/v1/control/resume` | Resume everything or one worker. Optional `{"clear_breakers": true}` |
| `POST` | `/api/v1/control/crash` | Chaos demo: crash one worker and watch it self-heal |
| `POST` | `/api/v1/control/reset-demo` | Wipe the ledger, release breakers, reset weights, optionally reseed (`{"seed": true}`) |
| `POST` | `/api/v1/events/inject` | Inject a custom event and get the guardrail decision back synchronously |
| `POST` | `/api/v1/council/run` | Run an AI Council audit now |
| `GET` | `/api/v1/council/history` | Recent council audits, newest first. Query: `limit` (1-200) |
| `GET` | `/api/v1/council/weights` | Live `weights.json` state, council mode and hard bounds |
| `WS` | `/ws/telemetry` | Worker heartbeats, guardrail state and new decisions every second |

Try it from a terminal:

```bash
curl -X POST http://localhost:8000/api/v1/events/inject \
  -H "Content-Type: application/json" \
  -d '{"asset_or_entity": "EURUSD", "side": "BUY", "proposed_risk_pct": 5.0}'
```

---

## Optional configuration (`.env`)

AegisFlow needs **no secrets** to run. Everything below is optional; copy `.env.example` to `.env` to enable it. Docker Compose picks up `.env` automatically.

| Variable | Effect |
| --- | --- |
| `GEMINI_API_KEY` | Enables Tier 1 of the AI Council (Gemini) |
| `OPENROUTER_API_KEY` | Enables Tier 2 of the AI Council (OpenRouter) |
| `TELEGRAM_BOT_TOKEN` + `TELEGRAM_CHAT_ID` | Enables the Telegram ChatOps bot (both required) |
| `AEGISFLOW_UID` / `AEGISFLOW_GID` | Docker only: run as your host user so `./aegisflow_data` stays writable on Linux |

With no keys, the council runs as `simulated_council` and ChatOps stays off. Never commit your real `.env`.

---

## Project layout

```
aegisflow/
  api.py            FastAPI REST + WebSocket + GET / (Mission Control)
  workers.py        Self-healing worker swarm and WorkerSupervisor
  ai_council.py     AI Council, 3-tier failover, weight store
  guardrails.py     Deterministic guardrail engine
  models.py         Pydantic models and config manager
  storage.py        SQLite (WAL) ledger
  chatops.py        Optional Telegram ChatOps
  static/index.html Mission Control UI (HTML + Tailwind CDN + vanilla JS)
run.py              CLI entrypoint
Dockerfile          python:3.11-slim, non-root, HEALTHCHECK
docker-compose.yml  One-command stack
tests/              pytest suite
```

> Tailwind is loaded from its CDN, so the dashboard's styling needs internet access in the browser. The API itself works fully offline.
