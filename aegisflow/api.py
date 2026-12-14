"""FastAPI REST + WebSocket control plane for AegisFlow (plus the Milestone 3 Mission Control UI at ``GET /``)."""

import asyncio
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import APIRouter, FastAPI, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

from aegisflow import __version__
from aegisflow.ai_council import AICouncil, WEIGHT_MAX, WEIGHT_MIN
from aegisflow.chatops import start_chatops_if_configured
from aegisflow.models import NAME_PATTERN, Side, TaskEvent
from aegisflow.workers import SupervisorSettings, WorkerSupervisor

logger = logging.getLogger("aegisflow.api")

STATIC_DIR = Path(__file__).resolve().parent / "static"
DASHBOARD_FILE = STATIC_DIR / "index.html"

router = APIRouter()


# --------------------------------------------------------------------------- schemas
class PauseRequest(BaseModel):
    """Pause everything (worker omitted/null) or a single worker/agent by name."""

    worker: str | None = Field(default=None, pattern=NAME_PATTERN, examples=["agent_fx"])
    reason: str = Field(default="manual", max_length=200)


class ResumeRequest(BaseModel):
    """Resume everything (worker omitted/null) or one worker; optionally release breakers."""

    worker: str | None = Field(default=None, pattern=NAME_PATTERN, examples=["agent_fx"])
    clear_breakers: bool = False


class InjectEventRequest(BaseModel):
    """A custom test event. Try an oversized 5.0% risk, or a correlated pair."""

    source_worker: str = Field(default="manual_injector", pattern=NAME_PATTERN)
    asset_or_entity: str = Field(pattern=r"^[A-Za-z0-9_.\-/]{1,32}$", examples=["EURUSD"])
    side: Side = Side.BUY
    proposed_risk_pct: float = Field(ge=0.0, le=100.0, allow_inf_nan=False, examples=[5.0])
    confidence_score: float = Field(default=0.9, ge=0.0, le=1.0, allow_inf_nan=False)
    latency_ms: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)


class CrashRequest(BaseModel):
    """Chaos demo: make a worker crash once and watch it self-heal with backoff."""

    worker: str = Field(pattern=NAME_PATTERN, examples=["execution_router"])
    message: str = Field(default="chaos: injected fault", max_length=200)


class ResetRequest(BaseModel):
    seed: bool = True


def _supervisor(source: Request | WebSocket) -> WorkerSupervisor:
    return source.app.state.supervisor


# ------------------------------------------------------------- Mission Control UI (Milestone 3)
@router.get("/", response_class=HTMLResponse, include_in_schema=False)
def mission_control() -> HTMLResponse:
    """Serve the single-file Mission Control dashboard (HTML5 + Tailwind CDN + vanilla JS, no build step)."""
    try:
        html = DASHBOARD_FILE.read_text(encoding="utf-8")
    except OSError as exc:
        logger.error("Mission Control UI missing at %s: %s", DASHBOARD_FILE, exc)
        raise HTTPException(status_code=404, detail="Mission Control UI not found (aegisflow/static/index.html)") from exc
    return HTMLResponse(html, headers={"Cache-Control": "no-store"})


# -------------------------------------------------------------------------- endpoints
@router.get("/health", tags=["system"])
def health(request: Request) -> JSONResponse:
    """System uptime, database status and number of live workers."""
    supervisor = _supervisor(request)
    db: dict[str, Any]
    try:
        db = {
            "status": "ok" if supervisor.ledger.ping() else "error",
            "journal_mode": supervisor.ledger.journal_mode(),
            "audit_rows": supervisor.ledger.count_audit(),
        }
    except Exception as exc:  # noqa: BLE001
        db = {"status": "error", "detail": f"{type(exc).__name__}: {exc}"}
    workers = supervisor.workers()
    alive = sum(1 for worker in workers if worker.is_alive())
    healthy = db["status"] == "ok" and alive == len(workers)
    body = {
        "status": "ok" if healthy else "degraded",
        "version": __version__,
        "uptime_sec": supervisor.uptime_sec(),
        "database": db,
        "active_workers": alive,
        "total_workers": len(workers),
        "global_pause": supervisor.config.get().global_pause,
    }
    return JSONResponse(body, status_code=200 if db["status"] == "ok" else 503)


@router.get("/api/v1/workers", tags=["workers"])
def list_workers(request: Request) -> dict[str, Any]:
    """Live status, uptime, processed and error counts for every worker."""
    views = _supervisor(request).worker_views()
    return {"count": len(views), "workers": views}


@router.get("/api/v1/guardrails/status", tags=["guardrails"])
def guardrails_status(request: Request) -> dict[str, Any]:
    """Portfolio exposure, daily PnL, active circuit breakers and config thresholds."""
    return _supervisor(request).engine.status()


@router.get("/api/v1/audit", tags=["audit"])
def audit(
    request: Request,
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
    approved: bool | None = Query(None, description="Filter by verdict"),
) -> dict[str, Any]:
    """Recent approved and rejected events with exact reason codes and latency (ms)."""
    ledger = _supervisor(request).ledger
    items = ledger.query_audit(limit=limit, offset=offset, approved=approved)
    return {
        "count": len(items),
        "limit": limit,
        "offset": offset,
        "total": ledger.count_audit(approved),
        "items": items,
    }


@router.post("/api/v1/control/pause", tags=["control"])
def pause(request: Request, body: PauseRequest | None = None) -> dict[str, Any]:
    """Pause the whole system (no body) or one worker/agent (``worker`` set)."""
    supervisor = _supervisor(request)
    body = body or PauseRequest()
    if body.worker is None:
        supervisor.set_global_pause(True)
        scope = "global"
    else:
        supervisor.pause_worker(body.worker, reason=body.reason)
        scope = "worker"
    return {
        "scope": scope,
        "worker": body.worker,
        "global_pause": supervisor.config.get().global_pause,
        "paused_workers": supervisor.engine.paused_workers(),
    }


@router.post("/api/v1/control/resume", tags=["control"])
def resume(request: Request, body: ResumeRequest | None = None) -> dict[str, Any]:
    """Resume the whole system (no body) or one worker/agent; can also release breakers."""
    supervisor = _supervisor(request)
    body = body or ResumeRequest()
    if body.worker is None:
        supervisor.set_global_pause(False)
        scope = "global"
    else:
        supervisor.resume_worker(body.worker)
        scope = "worker"
    cleared = supervisor.engine.clear_breakers() if body.clear_breakers else 0
    return {
        "scope": scope,
        "worker": body.worker,
        "global_pause": supervisor.config.get().global_pause,
        "paused_workers": supervisor.engine.paused_workers(),
        "breakers_cleared": cleared,
    }


@router.post("/api/v1/control/crash", tags=["control"])
def crash_worker(request: Request, body: CrashRequest) -> dict[str, Any]:
    """Chaos demo: crash one worker on purpose and watch it recover."""
    worker = _supervisor(request).get_worker(body.worker)
    if worker is None:
        raise HTTPException(status_code=404, detail=f"Unknown worker '{body.worker}'")
    worker.inject_fault(body.message)
    return {"worker": body.worker, "fault_injected": True}


@router.post("/api/v1/control/reset-demo", tags=["control"])
def reset_demo(request: Request, body: ResetRequest | None = None) -> dict[str, Any]:
    """Wipe the ledger, release breakers and (optionally) reseed the demo story."""
    supervisor = _supervisor(request)
    body = body or ResetRequest()
    supervisor.reset_demo(seed=body.seed)
    return {"reset": True, "seeded": body.seed, "guardrails": supervisor.engine.status()}


@router.post("/api/v1/events/inject", tags=["events"])
def inject_event(request: Request, body: InjectEventRequest) -> dict[str, Any]:
    """Inject a custom event and watch the guardrail engine judge it live."""
    event = TaskEvent(
        source_worker=body.source_worker,
        asset_or_entity=body.asset_or_entity,
        side=body.side,
        proposed_risk_pct=body.proposed_risk_pct,
        confidence_score=body.confidence_score,
        latency_ms=body.latency_ms,
    )
    decision = _supervisor(request).process_event(event)
    return {"event": event.model_dump(mode="json"), "decision": decision.model_dump(mode="json")}


# ----------------------------------------------------------------- AI Council (Milestone 2)
@router.post("/api/v1/council/run", tags=["council"])
def council_run(request: Request) -> dict[str, Any]:
    """Run an AI Council audit now: snapshot the ledger, deliberate, clamp and update weights.json."""
    return _supervisor(request).council_service.run_audit(trigger="api")


@router.get("/api/v1/council/history", tags=["council"])
def council_history(request: Request, limit: int = Query(20, ge=1, le=200)) -> dict[str, Any]:
    """Recent council audits (newest first): verdict, provider tier used, weight changes and latency."""
    supervisor = _supervisor(request)
    items = supervisor.council_service.history(limit=limit)
    return {"count": len(items), "limit": limit, "mode": supervisor.council.mode, "items": items}


@router.get("/api/v1/council/weights", tags=["council"])
def council_weights(request: Request) -> dict[str, Any]:
    """The live weights.json state the ExecutionRouter scales approved risk by (hard bounds 0.25x-1.25x)."""
    supervisor = _supervisor(request)
    body = supervisor.weights.snapshot()
    body["mode"] = supervisor.council.mode
    body["bounds"] = {"min": WEIGHT_MIN, "max": WEIGHT_MAX}
    return body


@router.websocket("/ws/telemetry")
async def telemetry(websocket: WebSocket) -> None:
    """Broadcast worker heartbeats and new guardrail decisions every second."""
    await websocket.accept()
    supervisor = _supervisor(websocket)
    interval = websocket.app.state.settings.telemetry_interval_sec
    cursor: int | None = None
    try:
        while True:
            payload, cursor = await asyncio.to_thread(supervisor.telemetry_snapshot, cursor)
            await websocket.send_json(payload)
            await asyncio.sleep(interval)
    except (WebSocketDisconnect, RuntimeError):
        logger.debug("Telemetry client disconnected")


# ------------------------------------------------------------------------ app factory
def create_app(settings: SupervisorSettings | None = None, council: AICouncil | None = None) -> FastAPI:
    """Build the FastAPI app. The supervisor (and optional Telegram ChatOps) start/stop with the lifespan.

    ``council`` lets callers inject a pre-built AICouncil (tests, custom providers); by default
    it is built from ``GEMINI_API_KEY`` / ``OPENROUTER_API_KEY`` (none set -> simulated_council).
    """
    resolved = settings or SupervisorSettings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        supervisor = WorkerSupervisor(resolved, council=council)
        supervisor.start()
        app.state.supervisor = supervisor
        app.state.chatops = None
        if resolved.chatops_enabled:
            try:
                app.state.chatops = start_chatops_if_configured(supervisor)
            except Exception:  # noqa: BLE001 - ChatOps is optional and must never block startup
                logger.exception("ChatOps failed to start; continuing without it")
        logger.info("AegisFlow started: %d workers", len(supervisor.workers()))
        try:
            yield
        finally:
            if app.state.chatops is not None:
                await asyncio.to_thread(app.state.chatops.stop)
            await asyncio.to_thread(supervisor.stop)
            supervisor.close()
            logger.info("AegisFlow stopped cleanly")

    app = FastAPI(
        title="AegisFlow - Multi-Worker Autonomous AI & Risk Orchestration Engine",
        version=__version__,
        description=(
            "Guardrail-first orchestration control plane running on 100% synthetic data. "
            "Try `POST /api/v1/events/inject` with a 5.0% risk event, or a correlated pair, "
            "and watch the deterministic guardrail engine block it live. "
            "Milestone 2 adds the AI Council: `POST /api/v1/council/run` audits recent decisions and "
            "tunes per-worker risk weights (hard bounds 0.25x-1.25x). "
            "Milestone 3 adds the live Mission Control dashboard at `GET /`."
        ),
        lifespan=lifespan,
    )
    app.state.settings = resolved
    app.include_router(router)
    return app


app = create_app()
