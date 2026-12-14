"""Multi-worker swarm and self-healing supervisor for AegisFlow.

* ``BaseWorker``  - thread worker with graceful shutdown, exponential-backoff crash
  recovery, heartbeat reporting and per-worker exception isolation.
* ``MarketFeedWorker`` / ``ExecutionRouterWorker`` / ``WatchdogWorker`` - the swarm.
* ``CouncilWorker`` (Milestone 2, opt-in) - periodic AI Council self-tuning audits.
* ``WorkerSupervisor`` - owns config, ledger, guardrails, queue, weights and all workers.
"""

from __future__ import annotations

import logging
import math
import os
import queue
import random
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from aegisflow.ai_council import AICouncil, CouncilService, WeightStore
from aegisflow.guardrails import GuardrailEngine, pause_file_path
from aegisflow.models import (
    ConfigManager,
    GuardrailDecision,
    Side,
    SystemConfig,
    TaskEvent,
    WorkerHeartbeat,
    WorkerStatus,
    utc_now,
)
from aegisflow.storage import Ledger

logger = logging.getLogger("aegisflow.workers")


def backoff_delay(attempt: int, base: float = 1.0, cap: float = 16.0) -> float:
    """Exponential backoff: base * 2**attempt, capped (defaults: 1s, 2s, 4s, 8s, 16s, 16s...)."""
    return min(cap, base * (2 ** max(0, attempt)))


# =============================================================================
# Base worker
# =============================================================================
class BaseWorker(ABC):
    """Abstract thread worker. Subclasses implement ``tick``.

    ``tick`` is called repeatedly. An exception escaping ``tick`` is treated as a
    crash: it is recorded, the worker enters DEGRADED, waits an exponentially
    growing delay (interruptible by shutdown) and resumes. Other workers and the
    orchestrator are never affected.
    """

    def __init__(
        self,
        name: str,
        *,
        stop_event: threading.Event,
        pause_dir: str | Path,
        base_backoff_sec: float = 1.0,
        max_backoff_sec: float = 16.0,
        healthy_reset_sec: float = 30.0,
    ) -> None:
        self.name = name
        self.stop_event = stop_event
        self.pause_dir = Path(pause_dir)
        self._base_backoff = base_backoff_sec
        self._max_backoff = max_backoff_sec
        self._healthy_reset = healthy_reset_sec

        self._state_lock = threading.Lock()
        self._status = WorkerStatus.STOPPED
        self._processed = 0
        self._errors = 0
        self._restarts = 0
        self._last_error: str | None = None
        self._started_mono: float | None = None
        self._last_beat_mono = time.monotonic()
        self._last_beat_utc = utc_now()
        self._fault: str | None = None
        self.backoff_history: list[float] = []
        self._thread: threading.Thread | None = None

    # ---------------------------------------------------------------- subclass API
    @abstractmethod
    def tick(self) -> None:
        """One unit of work. Must return reasonably quickly (< a few seconds)."""

    def on_start(self) -> None:
        """Hook run at the start of every (re)start of the run loop."""

    def on_stop(self) -> None:
        """Hook run once when the thread exits."""

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        with self._state_lock:
            self._started_mono = time.monotonic()
            self._last_beat_mono = time.monotonic()
        self._thread = threading.Thread(target=self._thread_main, name=f"aegisflow-{self.name}", daemon=True)
        self._thread.start()

    def restart(self) -> bool:
        """Relaunch a dead thread (used by the watchdog). False if not applicable."""
        if self._thread is None or self._thread.is_alive() or self.stop_event.is_set():
            return False
        with self._state_lock:
            self._restarts += 1
        logger.warning("Restarting dead worker thread: %s", self.name)
        self.start()
        return True

    def join(self, timeout: float | None = None) -> None:
        if self._thread is not None:
            self._thread.join(timeout)

    def is_alive(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    # ----------------------------------------------------------------- thread body
    def _thread_main(self) -> None:
        attempt = 0
        try:
            while not self.stop_event.is_set():
                run_started = time.monotonic()
                try:
                    self._set_status(WorkerStatus.RUNNING)
                    self.on_start()
                    self._run_loop()
                    break  # clean exit: stop requested
                except Exception as exc:  # noqa: BLE001 - isolation boundary
                    if time.monotonic() - run_started >= self._healthy_reset:
                        attempt = 0
                    delay = backoff_delay(attempt, self._base_backoff, self._max_backoff)
                    attempt += 1
                    self._record_crash(exc, delay)
                    if self.stop_event.wait(delay):
                        break
        finally:
            try:
                self.on_stop()
            except Exception:  # noqa: BLE001
                logger.exception("on_stop failed for worker %s", self.name)
            self._set_status(WorkerStatus.STOPPED)
            self._beat()

    def _run_loop(self) -> None:
        while not self.stop_event.is_set():
            self._beat()
            if self.is_paused():
                self._set_status(WorkerStatus.PAUSED)
                self.stop_event.wait(0.1)
                continue
            if self._current_status() is not WorkerStatus.RUNNING:
                self._set_status(WorkerStatus.RUNNING)
            fault = self._take_fault()
            if fault is not None:
                raise RuntimeError(fault)
            self.tick()

    def _record_crash(self, exc: Exception, delay: float) -> None:
        with self._state_lock:
            self._errors += 1
            self._last_error = f"{type(exc).__name__}: {exc}"
            self._status = WorkerStatus.DEGRADED
            self.backoff_history.append(delay)
            del self.backoff_history[:-50]
        self._beat()
        logger.warning("Worker %s crashed (%s); restarting in %.2fs", self.name, exc, delay, exc_info=exc)

    # ----------------------------------------------------------------- state helpers
    def _set_status(self, status: WorkerStatus) -> None:
        with self._state_lock:
            self._status = status

    def _current_status(self) -> WorkerStatus:
        with self._state_lock:
            return self._status

    def _beat(self) -> None:
        with self._state_lock:
            self._last_beat_mono = time.monotonic()
            self._last_beat_utc = utc_now()

    def mark_processed(self, count: int = 1) -> None:
        with self._state_lock:
            self._processed += count

    def mark_error(self, message: str | None = None) -> None:
        with self._state_lock:
            self._errors += 1
            if message:
                self._last_error = message

    def mark_degraded(self, reason: str) -> None:
        """Flag the worker as DEGRADED (used by the watchdog for stalls)."""
        with self._state_lock:
            self._status = WorkerStatus.DEGRADED
            self._last_error = reason

    def inject_fault(self, message: str = "injected fault") -> None:
        """Make the next loop iteration crash (chaos / self-healing demo)."""
        with self._state_lock:
            self._fault = message

    def _take_fault(self) -> str | None:
        with self._state_lock:
            fault, self._fault = self._fault, None
            return fault

    def is_paused(self) -> bool:
        return pause_file_path(self.pause_dir, self.name).exists()

    def seconds_since_beat(self) -> float:
        with self._state_lock:
            return time.monotonic() - self._last_beat_mono

    def interruptible_sleep(self, seconds: float) -> bool:
        """Sleep up to ``seconds`` while beating; returns True if shutdown was requested."""
        deadline = time.monotonic() + seconds
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return self.stop_event.is_set()
            if self.stop_event.wait(min(remaining, 0.5)):
                return True
            self._beat()

    # --------------------------------------------------------------------- reports
    def heartbeat(self) -> WorkerHeartbeat:
        with self._state_lock:
            uptime = 0.0
            if self._started_mono is not None and self._status is not WorkerStatus.STOPPED:
                uptime = time.monotonic() - self._started_mono
            return WorkerHeartbeat(
                worker_name=self.name,
                status=self._status,
                pid=os.getpid(),
                uptime_sec=round(uptime, 3),
                processed_count=self._processed,
                error_count=self._errors,
                last_heartbeat_utc=self._last_beat_utc,
            )

    def details(self) -> dict[str, Any]:
        with self._state_lock:
            last_error = self._last_error
            restarts = self._restarts
            backoffs = list(self.backoff_history[-5:])
        return {
            "thread_alive": self.is_alive(),
            "paused": self.is_paused(),
            "restarts": restarts,
            "last_error": last_error,
            "recent_backoffs_sec": backoffs,
            "seconds_since_heartbeat": round(self.seconds_since_beat(), 3),
        }


# =============================================================================
# Concrete workers
# =============================================================================
class MarketFeedWorker(BaseWorker):
    """Streams synthetic multi-asset signal events into the internal queue."""

    AGENTS: tuple[str, ...] = ("agent_fx", "agent_index", "agent_metals", "agent_crypto")
    ASSETS: tuple[str, ...] = (
        "EURUSD", "GBPUSD", "USDJPY",
        "USTEC", "US30", "US500",
        "XAUUSD", "XAGUSD",
        "BTCUSD", "ETHUSD",
    )

    def __init__(
        self,
        out_queue: "queue.Queue[TaskEvent]",
        *,
        interval_sec: float = 1.0,
        rng: random.Random | None = None,
        **base_kwargs: Any,
    ) -> None:
        super().__init__("market_feed", **base_kwargs)
        self._queue = out_queue
        self._interval = interval_sec
        self._rng = rng or random.Random()

    def make_event(self) -> TaskEvent:
        """Build one realistic synthetic signal (about 6% are deliberately oversized)."""
        rng = self._rng
        if rng.random() < 0.06:
            risk = round(rng.uniform(1.5, 5.0), 2)
        else:
            risk = rng.choice((0.25, 0.5, 0.5, 0.75, 1.0))
        return TaskEvent(
            source_worker=rng.choice(self.AGENTS),
            asset_or_entity=rng.choice(self.ASSETS),
            side=rng.choice((Side.BUY, Side.SELL)),
            proposed_risk_pct=risk,
            confidence_score=round(rng.betavariate(5, 2), 3),
            latency_ms=round(max(0.5, rng.lognormvariate(math.log(12.0), 0.5)), 2),
        )

    def tick(self) -> None:
        event = self.make_event()
        try:
            self._queue.put_nowait(event)
        except queue.Full:
            self.mark_error("event queue full - dropped signal")
        else:
            self.mark_processed()
        self.interruptible_sleep(self._interval * self._rng.uniform(0.5, 1.5))


class ExecutionRouterWorker(BaseWorker):
    """Consumes events, applies guardrails, records verdicts and settles simulated PnL."""

    def __init__(
        self,
        in_queue: "queue.Queue[TaskEvent]",
        engine: GuardrailEngine,
        ledger: Ledger,
        *,
        hold_range_sec: tuple[float, float] = (8.0, 25.0),
        rng: random.Random | None = None,
        weights: WeightStore | None = None,
        config: ConfigManager | None = None,
        **base_kwargs: Any,
    ) -> None:
        super().__init__("execution_router", **base_kwargs)
        self._queue = in_queue
        self._engine = engine
        self._ledger = ledger
        self._hold_range = hold_range_sec
        self._rng = rng or random.Random()
        self._weights = weights
        self._config = config
        self._process_lock = threading.Lock()

    def _apply_weight(self, decision: GuardrailDecision, worker: str) -> GuardrailDecision:
        """Scale an *approved* risk by the worker's tuned weight (Milestone 2 closed loop).

        Scaling down is always safe. Scaling up is re-capped by the single-action risk cap and
        the remaining portfolio exposure headroom, and never goes below the risk the
        GuardrailEngine already approved - so the weight can never push a position past a
        guardrail limit.
        """
        if self._weights is None or not decision.approved:
            return decision
        factor = self._weights.factor_for(worker)
        if abs(factor - 1.0) < 1e-12:
            return decision
        base = decision.adjusted_risk_pct
        scaled = base * factor
        if scaled > base:
            if self._config is None:
                scaled = base
            else:
                cfg = self._config.get()
                headroom = max(0.0, cfg.max_total_exposure_pct - self._ledger.current_exposure_pct())
                scaled = max(base, min(scaled, cfg.max_single_risk_pct, headroom))
        return decision.model_copy(update={"adjusted_risk_pct": round(scaled, 10)})

    def process(self, event: TaskEvent) -> GuardrailDecision:
        """Judge, audit and (if approved) open a simulated position - atomically.

        Also used synchronously by the ``/events/inject`` endpoint, so live injected
        events and queued feed events share one lock and one code path.
        """
        with self._process_lock:
            decision = self._engine.evaluate(event)
            decision = self._apply_weight(decision, event.source_worker)
            self._ledger.log_decision(event, decision)
            if decision.approved:
                low, high = self._hold_range
                self._ledger.open_position(event, decision.adjusted_risk_pct, hold_sec=self._rng.uniform(low, high))
            self.mark_processed()
            return decision

    def settle_due(self, now_epoch: float | None = None) -> int:
        """Close expired simulated positions and book their realized PnL."""
        settled = 0
        for position in self._ledger.due_positions(now_epoch):
            r_multiple = min(2.5, max(-1.0, self._rng.gauss(0.10, 1.0)))
            pnl = round(float(position["risk_pct"]) * r_multiple, 4)
            if self._ledger.close_position(position["position_id"], pnl, now_epoch):
                settled += 1
        return settled

    def tick(self) -> None:
        self.settle_due()
        try:
            event = self._queue.get(timeout=0.25)
        except queue.Empty:
            return
        try:
            self.process(event)
        except Exception as exc:  # noqa: BLE001 - a poison event must not crash the router
            self.mark_error(f"{type(exc).__name__}: {exc}")
            logger.exception("Router failed to process event %s", getattr(event, "id", "?"))


class WatchdogWorker(BaseWorker):
    """Monitors heartbeats, detects stalls, restarts dead threads, enforces drawdown."""

    def __init__(
        self,
        get_workers: Callable[[], list[BaseWorker]],
        engine: GuardrailEngine,
        ledger: Ledger,
        *,
        interval_sec: float = 2.0,
        stall_timeout_sec: float = 6.0,
        **base_kwargs: Any,
    ) -> None:
        super().__init__("watchdog", **base_kwargs)
        self._get_workers = get_workers
        self._engine = engine
        self._ledger = ledger
        self._interval = interval_sec
        self._stall_timeout = stall_timeout_sec
        self._cycles = 0
        self.last_report: dict[str, Any] = {"stalled": [], "restarted": [], "breakers": []}

    def run_cycle(self) -> dict[str, Any]:
        """One monitoring pass (public so tests and operators can trigger it directly)."""
        stalled: list[str] = []
        restarted: list[str] = []
        for worker in self._get_workers():
            if worker is not self:
                if not worker.is_alive():
                    if worker.restart():
                        restarted.append(worker.name)
                elif worker.seconds_since_beat() > self._stall_timeout:
                    worker.mark_degraded(f"stalled: no heartbeat for {worker.seconds_since_beat():.1f}s")
                    stalled.append(worker.name)
            try:
                self._ledger.log_heartbeat(worker.heartbeat())
            except Exception:  # noqa: BLE001
                logger.exception("Could not log heartbeat for %s", worker.name)
        self._engine.check_drawdown()
        self._cycles += 1
        if self._cycles % 200 == 0:
            self._ledger.prune_health()
        self.last_report = {"stalled": stalled, "restarted": restarted, "breakers": self._engine.active_breakers()}
        self.mark_processed()
        return self.last_report

    def tick(self) -> None:
        self.run_cycle()
        self.interruptible_sleep(self._interval)


class CouncilWorker(BaseWorker):
    """Runs the AI Council self-tuning audit on a schedule (opt-in via ``council_enabled``).

    The audit runs in a helper thread while this worker keeps beating, so a slow provider
    never makes the watchdog think the worker is stalled. Failures are counted as worker
    errors; they never crash the worker (the council itself falls back to Tier 3).
    """

    def __init__(
        self,
        service: CouncilService,
        *,
        interval_sec: float = 300.0,
        initial_delay_sec: float = 30.0,
        **base_kwargs: Any,
    ) -> None:
        super().__init__("council", **base_kwargs)
        self._service = service
        self._interval = max(0.01, float(interval_sec))
        self._next_run = time.monotonic() + max(0.0, float(initial_delay_sec))
        self.last_run: dict[str, Any] | None = None

    def run_once(self, trigger: str = "scheduled") -> dict[str, Any] | None:
        """Run one audit; returns the run record, or None if it failed or shutdown interrupted it."""
        outcome: dict[str, Any] = {}

        def target() -> None:
            try:
                outcome["run"] = self._service.run_audit(trigger=trigger)
            except Exception as exc:  # noqa: BLE001 - reported below, never raised into the worker loop
                outcome["error"] = exc

        thread = threading.Thread(target=target, name="aegisflow-council-audit", daemon=True)
        thread.start()
        while thread.is_alive():
            thread.join(0.25)
            self._beat()
            if self.stop_event.is_set():
                return None
        error = outcome.get("error")
        if error is not None:
            self.mark_error(f"{type(error).__name__}: {error}")
            logger.warning("Council audit failed: %s", error)
            return None
        self.last_run = outcome.get("run")
        self.mark_processed()
        return self.last_run

    def tick(self) -> None:
        remaining = self._next_run - time.monotonic()
        if remaining > 0:
            self.interruptible_sleep(min(remaining, 0.5))
            return
        self._next_run = time.monotonic() + self._interval
        self.run_once()


# =============================================================================
# Supervisor
# =============================================================================
@dataclass
class SupervisorSettings:
    """Runtime settings. Everything lives under ``data_dir`` (no secrets required)."""

    data_dir: Path = Path("aegisflow_data")
    feed_enabled: bool = True
    feed_interval_sec: float = 1.0
    watchdog_interval_sec: float = 2.0
    stall_timeout_sec: float = 6.0
    base_backoff_sec: float = 1.0
    max_backoff_sec: float = 16.0
    position_hold_range_sec: tuple[float, float] = (8.0, 25.0)
    telemetry_interval_sec: float = 1.0
    queue_maxsize: int = 1000
    rng_seed: int | None = None
    fresh_start: bool = False
    # Milestone 2 (both opt-in so Milestone 1 behaviour is unchanged by default)
    council_enabled: bool = False
    council_interval_sec: float = 300.0
    council_initial_delay_sec: float = 30.0
    chatops_enabled: bool = False

    def __post_init__(self) -> None:
        self.data_dir = Path(self.data_dir)

    @property
    def db_path(self) -> Path:
        return self.data_dir / "aegisflow_ledger.db"

    @property
    def config_path(self) -> Path:
        return self.data_dir / "aegisflow_config.json"

    @property
    def pause_dir(self) -> Path:
        return self.data_dir

    @property
    def weights_path(self) -> Path:
        return self.data_dir / "weights.json"

    @property
    def council_history_path(self) -> Path:
        return self.data_dir / "council_history.jsonl"

    @classmethod
    def from_env(cls) -> "SupervisorSettings":
        """Optional overrides: AEGISFLOW_DATA_DIR, AEGISFLOW_SEED, AEGISFLOW_FEED_INTERVAL,
        AEGISFLOW_COUNCIL (1/true), AEGISFLOW_COUNCIL_INTERVAL, AEGISFLOW_CHATOPS (1/true)."""
        settings = cls()
        if os.environ.get("AEGISFLOW_DATA_DIR"):
            settings.data_dir = Path(os.environ["AEGISFLOW_DATA_DIR"])
        if os.environ.get("AEGISFLOW_SEED"):
            settings.rng_seed = int(os.environ["AEGISFLOW_SEED"])
        if os.environ.get("AEGISFLOW_FEED_INTERVAL"):
            settings.feed_interval_sec = float(os.environ["AEGISFLOW_FEED_INTERVAL"])
        truthy = {"1", "true", "yes", "on"}
        if os.environ.get("AEGISFLOW_COUNCIL"):
            settings.council_enabled = os.environ["AEGISFLOW_COUNCIL"].strip().lower() in truthy
        if os.environ.get("AEGISFLOW_COUNCIL_INTERVAL"):
            settings.council_interval_sec = float(os.environ["AEGISFLOW_COUNCIL_INTERVAL"])
        if os.environ.get("AEGISFLOW_CHATOPS"):
            settings.chatops_enabled = os.environ["AEGISFLOW_CHATOPS"].strip().lower() in truthy
        return settings


class WorkerSupervisor:
    """Owns the config, ledger, guardrails, event queue, weights and the worker swarm."""

    def __init__(self, settings: SupervisorSettings | None = None, council: AICouncil | None = None) -> None:
        self.settings = settings or SupervisorSettings()
        s = self.settings
        s.data_dir.mkdir(parents=True, exist_ok=True)

        self.config = ConfigManager(s.config_path)
        self.ledger = Ledger(s.db_path)
        self.engine = GuardrailEngine(self.config, self.ledger, s.pause_dir)
        self.weights = WeightStore(s.weights_path)
        self.council = council if council is not None else AICouncil.from_env()
        self.council_service = CouncilService(
            self.ledger,
            self.config,
            self.weights,
            self.council,
            engine=self.engine,
            history_path=s.council_history_path,
        )
        logger.info("AI Council mode: %s", self.council.mode)
        self.event_queue: "queue.Queue[TaskEvent]" = queue.Queue(maxsize=s.queue_maxsize)
        self._stop = threading.Event()
        self._started_mono: float | None = None

        def rng(offset: int) -> random.Random:
            return random.Random(None if s.rng_seed is None else s.rng_seed + offset)

        common: dict[str, Any] = {
            "stop_event": self._stop,
            "pause_dir": s.pause_dir,
            "base_backoff_sec": s.base_backoff_sec,
            "max_backoff_sec": s.max_backoff_sec,
        }
        self.router = ExecutionRouterWorker(
            self.event_queue,
            self.engine,
            self.ledger,
            hold_range_sec=s.position_hold_range_sec,
            rng=rng(1),
            weights=self.weights,
            config=self.config,
            **common,
        )
        self.council_worker: CouncilWorker | None = (
            CouncilWorker(
                self.council_service,
                interval_sec=s.council_interval_sec,
                initial_delay_sec=s.council_initial_delay_sec,
                **common,
            )
            if s.council_enabled
            else None
        )
        self.feed: MarketFeedWorker | None = (
            MarketFeedWorker(self.event_queue, interval_sec=s.feed_interval_sec, rng=rng(2), **common)
            if s.feed_enabled
            else None
        )
        self.watchdog = WatchdogWorker(
            self.workers,
            self.engine,
            self.ledger,
            interval_sec=s.watchdog_interval_sec,
            stall_timeout_sec=s.stall_timeout_sec,
            **common,
        )

    # ------------------------------------------------------------------- lifecycle
    def workers(self) -> list[BaseWorker]:
        swarm: list[BaseWorker] = []
        if self.feed is not None:
            swarm.append(self.feed)
        swarm.append(self.router)
        if self.council_worker is not None:
            swarm.append(self.council_worker)
        swarm.append(self.watchdog)
        return swarm

    def get_worker(self, name: str) -> BaseWorker | None:
        return next((w for w in self.workers() if w.name == name), None)

    def start(self) -> None:
        if self._started_mono is not None:
            return
        if self.settings.fresh_start:
            self.ledger.reset_demo_state(seed=True)
        self._started_mono = time.monotonic()
        self.router.start()
        if self.feed is not None:
            self.feed.start()
        if self.council_worker is not None:
            self.council_worker.start()
        self.watchdog.start()

    def stop(self, timeout: float = 5.0) -> list[str]:
        """Signal shutdown and join every worker; returns names still alive (normally [])."""
        self._stop.set()
        deadline = time.monotonic() + timeout
        for worker in self.workers():
            worker.join(max(0.0, deadline - time.monotonic()))
        return [w.name for w in self.workers() if w.is_alive()]

    def close(self) -> None:
        self.ledger.close()

    def uptime_sec(self) -> float:
        return 0.0 if self._started_mono is None else round(time.monotonic() - self._started_mono, 3)

    # -------------------------------------------------------------------- commands
    def process_event(self, event: TaskEvent) -> GuardrailDecision:
        """Synchronously run an event through guardrails + ledger (used by inject)."""
        return self.router.process(event)

    def pause_worker(self, name: str, reason: str = "manual") -> Path:
        path = pause_file_path(self.settings.pause_dir, name)
        path.write_text(f"paused_at={utc_now().isoformat()} reason={reason}\n", encoding="utf-8")
        return path

    def resume_worker(self, name: str) -> bool:
        path = pause_file_path(self.settings.pause_dir, name)
        existed = path.exists()
        path.unlink(missing_ok=True)
        return existed

    def set_global_pause(self, paused: bool) -> SystemConfig:
        return self.config.update(global_pause=paused)

    def reset_demo(self, seed: bool = True) -> None:
        self.ledger.reset_demo_state(seed=seed)
        self.engine.reset_runtime_state()
        self.weights.reset()
        self.council_service.clear_history()

    # ------------------------------------------------------------------- reporting
    def worker_views(self) -> list[dict[str, Any]]:
        views: list[dict[str, Any]] = []
        for worker in self.workers():
            view = worker.heartbeat().model_dump(mode="json")
            view.update(worker.details())
            views.append(view)
        return views

    def telemetry_snapshot(self, cursor: int | None = None) -> tuple[dict[str, Any], int]:
        """Payload for the WebSocket stream plus the new audit cursor."""
        if cursor is None:
            cursor = max(0, self.ledger.latest_audit_id() - 10)
        decisions = self.ledger.audit_after(cursor, limit=100)
        if decisions:
            cursor = int(decisions[-1]["id"])
        status = self.engine.status()
        payload = {
            "type": "telemetry",
            "ts": utc_now().isoformat(),
            "uptime_sec": self.uptime_sec(),
            "workers": self.worker_views(),
            "guardrails": {
                "portfolio_exposure_pct": status["portfolio_exposure_pct"],
                "daily_pnl_pct": status["daily_pnl_pct"],
                "active_breakers": status["active_breakers"],
                "global_pause": status["global_pause"],
                "paused_workers": status["paused_workers"],
            },
            "decisions": decisions,
        }
        return payload, cursor
