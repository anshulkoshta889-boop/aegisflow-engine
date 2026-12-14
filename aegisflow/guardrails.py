"""Deterministic risk & safety circuit-breaker engine for AegisFlow.

Every proposed TaskEvent is judged *before* anything executes. Rules run in a
fixed order and the first failing rule produces the verdict, so the same state
always yields the same decision:

    1. GLOBAL_PAUSE                  - global kill switch in the config
    2. WORKER_PAUSED                 - ``PAUSE_<WORKER>.txt`` exists for the source worker
    3. CIRCUIT_BREAKER_DRAWDOWN      - daily realized drawdown reached its limit (latching)
    4. RATE_LIMIT_EXCEEDED           - sliding 60 s window burst protection
    5. RISK_CAP_EXCEEDED / clamp     - single-action risk cap
    6. EXPOSURE_CEILING              - portfolio-wide open risk ceiling
    7. CORRELATION_LOCK              - another worker already holds a correlated asset

The engine only *reads* the ledger; opening positions is the router's job.
"""

from __future__ import annotations

import logging
import re
import threading
import time
from collections import deque
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from aegisflow.models import ConfigManager, GuardrailDecision, TaskEvent
from aegisflow.storage import Ledger

logger = logging.getLogger("aegisflow.guardrails")

_EPS = 1e-9


class ReasonCode:
    """Stable machine-readable verdict codes."""

    APPROVED = "APPROVED"
    APPROVED_CLAMPED = "APPROVED_CLAMPED"
    GLOBAL_PAUSE = "GLOBAL_PAUSE"
    WORKER_PAUSED = "WORKER_PAUSED"
    CIRCUIT_BREAKER_DRAWDOWN = "CIRCUIT_BREAKER_DRAWDOWN"
    RATE_LIMIT_EXCEEDED = "RATE_LIMIT_EXCEEDED"
    RISK_CAP_EXCEEDED = "RISK_CAP_EXCEEDED"
    EXPOSURE_CEILING = "EXPOSURE_CEILING"
    CORRELATION_LOCK = "CORRELATION_LOCK"


BREAKER_DRAWDOWN = ReasonCode.CIRCUIT_BREAKER_DRAWDOWN


def pause_file_path(pause_dir: str | Path, worker: str) -> Path:
    """Path of the ``PAUSE_<WORKER>.txt`` kill file for a worker (sanitised, upper-case)."""
    safe = re.sub(r"[^A-Za-z0-9_\-]", "_", worker).upper()
    return Path(pause_dir) / f"PAUSE_{safe}.txt"


class GuardrailEngine:
    """Evaluates TaskEvents against the live SystemConfig and portfolio state."""

    WINDOW_SEC = 60.0

    def __init__(
        self,
        config: ConfigManager,
        ledger: Ledger,
        pause_dir: str | Path,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._config = config
        self._ledger = ledger
        self.pause_dir = Path(pause_dir)
        self._clock = clock
        self._lock = threading.RLock()
        self._window: deque[float] = deque()
        self._breakers: dict[str, dict[str, str]] = {}

    # ----------------------------------------------------------------- pause gates
    def is_worker_paused(self, worker: str) -> bool:
        return pause_file_path(self.pause_dir, worker).exists()

    def paused_workers(self) -> list[str]:
        """Upper-case worker tokens that currently have a PAUSE_<WORKER>.txt file."""
        if not self.pause_dir.exists():
            return []
        return sorted(path.stem[len("PAUSE_"):] for path in self.pause_dir.glob("PAUSE_*.txt"))

    # -------------------------------------------------------------------- breakers
    @staticmethod
    def _today() -> str:
        return datetime.now(timezone.utc).strftime("%Y-%m-%d")

    def _expire_stale_breakers(self) -> None:
        today = self._today()
        for name in [n for n, meta in self._breakers.items() if meta["day"] != today]:
            del self._breakers[name]

    def active_breakers(self) -> list[str]:
        with self._lock:
            self._expire_stale_breakers()
            return sorted(self._breakers)

    def trip_breaker(self, name: str, reason: str = "") -> bool:
        """Latch a breaker. Returns True if it was newly tripped."""
        with self._lock:
            if name in self._breakers:
                return False
            self._breakers[name] = {"day": self._today(), "reason": reason}
            logger.warning("Circuit breaker tripped: %s (%s)", name, reason)
            return True

    def clear_breakers(self) -> int:
        """Release every latched breaker; returns how many were cleared."""
        with self._lock:
            cleared = len(self._breakers)
            self._breakers.clear()
            return cleared

    def reset_runtime_state(self) -> None:
        """Clear breakers and the rate-limit window (used by demo reset)."""
        with self._lock:
            self._breakers.clear()
            self._window.clear()

    def check_drawdown(self) -> bool:
        """Trip the drawdown breaker if today's realized drawdown reached the limit.

        Returns True when the drawdown breaker is (now) latched.
        """
        cfg = self._config.get()
        daily_pnl = self._ledger.daily_pnl_pct()
        with self._lock:
            self._expire_stale_breakers()
            if -daily_pnl >= cfg.max_daily_drawdown_pct - _EPS:
                self.trip_breaker(BREAKER_DRAWDOWN, f"daily PnL {daily_pnl:.4f}% <= -{cfg.max_daily_drawdown_pct}%")
            return BREAKER_DRAWDOWN in self._breakers

    # ------------------------------------------------------------------ evaluation
    def evaluate(self, event: TaskEvent) -> GuardrailDecision:
        """Judge one event. Never raises for a well-formed TaskEvent."""
        started = time.perf_counter()
        with self._lock:
            decision = self._evaluate_locked(event)
        decision.checked_in_ms = round((time.perf_counter() - started) * 1000.0, 4)
        return decision

    def _decision(self, approved: bool, reason: str, risk: float) -> GuardrailDecision:
        return GuardrailDecision(
            approved=approved,
            reason_code=reason,
            adjusted_risk_pct=risk if approved else 0.0,
            active_breakers=sorted(self._breakers),
            checked_in_ms=0.0,
        )

    def _evaluate_locked(self, event: TaskEvent) -> GuardrailDecision:
        cfg = self._config.get()

        # 1 + 2: pause gates
        if cfg.global_pause:
            return self._decision(False, ReasonCode.GLOBAL_PAUSE, 0.0)
        if self.is_worker_paused(event.source_worker):
            return self._decision(False, ReasonCode.WORKER_PAUSED, 0.0)

        # 3: daily drawdown kill-switch (latching)
        self._expire_stale_breakers()
        daily_pnl = self._ledger.daily_pnl_pct()
        if -daily_pnl >= cfg.max_daily_drawdown_pct - _EPS:
            self.trip_breaker(BREAKER_DRAWDOWN, f"daily PnL {daily_pnl:.4f}% <= -{cfg.max_daily_drawdown_pct}%")
        if BREAKER_DRAWDOWN in self._breakers:
            return self._decision(False, ReasonCode.CIRCUIT_BREAKER_DRAWDOWN, 0.0)

        # 4: sliding-window rate limiter (only events that reach this gate are counted)
        now = self._clock()
        cutoff = now - self.WINDOW_SEC
        while self._window and self._window[0] <= cutoff:
            self._window.popleft()
        if len(self._window) >= cfg.max_events_per_min:
            return self._decision(False, ReasonCode.RATE_LIMIT_EXCEEDED, 0.0)
        self._window.append(now)

        # 5: single-action risk cap (reject or clamp)
        risk = event.proposed_risk_pct
        reason = ReasonCode.APPROVED
        if risk > cfg.max_single_risk_pct + _EPS:
            if cfg.oversize_policy == "clamp":
                risk = cfg.max_single_risk_pct
                reason = ReasonCode.APPROVED_CLAMPED
            else:
                return self._decision(False, ReasonCode.RISK_CAP_EXCEEDED, 0.0)

        # 6: portfolio exposure ceiling
        positions = self._ledger.open_positions()
        exposure = sum(float(p["risk_pct"]) for p in positions)
        if exposure + risk > cfg.max_total_exposure_pct + _EPS:
            return self._decision(False, ReasonCode.EXPOSURE_CEILING, 0.0)

        # 7: cross-worker correlation lock
        related = cfg.correlated_with(event.asset_or_entity) | {event.asset_or_entity}
        for position in positions:
            if position["source_worker"] != event.source_worker and position["asset"] in related:
                return self._decision(False, ReasonCode.CORRELATION_LOCK, 0.0)

        return self._decision(True, reason, risk)

    # ---------------------------------------------------------------------- status
    def status(self) -> dict[str, Any]:
        """Snapshot for the control plane: exposure, PnL, breakers and thresholds."""
        cfg = self._config.get()
        exposure = self._ledger.current_exposure_pct()
        daily_pnl = self._ledger.daily_pnl_pct()
        with self._lock:
            self._expire_stale_breakers()
            cutoff = self._clock() - self.WINDOW_SEC
            in_window = sum(1 for stamp in self._window if stamp > cutoff)
            breakers = sorted(self._breakers)
        return {
            "portfolio_exposure_pct": exposure,
            "exposure_headroom_pct": round(max(0.0, cfg.max_total_exposure_pct - exposure), 10),
            "daily_pnl_pct": daily_pnl,
            "daily_drawdown_pct": round(max(0.0, -daily_pnl), 10),
            "open_positions": self._ledger.count_positions("OPEN"),
            "active_breakers": breakers,
            "global_pause": cfg.global_pause,
            "paused_workers": self.paused_workers(),
            "events_in_window": in_window,
            "config": cfg.model_dump(mode="json"),
            "config_error": self._config.last_error,
        }
