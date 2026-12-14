"""Pydantic v2 schemas and the hot-reloadable configuration manager for AegisFlow."""

from __future__ import annotations

import json
import os
import threading
import time
import uuid
from collections.abc import Callable
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

# Worker / agent names become part of file names (PAUSE_<NAME>.txt), so they are
# restricted to a safe alphabet. This blocks path traversal through the API.
NAME_PATTERN = r"^[A-Za-z0-9_\-]{1,64}$"
ASSET_PATTERN = r"^[A-Z0-9_.\-/]{1,32}$"

DEFAULT_CORRELATION_GROUPS: list[list[str]] = [
    ["EURUSD", "GBPUSD"],
    ["USTEC", "US30", "US500"],
    ["XAUUSD", "XAGUSD"],
]


def utc_now() -> datetime:
    """Timezone-aware current UTC time."""
    return datetime.now(timezone.utc)


def new_event_id() -> str:
    """Opaque unique event identifier."""
    return uuid.uuid4().hex


class Side(str, Enum):
    """Direction of a proposed action."""

    BUY = "BUY"
    SELL = "SELL"


class WorkerStatus(str, Enum):
    """Lifecycle state reported by every worker heartbeat."""

    RUNNING = "RUNNING"
    PAUSED = "PAUSED"
    DEGRADED = "DEGRADED"
    STOPPED = "STOPPED"


class TaskEvent(BaseModel):
    """A proposed action emitted by a worker/agent and judged by the guardrails."""

    id: str = Field(default_factory=new_event_id, min_length=1, max_length=64)
    source_worker: str = Field(pattern=NAME_PATTERN)
    asset_or_entity: str = Field(pattern=ASSET_PATTERN)
    side: Side
    proposed_risk_pct: float = Field(ge=0.0, le=100.0, allow_inf_nan=False)
    confidence_score: float = Field(default=0.5, ge=0.0, le=1.0, allow_inf_nan=False)
    latency_ms: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    timestamp: datetime = Field(default_factory=utc_now)

    @field_validator("asset_or_entity", mode="before")
    @classmethod
    def _normalise_asset(cls, value: Any) -> Any:
        if isinstance(value, str):
            return value.strip().upper()
        return value


class GuardrailDecision(BaseModel):
    """Verdict returned by the guardrail engine for one TaskEvent.

    ``adjusted_risk_pct`` is the risk the engine actually permits: the proposed
    value when approved, a clamped value when clamped, and 0.0 when rejected.
    """

    approved: bool
    reason_code: str
    adjusted_risk_pct: float = Field(default=0.0, ge=0.0)
    active_breakers: list[str] = Field(default_factory=list)
    checked_in_ms: float = Field(default=0.0, ge=0.0)


class WorkerHeartbeat(BaseModel):
    """Point-in-time health report for one worker."""

    worker_name: str
    status: WorkerStatus
    pid: int
    uptime_sec: float = Field(ge=0.0)
    processed_count: int = Field(ge=0)
    error_count: int = Field(ge=0)
    last_heartbeat_utc: datetime


class SystemConfig(BaseModel):
    """Hot-reloadable guardrail configuration (persisted as JSON)."""

    model_config = ConfigDict(extra="ignore")

    max_total_exposure_pct: float = Field(default=3.0, gt=0.0, le=100.0)
    max_single_risk_pct: float = Field(default=1.0, gt=0.0, le=100.0)
    max_daily_drawdown_pct: float = Field(default=2.0, gt=0.0, le=100.0)
    max_events_per_min: int = Field(default=30, ge=1, le=100_000)
    correlation_groups: list[list[str]] = Field(
        default_factory=lambda: [list(group) for group in DEFAULT_CORRELATION_GROUPS]
    )
    global_pause: bool = False
    # What to do with an event above max_single_risk_pct: refuse it, or clamp it.
    oversize_policy: Literal["reject", "clamp"] = "reject"

    @field_validator("correlation_groups")
    @classmethod
    def _normalise_groups(cls, groups: list[list[str]]) -> list[list[str]]:
        cleaned: list[list[str]] = []
        for group in groups:
            members = [item.strip().upper() for item in group if item.strip()]
            if members:
                cleaned.append(members)
        return cleaned

    def correlated_with(self, asset: str) -> frozenset[str]:
        """Every asset that shares at least one correlation group with ``asset``."""
        target = asset.strip().upper()
        related: set[str] = set()
        for group in self.correlation_groups:
            if target in group:
                related.update(group)
        return frozenset(related)


class ConfigManager:
    """Loads SystemConfig from JSON and hot-reloads it when the file changes.

    * Reads are lock-free; the file is re-stat'ed at most every ``reload_interval_sec``.
    * A malformed edit never takes the system down: the last good config is kept
      and the problem is exposed via ``last_error``.
    * ``update`` validates, then writes atomically (tmp file + ``os.replace``).
    """

    def __init__(
        self,
        path: str | Path,
        reload_interval_sec: float = 0.25,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.path = Path(path)
        self._interval = reload_interval_sec
        self._clock = clock
        self._lock = threading.RLock()
        self._config = SystemConfig()
        self._signature: tuple[int, int] | None = None
        self._last_check = float("-inf")
        self.last_error: str | None = None
        self.reload_count = 0
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            self.reload()
        else:
            self._write(self._config)

    def _stat_signature(self) -> tuple[int, int] | None:
        try:
            stat = self.path.stat()
        except FileNotFoundError:
            return None
        return (stat.st_mtime_ns, stat.st_size)

    def _write(self, config: SystemConfig) -> None:
        payload = json.dumps(config.model_dump(mode="json"), indent=2) + "\n"
        tmp_path = self.path.with_name(self.path.name + ".tmp")
        tmp_path.write_text(payload, encoding="utf-8")
        try:
            os.replace(tmp_path, self.path)
        except PermissionError:  # Windows: target briefly locked by an editor/AV
            self.path.write_text(payload, encoding="utf-8")
            tmp_path.unlink(missing_ok=True)
        self._signature = self._stat_signature()

    def _load_from_disk(self) -> None:
        signature = self._stat_signature()
        if signature is None:
            self._write(self._config)
            return
        try:
            raw = self.path.read_text(encoding="utf-8-sig")
            self._config = SystemConfig.model_validate(json.loads(raw))
            self.last_error = None
            self.reload_count += 1
        except (OSError, ValueError, ValidationError) as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
        self._signature = signature

    def reload(self) -> SystemConfig:
        """Force a re-read from disk regardless of the throttle."""
        with self._lock:
            self._load_from_disk()
            return self._config

    def get(self) -> SystemConfig:
        """Current config; picks up on-disk edits automatically."""
        now = self._clock()
        if now - self._last_check >= self._interval:
            with self._lock:
                self._last_check = now
                if self._stat_signature() != self._signature:
                    self._load_from_disk()
        return self._config

    def update(self, **changes: Any) -> SystemConfig:
        """Validate and persist a partial update; raises ValidationError if invalid."""
        with self._lock:
            merged = {**self._config.model_dump(), **changes}
            updated = SystemConfig.model_validate(merged)
            self._write(updated)
            self._config = updated
            self.last_error = None
            return updated
