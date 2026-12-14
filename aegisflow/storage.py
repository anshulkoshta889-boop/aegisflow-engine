"""Thread-safe SQLite (WAL) audit ledger for AegisFlow.

Design notes
------------
* Every thread gets its own connection (thread-local); all writes are serialised
  through one in-process lock and wrapped in ``BEGIN IMMEDIATE`` transactions.
* The database runs in WAL mode so API readers never block the worker writers.
* Three tables: ``audit_decisions``, ``worker_health`` and ``exposure_state``.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from aegisflow.models import GuardrailDecision, Side, TaskEvent, WorkerHeartbeat

SCHEMA = """
CREATE TABLE IF NOT EXISTS audit_decisions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    event_id TEXT NOT NULL,
    recorded_utc TEXT NOT NULL,
    event_timestamp_utc TEXT NOT NULL,
    source_worker TEXT NOT NULL,
    asset TEXT NOT NULL,
    side TEXT NOT NULL,
    proposed_risk_pct REAL NOT NULL,
    confidence_score REAL NOT NULL,
    event_latency_ms REAL NOT NULL,
    approved INTEGER NOT NULL,
    reason_code TEXT NOT NULL,
    adjusted_risk_pct REAL NOT NULL,
    active_breakers TEXT NOT NULL,
    checked_in_ms REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_audit_approved ON audit_decisions (approved, id);

CREATE TABLE IF NOT EXISTS worker_health (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    worker_name TEXT NOT NULL,
    status TEXT NOT NULL,
    pid INTEGER NOT NULL,
    uptime_sec REAL NOT NULL,
    processed_count INTEGER NOT NULL,
    error_count INTEGER NOT NULL,
    last_heartbeat_utc TEXT NOT NULL,
    recorded_utc TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_health_worker ON worker_health (worker_name, id);

CREATE TABLE IF NOT EXISTS exposure_state (
    position_id TEXT PRIMARY KEY,
    event_id TEXT NOT NULL,
    source_worker TEXT NOT NULL,
    asset TEXT NOT NULL,
    side TEXT NOT NULL,
    risk_pct REAL NOT NULL,
    status TEXT NOT NULL,
    opened_utc TEXT NOT NULL,
    opened_epoch REAL NOT NULL,
    expires_epoch REAL NOT NULL,
    closed_utc TEXT,
    closed_day TEXT,
    realized_pnl_pct REAL NOT NULL DEFAULT 0.0
);
CREATE INDEX IF NOT EXISTS idx_exposure_status ON exposure_state (status, opened_epoch);
CREATE INDEX IF NOT EXISTS idx_exposure_closed_day ON exposure_state (closed_day);
"""


def _iso(epoch: float) -> str:
    return datetime.fromtimestamp(epoch, tz=timezone.utc).isoformat()


def _day(epoch: float) -> str:
    return datetime.fromtimestamp(epoch, tz=timezone.utc).strftime("%Y-%m-%d")


def utc_day_today() -> str:
    """UTC calendar day used to bucket realized PnL."""
    return _day(time.time())


class Ledger:
    """Audit ledger + simulated exposure book backed by SQLite in WAL mode."""

    def __init__(self, db_path: str | Path = "aegisflow_ledger.db", busy_timeout_sec: float = 10.0) -> None:
        self.db_path = str(db_path)
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._busy_timeout_sec = busy_timeout_sec
        self._local = threading.local()
        self._connections: list[sqlite3.Connection] = []
        self._registry_lock = threading.Lock()
        self._write_lock = threading.RLock()
        self._closed = False
        with self._write_lock:
            # executescript manages its own transaction, so it runs outside _tx().
            self._conn().executescript(SCHEMA)

    # ------------------------------------------------------------------ plumbing
    def _conn(self) -> sqlite3.Connection:
        if self._closed:
            raise RuntimeError("Ledger is closed")
        conn: sqlite3.Connection | None = getattr(self._local, "conn", None)
        if conn is None:
            conn = sqlite3.connect(
                self.db_path,
                timeout=self._busy_timeout_sec,
                isolation_level=None,  # autocommit; transactions are explicit
                check_same_thread=False,  # only so close() may run from another thread
            )
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute(f"PRAGMA busy_timeout={int(self._busy_timeout_sec * 1000)}")
            self._local.conn = conn
            with self._registry_lock:
                self._connections.append(conn)
        return conn

    @contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        conn = self._conn()
        with self._write_lock:
            conn.execute("BEGIN IMMEDIATE")
            try:
                yield conn
            except BaseException:
                conn.execute("ROLLBACK")
                raise
            else:
                conn.execute("COMMIT")

    def close(self) -> None:
        """Close every thread's connection. Safe to call more than once."""
        with self._registry_lock:
            self._closed = True
            for conn in self._connections:
                try:
                    conn.close()
                except sqlite3.Error:
                    pass
            self._connections.clear()

    def __enter__(self) -> "Ledger":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    # --------------------------------------------------------------- diagnostics
    def journal_mode(self) -> str:
        return str(self._conn().execute("PRAGMA journal_mode").fetchone()[0]).lower()

    def ping(self) -> bool:
        return self._conn().execute("SELECT 1").fetchone()[0] == 1

    def table_names(self) -> list[str]:
        rows = self._conn().execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        ).fetchall()
        return [str(row["name"]) for row in rows]

    # ------------------------------------------------------------ audit decisions
    def log_decision(self, event: TaskEvent, decision: GuardrailDecision) -> int:
        """Persist a proposed event with its guardrail verdict; returns the audit row id."""
        with self._tx() as conn:
            cursor = conn.execute(
                """
                INSERT INTO audit_decisions (
                    event_id, recorded_utc, event_timestamp_utc, source_worker, asset, side,
                    proposed_risk_pct, confidence_score, event_latency_ms, approved,
                    reason_code, adjusted_risk_pct, active_breakers, checked_in_ms
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event.id,
                    _iso(time.time()),
                    event.timestamp.isoformat(),
                    event.source_worker,
                    event.asset_or_entity,
                    event.side.value,
                    event.proposed_risk_pct,
                    event.confidence_score,
                    event.latency_ms,
                    1 if decision.approved else 0,
                    decision.reason_code,
                    decision.adjusted_risk_pct,
                    json.dumps(decision.active_breakers),
                    decision.checked_in_ms,
                ),
            )
            return int(cursor.lastrowid)

    @staticmethod
    def _audit_row(row: sqlite3.Row) -> dict[str, Any]:
        item = dict(row)
        item["approved"] = bool(item["approved"])
        item["active_breakers"] = json.loads(item["active_breakers"])
        return item

    def query_audit(self, limit: int = 50, offset: int = 0, approved: bool | None = None) -> list[dict[str, Any]]:
        """Newest-first paginated audit log, optionally filtered by verdict."""
        limit = max(1, min(int(limit), 1000))
        offset = max(0, int(offset))
        sql = "SELECT * FROM audit_decisions"
        params: list[Any] = []
        if approved is not None:
            sql += " WHERE approved = ?"
            params.append(1 if approved else 0)
        sql += " ORDER BY id DESC LIMIT ? OFFSET ?"
        params.extend([limit, offset])
        return [self._audit_row(row) for row in self._conn().execute(sql, params).fetchall()]

    def audit_after(self, last_id: int, limit: int = 100) -> list[dict[str, Any]]:
        """Oldest-first rows with id > last_id (used by the telemetry stream)."""
        rows = self._conn().execute(
            "SELECT * FROM audit_decisions WHERE id > ? ORDER BY id ASC LIMIT ?",
            (int(last_id), max(1, min(int(limit), 1000))),
        ).fetchall()
        return [self._audit_row(row) for row in rows]

    def count_audit(self, approved: bool | None = None) -> int:
        if approved is None:
            row = self._conn().execute("SELECT COUNT(*) FROM audit_decisions").fetchone()
        else:
            row = self._conn().execute(
                "SELECT COUNT(*) FROM audit_decisions WHERE approved = ?", (1 if approved else 0,)
            ).fetchone()
        return int(row[0])

    def latest_audit_id(self) -> int:
        row = self._conn().execute("SELECT COALESCE(MAX(id), 0) FROM audit_decisions").fetchone()
        return int(row[0])

    # --------------------------------------------------------------- worker health
    def log_heartbeat(self, heartbeat: WorkerHeartbeat) -> int:
        with self._tx() as conn:
            cursor = conn.execute(
                """
                INSERT INTO worker_health (
                    worker_name, status, pid, uptime_sec, processed_count, error_count,
                    last_heartbeat_utc, recorded_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    heartbeat.worker_name,
                    heartbeat.status.value,
                    heartbeat.pid,
                    heartbeat.uptime_sec,
                    heartbeat.processed_count,
                    heartbeat.error_count,
                    heartbeat.last_heartbeat_utc.isoformat(),
                    _iso(time.time()),
                ),
            )
            return int(cursor.lastrowid)

    def query_health(self, worker_name: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        limit = max(1, min(int(limit), 1000))
        if worker_name is None:
            rows = self._conn().execute(
                "SELECT * FROM worker_health ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        else:
            rows = self._conn().execute(
                "SELECT * FROM worker_health WHERE worker_name = ? ORDER BY id DESC LIMIT ?",
                (worker_name, limit),
            ).fetchall()
        return [dict(row) for row in rows]

    def prune_health(self, keep_rows: int = 20000) -> int:
        """Bound the heartbeat history; returns the number of deleted rows."""
        with self._tx() as conn:
            cursor = conn.execute(
                "DELETE FROM worker_health WHERE id <= (SELECT COALESCE(MAX(id), 0) FROM worker_health) - ?",
                (int(keep_rows),),
            )
            return int(cursor.rowcount)

    # ------------------------------------------------------- simulated exposure book
    def open_position(
        self,
        event: TaskEvent,
        risk_pct: float,
        hold_sec: float,
        now_epoch: float | None = None,
    ) -> str:
        """Record a simulated open position that settles after ``hold_sec`` seconds."""
        now = time.time() if now_epoch is None else now_epoch
        position_id = uuid.uuid4().hex
        with self._tx() as conn:
            conn.execute(
                """
                INSERT INTO exposure_state (
                    position_id, event_id, source_worker, asset, side, risk_pct, status,
                    opened_utc, opened_epoch, expires_epoch
                ) VALUES (?, ?, ?, ?, ?, ?, 'OPEN', ?, ?, ?)
                """,
                (
                    position_id,
                    event.id,
                    event.source_worker,
                    event.asset_or_entity,
                    event.side.value,
                    float(risk_pct),
                    _iso(now),
                    now,
                    now + float(hold_sec),
                ),
            )
        return position_id

    def close_position(self, position_id: str, realized_pnl_pct: float, now_epoch: float | None = None) -> bool:
        """Close an open position and book its realized PnL; False if not open."""
        now = time.time() if now_epoch is None else now_epoch
        with self._tx() as conn:
            cursor = conn.execute(
                """
                UPDATE exposure_state
                   SET status = 'CLOSED', closed_utc = ?, closed_day = ?, realized_pnl_pct = ?
                 WHERE position_id = ? AND status = 'OPEN'
                """,
                (_iso(now), _day(now), float(realized_pnl_pct), position_id),
            )
            return cursor.rowcount == 1

    def open_positions(self) -> list[dict[str, Any]]:
        rows = self._conn().execute(
            "SELECT * FROM exposure_state WHERE status = 'OPEN' ORDER BY opened_epoch ASC"
        ).fetchall()
        return [dict(row) for row in rows]

    def due_positions(self, now_epoch: float | None = None) -> list[dict[str, Any]]:
        now = time.time() if now_epoch is None else now_epoch
        rows = self._conn().execute(
            "SELECT * FROM exposure_state WHERE status = 'OPEN' AND expires_epoch <= ? ORDER BY expires_epoch ASC",
            (now,),
        ).fetchall()
        return [dict(row) for row in rows]

    def count_positions(self, status: str | None = None) -> int:
        if status is None:
            row = self._conn().execute("SELECT COUNT(*) FROM exposure_state").fetchone()
        else:
            row = self._conn().execute(
                "SELECT COUNT(*) FROM exposure_state WHERE status = ?", (status,)
            ).fetchone()
        return int(row[0])

    def current_exposure_pct(self) -> float:
        """Total risk currently open across every worker."""
        row = self._conn().execute(
            "SELECT COALESCE(SUM(risk_pct), 0.0) FROM exposure_state WHERE status = 'OPEN'"
        ).fetchone()
        return round(float(row[0]), 10)

    def exposure_by_asset(self) -> dict[str, float]:
        rows = self._conn().execute(
            "SELECT asset, SUM(risk_pct) AS total FROM exposure_state WHERE status = 'OPEN' GROUP BY asset"
        ).fetchall()
        return {str(row["asset"]): round(float(row["total"]), 10) for row in rows}

    def daily_pnl_pct(self, day: str | None = None) -> float:
        """Realized PnL (percent of equity) of positions closed on the given UTC day."""
        row = self._conn().execute(
            "SELECT COALESCE(SUM(realized_pnl_pct), 0.0) FROM exposure_state "
            "WHERE status = 'CLOSED' AND closed_day = ?",
            (day or utc_day_today(),),
        ).fetchone()
        return round(float(row[0]), 10)

    # ------------------------------------------------------------- reset / seeding
    def reset_state(self) -> None:
        """Wipe every table (audit, health and exposure)."""
        with self._tx() as conn:
            conn.execute("DELETE FROM audit_decisions")
            conn.execute("DELETE FROM worker_health")
            conn.execute("DELETE FROM exposure_state")
            conn.execute(
                "DELETE FROM sqlite_sequence WHERE name IN ('audit_decisions', 'worker_health')"
            )

    def seed_demo_state(self) -> None:
        """Seed a small, recruiter-friendly story: a few closed trades and one open position."""
        approved = GuardrailDecision(approved=True, reason_code="APPROVED", adjusted_risk_pct=0.5, checked_in_ms=0.05)
        closed_trades = [
            ("agent_fx", "EURUSD", Side.BUY, 0.40),
            ("agent_index", "USTEC", Side.SELL, -0.15),
            ("agent_metals", "XAUUSD", Side.BUY, 0.25),
        ]
        for index, (worker, asset, side, pnl) in enumerate(closed_trades):
            event = TaskEvent(
                id=f"seed-closed-{index}",
                source_worker=worker,
                asset_or_entity=asset,
                side=side,
                proposed_risk_pct=0.5,
                confidence_score=0.8,
                latency_ms=9.0,
            )
            self.log_decision(event, approved)
            position_id = self.open_position(event, 0.5, hold_sec=0.0)
            self.close_position(position_id, pnl)

        rejected_event = TaskEvent(
            id="seed-rejected-0",
            source_worker="agent_crypto",
            asset_or_entity="BTCUSD",
            side=Side.BUY,
            proposed_risk_pct=4.0,
            confidence_score=0.6,
            latency_ms=14.0,
        )
        self.log_decision(
            rejected_event,
            GuardrailDecision(approved=False, reason_code="RISK_CAP_EXCEEDED", adjusted_risk_pct=0.0, checked_in_ms=0.04),
        )

        open_event = TaskEvent(
            id="seed-open-0",
            source_worker="agent_fx",
            asset_or_entity="EURUSD",
            side=Side.BUY,
            proposed_risk_pct=0.5,
            confidence_score=0.85,
            latency_ms=8.0,
        )
        self.log_decision(open_event, approved)
        self.open_position(open_event, 0.5, hold_sec=90.0)

    def reset_demo_state(self, seed: bool = True) -> None:
        """Wipe everything and (optionally) seed the demo story."""
        self.reset_state()
        if seed:
            self.seed_demo_state()
