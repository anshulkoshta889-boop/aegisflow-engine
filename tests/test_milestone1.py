"""AegisFlow Milestone 1 - comprehensive pytest suite.

Covers models, hot-reload config, the SQLite WAL ledger, every guardrail rule,
worker crash recovery with exponential backoff, the supervisor, and the FastAPI
REST / WebSocket control plane (via TestClient).
"""

import json
import os
import queue
import threading
import time
from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from aegisflow.api import create_app
from aegisflow.guardrails import BREAKER_DRAWDOWN, GuardrailEngine, ReasonCode, pause_file_path
from aegisflow.models import (
    ConfigManager,
    GuardrailDecision,
    Side,
    SystemConfig,
    TaskEvent,
    WorkerHeartbeat,
    WorkerStatus,
)
from aegisflow.storage import Ledger
from aegisflow.workers import (
    BaseWorker,
    ExecutionRouterWorker,
    MarketFeedWorker,
    SupervisorSettings,
    WatchdogWorker,
    WorkerSupervisor,
    backoff_delay,
)


# ----------------------------------------------------------------------------- helpers
class FakeClock:
    def __init__(self, start: float = 1000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def ev(worker="agent_a", asset="EURUSD", risk=0.5, side=Side.BUY, **kwargs) -> TaskEvent:
    return TaskEvent(
        source_worker=worker,
        asset_or_entity=asset,
        side=side,
        proposed_risk_pct=risk,
        confidence_score=0.9,
        **kwargs,
    )


def approved_decision(risk=0.5) -> GuardrailDecision:
    return GuardrailDecision(approved=True, reason_code="APPROVED", adjusted_risk_pct=risk, checked_in_ms=0.1)


def hold(ledger: Ledger, worker: str, asset: str, risk: float, hold_sec: float = 600.0) -> str:
    return ledger.open_position(ev(worker, asset, risk), risk, hold_sec)


def book_loss(ledger: Ledger, pnl: float, now_epoch: float | None = None) -> None:
    position_id = hold(ledger, "agent_x", "USDJPY", 0.5)
    assert ledger.close_position(position_id, pnl, now_epoch)


def wait_until(predicate, timeout: float = 5.0, interval: float = 0.01) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return predicate()


class ScriptedWorker(BaseWorker):
    """Crashes ``fail_times`` times, then ticks normally."""

    def __init__(self, name="scripted", fail_times=0, **kwargs):
        super().__init__(name, **kwargs)
        self.fail_times = fail_times
        self.calls = 0
        self.good_ticks = 0

    def tick(self) -> None:
        self.calls += 1
        if self.calls <= self.fail_times:
            raise RuntimeError(f"boom {self.calls}")
        self.good_ticks += 1
        self.mark_processed()
        self.stop_event.wait(0.01)


class BlockingWorker(BaseWorker):
    """Blocks inside tick without beating - simulates a stalled worker."""

    def tick(self) -> None:
        self.stop_event.wait(5.0)


class DieOnceWorker(BaseWorker):
    """First tick kills the thread outright (SystemExit); later ticks are healthy."""

    def __init__(self, name="mortal", **kwargs):
        super().__init__(name, **kwargs)
        self.died = False

    def tick(self) -> None:
        if not self.died:
            self.died = True
            raise SystemExit
        self.mark_processed()
        self.stop_event.wait(0.01)


# --------------------------------------------------------------------------- fixtures
@pytest.fixture
def ledger(tmp_path):
    instance = Ledger(tmp_path / "ledger.db")
    yield instance
    instance.close()


@pytest.fixture
def config(tmp_path):
    return ConfigManager(tmp_path / "config.json", reload_interval_sec=0.0)


@pytest.fixture
def clock():
    return FakeClock()


@pytest.fixture
def engine(config, ledger, tmp_path, clock):
    pause_dir = tmp_path / "pause"
    pause_dir.mkdir()
    return GuardrailEngine(config, ledger, pause_dir, clock=clock)


@pytest.fixture
def worker_kwargs(tmp_path):
    stop = threading.Event()
    pause_dir = tmp_path / "worker_pause"
    pause_dir.mkdir()
    return {"stop_event": stop, "pause_dir": pause_dir, "base_backoff_sec": 0.01, "max_backoff_sec": 0.2}


@pytest.fixture
def api_settings(tmp_path):
    return SupervisorSettings(
        data_dir=tmp_path / "data",
        feed_enabled=False,
        watchdog_interval_sec=0.2,
        stall_timeout_sec=5.0,
        base_backoff_sec=0.05,
        position_hold_range_sec=(600.0, 900.0),
        telemetry_interval_sec=0.1,
        rng_seed=7,
    )


@pytest.fixture
def client(api_settings):
    app = create_app(api_settings)
    with TestClient(app) as test_client:
        yield test_client


def inject(client, **payload):
    body = {"source_worker": "agent_a", "asset_or_entity": "EURUSD", "side": "BUY", "proposed_risk_pct": 0.5}
    body.update(payload)
    response = client.post("/api/v1/events/inject", json=body)
    assert response.status_code == 200, response.text
    return response.json()["decision"]


# ================================================================================ models
def test_system_config_defaults_match_spec():
    cfg = SystemConfig()
    assert cfg.max_total_exposure_pct == 3.0
    assert cfg.max_single_risk_pct == 1.0
    assert cfg.max_daily_drawdown_pct == 2.0
    assert cfg.max_events_per_min == 30
    assert cfg.global_pause is False
    assert cfg.correlation_groups == [["EURUSD", "GBPUSD"], ["USTEC", "US30", "US500"], ["XAUUSD", "XAGUSD"]]


def test_task_event_normalises_asset_and_assigns_id_and_timestamp():
    event = ev(asset=" eurusd ")
    assert event.asset_or_entity == "EURUSD"
    assert event.id and event.timestamp.tzinfo is not None


def test_task_event_rejects_negative_risk():
    with pytest.raises(ValidationError):
        ev(risk=-0.1)


def test_task_event_rejects_path_traversal_worker_name():
    with pytest.raises(ValidationError):
        ev(worker="../evil")


def test_task_event_rejects_confidence_out_of_range():
    with pytest.raises(ValidationError):
        TaskEvent(source_worker="a", asset_or_entity="EURUSD", side=Side.BUY, proposed_risk_pct=0.5, confidence_score=1.5)


def test_system_config_rejects_non_positive_limits():
    with pytest.raises(ValidationError):
        SystemConfig(max_single_risk_pct=0)
    with pytest.raises(ValidationError):
        SystemConfig(max_events_per_min=0)


def test_system_config_correlated_with_is_case_insensitive():
    cfg = SystemConfig()
    assert cfg.correlated_with("ustec") == frozenset({"USTEC", "US30", "US500"})
    assert cfg.correlated_with("BTCUSD") == frozenset()


def test_worker_heartbeat_and_decision_models_roundtrip():
    beat = WorkerHeartbeat(
        worker_name="w", status=WorkerStatus.DEGRADED, pid=os.getpid(), uptime_sec=1.5,
        processed_count=3, error_count=1, last_heartbeat_utc=datetime.now(timezone.utc),
    )
    assert WorkerHeartbeat.model_validate_json(beat.model_dump_json()).status is WorkerStatus.DEGRADED
    decision = GuardrailDecision(approved=False, reason_code="X", adjusted_risk_pct=0.0, active_breakers=["B"], checked_in_ms=0.2)
    assert GuardrailDecision.model_validate(decision.model_dump()).active_breakers == ["B"]


# ========================================================================= config manager
def test_config_manager_creates_default_file(tmp_path):
    path = tmp_path / "nested" / "cfg.json"
    manager = ConfigManager(path)
    assert path.exists()
    assert json.loads(path.read_text(encoding="utf-8"))["max_total_exposure_pct"] == 3.0
    assert manager.get().max_events_per_min == 30


def test_config_manager_hot_reloads_edits(tmp_path):
    path = tmp_path / "cfg.json"
    manager = ConfigManager(path, reload_interval_sec=0.0)
    data = json.loads(path.read_text(encoding="utf-8"))
    data["max_total_exposure_pct"] = 12.75
    path.write_text(json.dumps(data), encoding="utf-8")
    assert manager.get().max_total_exposure_pct == 12.75
    assert manager.reload_count >= 1


def test_config_manager_keeps_last_good_config_on_invalid_json(tmp_path):
    path = tmp_path / "cfg.json"
    manager = ConfigManager(path, reload_interval_sec=0.0)
    path.write_text("{ this is not json !!!", encoding="utf-8")
    assert manager.get().max_total_exposure_pct == 3.0
    assert manager.last_error is not None


def test_config_manager_update_persists_atomically(tmp_path):
    path = tmp_path / "cfg.json"
    manager = ConfigManager(path, reload_interval_sec=0.0)
    manager.update(global_pause=True, max_events_per_min=7)
    assert not path.with_name("cfg.json.tmp").exists()
    reloaded = ConfigManager(path)
    assert reloaded.get().global_pause is True and reloaded.get().max_events_per_min == 7


def test_config_manager_update_rejects_invalid_values(tmp_path):
    manager = ConfigManager(tmp_path / "cfg.json", reload_interval_sec=0.0)
    with pytest.raises(ValidationError):
        manager.update(max_single_risk_pct=-5)
    assert manager.get().max_single_risk_pct == 1.0


# ================================================================================ storage
def test_ledger_uses_wal_journal_mode(ledger):
    assert ledger.journal_mode() == "wal"
    assert ledger.ping() is True


def test_ledger_creates_required_tables(ledger):
    assert {"audit_decisions", "worker_health", "exposure_state"} <= set(ledger.table_names())


def test_ledger_log_and_query_audit_newest_first(ledger):
    first, second = ev(asset="EURUSD"), ev(asset="USTEC")
    ledger.log_decision(first, approved_decision())
    ledger.log_decision(
        second,
        GuardrailDecision(approved=False, reason_code="RISK_CAP_EXCEEDED", adjusted_risk_pct=0.0, active_breakers=["X"], checked_in_ms=0.3),
    )
    rows = ledger.query_audit(limit=10)
    assert [row["event_id"] for row in rows] == [second.id, first.id]
    assert rows[0]["approved"] is False and rows[0]["reason_code"] == "RISK_CAP_EXCEEDED"
    assert rows[0]["active_breakers"] == ["X"] and rows[0]["checked_in_ms"] == pytest.approx(0.3)


def test_ledger_audit_pagination_and_filtering(ledger):
    for index in range(10):
        decision = approved_decision() if index % 2 == 0 else GuardrailDecision(approved=False, reason_code="NO", adjusted_risk_pct=0.0)
        ledger.log_decision(ev(), decision)
    assert len(ledger.query_audit(limit=4)) == 4
    page_one = ledger.query_audit(limit=4, offset=0)
    page_two = ledger.query_audit(limit=4, offset=4)
    assert {row["id"] for row in page_one}.isdisjoint({row["id"] for row in page_two})
    assert ledger.count_audit() == 10
    assert ledger.count_audit(approved=True) == 5
    assert all(row["approved"] for row in ledger.query_audit(limit=50, approved=True))


def test_ledger_audit_after_returns_oldest_first(ledger):
    ids = [ledger.log_decision(ev(), approved_decision()) for _ in range(5)]
    rows = ledger.audit_after(ids[1])
    assert [row["id"] for row in rows] == ids[2:]
    assert ledger.latest_audit_id() == ids[-1]


def test_ledger_heartbeat_history(ledger):
    beat = WorkerHeartbeat(
        worker_name="router", status=WorkerStatus.RUNNING, pid=1, uptime_sec=2.0,
        processed_count=5, error_count=0, last_heartbeat_utc=datetime.now(timezone.utc),
    )
    ledger.log_heartbeat(beat)
    ledger.log_heartbeat(beat)
    assert len(ledger.query_health("router")) == 2
    assert ledger.query_health("nobody") == []
    assert ledger.query_health()[0]["status"] == "RUNNING"


def test_ledger_exposure_open_and_close(ledger):
    first = hold(ledger, "a", "EURUSD", 0.5)
    hold(ledger, "b", "USTEC", 0.75)
    assert ledger.current_exposure_pct() == pytest.approx(1.25)
    assert ledger.exposure_by_asset() == {"EURUSD": 0.5, "USTEC": 0.75}
    assert ledger.close_position(first, 0.2) is True
    assert ledger.current_exposure_pct() == pytest.approx(0.75)
    assert ledger.close_position(first, 0.2) is False  # already closed
    assert ledger.close_position("missing", 0.0) is False


def test_ledger_daily_pnl_counts_only_today(ledger):
    book_loss(ledger, -0.7)
    book_loss(ledger, 0.2)
    book_loss(ledger, -3.0, now_epoch=time.time() - 3 * 86400)
    assert ledger.daily_pnl_pct() == pytest.approx(-0.5)


def test_ledger_due_positions(ledger):
    ledger.open_position(ev(), 0.5, hold_sec=10.0, now_epoch=1000.0)
    assert ledger.due_positions(now_epoch=1005.0) == []
    assert len(ledger.due_positions(now_epoch=1010.0)) == 1


def test_ledger_reset_and_seed_demo_state(ledger):
    hold(ledger, "a", "EURUSD", 1.0)
    ledger.reset_demo_state(seed=False)
    assert ledger.count_audit() == 0 and ledger.current_exposure_pct() == 0.0
    ledger.reset_demo_state(seed=True)
    assert ledger.count_audit() == 5
    assert ledger.current_exposure_pct() == pytest.approx(0.5)
    assert ledger.daily_pnl_pct() == pytest.approx(0.5)
    assert ledger.count_audit(approved=False) == 1


def test_ledger_is_thread_safe_under_concurrent_writers(ledger):
    errors: list[Exception] = []

    def writer(index: int) -> None:
        try:
            for _ in range(25):
                ledger.log_decision(ev(worker=f"w{index}"), approved_decision(0.1))
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=writer, args=(i,)) for i in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []
    assert ledger.count_audit() == 200


def test_ledger_persists_across_reopen(tmp_path):
    path = tmp_path / "persist.db"
    first = Ledger(path)
    first.log_decision(ev(), approved_decision())
    first.close()
    second = Ledger(path)
    try:
        assert second.count_audit() == 1
        assert second.journal_mode() == "wal"
    finally:
        second.close()


def test_ledger_prune_health_bounds_history(ledger):
    beat = WorkerHeartbeat(
        worker_name="w", status=WorkerStatus.RUNNING, pid=1, uptime_sec=0.0,
        processed_count=0, error_count=0, last_heartbeat_utc=datetime.now(timezone.utc),
    )
    for _ in range(30):
        ledger.log_heartbeat(beat)
    ledger.prune_health(keep_rows=10)
    assert len(ledger.query_health(limit=100)) == 10


# ============================================================================== guardrails
def test_guardrail_approves_clean_event(engine):
    decision = engine.evaluate(ev(risk=0.5))
    assert decision.approved and decision.reason_code == ReasonCode.APPROVED
    assert decision.adjusted_risk_pct == 0.5 and decision.active_breakers == []
    assert decision.checked_in_ms >= 0.0


def test_global_pause_blocks_everything(engine, config):
    config.update(global_pause=True)
    decision = engine.evaluate(ev())
    assert not decision.approved and decision.reason_code == ReasonCode.GLOBAL_PAUSE
    assert decision.adjusted_risk_pct == 0.0


def test_worker_pause_file_blocks_only_that_worker(engine):
    pause_file_path(engine.pause_dir, "agent_fx").write_text("paused", encoding="utf-8")
    assert (engine.pause_dir / "PAUSE_AGENT_FX.txt").exists()
    blocked = engine.evaluate(ev(worker="agent_fx"))
    other = engine.evaluate(ev(worker="agent_index", asset="USTEC"))
    assert blocked.reason_code == ReasonCode.WORKER_PAUSED and not blocked.approved
    assert other.approved


def test_removing_pause_file_resumes_worker(engine):
    path = pause_file_path(engine.pause_dir, "agent_fx")
    path.write_text("x", encoding="utf-8")
    assert not engine.evaluate(ev(worker="agent_fx")).approved
    path.unlink()
    assert engine.evaluate(ev(worker="agent_fx")).approved


def test_pause_file_path_sanitises_names(tmp_path):
    path = pause_file_path(tmp_path, "../../etc/passwd")
    assert path.parent == tmp_path and "/" not in path.name and ".." not in path.name


def test_single_risk_cap_rejects_oversized_event(engine):
    decision = engine.evaluate(ev(risk=1.5))
    assert not decision.approved and decision.reason_code == ReasonCode.RISK_CAP_EXCEEDED


def test_single_risk_cap_allows_exact_limit(engine):
    assert engine.evaluate(ev(risk=1.0)).approved


def test_single_risk_cap_clamps_when_policy_is_clamp(engine, config):
    config.update(oversize_policy="clamp")
    decision = engine.evaluate(ev(risk=5.0))
    assert decision.approved and decision.reason_code == ReasonCode.APPROVED_CLAMPED
    assert decision.adjusted_risk_pct == pytest.approx(1.0)


def test_exposure_ceiling_rejects_when_total_would_exceed(engine, ledger):
    hold(ledger, "a", "EURUSD", 1.0)
    hold(ledger, "b", "USTEC", 1.0)
    hold(ledger, "c", "XAUUSD", 0.5)
    decision = engine.evaluate(ev(worker="d", asset="BTCUSD", risk=0.6))
    assert not decision.approved and decision.reason_code == ReasonCode.EXPOSURE_CEILING


def test_exposure_ceiling_allows_exactly_at_limit(engine, ledger):
    hold(ledger, "a", "EURUSD", 1.0)
    hold(ledger, "b", "USTEC", 1.0)
    hold(ledger, "c", "XAUUSD", 0.5)
    assert engine.evaluate(ev(worker="d", asset="BTCUSD", risk=0.5)).approved


def test_exposure_ceiling_respects_hot_reloaded_limit(engine, ledger, config):
    hold(ledger, "a", "EURUSD", 1.0)
    assert engine.evaluate(ev(worker="b", asset="BTCUSD", risk=1.0)).approved
    config.update(max_total_exposure_pct=1.5)
    assert engine.evaluate(ev(worker="b", asset="BTCUSD", risk=1.0)).reason_code == ReasonCode.EXPOSURE_CEILING


@pytest.mark.parametrize(
    "held,proposed",
    [("USTEC", "US30"), ("US500", "USTEC"), ("EURUSD", "GBPUSD"), ("XAUUSD", "XAGUSD")],
)
def test_correlation_lock_blocks_correlated_assets_across_workers(engine, ledger, held, proposed):
    hold(ledger, "worker_one", held, 0.5)
    decision = engine.evaluate(ev(worker="worker_two", asset=proposed, risk=0.5))
    assert not decision.approved and decision.reason_code == ReasonCode.CORRELATION_LOCK


def test_correlation_lock_blocks_same_asset_from_another_worker(engine, ledger):
    hold(ledger, "worker_one", "USTEC", 0.5)
    assert engine.evaluate(ev(worker="worker_two", asset="USTEC")).reason_code == ReasonCode.CORRELATION_LOCK


def test_correlation_lock_allows_same_worker_and_uncorrelated_assets(engine, ledger):
    hold(ledger, "worker_one", "USTEC", 0.5)
    assert engine.evaluate(ev(worker="worker_one", asset="US30")).approved
    assert engine.evaluate(ev(worker="worker_two", asset="EURUSD")).approved


def test_correlation_lock_releases_after_position_closes(engine, ledger):
    position_id = hold(ledger, "worker_one", "EURUSD", 0.5)
    assert not engine.evaluate(ev(worker="worker_two", asset="GBPUSD")).approved
    ledger.close_position(position_id, 0.1)
    assert engine.evaluate(ev(worker="worker_two", asset="GBPUSD")).approved


def test_correlation_groups_are_hot_reloadable(engine, ledger, config):
    hold(ledger, "worker_one", "BTCUSD", 0.5)
    assert engine.evaluate(ev(worker="worker_two", asset="ETHUSD")).approved
    config.update(correlation_groups=[["BTCUSD", "ETHUSD"]])
    assert engine.evaluate(ev(worker="worker_two", asset="ETHUSD")).reason_code == ReasonCode.CORRELATION_LOCK


def test_drawdown_kill_switch_trips_at_limit(engine, ledger):
    book_loss(ledger, -2.0)
    decision = engine.evaluate(ev())
    assert not decision.approved and decision.reason_code == ReasonCode.CIRCUIT_BREAKER_DRAWDOWN
    assert BREAKER_DRAWDOWN in decision.active_breakers
    assert BREAKER_DRAWDOWN in engine.active_breakers()


def test_drawdown_below_limit_does_not_trip(engine, ledger):
    book_loss(ledger, -1.99)
    assert engine.evaluate(ev()).approved
    assert engine.active_breakers() == []


def test_profits_never_trip_drawdown(engine, ledger):
    book_loss(ledger, 5.0)
    assert engine.evaluate(ev()).approved


def test_drawdown_breaker_latches_until_cleared(engine, ledger):
    book_loss(ledger, -2.5)
    assert engine.check_drawdown() is True
    book_loss(ledger, 10.0)  # PnL recovers, but the latch must hold
    assert engine.evaluate(ev()).reason_code == ReasonCode.CIRCUIT_BREAKER_DRAWDOWN
    assert engine.clear_breakers() == 1
    assert engine.evaluate(ev()).approved


def test_drawdown_ignores_losses_from_previous_days(engine, ledger):
    book_loss(ledger, -5.0, now_epoch=time.time() - 2 * 86400)
    assert engine.evaluate(ev()).approved


def test_sliding_window_rate_limiter_rejects_bursts(engine, config, clock):
    config.update(max_events_per_min=5)
    for _ in range(5):
        assert engine.evaluate(ev(risk=0.1)).approved
    decision = engine.evaluate(ev(risk=0.1))
    assert not decision.approved and decision.reason_code == ReasonCode.RATE_LIMIT_EXCEEDED


def test_rate_limiter_window_slides(engine, config, clock):
    config.update(max_events_per_min=5)
    for _ in range(5):
        assert engine.evaluate(ev(risk=0.1)).approved
        clock.advance(10)  # events at t=0,10,20,30,40; now t=50
    assert engine.evaluate(ev(risk=0.1)).reason_code == ReasonCode.RATE_LIMIT_EXCEEDED
    clock.advance(10.5)  # t=60.5 -> the t=0 event aged out
    assert engine.evaluate(ev(risk=0.1)).approved
    assert engine.evaluate(ev(risk=0.1)).reason_code == ReasonCode.RATE_LIMIT_EXCEEDED


def test_rate_limiter_fully_recovers_after_a_minute(engine, config, clock):
    config.update(max_events_per_min=3)
    for _ in range(3):
        engine.evaluate(ev(risk=0.1))
    assert not engine.evaluate(ev(risk=0.1)).approved
    clock.advance(61)
    assert all(engine.evaluate(ev(risk=0.1)).approved for _ in range(3))


def test_paused_events_do_not_consume_rate_budget(engine, config):
    config.update(max_events_per_min=2, global_pause=True)
    for _ in range(10):
        assert engine.evaluate(ev()).reason_code == ReasonCode.GLOBAL_PAUSE
    config.update(global_pause=False)
    assert engine.evaluate(ev(risk=0.1)).approved


def test_rule_precedence_pause_beats_risk_cap(engine, config):
    config.update(global_pause=True)
    assert engine.evaluate(ev(risk=9.0)).reason_code == ReasonCode.GLOBAL_PAUSE


def test_rule_precedence_drawdown_beats_risk_cap(engine, ledger):
    book_loss(ledger, -3.0)
    assert engine.evaluate(ev(risk=9.0)).reason_code == ReasonCode.CIRCUIT_BREAKER_DRAWDOWN


def test_guardrail_decisions_are_deterministic(engine, config, ledger):
    config.update(max_events_per_min=10_000)
    hold(ledger, "worker_one", "USTEC", 0.5)
    verdicts = {engine.evaluate(ev(worker="worker_two", asset="US30")).reason_code for _ in range(100)}
    assert verdicts == {ReasonCode.CORRELATION_LOCK}


def test_guardrail_engine_is_fast(engine, config):
    config.update(max_events_per_min=100_000)
    timings = sorted(engine.evaluate(ev(risk=0.1)).checked_in_ms for _ in range(200))
    assert timings[len(timings) // 2] < 5.0  # median; typically well under 1 ms


def test_guardrail_status_reports_exposure_pnl_and_thresholds(engine, ledger):
    hold(ledger, "a", "EURUSD", 1.0)
    book_loss(ledger, -0.4)
    status = engine.status()
    assert status["portfolio_exposure_pct"] == pytest.approx(1.0)
    assert status["daily_pnl_pct"] == pytest.approx(-0.4)
    assert status["exposure_headroom_pct"] == pytest.approx(2.0)
    assert status["config"]["max_total_exposure_pct"] == 3.0 and status["active_breakers"] == []


def test_paused_workers_listing(engine):
    pause_file_path(engine.pause_dir, "agent_fx").write_text("x", encoding="utf-8")
    assert engine.paused_workers() == ["AGENT_FX"]


# ================================================================================= workers
def test_backoff_delay_sequence_is_exponential_and_capped():
    assert [backoff_delay(n) for n in range(7)] == [1.0, 2.0, 4.0, 8.0, 16.0, 16.0, 16.0]


def test_backoff_delay_honours_custom_base_and_cap():
    assert [backoff_delay(n, base=0.5, cap=3.0) for n in range(5)] == [0.5, 1.0, 2.0, 3.0, 3.0]


def test_worker_recovers_from_crashes_with_exponential_backoff(worker_kwargs):
    worker = ScriptedWorker(fail_times=3, **worker_kwargs)
    worker.start()
    assert wait_until(lambda: worker.good_ticks >= 3)
    assert worker.backoff_history[:3] == pytest.approx([0.01, 0.02, 0.04])
    beat = worker.heartbeat()
    assert beat.error_count == 3 and beat.status is WorkerStatus.RUNNING
    assert worker.details()["last_error"] == "RuntimeError: boom 3"
    worker.stop_event.set()
    worker.join(2.0)
    assert not worker.is_alive()


def test_backoff_is_capped_at_max(worker_kwargs):
    worker = ScriptedWorker(fail_times=6, **worker_kwargs)  # base 0.01, cap 0.2
    worker.start()
    assert wait_until(lambda: worker.good_ticks >= 1, timeout=10)
    assert max(worker.backoff_history) <= 0.2 + 1e-9
    assert worker.backoff_history[:5] == pytest.approx([0.01, 0.02, 0.04, 0.08, 0.16])
    assert worker.backoff_history[5] == pytest.approx(0.2)
    worker.stop_event.set()
    worker.join(2.0)


def test_crashing_worker_never_affects_other_workers(worker_kwargs):
    crasher = ScriptedWorker(name="crasher", fail_times=10_000, **worker_kwargs)
    steady = ScriptedWorker(name="steady", **worker_kwargs)
    crasher.start()
    steady.start()
    assert wait_until(lambda: steady.good_ticks >= 10 and crasher.heartbeat().error_count >= 2)
    assert steady.heartbeat().error_count == 0 and steady.heartbeat().status is WorkerStatus.RUNNING
    worker_kwargs["stop_event"].set()
    crasher.join(2.0)
    steady.join(2.0)
    assert not crasher.is_alive() and not steady.is_alive()


def test_shutdown_interrupts_backoff_sleep(tmp_path):
    stop = threading.Event()
    worker = ScriptedWorker(
        fail_times=100, stop_event=stop, pause_dir=tmp_path, base_backoff_sec=30.0, max_backoff_sec=30.0
    )
    worker.start()
    assert wait_until(lambda: worker.heartbeat().status is WorkerStatus.DEGRADED)
    started = time.monotonic()
    stop.set()
    worker.join(3.0)
    assert not worker.is_alive() and time.monotonic() - started < 2.0
    assert worker.heartbeat().status is WorkerStatus.STOPPED


def test_worker_graceful_shutdown_reports_stopped(worker_kwargs):
    worker = ScriptedWorker(**worker_kwargs)
    worker.start()
    assert wait_until(lambda: worker.heartbeat().status is WorkerStatus.RUNNING)
    worker.stop_event.set()
    worker.join(2.0)
    assert not worker.is_alive() and worker.heartbeat().status is WorkerStatus.STOPPED


def test_worker_pause_file_pauses_and_resumes(worker_kwargs):
    worker = ScriptedWorker(**worker_kwargs)
    pause_path = pause_file_path(worker_kwargs["pause_dir"], "scripted")
    pause_path.write_text("x", encoding="utf-8")
    worker.start()
    assert wait_until(lambda: worker.heartbeat().status is WorkerStatus.PAUSED)
    assert worker.calls == 0
    pause_path.unlink()
    assert wait_until(lambda: worker.good_ticks >= 2)
    assert worker.heartbeat().status is WorkerStatus.RUNNING
    worker.stop_event.set()
    worker.join(2.0)


def test_worker_heartbeat_fields(worker_kwargs):
    worker = ScriptedWorker(**worker_kwargs)
    worker.start()
    assert wait_until(lambda: worker.good_ticks >= 2)
    beat = worker.heartbeat()
    assert beat.worker_name == "scripted" and beat.pid == os.getpid()
    assert beat.uptime_sec > 0 and beat.processed_count >= 2
    assert (datetime.now(timezone.utc) - beat.last_heartbeat_utc) < timedelta(seconds=5)
    worker.stop_event.set()
    worker.join(2.0)


def test_inject_fault_triggers_crash_and_recovery(worker_kwargs):
    worker = ScriptedWorker(**worker_kwargs)
    worker.start()
    assert wait_until(lambda: worker.good_ticks >= 1)
    worker.inject_fault("chaos")
    assert wait_until(lambda: worker.heartbeat().error_count == 1)
    before = worker.good_ticks
    assert wait_until(lambda: worker.good_ticks > before)
    assert worker.details()["last_error"] == "RuntimeError: chaos"
    worker.stop_event.set()
    worker.join(2.0)


def test_market_feed_emits_valid_events(worker_kwargs):
    out: queue.Queue = queue.Queue()
    import random

    feed = MarketFeedWorker(out, interval_sec=0.005, rng=random.Random(42), **worker_kwargs)
    feed.start()
    assert wait_until(lambda: out.qsize() >= 10)
    worker_kwargs["stop_event"].set()
    feed.join(2.0)
    events = [out.get_nowait() for _ in range(10)]
    assert all(isinstance(event, TaskEvent) for event in events)
    assert all(event.source_worker in MarketFeedWorker.AGENTS for event in events)
    assert all(event.asset_or_entity in MarketFeedWorker.ASSETS for event in events)


def test_market_feed_is_reproducible_with_a_seed(worker_kwargs):
    import random

    def sample(seed: int):
        feed = MarketFeedWorker(queue.Queue(), rng=random.Random(seed), **worker_kwargs)
        return [(e.source_worker, e.asset_or_entity, e.side, e.proposed_risk_pct) for e in (feed.make_event() for _ in range(20))]

    assert sample(5) == sample(5)
    assert sample(5) != sample(6)


def make_router(ledger, engine, worker_kwargs, **extra):
    import random

    in_queue: queue.Queue = queue.Queue()
    router = ExecutionRouterWorker(in_queue, engine, ledger, rng=random.Random(1), **worker_kwargs, **extra)
    return router, in_queue


def test_router_process_records_verdict_and_opens_position(ledger, engine, worker_kwargs):
    router, _ = make_router(ledger, engine, worker_kwargs)
    decision = router.process(ev(risk=0.5))
    assert decision.approved
    rows = ledger.query_audit()
    assert len(rows) == 1 and rows[0]["approved"] is True
    assert ledger.current_exposure_pct() == pytest.approx(0.5)


def test_router_rejected_event_is_audited_without_opening_position(ledger, engine, worker_kwargs):
    router, _ = make_router(ledger, engine, worker_kwargs)
    decision = router.process(ev(risk=5.0))
    assert not decision.approved
    assert ledger.query_audit()[0]["reason_code"] == ReasonCode.RISK_CAP_EXCEEDED
    assert ledger.current_exposure_pct() == 0.0


def test_router_consumes_queue_end_to_end(ledger, engine, worker_kwargs):
    router, in_queue = make_router(ledger, engine, worker_kwargs)
    in_queue.put(ev(risk=0.5))
    in_queue.put(ev(worker="agent_b", asset="GBPUSD", risk=0.5))  # correlated with the first
    router.start()
    assert wait_until(lambda: ledger.count_audit() == 2)
    worker_kwargs["stop_event"].set()
    router.join(2.0)
    reasons = sorted(row["reason_code"] for row in ledger.query_audit())
    assert reasons == [ReasonCode.APPROVED, ReasonCode.CORRELATION_LOCK]
    assert router.heartbeat().processed_count == 2


def test_router_settles_due_positions_and_books_pnl(ledger, engine, worker_kwargs):
    router, _ = make_router(ledger, engine, worker_kwargs)
    position_id = ledger.open_position(ev(risk=1.0), 1.0, hold_sec=0.0)
    assert router.settle_due() == 1
    assert ledger.count_positions("OPEN") == 0 and ledger.count_positions("CLOSED") == 1
    assert -1.0 <= ledger.daily_pnl_pct() <= 2.5
    assert ledger.close_position(position_id, 0.0) is False


def test_router_survives_poison_events(ledger, engine, worker_kwargs):
    router, in_queue = make_router(ledger, engine, worker_kwargs)
    in_queue.put("not-an-event")  # type: ignore[arg-type]
    in_queue.put(ev(risk=0.5))
    router.start()
    assert wait_until(lambda: ledger.count_audit() == 1)
    assert router.heartbeat().error_count == 1 and router.is_alive()
    worker_kwargs["stop_event"].set()
    router.join(2.0)


def make_watchdog(workers, ledger, engine, worker_kwargs, stall=0.2):
    return WatchdogWorker(lambda: workers, engine, ledger, interval_sec=0.01, stall_timeout_sec=stall, **worker_kwargs)


def test_watchdog_detects_stalled_worker(ledger, engine, worker_kwargs):
    blocker = BlockingWorker("blocker", **worker_kwargs)
    blocker.start()
    time.sleep(0.4)
    watchdog = make_watchdog([blocker], ledger, engine, worker_kwargs, stall=0.2)
    report = watchdog.run_cycle()
    assert report["stalled"] == ["blocker"]
    assert blocker.heartbeat().status is WorkerStatus.DEGRADED
    assert "stalled" in blocker.details()["last_error"]
    worker_kwargs["stop_event"].set()
    blocker.join(2.0)


def test_watchdog_logs_heartbeat_telemetry(ledger, engine, worker_kwargs):
    steady = ScriptedWorker("steady", **worker_kwargs)
    steady.start()
    assert wait_until(lambda: steady.good_ticks >= 1)
    watchdog = make_watchdog([steady], ledger, engine, worker_kwargs, stall=5.0)
    watchdog.run_cycle()
    rows = ledger.query_health("steady")
    assert len(rows) == 1 and rows[0]["status"] == "RUNNING"
    worker_kwargs["stop_event"].set()
    steady.join(2.0)


def test_watchdog_enforces_daily_drawdown_breaker(ledger, engine, worker_kwargs):
    book_loss(ledger, -2.5)
    watchdog = make_watchdog([], ledger, engine, worker_kwargs)
    report = watchdog.run_cycle()
    assert BREAKER_DRAWDOWN in report["breakers"]
    assert BREAKER_DRAWDOWN in engine.active_breakers()


def test_watchdog_restarts_a_dead_worker_thread(ledger, engine, worker_kwargs):
    mortal = DieOnceWorker(**worker_kwargs)
    mortal.start()
    assert wait_until(lambda: not mortal.is_alive())
    watchdog = make_watchdog([mortal], ledger, engine, worker_kwargs, stall=5.0)
    assert watchdog.run_cycle()["restarted"] == ["mortal"]
    assert wait_until(lambda: mortal.heartbeat().processed_count >= 2)
    assert mortal.details()["restarts"] == 1
    worker_kwargs["stop_event"].set()
    mortal.join(2.0)


def test_watchdog_does_not_restart_workers_after_shutdown(ledger, engine, worker_kwargs):
    mortal = DieOnceWorker(**worker_kwargs)
    mortal.start()
    assert wait_until(lambda: not mortal.is_alive())
    worker_kwargs["stop_event"].set()
    watchdog = make_watchdog([mortal], ledger, engine, worker_kwargs, stall=5.0)
    assert watchdog.run_cycle()["restarted"] == []


# ============================================================================== supervisor
def test_supervisor_runs_pipeline_and_stops_cleanly(tmp_path):
    settings = SupervisorSettings(
        data_dir=tmp_path / "sup",
        feed_interval_sec=0.01,
        watchdog_interval_sec=0.05,
        position_hold_range_sec=(0.05, 0.1),
        rng_seed=3,
    )
    supervisor = WorkerSupervisor(settings)
    supervisor.start()
    try:
        assert {w.name for w in supervisor.workers()} == {"market_feed", "execution_router", "watchdog"}
        assert wait_until(lambda: supervisor.ledger.count_audit() >= 5, timeout=8)
        assert wait_until(lambda: supervisor.ledger.count_positions("CLOSED") >= 1, timeout=8)
        assert wait_until(lambda: len(supervisor.ledger.query_health(limit=5)) >= 3, timeout=8)
    finally:
        still_alive = supervisor.stop()
    assert still_alive == []
    assert all(not worker.is_alive() for worker in supervisor.workers())
    supervisor.close()


def test_supervisor_pause_and_resume_helpers(tmp_path):
    supervisor = WorkerSupervisor(SupervisorSettings(data_dir=tmp_path / "sup2", feed_enabled=False))
    try:
        path = supervisor.pause_worker("agent_fx")
        assert path.exists() and supervisor.engine.is_worker_paused("agent_fx")
        assert supervisor.resume_worker("agent_fx") is True
        assert supervisor.resume_worker("agent_fx") is False
        assert supervisor.set_global_pause(True).global_pause is True
        assert supervisor.config.get().global_pause is True
    finally:
        supervisor.close()


def test_supervisor_telemetry_snapshot_streams_new_decisions_once(tmp_path):
    supervisor = WorkerSupervisor(SupervisorSettings(data_dir=tmp_path / "sup3", feed_enabled=False))
    try:
        supervisor.process_event(ev(risk=0.5))
        payload, cursor = supervisor.telemetry_snapshot(None)
        assert payload["type"] == "telemetry" and len(payload["decisions"]) == 1
        payload_two, cursor_two = supervisor.telemetry_snapshot(cursor)
        assert payload_two["decisions"] == [] and cursor_two == cursor
    finally:
        supervisor.close()


# ===================================================================================== API
def test_health_endpoint(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["database"]["status"] == "ok" and body["database"]["journal_mode"] == "wal"
    assert body["active_workers"] == 2 and body["total_workers"] == 2
    assert body["uptime_sec"] >= 0


def test_swagger_docs_and_openapi_expose_all_routes(client):
    assert client.get("/docs").status_code == 200
    paths = client.get("/openapi.json").json()["paths"]
    for route in (
        "/health", "/api/v1/workers", "/api/v1/guardrails/status", "/api/v1/audit",
        "/api/v1/control/pause", "/api/v1/control/resume", "/api/v1/events/inject",
    ):
        assert route in paths


def test_workers_endpoint_lists_live_workers(client):
    assert wait_until(lambda: all(w["status"] == "RUNNING" for w in client.get("/api/v1/workers").json()["workers"]))
    body = client.get("/api/v1/workers").json()
    names = {worker["worker_name"] for worker in body["workers"]}
    assert names == {"execution_router", "watchdog"}
    for worker in body["workers"]:
        for key in ("status", "pid", "uptime_sec", "processed_count", "error_count", "last_heartbeat_utc", "thread_alive"):
            assert key in worker


def test_guardrails_status_endpoint_defaults(client):
    body = client.get("/api/v1/guardrails/status").json()
    assert body["portfolio_exposure_pct"] == 0.0 and body["daily_pnl_pct"] == 0.0
    assert body["active_breakers"] == [] and body["global_pause"] is False
    assert body["config"]["max_total_exposure_pct"] == 3.0


def test_inject_normal_event_is_approved(client):
    decision = inject(client, proposed_risk_pct=0.5)
    assert decision["approved"] is True and decision["reason_code"] == "APPROVED"
    assert decision["checked_in_ms"] >= 0
    assert client.get("/api/v1/guardrails/status").json()["portfolio_exposure_pct"] == pytest.approx(0.5)


def test_inject_oversized_event_is_blocked_live(client):
    decision = inject(client, proposed_risk_pct=5.0)
    assert decision["approved"] is False and decision["reason_code"] == "RISK_CAP_EXCEEDED"
    assert client.get("/api/v1/guardrails/status").json()["portfolio_exposure_pct"] == 0.0


def test_inject_correlated_pair_is_blocked_by_correlation_lock(client):
    assert inject(client, source_worker="desk_one", asset_or_entity="EURUSD")["approved"] is True
    blocked = inject(client, source_worker="desk_two", asset_or_entity="GBPUSD")
    assert blocked["approved"] is False and blocked["reason_code"] == "CORRELATION_LOCK"
    assert inject(client, source_worker="desk_two", asset_or_entity="XAUUSD")["approved"] is True


def test_inject_hits_portfolio_exposure_ceiling(client):
    for worker, asset in (("w1", "EURUSD"), ("w2", "USTEC"), ("w3", "XAUUSD")):
        assert inject(client, source_worker=worker, asset_or_entity=asset, proposed_risk_pct=1.0)["approved"]
    decision = inject(client, source_worker="w4", asset_or_entity="BTCUSD", proposed_risk_pct=0.5)
    assert decision["reason_code"] == "EXPOSURE_CEILING"


def test_inject_validates_payload(client):
    base = {"asset_or_entity": "EURUSD", "proposed_risk_pct": 0.5}
    assert client.post("/api/v1/events/inject", json={**base, "proposed_risk_pct": -1}).status_code == 422
    assert client.post("/api/v1/events/inject", json={**base, "side": "HODL"}).status_code == 422
    assert client.post("/api/v1/events/inject", json={**base, "source_worker": "../x"}).status_code == 422
    assert client.post("/api/v1/events/inject", json={"proposed_risk_pct": 0.5}).status_code == 422


def test_audit_endpoint_lists_decisions_with_reason_and_latency(client):
    inject(client, proposed_risk_pct=0.5)
    inject(client, proposed_risk_pct=5.0)
    body = client.get("/api/v1/audit?limit=50").json()
    assert body["total"] == 2 and body["count"] == 2
    newest, oldest = body["items"]
    assert newest["reason_code"] == "RISK_CAP_EXCEEDED" and oldest["reason_code"] == "APPROVED"
    assert all("checked_in_ms" in item and "event_latency_ms" in item for item in body["items"])
    assert [item["approved"] for item in client.get("/api/v1/audit?approved=false").json()["items"]] == [False]


def test_audit_endpoint_limit_validation_and_pagination(client):
    for _ in range(3):
        inject(client, proposed_risk_pct=5.0)
    assert client.get("/api/v1/audit?limit=0").status_code == 422
    assert client.get("/api/v1/audit?limit=501").status_code == 422
    assert len(client.get("/api/v1/audit?limit=2").json()["items"]) == 2
    assert len(client.get("/api/v1/audit?limit=2&offset=2").json()["items"]) == 1


def test_global_pause_and_resume_endpoints(client):
    paused = client.post("/api/v1/control/pause")
    assert paused.status_code == 200 and paused.json()["global_pause"] is True
    assert inject(client)["reason_code"] == "GLOBAL_PAUSE"
    assert client.get("/health").json()["global_pause"] is True
    resumed = client.post("/api/v1/control/resume")
    assert resumed.json()["global_pause"] is False
    assert inject(client)["approved"] is True


def test_individual_worker_pause_and_resume(client, api_settings):
    response = client.post("/api/v1/control/pause", json={"worker": "agent_fx"})
    assert response.json()["scope"] == "worker" and response.json()["paused_workers"] == ["AGENT_FX"]
    assert (api_settings.pause_dir / "PAUSE_AGENT_FX.txt").exists()
    assert inject(client, source_worker="agent_fx")["reason_code"] == "WORKER_PAUSED"
    assert inject(client, source_worker="agent_idx", asset_or_entity="USTEC")["approved"] is True
    client.post("/api/v1/control/resume", json={"worker": "agent_fx"})
    assert not (api_settings.pause_dir / "PAUSE_AGENT_FX.txt").exists()
    assert inject(client, source_worker="agent_fx")["approved"] is True


def test_pausing_a_real_worker_flips_its_status(client):
    client.post("/api/v1/control/pause", json={"worker": "watchdog"})
    assert wait_until(lambda: next(w for w in client.get("/api/v1/workers").json()["workers"] if w["worker_name"] == "watchdog")["status"] == "PAUSED")
    client.post("/api/v1/control/resume", json={"worker": "watchdog"})
    assert wait_until(lambda: next(w for w in client.get("/api/v1/workers").json()["workers"] if w["worker_name"] == "watchdog")["status"] == "RUNNING")


def test_pause_rejects_unsafe_worker_names(client):
    assert client.post("/api/v1/control/pause", json={"worker": "../evil"}).status_code == 422
    assert client.post("/api/v1/control/resume", json={"worker": "a b"}).status_code == 422


def test_drawdown_breaker_via_api_and_release(client):
    ledger = client.app.state.supervisor.ledger
    book_loss(ledger, -2.5)
    decision = inject(client)
    assert decision["reason_code"] == "CIRCUIT_BREAKER_DRAWDOWN"
    assert "CIRCUIT_BREAKER_DRAWDOWN" in decision["active_breakers"]
    assert "CIRCUIT_BREAKER_DRAWDOWN" in client.get("/api/v1/guardrails/status").json()["active_breakers"]
    reset = client.post("/api/v1/control/reset-demo", json={"seed": False})
    assert reset.json()["reset"] is True
    assert inject(client)["approved"] is True


def test_resume_can_clear_breakers(client):
    ledger = client.app.state.supervisor.ledger
    book_loss(ledger, -2.5)
    inject(client)
    book_loss(ledger, 5.0)  # PnL recovers; breaker still latched
    assert inject(client)["reason_code"] == "CIRCUIT_BREAKER_DRAWDOWN"
    response = client.post("/api/v1/control/resume", json={"clear_breakers": True})
    assert response.json()["breakers_cleared"] == 1
    assert inject(client)["approved"] is True


def test_reset_demo_endpoint_seeds_story(client):
    body = client.post("/api/v1/control/reset-demo").json()
    assert body["seeded"] is True and body["guardrails"]["portfolio_exposure_pct"] == pytest.approx(0.5)
    assert client.get("/api/v1/audit").json()["total"] == 5
    assert inject(client, source_worker="other", asset_or_entity="GBPUSD")["reason_code"] == "CORRELATION_LOCK"


def test_crash_endpoint_demonstrates_self_healing(client):
    response = client.post("/api/v1/control/crash", json={"worker": "watchdog"})
    assert response.status_code == 200 and response.json()["fault_injected"] is True

    def watchdog_view():
        return next(w for w in client.get("/api/v1/workers").json()["workers"] if w["worker_name"] == "watchdog")

    assert wait_until(lambda: watchdog_view()["error_count"] >= 1)
    assert wait_until(lambda: watchdog_view()["status"] == "RUNNING")
    assert watchdog_view()["last_error"] == "RuntimeError: chaos: injected fault"
    assert client.get("/health").json()["active_workers"] == 2
    assert client.post("/api/v1/control/crash", json={"worker": "ghost"}).status_code == 404


def test_websocket_telemetry_streams_heartbeats_and_decisions(client):
    with client.websocket_connect("/ws/telemetry") as websocket:
        first = websocket.receive_json()
        assert first["type"] == "telemetry"
        assert {"workers", "guardrails", "decisions", "uptime_sec"} <= set(first)
        assert {w["worker_name"] for w in first["workers"]} == {"execution_router", "watchdog"}
        event_id = client.post(
            "/api/v1/events/inject",
            json={"source_worker": "ws_test", "asset_or_entity": "EURUSD", "proposed_risk_pct": 5.0},
        ).json()["event"]["id"]
        seen = None
        for _ in range(30):
            message = websocket.receive_json()
            seen = next((d for d in message["decisions"] if d["event_id"] == event_id), None)
            if seen:
                break
        assert seen is not None and seen["reason_code"] == "RISK_CAP_EXCEEDED"


def test_app_lifespan_stops_all_workers_on_shutdown(api_settings):
    app = create_app(api_settings)
    with TestClient(app) as test_client:
        supervisor = test_client.app.state.supervisor
        assert all(worker.is_alive() for worker in supervisor.workers())
    assert all(not worker.is_alive() for worker in supervisor.workers())
