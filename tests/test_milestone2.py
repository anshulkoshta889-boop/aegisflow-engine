"""AegisFlow Milestone 2 - pytest suite.

Covers the 3-tier AI failover chain (Gemini -> OpenRouter -> deterministic heuristic), the
zero-config offline ``simulated_council`` mode, the bounded atomic ``weights.json`` store, the
closed-loop tuner, weight scaling in the ExecutionRouter (still capped by the guardrails), the
CouncilWorker, the Telegram ChatOps controller/bot, and the new ``/api/v1/council/*`` endpoints.

Everything is offline: provider HTTP and Telegram are replaced by in-process fakes.
"""

import json
import math
import os
import threading
import time

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from aegisflow.ai_council import (
    WEIGHT_MAX,
    WEIGHT_MIN,
    AICouncil,
    CouncilService,
    CouncilVerdict,
    GeminiProvider,
    MarketRegime,
    OpenRouterProvider,
    ProviderError,
    WeightStore,
    clamp_weight,
    extract_json_object,
    heuristic_assessment,
    recent_closed_positions,
)
from aegisflow.api import create_app
from aegisflow.chatops import (
    ChatOpsBot,
    ChatOpsController,
    TelegramAPIError,
    TelegramClient,
    parse_command,
    start_chatops_if_configured,
)
from aegisflow.models import ConfigManager, GuardrailDecision, Side, TaskEvent
from aegisflow.storage import Ledger
from aegisflow.workers import (
    CouncilWorker,
    ExecutionRouterWorker,
    SupervisorSettings,
    WorkerSupervisor,
)

GEMINI_KEY = "AIza-test-gemini-secret-123"
OPENROUTER_KEY = "sk-or-test-openrouter-secret-456"
BOT_TOKEN = "123456789:AAH-test_bot_token_value"
CHAT_ID = "424242"


# ----------------------------------------------------------------------------- helpers
@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    """No real keys or tokens may leak into (or out of) the test run."""
    for name in (
        "GEMINI_API_KEY",
        "OPENROUTER_API_KEY",
        "GEMINI_MODEL",
        "OPENROUTER_MODEL",
        "TELEGRAM_BOT_TOKEN",
        "TELEGRAM_CHAT_ID",
        "AEGISFLOW_COUNCIL",
        "AEGISFLOW_COUNCIL_INTERVAL",
        "AEGISFLOW_CHATOPS",
    ):
        monkeypatch.delenv(name, raising=False)


def wait_until(predicate, timeout: float = 5.0, interval: float = 0.01) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return predicate()


def ev(worker="agent_a", asset="EURUSD", risk=0.5, side=Side.BUY, confidence=0.9, **kwargs) -> TaskEvent:
    return TaskEvent(
        source_worker=worker,
        asset_or_entity=asset,
        side=side,
        proposed_risk_pct=risk,
        confidence_score=confidence,
        **kwargs,
    )


def approved_decision(risk=0.5) -> GuardrailDecision:
    return GuardrailDecision(approved=True, reason_code="APPROVED", adjusted_risk_pct=risk, checked_in_ms=0.1)


def rejected_decision() -> GuardrailDecision:
    return GuardrailDecision(approved=False, reason_code="RISK_CAP_EXCEEDED", adjusted_risk_pct=0.0, checked_in_ms=0.1)


def seed_worker(ledger: Ledger, worker: str, approved=0, rejected=0, closed_pnls=(), confidence=0.9) -> None:
    """Write audit rows and settled positions for one worker."""
    for _ in range(approved):
        ledger.log_decision(ev(worker, confidence=confidence), approved_decision())
    for _ in range(rejected):
        ledger.log_decision(ev(worker, risk=5.0, confidence=confidence), rejected_decision())
    for pnl in closed_pnls:
        position_id = ledger.open_position(ev(worker, "USDJPY"), 0.5, hold_sec=0.0)
        assert ledger.close_position(position_id, pnl)


def verdict_payload(regime="risk_on", weights=None, multiplier=1.0, summary="Quant and Risk Officer agree."):
    return {
        "market_regime": regime,
        "recommended_weights": weights or {},
        "risk_multiplier": multiplier,
        "debate_summary": summary,
    }


def gemini_response(payload) -> dict:
    return {"candidates": [{"content": {"parts": [{"text": json.dumps(payload)}]}}]}


def openrouter_response(payload) -> dict:
    return {"choices": [{"message": {"content": json.dumps(payload)}}]}


class FakeHttp:
    """Scripted provider transport: routes are ``(url_substring, response | Exception | callable)``."""

    def __init__(self, routes=()):
        self.routes = list(routes)
        self.calls: list[dict] = []

    def __call__(self, url, headers, payload, timeout):
        self.calls.append({"url": url, "headers": dict(headers), "payload": payload, "timeout": timeout})
        for needle, result in self.routes:
            if needle in url:
                if isinstance(result, Exception):
                    raise result
                if callable(result):
                    return result(url, headers, payload)
                return result
        raise AssertionError(f"unexpected URL {url}")

    def urls(self) -> list[str]:
        return [call["url"] for call in self.calls]


class FakeTelegram:
    """In-process Telegram Bot API."""

    def __init__(self, updates=None):
        self.updates = list(updates or [])
        self.sent: list[dict] = []
        self.calls: list[tuple[str, dict]] = []

    def __call__(self, url, payload, timeout):
        method = url.rsplit("/", 1)[-1]
        self.calls.append((method, dict(payload)))
        if method == "getUpdates":
            offset = payload.get("offset")
            if offset == -1:
                result = self.updates[-1:]
            else:
                result = [u for u in self.updates if offset is None or u["update_id"] >= offset]
            if not result:
                time.sleep(0.01)
            return {"ok": True, "result": result}
        if method == "sendMessage":
            self.sent.append(dict(payload))
            return {"ok": True, "result": {"message_id": len(self.sent)}}
        return {"ok": False, "description": "unknown method"}


def tg_update(update_id: int, text: str, chat_id=int(CHAT_ID)) -> dict:
    return {"update_id": update_id, "message": {"message_id": update_id, "chat": {"id": chat_id}, "text": text}}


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
def weights(tmp_path):
    return WeightStore(tmp_path / "weights.json", reload_interval_sec=0.0)


@pytest.fixture
def service(ledger, config, weights):
    return CouncilService(ledger, config, weights, AICouncil())


@pytest.fixture
def worker_kwargs(tmp_path):
    pause_dir = tmp_path / "worker_pause"
    pause_dir.mkdir()
    return {"stop_event": threading.Event(), "pause_dir": pause_dir, "base_backoff_sec": 0.01, "max_backoff_sec": 0.2}


@pytest.fixture
def supervisor(tmp_path):
    instance = WorkerSupervisor(SupervisorSettings(data_dir=tmp_path / "sup", feed_enabled=False))
    yield instance
    instance.close()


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
    with TestClient(create_app(api_settings)) as test_client:
        yield test_client


def inject(client, **payload):
    body = {"source_worker": "agent_a", "asset_or_entity": "EURUSD", "side": "BUY", "proposed_risk_pct": 0.5}
    body.update(payload)
    response = client.post("/api/v1/events/inject", json=body)
    assert response.status_code == 200, response.text
    return response.json()["decision"]


# ============================================================ 3-tier AI failover chain
def test_tier1_gemini_success_skips_other_tiers():
    http = FakeHttp([("generativelanguage", gemini_response(verdict_payload("risk_on", {"agent_fx": 1.1})))])
    council = AICouncil(gemini_api_key=GEMINI_KEY, openrouter_api_key=OPENROUTER_KEY, http_post=http)
    verdict = council.deliberate({"workers": {}})
    assert verdict.provider_used == "gemini"
    assert verdict.market_regime is MarketRegime.RISK_ON
    assert verdict.recommended_weights == {"agent_fx": 1.1}
    assert len(http.calls) == 1 and "openrouter" not in http.urls()[0]


def test_gemini_key_goes_in_header_never_in_url_or_body():
    http = FakeHttp([("generativelanguage", gemini_response(verdict_payload()))])
    AICouncil(gemini_api_key=GEMINI_KEY, http_post=http).deliberate({"workers": {}})
    call = http.calls[0]
    assert call["headers"]["x-goog-api-key"] == GEMINI_KEY
    assert GEMINI_KEY not in call["url"] and GEMINI_KEY not in json.dumps(call["payload"])
    assert call["url"].startswith("https://generativelanguage.googleapis.com/")
    assert call["payload"]["generationConfig"]["responseMimeType"] == "application/json"


def test_tier1_failure_fails_over_to_tier2_openrouter():
    http = FakeHttp(
        [
            ("generativelanguage", ProviderError("HTTP 503 from provider")),
            ("openrouter.ai", openrouter_response(verdict_payload("choppy", {"agent_fx": 0.9}, 0.85))),
        ]
    )
    council = AICouncil(gemini_api_key=GEMINI_KEY, openrouter_api_key=OPENROUTER_KEY, http_post=http)
    verdict = council.deliberate({"workers": {}})
    assert verdict.provider_used == "openrouter"
    assert verdict.market_regime is MarketRegime.CHOPPY
    assert [a["provider"] for a in council.last_attempts] == ["gemini", "openrouter"]
    assert [a["ok"] for a in council.last_attempts] == [False, True]
    assert http.calls[1]["headers"]["Authorization"] == f"Bearer {OPENROUTER_KEY}"


def test_tier1_and_tier2_failure_fall_back_to_deterministic_heuristic():
    http = FakeHttp(
        [("generativelanguage", TimeoutError("timed out")), ("openrouter.ai", ProviderError("HTTP 429 from provider"))]
    )
    council = AICouncil(gemini_api_key=GEMINI_KEY, openrouter_api_key=OPENROUTER_KEY, http_post=http)
    verdict = council.deliberate({"workers": {}, "totals": {"decisions": 0}})
    assert verdict.provider_used == "deterministic_heuristic"
    assert [a["provider"] for a in council.last_attempts] == ["gemini", "openrouter", "deterministic_heuristic"]
    assert [a["ok"] for a in council.last_attempts] == [False, False, True]


def test_invalid_json_from_tier1_triggers_failover():
    http = FakeHttp(
        [
            ("generativelanguage", {"candidates": [{"content": {"parts": [{"text": "I cannot comply."}]}}]}),
            ("openrouter.ai", openrouter_response(verdict_payload())),
        ]
    )
    council = AICouncil(gemini_api_key=GEMINI_KEY, openrouter_api_key=OPENROUTER_KEY, http_post=http)
    assert council.deliberate({"workers": {}}).provider_used == "openrouter"


def test_schema_violation_from_tier1_triggers_failover():
    bad = verdict_payload(regime="to_the_moon")
    http = FakeHttp(
        [
            ("generativelanguage", gemini_response(bad)),
            ("openrouter.ai", openrouter_response(verdict_payload())),
        ]
    )
    council = AICouncil(gemini_api_key=GEMINI_KEY, openrouter_api_key=OPENROUTER_KEY, http_post=http)
    assert council.deliberate({"workers": {}}).provider_used == "openrouter"
    assert "ValidationError" in council.last_attempts[0]["error"]


def test_unexpected_response_shape_triggers_failover():
    http = FakeHttp([("generativelanguage", {"promptFeedback": {"blockReason": "SAFETY"}})])
    council = AICouncil(gemini_api_key=GEMINI_KEY, http_post=http)
    assert council.deliberate({"workers": {}}).provider_used == "deterministic_heuristic"
    assert "unexpected Gemini response shape" in council.last_attempts[0]["error"]


def test_only_openrouter_key_skips_tier1_and_falls_back_to_heuristic_on_failure():
    http = FakeHttp([("openrouter.ai", ProviderError("HTTP 500 from provider"))])
    council = AICouncil(openrouter_api_key=OPENROUTER_KEY, http_post=http)
    assert council.mode == "live"
    verdict = council.deliberate({"workers": {}})
    assert verdict.provider_used == "deterministic_heuristic"
    assert all("generativelanguage" not in url for url in http.urls())
    assert [a["provider"] for a in council.last_attempts] == ["openrouter", "deterministic_heuristic"]


def test_only_gemini_key_failure_goes_straight_to_heuristic_skipping_tier2():
    http = FakeHttp([("generativelanguage", ProviderError("HTTP 500 from provider"))])
    council = AICouncil(gemini_api_key=GEMINI_KEY, http_post=http)
    assert council.deliberate({"workers": {}}).provider_used == "deterministic_heuristic"
    assert len(http.calls) == 1


def test_api_keys_are_redacted_from_recorded_errors():
    http = FakeHttp([("generativelanguage", RuntimeError(f"connection reset for key={GEMINI_KEY}"))])
    council = AICouncil(gemini_api_key=GEMINI_KEY, http_post=http)
    council.deliberate({"workers": {}})
    error = council.last_attempts[0]["error"]
    assert GEMINI_KEY not in error and "***" in error


def test_describe_never_exposes_key_material():
    council = AICouncil(gemini_api_key=GEMINI_KEY, openrouter_api_key=OPENROUTER_KEY, http_post=FakeHttp())
    blob = json.dumps(council.describe())
    assert GEMINI_KEY not in blob and OPENROUTER_KEY not in blob
    tiers = {t["provider"]: t["configured"] for t in council.describe()["tiers"]}
    assert tiers == {"gemini": True, "openrouter": True, "deterministic_heuristic": True}


def test_markdown_fenced_json_is_accepted():
    fenced = "```json\n" + json.dumps(verdict_payload("risk_off", {}, 0.5)) + "\n```"
    http = FakeHttp([("generativelanguage", {"candidates": [{"content": {"parts": [{"text": fenced}]}}]})])
    verdict = AICouncil(gemini_api_key=GEMINI_KEY, http_post=http).deliberate({"workers": {}})
    assert verdict.provider_used == "gemini" and verdict.market_regime is MarketRegime.RISK_OFF


def test_verdict_latency_is_recorded():
    http = FakeHttp([("generativelanguage", lambda *a: (time.sleep(0.02), gemini_response(verdict_payload()))[1])])
    verdict = AICouncil(gemini_api_key=GEMINI_KEY, http_post=http).deliberate({"workers": {}})
    assert verdict.latency_ms >= 15.0


def test_from_env_reads_keys_and_ignores_blank_values():
    council = AICouncil.from_env({"GEMINI_API_KEY": "  ", "OPENROUTER_API_KEY": ""})
    assert council.mode == "simulated_council"
    live = AICouncil.from_env({"GEMINI_API_KEY": GEMINI_KEY})
    assert live.mode == "live"
    assert {t["provider"]: t["configured"] for t in live.describe()["tiers"]}["gemini"] is True


def test_provider_models_are_validated_against_url_injection():
    http = FakeHttp([("generativelanguage", gemini_response(verdict_payload()))])
    provider = GeminiProvider(GEMINI_KEY, model="../../evil?x=1", http_post=http)
    provider.propose({})
    assert "evil" not in http.calls[0]["url"]
    assert "gemini-2.0-flash" in http.calls[0]["url"]
    router = OpenRouterProvider(OPENROUTER_KEY, model="bad model!", http_post=FakeHttp([("openrouter.ai", openrouter_response(verdict_payload()))]))
    router.propose({})
    assert router._model == "openai/gpt-4o-mini"


# ============================================================ offline simulated council
def test_no_keys_runs_in_simulated_council_mode_with_realistic_debate():
    council = AICouncil.from_env({})
    assert council.mode == "simulated_council"
    snapshot = {
        "totals": {"decisions": 12, "approved": 9, "rejected": 3},
        "workers": {"agent_fx": {"decisions": 12, "rejected": 3, "closed": 4, "pnl_pct": 0.9, "current_weight": 1.0}},
        "portfolio": {"exposure_pct": 0.5, "daily_pnl_pct": 0.3, "active_breakers": []},
        "limits": {"max_daily_drawdown_pct": 2.0},
    }
    verdict = council.deliberate(snapshot)
    assert verdict.provider_used == "simulated_council"
    for role in ("Quant Analyst", "Risk Officer", "Macro Strategist", "Moderator"):
        assert role in verdict.debate_summary
    assert council.last_attempts[0]["provider"] == "simulated_council" and council.last_attempts[0]["ok"]


def test_simulated_council_makes_no_network_calls():
    http = FakeHttp()
    council = AICouncil(http_post=http)
    council.deliberate({"workers": {}})
    assert http.calls == []


def test_simulated_council_is_deterministic_for_identical_telemetry():
    council = AICouncil()
    snapshot = {
        "generated_utc": "2026-01-01T00:00:00+00:00",
        "totals": {"decisions": 8, "approved": 6, "rejected": 2},
        "workers": {"a": {"decisions": 8, "closed": 3, "pnl_pct": -0.6, "current_weight": 1.0}},
        "portfolio": {"daily_pnl_pct": -0.6},
    }
    first = council.deliberate(snapshot)
    second = council.deliberate({**snapshot, "generated_utc": "2030-12-31T23:59:59+00:00"})
    assert first.debate_summary == second.debate_summary
    assert first.recommended_weights == second.recommended_weights


# ============================================================ verdict schema + parsing
def test_verdict_regime_aliases_normalise():
    assert CouncilVerdict.model_validate(verdict_payload("Risk-On")).market_regime is MarketRegime.RISK_ON
    assert CouncilVerdict.model_validate(verdict_payload("volatile")).market_regime is MarketRegime.CHOPPY
    assert CouncilVerdict.model_validate(verdict_payload("BEARISH")).market_regime is MarketRegime.RISK_OFF


def test_verdict_rejects_unknown_regime_and_missing_regime():
    with pytest.raises(ValidationError):
        CouncilVerdict.model_validate(verdict_payload("moonshot"))
    with pytest.raises(ValidationError):
        CouncilVerdict.model_validate({"recommended_weights": {}, "risk_multiplier": 1.0})


def test_verdict_drops_invalid_worker_names_and_non_numeric_weights():
    verdict = CouncilVerdict.model_validate(
        verdict_payload(
            weights={"good": 1.1, "../evil": 1.0, "bad space": 1.0, "nan": float("nan"), "neg": -1, "txt": "abc", "num_str": "0.9"}
        )
    )
    assert verdict.recommended_weights == {"good": 1.1, "num_str": 0.9}


def test_verdict_has_all_required_output_fields():
    fields = set(CouncilVerdict.model_fields)
    assert {"market_regime", "recommended_weights", "risk_multiplier", "debate_summary", "provider_used", "latency_ms"} <= fields


@pytest.mark.parametrize("text", ["", "   ", "no json here", "[1, 2, 3]", "{broken", "42"])
def test_extract_json_object_rejects_garbage(text):
    with pytest.raises(ProviderError):
        extract_json_object(text)


def test_extract_json_object_finds_object_inside_chatter():
    assert extract_json_object('Sure! {"a": 1} hope that helps') == {"a": 1}


# ============================================================ deterministic heuristic
def _snapshot(workers, decisions=10, rejected=0, daily_pnl=0.0, breakers=()):
    return {
        "totals": {"decisions": decisions, "approved": decisions - rejected, "rejected": rejected},
        "workers": workers,
        "portfolio": {"daily_pnl_pct": daily_pnl, "active_breakers": list(breakers), "exposure_pct": 0.0},
        "limits": {"max_daily_drawdown_pct": 2.0},
    }


def test_heuristic_rewards_winners_and_penalises_losers():
    snapshot = _snapshot(
        {
            "agent_win": {"decisions": 6, "rejected": 0, "closed": 4, "pnl_pct": 0.8, "current_weight": 1.0, "avg_confidence": 0.8},
            "agent_loss": {"decisions": 6, "rejected": 0, "closed": 4, "pnl_pct": -0.8, "current_weight": 1.0, "avg_confidence": 0.8},
        }
    )
    weights = heuristic_assessment(snapshot)["recommended_weights"]
    assert weights["agent_win"] == pytest.approx(1.10)
    assert weights["agent_loss"] == pytest.approx(0.85)


def test_heuristic_penalises_heavy_rejection_and_low_confidence():
    snapshot = _snapshot(
        {"agent_noisy": {"decisions": 10, "rejected": 8, "closed": 0, "pnl_pct": 0.0, "current_weight": 1.0, "avg_confidence": 0.3}},
        decisions=10,
        rejected=8,
    )
    assessment = heuristic_assessment(snapshot)
    assert assessment["recommended_weights"]["agent_noisy"] == pytest.approx(0.85)
    assert assessment["market_regime"] == "choppy"


def test_heuristic_breaker_or_drawdown_means_risk_off_and_lower_multiplier():
    by_breaker = heuristic_assessment(_snapshot({}, breakers=["CIRCUIT_BREAKER_DRAWDOWN"]))
    by_drawdown = heuristic_assessment(_snapshot({}, daily_pnl=-1.6))
    for result in (by_breaker, by_drawdown):
        assert result["market_regime"] == "risk_off" and result["risk_multiplier"] < 1.0


def test_heuristic_output_is_always_inside_hard_bounds_and_deterministic():
    worst = _snapshot(
        {"w": {"decisions": 50, "rejected": 50, "closed": 50, "pnl_pct": -500.0, "current_weight": 0.26, "avg_confidence": 0.0}},
        decisions=50,
        rejected=50,
        breakers=["X"],
    )
    best = _snapshot({"w": {"decisions": 50, "rejected": 0, "closed": 50, "pnl_pct": 500.0, "current_weight": 1.24}}, decisions=50)
    for snapshot in (worst, best):
        weight = heuristic_assessment(snapshot)["recommended_weights"]["w"]
        assert WEIGHT_MIN <= weight <= WEIGHT_MAX
        assert heuristic_assessment(snapshot) == heuristic_assessment(snapshot)


def test_heuristic_relaxes_quiet_workers_back_toward_neutral():
    snapshot = _snapshot({"w": {"decisions": 1, "rejected": 0, "closed": 0, "pnl_pct": 0.0, "current_weight": 0.80}}, decisions=1)
    assert heuristic_assessment(snapshot)["recommended_weights"]["w"] == pytest.approx(0.85)


# ============================================================ weights.json store
def test_weight_store_creates_default_file_and_neutral_factors(tmp_path):
    path = tmp_path / "aegisflow_data" / "weights.json"
    store = WeightStore(path)
    assert path.exists()
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["weights"] == {} and data["risk_multiplier"] == 1.0 and data["version"] == 1
    assert store.factor_for("anyone") == 1.0 and store.weight_for("anyone") == 1.0


def test_weight_update_clamps_to_hard_bounds_and_reports_it(weights):
    result = weights.update({"too_high": 9.0, "too_low": 0.0, "fine": 1.1})
    assert result["applied"] == {"too_high": WEIGHT_MAX, "too_low": WEIGHT_MIN, "fine": 1.1}
    assert {item["worker"] for item in result["clamped"]} == {"too_high", "too_low"}
    assert weights.weight_for("too_high") == WEIGHT_MAX and weights.weight_for("too_low") == WEIGHT_MIN


@pytest.mark.parametrize("value", [-0.5, float("nan"), float("inf"), "abc", None, True, [1.0]])
def test_weight_update_rejects_invalid_values_and_keeps_old_weight(weights, value):
    weights.update({"agent_fx": 1.1})
    result = weights.update({"agent_fx": value})
    assert "agent_fx" in result["rejected"]
    assert weights.weight_for("agent_fx") == 1.1


def test_weight_update_rejects_unsafe_worker_names(weights):
    result = weights.update({"../../etc/passwd": 1.0, "a b": 1.0, "ok_name": 1.0})
    assert set(result["rejected"]) == {"../../etc/passwd", "a b"}
    assert list(weights.snapshot()["weights"]) == ["ok_name"]


def test_risk_multiplier_is_clamped_too(weights):
    result = weights.update({}, risk_multiplier=7.5)
    assert result["risk_multiplier"] == WEIGHT_MAX
    assert result["clamped"] == [{"worker": "risk_multiplier", "proposed": 7.5, "applied": WEIGHT_MAX}]
    assert weights.factor_for("unknown") == WEIGHT_MAX


def test_factor_combines_weight_and_multiplier_within_bounds(weights):
    weights.update({"w": 1.1}, risk_multiplier=1.1)
    assert weights.factor_for("w") == pytest.approx(1.21)
    weights.update({"w": 1.25}, risk_multiplier=1.25)
    assert weights.factor_for("w") == WEIGHT_MAX
    weights.update({"w": 0.3}, risk_multiplier=0.5)
    assert weights.factor_for("w") == WEIGHT_MIN


def test_weight_update_is_atomic_and_persists_across_instances(tmp_path):
    path = tmp_path / "weights.json"
    store = WeightStore(path, reload_interval_sec=0.0)
    store.update({"agent_fx": 0.8, "agent_index": 1.2}, risk_multiplier=0.9, source="council:test")
    assert not (tmp_path / "weights.json.tmp").exists()
    on_disk = json.loads(path.read_text(encoding="utf-8"))
    assert on_disk["weights"] == {"agent_fx": 0.8, "agent_index": 1.2} and on_disk["source"] == "council:test"
    reopened = WeightStore(path, reload_interval_sec=0.0)
    assert reopened.weights() == {"agent_fx": 0.8, "agent_index": 1.2}
    assert reopened.snapshot()["risk_multiplier"] == 0.9


def test_failed_write_leaves_file_and_memory_untouched(tmp_path, monkeypatch):
    path = tmp_path / "weights.json"
    store = WeightStore(path, reload_interval_sec=0.0)
    store.update({"agent_fx": 0.8})
    before = path.read_text(encoding="utf-8")

    def boom(*_args, **_kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError):
        store.update({"agent_fx": 0.3})
    monkeypatch.undo()
    assert path.read_text(encoding="utf-8") == before
    assert store.weight_for("agent_fx") == 0.8
    assert not (tmp_path / "weights.json.tmp").exists()


def test_malformed_weights_file_keeps_last_good_state_and_reports_error(tmp_path):
    path = tmp_path / "weights.json"
    store = WeightStore(path, reload_interval_sec=0.0)
    store.update({"agent_fx": 0.8})
    path.write_text("{ not json", encoding="utf-8")
    assert store.weight_for("agent_fx") == 0.8
    assert store.snapshot()["last_error"] is not None


def test_out_of_bounds_values_in_hand_edited_file_are_clamped_on_load(tmp_path):
    path = tmp_path / "weights.json"
    path.write_text(json.dumps({"risk_multiplier": 50, "weights": {"a": 99, "b": 0.001, "c": "bad"}}), encoding="utf-8")
    store = WeightStore(path, reload_interval_sec=0.0)
    assert store.weights() == {"a": WEIGHT_MAX, "b": WEIGHT_MIN}
    assert store.snapshot()["risk_multiplier"] == WEIGHT_MAX


def test_external_edits_are_hot_reloaded(tmp_path):
    path = tmp_path / "weights.json"
    store = WeightStore(path, reload_interval_sec=0.0)
    path.write_text(json.dumps({"risk_multiplier": 1.0, "weights": {"agent_fx": 0.5, "agent_extra_long_name": 0.6}}), encoding="utf-8")
    assert store.weight_for("agent_fx") == 0.5


def test_concurrent_updates_never_corrupt_weights_json(tmp_path):
    path = tmp_path / "weights.json"
    store = WeightStore(path, reload_interval_sec=0.0)

    def hammer(index: int) -> None:
        for step in range(10):
            store.update({f"worker_{index}": 0.5 + step * 0.05})

    threads = [threading.Thread(target=hammer, args=(i,)) for i in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    data = json.loads(path.read_text(encoding="utf-8"))
    assert set(data["weights"]) == {f"worker_{i}" for i in range(8)}
    assert all(WEIGHT_MIN <= value <= WEIGHT_MAX for value in data["weights"].values())


def test_weight_store_reset_restores_defaults(weights):
    weights.update({"agent_fx": 0.5}, risk_multiplier=0.8)
    weights.reset()
    assert weights.weights() == {} and weights.snapshot()["risk_multiplier"] == 1.0


def test_clamp_weight_bounds():
    assert clamp_weight(-3) == WEIGHT_MIN and clamp_weight(99) == WEIGHT_MAX and clamp_weight(1.0) == 1.0
    assert (WEIGHT_MIN, WEIGHT_MAX) == (0.25, 1.25)


# ============================================================ closed-loop tuner service
def test_snapshot_reads_audit_decisions_and_exposure_pnl_from_ledger(ledger, service):
    seed_worker(ledger, "agent_fx", approved=4, rejected=2, closed_pnls=(0.3, -0.1, 0.2))
    seed_worker(ledger, "agent_index", approved=1, closed_pnls=(-0.4,))
    snapshot = service.build_snapshot()
    fx = snapshot["workers"]["agent_fx"]
    assert (fx["decisions"], fx["approved"], fx["rejected"]) == (6, 4, 2)
    assert fx["closed"] == 3 and fx["wins"] == 2 and fx["pnl_pct"] == pytest.approx(0.4)
    assert snapshot["workers"]["agent_index"]["pnl_pct"] == pytest.approx(-0.4)
    assert snapshot["totals"]["decisions"] == 7 and snapshot["totals"]["closed_positions"] == 4
    assert snapshot["portfolio"]["daily_pnl_pct"] == pytest.approx(0.0, abs=1e-9)
    assert len(recent_closed_positions(ledger)) == 4


def test_run_audit_updates_weights_json_and_records_history(ledger, service, weights):
    seed_worker(ledger, "agent_win", approved=6, closed_pnls=(0.3, 0.3, 0.3, 0.3))
    seed_worker(ledger, "agent_loss", approved=6, closed_pnls=(-0.3, -0.3, -0.3, -0.3))
    record = service.run_audit(trigger="test")
    assert record["id"] == 1 and record["trigger"] == "test" and record["mode"] == "simulated_council"
    assert record["verdict"]["provider_used"] == "simulated_council"
    assert weights.weight_for("agent_win") == pytest.approx(1.10)
    assert weights.weight_for("agent_loss") == pytest.approx(0.85)
    assert record["update"]["previous"] == {}
    assert service.latest()["id"] == 1 and len(service.history()) == 1


def test_closed_loop_weights_never_leave_hard_bounds_over_many_runs(ledger, service, weights):
    seed_worker(ledger, "agent_loss", approved=8, rejected=8, closed_pnls=(-0.5,) * 6, confidence=0.1)
    for _ in range(40):
        service.run_audit()
    assert weights.weight_for("agent_loss") == WEIGHT_MIN
    seed_worker(ledger, "agent_star", approved=8, closed_pnls=(0.5,) * 6)
    for _ in range(40):
        service.run_audit()
    assert WEIGHT_MIN <= weights.weight_for("agent_star") <= WEIGHT_MAX
    assert weights.weight_for("agent_loss") >= WEIGHT_MIN


def test_out_of_bounds_ai_proposals_are_clamped_and_reported(ledger, config, weights):
    seed_worker(ledger, "agent_fx", approved=2)
    http = FakeHttp([("generativelanguage", gemini_response(verdict_payload("risk_on", {"agent_fx": 5.0}, 9.0)))])
    service = CouncilService(ledger, config, weights, AICouncil(gemini_api_key=GEMINI_KEY, http_post=http))
    record = service.run_audit()
    assert record["verdict"]["provider_used"] == "gemini"
    assert weights.weight_for("agent_fx") == WEIGHT_MAX
    assert weights.snapshot()["risk_multiplier"] == WEIGHT_MAX
    assert {c["worker"] for c in record["update"]["clamped"]} == {"agent_fx", "risk_multiplier"}


def test_ai_proposals_for_unknown_workers_are_ignored(ledger, config, weights):
    seed_worker(ledger, "agent_fx", approved=2)
    payload = verdict_payload("neutral", {"agent_fx": 0.9, "ghost_worker": 0.5})
    http = FakeHttp([("generativelanguage", gemini_response(payload))])
    service = CouncilService(ledger, config, weights, AICouncil(gemini_api_key=GEMINI_KEY, http_post=http))
    record = service.run_audit()
    assert record["update"]["ignored_unknown"] == ["ghost_worker"]
    assert "ghost_worker" not in weights.weights() and weights.weight_for("agent_fx") == 0.9


def test_council_never_changes_guardrail_config(ledger, config, weights):
    seed_worker(ledger, "agent_fx", approved=2)
    before = config.get().model_dump()
    http = FakeHttp([("generativelanguage", gemini_response({**verdict_payload(), "max_total_exposure_pct": 99}))])
    CouncilService(ledger, config, weights, AICouncil(gemini_api_key=GEMINI_KEY, http_post=http)).run_audit()
    assert config.get().model_dump() == before


def test_run_audit_survives_total_provider_failure(ledger, config, weights):
    http = FakeHttp([("generativelanguage", ProviderError("down")), ("openrouter.ai", ProviderError("down"))])
    council = AICouncil(gemini_api_key=GEMINI_KEY, openrouter_api_key=OPENROUTER_KEY, http_post=http)
    record = CouncilService(ledger, config, weights, council).run_audit()
    assert record["verdict"]["provider_used"] == "deterministic_heuristic"
    assert [a["ok"] for a in record["attempts"]] == [False, False, True]


def test_history_is_newest_first_limited_and_persisted(tmp_path, ledger, config, weights):
    history_path = tmp_path / "council_history.jsonl"
    service = CouncilService(ledger, config, weights, AICouncil(), history_path=history_path)
    for _ in range(5):
        service.run_audit()
    assert [item["id"] for item in service.history(limit=3)] == [5, 4, 3]
    reopened = CouncilService(ledger, config, weights, AICouncil(), history_path=history_path)
    assert [item["id"] for item in reopened.history(limit=10)] == [5, 4, 3, 2, 1]
    assert reopened.run_audit()["id"] == 6


def test_clear_history_removes_runs_and_file(tmp_path, ledger, config, weights):
    history_path = tmp_path / "council_history.jsonl"
    service = CouncilService(ledger, config, weights, AICouncil(), history_path=history_path)
    service.run_audit()
    service.clear_history()
    assert service.history() == [] and service.latest() is None and not history_path.exists()


# ============================================================ router weight scaling (guardrail-capped)
@pytest.fixture
def router_parts(tmp_path, ledger, config, worker_kwargs):
    import queue

    from aegisflow.guardrails import GuardrailEngine

    pause_dir = tmp_path / "pause"
    pause_dir.mkdir()
    engine = GuardrailEngine(config, ledger, pause_dir)
    store = WeightStore(tmp_path / "w.json", reload_interval_sec=0.0)
    router = ExecutionRouterWorker(
        queue.Queue(), engine, ledger, hold_range_sec=(600.0, 900.0), weights=store, config=config, **worker_kwargs
    )
    return router, store, ledger, config


def test_router_scales_approved_risk_down_by_worker_weight(router_parts):
    router, store, ledger, _ = router_parts
    store.update({"agent_a": 0.5})
    decision = router.process(ev("agent_a", risk=0.5))
    assert decision.approved and decision.adjusted_risk_pct == pytest.approx(0.25)
    assert ledger.open_positions()[0]["risk_pct"] == pytest.approx(0.25)
    assert ledger.query_audit(limit=1)[0]["adjusted_risk_pct"] == pytest.approx(0.25)


def test_router_scales_up_but_never_beyond_single_risk_cap(router_parts):
    router, store, ledger, config = router_parts
    store.update({"agent_a": 1.25})
    decision = router.process(ev("agent_a", risk=0.4))
    assert decision.adjusted_risk_pct == pytest.approx(0.5)  # 0.4 * 1.25
    capped = router.process(ev("agent_a", asset="USTEC", risk=1.0))
    assert capped.adjusted_risk_pct == pytest.approx(config.get().max_single_risk_pct)  # 1.25 would exceed the 1.0% cap


def test_router_scale_up_never_exceeds_exposure_headroom(router_parts):
    router, store, ledger, config = router_parts
    config.update(max_total_exposure_pct=1.0)
    store.update({"agent_b": 1.25})
    assert router.process(ev("agent_x", asset="XAUUSD", risk=0.5)).approved
    decision = router.process(ev("agent_b", asset="USTEC", risk=0.5))
    assert decision.approved and decision.adjusted_risk_pct == pytest.approx(0.5)  # headroom is only 0.5
    assert ledger.current_exposure_pct() <= 1.0 + 1e-9


def test_rejected_events_are_never_resized_or_opened(router_parts):
    router, store, ledger, _ = router_parts
    store.update({"agent_a": 1.25})
    decision = router.process(ev("agent_a", risk=5.0))
    assert not decision.approved and decision.reason_code == "RISK_CAP_EXCEEDED" and decision.adjusted_risk_pct == 0.0
    assert ledger.open_positions() == []


def test_default_weights_leave_router_behaviour_unchanged(router_parts):
    router, _, ledger, _ = router_parts
    decision = router.process(ev("agent_a", risk=0.5))
    assert decision.approved and decision.adjusted_risk_pct == 0.5
    assert ledger.open_positions()[0]["risk_pct"] == 0.5


def test_only_the_active_workers_weight_applies(router_parts):
    router, store, ledger, _ = router_parts
    store.update({"agent_other": 0.25})
    assert router.process(ev("agent_a", risk=0.5)).adjusted_risk_pct == 0.5


def test_global_risk_multiplier_scales_every_worker(router_parts):
    router, store, _, _ = router_parts
    store.update({}, risk_multiplier=0.5)
    assert router.process(ev("agent_a", risk=0.8)).adjusted_risk_pct == pytest.approx(0.4)


# ============================================================ CouncilWorker + supervisor wiring
def test_supervisor_excludes_council_worker_by_default(supervisor):
    assert {w.name for w in supervisor.workers()} == {"execution_router", "watchdog"}
    assert supervisor.council.mode == "simulated_council"


def test_supervisor_includes_council_worker_when_enabled(tmp_path):
    settings = SupervisorSettings(data_dir=tmp_path / "c", feed_enabled=False, council_enabled=True)
    instance = WorkerSupervisor(settings)
    try:
        assert {w.name for w in instance.workers()} == {"execution_router", "council", "watchdog"}
        assert isinstance(instance.get_worker("council"), CouncilWorker)
    finally:
        instance.close()


def test_council_worker_runs_scheduled_audits_and_stops_cleanly(tmp_path):
    settings = SupervisorSettings(
        data_dir=tmp_path / "cw",
        feed_enabled=False,
        council_enabled=True,
        council_interval_sec=0.05,
        council_initial_delay_sec=0.0,
        watchdog_interval_sec=0.1,
    )
    instance = WorkerSupervisor(settings)
    instance.start()
    try:
        assert wait_until(lambda: len(instance.council_service.history(limit=50)) >= 3, timeout=8)
        assert all(item["trigger"] == "scheduled" for item in instance.council_service.history(limit=50))
        # history is appended inside run_audit, a moment before the worker bumps its own counter
        assert wait_until(
            lambda: next(v for v in instance.worker_views() if v["worker_name"] == "council")["processed_count"] >= 3
        )
        view = next(v for v in instance.worker_views() if v["worker_name"] == "council")
        assert view["error_count"] == 0
    finally:
        still_alive = instance.stop()
    assert still_alive == []
    instance.close()


def test_council_worker_audit_failure_is_counted_not_fatal(worker_kwargs):
    class ExplodingService:
        def run_audit(self, trigger="scheduled"):
            raise RuntimeError("ledger offline")

    worker = CouncilWorker(ExplodingService(), interval_sec=0.01, initial_delay_sec=0.0, **worker_kwargs)
    assert worker.run_once() is None
    assert worker.heartbeat().error_count == 1
    assert "ledger offline" in worker.details()["last_error"]


def test_council_worker_run_once_returns_record(service, worker_kwargs):
    worker = CouncilWorker(service, interval_sec=60.0, initial_delay_sec=60.0, **worker_kwargs)
    record = worker.run_once()
    assert record is not None and record["id"] == 1 and worker.last_run == record
    assert worker.heartbeat().processed_count == 1


def test_reset_demo_clears_weights_and_council_history(supervisor):
    supervisor.weights.update({"agent_fx": 0.5})
    supervisor.council_service.run_audit()
    supervisor.reset_demo(seed=False)
    assert supervisor.weights.weights() == {} and supervisor.council_service.history() == []


def test_settings_from_env_reads_milestone2_flags(monkeypatch):
    monkeypatch.setenv("AEGISFLOW_COUNCIL", "true")
    monkeypatch.setenv("AEGISFLOW_COUNCIL_INTERVAL", "42")
    monkeypatch.setenv("AEGISFLOW_CHATOPS", "1")
    settings = SupervisorSettings.from_env()
    assert settings.council_enabled and settings.council_interval_sec == 42.0 and settings.chatops_enabled
    assert settings.weights_path.name == "weights.json"


# ============================================================ ChatOps: parsing + commands
@pytest.mark.parametrize(
    ("text", "name", "args"),
    [
        ("/status", "status", ()),
        ("/PAUSE agent_fx", "pause", ("agent_fx",)),
        ("/pause@AegisBot agent_fx", "pause", ("agent_fx",)),
        ("  /resume   ", "resume", ()),
        ("/council run", "council", ("run",)),
    ],
)
def test_parse_command_variants(text, name, args):
    parsed = parse_command(text)
    assert parsed is not None and parsed.name == name and parsed.args == args


@pytest.mark.parametrize("text", ["hello", "", "/", "/123", "status", None, 42, "/bad-name"])
def test_parse_command_ignores_non_commands(text):
    assert parse_command(text) is None


def test_status_command_reports_overview(supervisor):
    supervisor.process_event(ev("agent_a", risk=0.5))
    reply = ChatOpsController(supervisor).handle_text("/status")
    assert "AegisFlow status" in reply and "Exposure: 0.50%" in reply
    assert "Global pause: OFF" in reply and "AI Council: simulated_council" in reply


def test_workers_and_guardrails_commands(supervisor):
    controller = ChatOpsController(supervisor)
    workers = controller.handle_text("/workers")
    assert "execution_router" in workers and "watchdog" in workers
    guardrails = controller.handle_text("/guardrails")
    assert "Max total exposure: 3.0%" in guardrails and "Active breakers: none" in guardrails


def test_pause_and_resume_global(supervisor):
    controller = ChatOpsController(supervisor)
    assert "Global pause ON" in controller.handle_text("/pause")
    assert supervisor.config.get().global_pause is True
    assert supervisor.process_event(ev()).reason_code == "GLOBAL_PAUSE"
    assert "Global pause OFF" in controller.handle_text("/resume")
    assert supervisor.config.get().global_pause is False


def test_pause_and_resume_single_worker(supervisor):
    controller = ChatOpsController(supervisor)
    assert "agent_fx paused" in controller.handle_text("/pause agent_fx")
    assert supervisor.engine.is_worker_paused("agent_fx")
    assert supervisor.process_event(ev("agent_fx")).reason_code == "WORKER_PAUSED"
    assert "agent_fx resumed" in controller.handle_text("/resume agent_fx")
    assert not supervisor.engine.is_worker_paused("agent_fx")
    assert "was not paused" in controller.handle_text("/resume agent_fx")


@pytest.mark.parametrize("arg", ["../evil", "a/b", "x" * 65, "bad;name"])
def test_pause_rejects_unsafe_worker_names(supervisor, arg):
    reply = ChatOpsController(supervisor).handle_text(f"/pause {arg}")
    assert "Invalid worker name" in reply
    assert supervisor.engine.paused_workers() == []


def test_pause_with_too_many_arguments_shows_usage(supervisor):
    assert ChatOpsController(supervisor).handle_text("/pause a b").startswith("Usage: /pause")


def test_council_command_shows_latest_and_can_run(supervisor):
    controller = ChatOpsController(supervisor)
    assert "No AI Council audit yet" in controller.handle_text("/council")
    ran = controller.handle_text("/council run")
    assert "Audit complete." in ran and "AI Council run #1" in ran and "simulated_council" in ran
    latest = controller.handle_text("/council")
    assert "AI Council run #1" in latest and "Regime:" in latest and "Moderator" in latest
    assert controller.handle_text("/council bogus").startswith("Usage: /council")


def test_unknown_command_and_plain_text(supervisor):
    controller = ChatOpsController(supervisor)
    assert "Unknown command /launch" in controller.handle_text("/launch")
    assert "/status" in controller.handle_text("/help")
    assert controller.handle_text("just chatting") is None


# ============================================================ ChatOps: bot + optional start
def test_bot_executes_commands_from_authorised_chat_only(supervisor):
    fake = FakeTelegram([tg_update(1, "/pause agent_fx"), tg_update(2, "/pause agent_evil", chat_id=999), tg_update(3, "hello")])
    bot = ChatOpsBot(ChatOpsController(supervisor), TelegramClient(BOT_TOKEN, post=fake), CHAT_ID)
    assert bot.poll_once() == 1
    assert supervisor.engine.is_worker_paused("agent_fx") and not supervisor.engine.is_worker_paused("agent_evil")
    assert len(fake.sent) == 1 and fake.sent[0]["chat_id"] == CHAT_ID and "agent_fx paused" in fake.sent[0]["text"]


def test_bot_advances_offset_and_never_replays_updates(supervisor):
    fake = FakeTelegram([tg_update(10, "/status")])
    bot = ChatOpsBot(ChatOpsController(supervisor), TelegramClient(BOT_TOKEN, post=fake), CHAT_ID)
    assert bot.poll_once() == 1
    assert bot.poll_once() == 0
    assert [p.get("offset") for m, p in fake.calls if m == "getUpdates"] == [None, 11]
    assert len(fake.sent) == 1


def test_bot_can_skip_backlog_queued_while_offline(supervisor):
    fake = FakeTelegram([tg_update(1, "/pause"), tg_update(2, "/pause agent_fx")])
    bot = ChatOpsBot(ChatOpsController(supervisor), TelegramClient(BOT_TOKEN, post=fake), CHAT_ID, skip_backlog=True)
    assert bot.poll_once() == 0
    assert supervisor.config.get().global_pause is False and fake.sent == []
    fake.updates.append(tg_update(3, "/status"))
    assert bot.poll_once() == 1


def test_bot_survives_send_failures(supervisor):
    class FlakySend(FakeTelegram):
        def __call__(self, url, payload, timeout):
            if url.endswith("sendMessage"):
                return {"ok": False, "description": "chat not found"}
            return super().__call__(url, payload, timeout)

    fake = FlakySend([tg_update(1, "/status")])
    bot = ChatOpsBot(ChatOpsController(supervisor), TelegramClient(BOT_TOKEN, post=fake), CHAT_ID)
    assert bot.poll_once() == 1


def test_telegram_client_redacts_token_from_transport_errors():
    def leaky(url, payload, timeout):
        raise RuntimeError(f"cannot reach {url}")

    client = TelegramClient(BOT_TOKEN, post=leaky)
    with pytest.raises(TelegramAPIError) as info:
        client.send_message(CHAT_ID, "hi")
    assert BOT_TOKEN not in str(info.value) and "***" in str(info.value)


def test_telegram_client_truncates_long_messages():
    fake = FakeTelegram()
    TelegramClient(BOT_TOKEN, post=fake).send_message(CHAT_ID, "x" * 9000)
    assert len(fake.sent[0]["text"]) <= 4000


def test_chatops_skipped_cleanly_without_env_vars(supervisor, caplog):
    with caplog.at_level("INFO", logger="aegisflow.chatops"):
        assert start_chatops_if_configured(supervisor, env={}) is None
        assert start_chatops_if_configured(supervisor, env={"TELEGRAM_BOT_TOKEN": BOT_TOKEN}) is None
        assert start_chatops_if_configured(supervisor, env={"TELEGRAM_CHAT_ID": CHAT_ID}) is None
    assert "ChatOps disabled" in caplog.text


def test_chatops_rejects_malformed_credentials(supervisor):
    assert start_chatops_if_configured(supervisor, env={"TELEGRAM_BOT_TOKEN": "bad token!", "TELEGRAM_CHAT_ID": CHAT_ID}) is None
    assert start_chatops_if_configured(supervisor, env={"TELEGRAM_BOT_TOKEN": BOT_TOKEN, "TELEGRAM_CHAT_ID": "@channel"}) is None


def test_chatops_starts_polls_and_stops_when_configured(supervisor, caplog):
    fake = FakeTelegram([])
    env = {"TELEGRAM_BOT_TOKEN": BOT_TOKEN, "TELEGRAM_CHAT_ID": CHAT_ID}
    with caplog.at_level("INFO", logger="aegisflow.chatops"):
        bot = start_chatops_if_configured(supervisor, env=env, post=fake)
    assert bot is not None and bot.is_alive()
    try:
        fake.updates.append(tg_update(5, "/workers"))
        assert wait_until(lambda: len(fake.sent) == 1, timeout=5)
        assert "execution_router" in fake.sent[0]["text"]
    finally:
        bot.stop()
    assert not bot.is_alive()
    assert BOT_TOKEN not in caplog.text


# ============================================================ REST: /api/v1/council/*
def test_council_endpoints_are_in_openapi(client):
    paths = client.get("/openapi.json").json()["paths"]
    for route in ("/api/v1/council/run", "/api/v1/council/history", "/api/v1/council/weights"):
        assert route in paths


def test_post_council_run_returns_verdict_in_simulated_mode(client):
    response = client.post("/api/v1/council/run")
    assert response.status_code == 200
    body = response.json()
    assert body["id"] == 1 and body["mode"] == "simulated_council" and body["trigger"] == "api"
    verdict = body["verdict"]
    for field in ("market_regime", "recommended_weights", "risk_multiplier", "debate_summary", "provider_used", "latency_ms"):
        assert field in verdict
    assert verdict["provider_used"] == "simulated_council" and verdict["latency_ms"] >= 0
    assert "update" in body and "attempts" in body


def test_get_council_weights_defaults_and_bounds(client):
    body = client.get("/api/v1/council/weights").json()
    assert body["weights"] == {} and body["risk_multiplier"] == 1.0
    assert body["bounds"] == {"min": 0.25, "max": 1.25} and body["mode"] == "simulated_council"


def test_council_history_is_newest_first_and_validates_limit(client):
    assert client.get("/api/v1/council/history").json()["items"] == []
    for _ in range(3):
        assert client.post("/api/v1/council/run").status_code == 200
    body = client.get("/api/v1/council/history?limit=2").json()
    assert [item["id"] for item in body["items"]] == [3, 2] and body["count"] == 2 and body["mode"] == "simulated_council"
    assert client.get("/api/v1/council/history?limit=0").status_code == 422
    assert client.get("/api/v1/council/history?limit=201").status_code == 422


def test_closed_loop_end_to_end_through_the_api(client):
    for _ in range(6):  # oversized events: every one is rejected by the risk cap
        assert inject(client, source_worker="agent_bad", asset_or_entity="BTCUSD", proposed_risk_pct=5.0)["approved"] is False
    run = client.post("/api/v1/council/run").json()
    assert run["data"]["decisions"] == 6
    weights = client.get("/api/v1/council/weights").json()
    assert weights["weights"]["agent_bad"] < 1.0
    assert WEIGHT_MIN <= weights["weights"]["agent_bad"] <= WEIGHT_MAX
    assert weights["source"].startswith("council:")


def test_tuned_weight_scales_live_injected_events_but_guardrails_still_cap(client):
    supervisor = client.app.state.supervisor
    supervisor.weights.update({"agent_a": 0.5})
    assert inject(client, proposed_risk_pct=0.8)["adjusted_risk_pct"] == pytest.approx(0.4)
    supervisor.weights.update({"agent_a": 1.25})
    assert inject(client, asset_or_entity="XAUUSD", proposed_risk_pct=1.0)["adjusted_risk_pct"] == pytest.approx(1.0)
    assert inject(client, asset_or_entity="USTEC", proposed_risk_pct=5.0)["reason_code"] == "RISK_CAP_EXCEEDED"


def test_council_run_with_failing_gemini_uses_deterministic_fallback_via_api(api_settings):
    http = FakeHttp([("generativelanguage", ProviderError("HTTP 503 from provider"))])
    council = AICouncil(gemini_api_key=GEMINI_KEY, http_post=http)
    with TestClient(create_app(api_settings, council=council)) as test_client:
        body = test_client.post("/api/v1/council/run").json()
        assert body["mode"] == "live" and body["verdict"]["provider_used"] == "deterministic_heuristic"
        assert [a["provider"] for a in body["attempts"]] == ["gemini", "deterministic_heuristic"]
        assert GEMINI_KEY not in json.dumps(body)


def test_council_run_prefers_tier1_when_available_via_api(api_settings):
    http = FakeHttp([("generativelanguage", gemini_response(verdict_payload("risk_on", {}, 1.1, "Gemini says go.")))])
    council = AICouncil(gemini_api_key=GEMINI_KEY, http_post=http)
    with TestClient(create_app(api_settings, council=council)) as test_client:
        body = test_client.post("/api/v1/council/run").json()
        assert body["verdict"]["provider_used"] == "gemini" and body["verdict"]["debate_summary"] == "Gemini says go."
        assert test_client.get("/api/v1/council/weights").json()["risk_multiplier"] == 1.1


def test_milestone1_endpoints_and_worker_counts_are_unchanged(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["total_workers"] == 2 and body["active_workers"] == 2
    names = {w["worker_name"] for w in client.get("/api/v1/workers").json()["workers"]}
    assert names == {"execution_router", "watchdog"}


def test_api_with_council_worker_enabled_lists_it(api_settings):
    api_settings.council_enabled = True
    api_settings.council_initial_delay_sec = 60.0
    with TestClient(create_app(api_settings)) as test_client:
        names = {w["worker_name"] for w in test_client.get("/api/v1/workers").json()["workers"]}
        assert names == {"execution_router", "council", "watchdog"}
        assert test_client.get("/health").json()["total_workers"] == 3


def test_lifespan_starts_and_stops_chatops_when_enabled(api_settings, monkeypatch):
    fake = FakeTelegram([])
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", BOT_TOKEN)
    monkeypatch.setenv("TELEGRAM_CHAT_ID", CHAT_ID)
    monkeypatch.setattr("aegisflow.chatops.default_telegram_post", fake)
    api_settings.chatops_enabled = True
    app = create_app(api_settings)
    with TestClient(app):
        bot = app.state.chatops
        assert bot is not None and bot.is_alive()
    assert not bot.is_alive()


def test_lifespan_skips_chatops_by_default_even_if_env_is_set(api_settings, monkeypatch):
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", BOT_TOKEN)
    monkeypatch.setenv("TELEGRAM_CHAT_ID", CHAT_ID)
    app = create_app(api_settings)
    with TestClient(app):
        assert app.state.chatops is None


def test_math_sanity_of_bounds_constants():
    assert math.isclose(WEIGHT_MIN * 4, 1.0) and math.isclose(WEIGHT_MAX * 0.8, 1.0)
