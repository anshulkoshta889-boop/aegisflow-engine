"""Milestone 3 tests: Mission Control UI, Docker packaging, README and M1/M2 regression checks.

The suite is self-contained: it builds its own app (feed, council worker and ChatOps off,
temporary data dir, no provider API keys) so it never touches the network or your real ledger.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import aegisflow
from aegisflow.api import DASHBOARD_FILE, create_app
from aegisflow.workers import SupervisorSettings

ROOT = Path(__file__).resolve().parents[1]
STATIC_INDEX = Path(aegisflow.__file__).resolve().parent / "static" / "index.html"


# ------------------------------------------------------------------------------ fixtures
@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    settings = SupervisorSettings(
        data_dir=tmp_path / "data",
        feed_enabled=False,
        council_enabled=False,
        chatops_enabled=False,
        rng_seed=7,
    )
    app = create_app(settings)
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture(scope="module")
def html() -> str:
    return STATIC_INDEX.read_text(encoding="utf-8")


def _read(name: str) -> str:
    return (ROOT / name).read_text(encoding="utf-8")


def _flatten(value) -> str:
    return json.dumps(value, default=str)


# ------------------------------------------------------------------- GET / (Mission Control)
def test_root_serves_html_dashboard(client):
    response = client.get("/")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert "<!DOCTYPE html>" in response.text


def test_root_body_matches_static_file(client):
    assert DASHBOARD_FILE == STATIC_INDEX
    assert client.get("/").text == STATIC_INDEX.read_text(encoding="utf-8")


def test_root_is_not_cached(client):
    assert "no-store" in client.get("/").headers.get("cache-control", "")


def test_root_is_hidden_from_openapi_schema(client):
    paths = client.get("/openapi.json").json()["paths"]
    assert "/" not in paths
    assert "/api/v1/events/inject" in paths


def test_dashboard_has_title_and_tailwind_cdn_without_build_step(html):
    assert "<title>AegisFlow Mission Control</title>" in html
    assert "https://cdn.tailwindcss.com" in html
    assert not (ROOT / "package.json").exists(), "Milestone 3 must stay zero-npm"
    assert "<script" in html and "</script>" in html


def test_dashboard_references_all_required_endpoints(html):
    required = [
        "/ws/telemetry",
        "/health",
        "/api/v1/workers",
        "/api/v1/guardrails/status",
        "/api/v1/audit",
        "/api/v1/events/inject",
        "/api/v1/control/pause",
        "/api/v1/control/resume",
        "/api/v1/control/reset-demo",
        "/api/v1/control/crash",
        "/api/v1/council/run",
        "/api/v1/council/history",
        "/api/v1/council/weights",
    ]
    missing = [path for path in required if path not in html]
    assert not missing, f"dashboard does not reference: {missing}"


def test_dashboard_has_demo_bar_controls(html):
    for label in (
        "Inject Oversized 5.0% Risk Trade",
        "Inject Valid 0.5% Trade",
        "Run AI Council Audit Now",
        "Global Pause",
        "Reset Demo",
    ):
        assert label in html, f"missing demo control: {label}"
    for element_id in ("btn-inject-bad", "btn-inject-good", "btn-council", "btn-pause", "btn-reset"):
        assert f'id="{element_id}"' in html


def test_dashboard_has_four_kpi_cards_and_states(html):
    for element_id in ("kpi-exposure", "kpi-pnl", "kpi-guard", "kpi-council"):
        assert f'id="{element_id}"' in html
    for token in ("3.0%", "0.25x", "1.25x", "ACTIVE", "TRIPPED", "GLOBAL PAUSE", "AI Council"):
        assert token in html


def test_dashboard_has_live_badge_websocket_and_polling_fallback(html):
    assert "new WebSocket(" in html
    assert "LIVE" in html and "RECONNECTING" in html
    assert "setInterval(refreshRest" in html, "REST polling fallback must be wired"


def test_dashboard_has_worker_grid_and_ledger_columns(html):
    assert 'id="workers-body"' in html and 'id="ledger-body"' in html
    for column in ("Uptime", "Processed", "Tuned weight", "Reason code", "Latency"):
        assert column in html


def test_every_api_path_in_dashboard_is_a_real_route(client, html):
    """Every endpoint the dashboard calls must exist (REST via OpenAPI, WebSocket via a real connect)."""
    referenced = set(re.findall(r"/(?:api/v1/[A-Za-z0-9_\-/]*[A-Za-z0-9_\-]|health|ws/telemetry)", html))
    assert referenced, "no endpoints found in dashboard"
    rest_paths = {path for path in referenced if not path.startswith("/ws/")}
    ws_paths = referenced - rest_paths

    documented = set(client.get("/openapi.json").json()["paths"])
    unknown = sorted(path for path in rest_paths if path not in documented)
    assert not unknown, f"dashboard references REST routes that do not exist: {unknown}"

    for path in sorted(ws_paths):
        with client.websocket_connect(path) as ws:
            assert ws.receive_json()["type"] == "telemetry"


# ------------------------------------------------------------------ Docker & packaging files
def test_dockerfile_is_slim_python_311_non_root_with_healthcheck():
    text = _read("Dockerfile")
    assert re.search(r"^FROM python:3\.11-slim", text, re.M)
    assert re.search(r"^USER\s+(?!root\b)\S+", text, re.M), "container must drop root"
    assert re.search(r"^EXPOSE 8000", text, re.M)
    assert "HEALTHCHECK" in text and "/health" in text
    assert re.search(r"^COPY .*aegisflow/", text, re.M)
    assert re.search(r"^COPY .*run\.py", text, re.M)
    assert "requirements.txt" in text
    assert "run.py" in text and "0.0.0.0" in text


def test_docker_compose_exposes_port_mounts_data_and_passes_env():
    text = _read("docker-compose.yml")
    assert "services:" in text and "aegisflow:" in text
    assert "8000:8000" in text
    assert "./aegisflow_data:/app/aegisflow_data" in text
    for key in ("GEMINI_API_KEY", "OPENROUTER_API_KEY", "TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID"):
        assert key in text


def test_docker_compose_parses_as_valid_yaml():
    yaml = pytest.importorskip("yaml")
    data = yaml.safe_load(_read("docker-compose.yml"))
    service = data["services"]["aegisflow"]
    assert "8000:8000" in service["ports"]
    assert any(str(volume).endswith(":/app/aegisflow_data") for volume in service["volumes"])
    assert set(service["environment"]) >= {"GEMINI_API_KEY", "OPENROUTER_API_KEY", "TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID"}


def test_env_example_documents_keys_and_ships_no_secrets():
    text = _read(".env.example")
    values = {}
    for line in text.splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, _, value = line.partition("=")
            values[key.strip()] = value.strip()
    assert set(values) >= {"GEMINI_API_KEY", "OPENROUTER_API_KEY", "TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID"}
    assert all(value == "" for value in values.values()), ".env.example must not contain real secrets"
    assert "optional" in text.lower()


def test_readme_is_recruiter_ready():
    text = _read("README.md")
    assert "```mermaid" in text
    for needle in (
        "docker compose up --build",
        "python run.py",
        "/ws/telemetry",
        "/api/v1/events/inject",
        "/api/v1/council/run",
        ".env",
        "SQLite",
        "WAL",
    ):
        assert needle in text, f"README is missing: {needle}"


# ------------------------------------------------- M1 + M2 regression (endpoints unchanged)
def test_health_endpoint_still_ok(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] in {"ok", "degraded"}
    assert body["database"]["status"] == "ok"
    assert "version" in body and "uptime_sec" in body


def test_workers_and_guardrail_status_endpoints_still_work(client):
    workers = client.get("/api/v1/workers")
    assert workers.status_code == 200
    body = workers.json()
    assert body["count"] == len(body["workers"]) >= 2
    assert {"worker_name", "status", "pid", "uptime_sec", "processed_count"} <= set(body["workers"][0])

    status = client.get("/api/v1/guardrails/status")
    assert status.status_code == 200
    assert {"portfolio_exposure_pct", "daily_pnl_pct", "active_breakers", "global_pause"} <= set(status.json())


def test_inject_oversized_risk_is_rejected_with_risk_cap_exceeded(client):
    response = client.post(
        "/api/v1/events/inject",
        json={"asset_or_entity": "EURUSD", "side": "BUY", "proposed_risk_pct": 5.0},
    )
    assert response.status_code == 200
    decision = response.json()["decision"]
    assert decision["approved"] is False
    assert "RISK_CAP_EXCEEDED" in _flatten(decision)

    audit = client.get("/api/v1/audit", params={"approved": "false", "limit": 5}).json()
    assert audit["total"] >= 1
    assert "RISK_CAP_EXCEEDED" in _flatten(audit["items"])


def test_inject_valid_trade_is_approved_and_audited(client):
    response = client.post(
        "/api/v1/events/inject",
        json={"asset_or_entity": "EURUSD", "side": "BUY", "proposed_risk_pct": 0.5, "confidence_score": 0.9},
    )
    assert response.status_code == 200
    assert response.json()["decision"]["approved"] is True
    audit = client.get("/api/v1/audit", params={"approved": "true"}).json()
    assert audit["total"] >= 1


def test_global_pause_and_resume_roundtrip(client):
    paused = client.post("/api/v1/control/pause")
    assert paused.status_code == 200 and paused.json()["global_pause"] is True
    assert client.get("/health").json()["global_pause"] is True

    resumed = client.post("/api/v1/control/resume", json={"clear_breakers": True})
    assert resumed.status_code == 200 and resumed.json()["global_pause"] is False
    assert "breakers_cleared" in resumed.json()


def test_worker_pause_resume_and_unknown_crash_target(client):
    assert client.post("/api/v1/control/pause", json={"worker": "agent_fx"}).json()["scope"] == "worker"
    assert client.post("/api/v1/control/resume", json={"worker": "agent_fx"}).json()["scope"] == "worker"
    assert client.post("/api/v1/control/crash", json={"worker": "no_such_worker"}).status_code == 404


def test_council_run_history_and_weights_still_work(client):
    run = client.post("/api/v1/council/run")
    assert run.status_code == 200

    history = client.get("/api/v1/council/history", params={"limit": 5}).json()
    assert history["count"] >= 1
    assert history["mode"] == "simulated_council"

    weights = client.get("/api/v1/council/weights").json()
    assert weights["bounds"] == {"min": 0.25, "max": 1.25}
    assert weights["mode"] == "simulated_council"


def test_reset_demo_still_works(client):
    client.post("/api/v1/events/inject", json={"asset_or_entity": "EURUSD", "proposed_risk_pct": 5.0})
    response = client.post("/api/v1/control/reset-demo", json={"seed": False})
    assert response.status_code == 200
    assert response.json()["reset"] is True
    assert client.get("/api/v1/audit").json()["total"] == 0


def test_websocket_telemetry_streams_the_payload_the_dashboard_reads(client):
    with client.websocket_connect("/ws/telemetry") as ws:
        payload = ws.receive_json()
    assert payload["type"] == "telemetry"
    assert isinstance(payload["workers"], list) and payload["workers"]
    assert {"portfolio_exposure_pct", "daily_pnl_pct", "active_breakers", "global_pause"} <= set(payload["guardrails"])
    assert "decisions" in payload and "uptime_sec" in payload
