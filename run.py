"""AegisFlow CLI entrypoint: ``python run.py`` serves the API on http://127.0.0.1:8000 (docs at /docs)."""

import argparse
import logging
import os
from pathlib import Path

import uvicorn

from aegisflow.ai_council import AICouncil
from aegisflow.api import create_app
from aegisflow.workers import SupervisorSettings


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AegisFlow - Multi-Worker Autonomous AI & Risk Orchestration Engine")
    parser.add_argument("--host", default="127.0.0.1", help="bind address (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="bind port (default: 8000)")
    parser.add_argument("--data-dir", default="aegisflow_data", help="folder for the ledger DB, config/weights JSON and PAUSE files")
    parser.add_argument("--feed-interval", type=float, default=1.0, help="average seconds between synthetic events")
    parser.add_argument("--seed", type=int, default=None, help="RNG seed for a reproducible synthetic feed")
    parser.add_argument("--no-feed", action="store_true", help="disable the synthetic feed (inject events manually)")
    parser.add_argument("--fresh", action="store_true", help="wipe the ledger and seed demo state on start")
    parser.add_argument("--no-council", action="store_true", help="disable the periodic AI Council self-tuning worker")
    parser.add_argument("--council-interval", type=float, default=300.0, help="seconds between scheduled AI Council audits (default: 300)")
    parser.add_argument("--no-chatops", action="store_true", help="never start the Telegram ChatOps bot, even if its env vars are set")
    parser.add_argument("--log-level", default="info", choices=["critical", "error", "warning", "info", "debug"])
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=getattr(logging, args.log_level.upper()), format="%(levelname)s %(name)s: %(message)s")
    settings = SupervisorSettings(
        data_dir=Path(args.data_dir),
        feed_enabled=not args.no_feed,
        feed_interval_sec=args.feed_interval,
        rng_seed=args.seed,
        fresh_start=args.fresh,
        council_enabled=not args.no_council,
        council_interval_sec=args.council_interval,
        chatops_enabled=not args.no_chatops,
    )
    council = AICouncil.from_env()
    app = create_app(settings, council=council)
    chatops_ready = bool(os.environ.get("TELEGRAM_BOT_TOKEN") and os.environ.get("TELEGRAM_CHAT_ID"))
    print(f"AegisFlow Milestone 2 -> http://{args.host}:{args.port}  (Swagger: /docs, telemetry: ws://{args.host}:{args.port}/ws/telemetry)")
    print(
        f"AI Council: {council.mode}"
        + (" (no API keys set - offline demo debate)" if council.mode == "simulated_council" else " (Gemini -> OpenRouter -> heuristic failover)")
        + f" | self-tuning worker: {'off' if args.no_council else f'every {args.council_interval:g}s'}"
        + f" | Telegram ChatOps: {'on' if chatops_ready and not args.no_chatops else 'off'}"
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
