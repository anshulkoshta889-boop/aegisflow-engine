"""Telegram ChatOps remote controller for AegisFlow (Milestone 2, optional).

* Pure ``urllib.request`` long-polling against the Telegram Bot API - no Telegram SDK.
* Starts only when ``TELEGRAM_BOT_TOKEN`` *and* ``TELEGRAM_CHAT_ID`` are set; otherwise it is
  skipped with one log line, so local runs and CI never fail.
* Only messages from the configured chat id are obeyed (everything else is ignored).
* The bot token is never logged and is redacted from error text.

Commands: ``/status`` ``/workers`` ``/guardrails`` ``/pause [worker]`` ``/resume [worker]``
``/council [run]`` and ``/help``.
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from aegisflow.models import NAME_PATTERN

logger = logging.getLogger("aegisflow.chatops")

TELEGRAM_API = "https://api.telegram.org"
MAX_MESSAGE_CHARS = 4000
MAX_RESPONSE_BYTES = 2_000_000

_NAME_RE = re.compile(NAME_PATTERN)
_COMMAND_RE = re.compile(r"^[a-z_]{1,32}$")
_TOKEN_RE = re.compile(r"^[A-Za-z0-9:_\-]{10,200}$")
_CHAT_ID_RE = re.compile(r"^-?\d{1,20}$")

TelegramPost = Callable[[str, dict[str, Any], float], dict[str, Any]]

HELP_TEXT = (
    "AegisFlow ChatOps commands:\n"
    "/status - system overview\n"
    "/workers - worker health\n"
    "/guardrails - limits, breakers and pauses\n"
    "/pause [worker] - pause everything, or one worker\n"
    "/resume [worker] - resume everything, or one worker\n"
    "/council - latest AI Council verdict\n"
    "/council run - run an AI Council audit now"
)


class TelegramAPIError(RuntimeError):
    """The Telegram API call failed (the message never contains the bot token)."""


def default_telegram_post(url: str, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
    """POST JSON with ``urllib`` and return the parsed JSON body."""
    request = urllib.request.Request(  # noqa: S310 - fixed https Telegram endpoint
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
            raw = response.read(MAX_RESPONSE_BYTES + 1)
    except urllib.error.HTTPError as exc:
        raise TelegramAPIError(f"HTTP {exc.code} from Telegram") from None
    except urllib.error.URLError as exc:
        raise TelegramAPIError(f"network error: {exc.reason}") from None
    except (TimeoutError, OSError) as exc:
        raise TelegramAPIError(f"network error: {type(exc).__name__}") from None
    if len(raw) > MAX_RESPONSE_BYTES:
        raise TelegramAPIError("Telegram response too large")
    try:
        body = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        raise TelegramAPIError("Telegram returned invalid JSON") from None
    if not isinstance(body, dict):
        raise TelegramAPIError("Telegram returned a non-object JSON body")
    return body


class TelegramClient:
    """Minimal Bot API client: ``getUpdates`` and ``sendMessage``."""

    def __init__(self, token: str, *, post: TelegramPost = default_telegram_post, base_url: str = TELEGRAM_API) -> None:
        self._token = token
        self._post = post
        self._base_url = base_url.rstrip("/")

    def _call(self, method: str, payload: dict[str, Any], timeout: float) -> Any:
        url = f"{self._base_url}/bot{self._token}/{method}"
        try:
            body = self._post(url, payload, timeout)
        except TelegramAPIError as exc:
            raise TelegramAPIError(str(exc).replace(self._token, "***")) from None
        except Exception as exc:  # noqa: BLE001 - never let a transport error leak the token
            raise TelegramAPIError(f"{type(exc).__name__}: {str(exc).replace(self._token, '***')}"[:300]) from None
        if not isinstance(body, dict) or not body.get("ok"):
            description = body.get("description", "request rejected") if isinstance(body, dict) else "bad response"
            raise TelegramAPIError(f"{method} failed: {str(description).replace(self._token, '***')}"[:300])
        return body.get("result")

    def get_updates(self, offset: int | None, timeout_sec: int = 20) -> list[dict[str, Any]]:
        payload: dict[str, Any] = {"timeout": int(timeout_sec), "allowed_updates": ["message"]}
        if offset is not None:
            payload["offset"] = int(offset)
        result = self._call("getUpdates", payload, float(timeout_sec) + 15.0)
        return [item for item in (result or []) if isinstance(item, dict)]

    def send_message(self, chat_id: str, text: str) -> None:
        clipped = text if len(text) <= MAX_MESSAGE_CHARS else text[: MAX_MESSAGE_CHARS - 3] + "..."
        self._call("sendMessage", {"chat_id": chat_id, "text": clipped}, 15.0)


# ------------------------------------------------------------------------------- parsing
@dataclass(frozen=True)
class ParsedCommand:
    name: str
    args: tuple[str, ...]


def parse_command(text: Any) -> ParsedCommand | None:
    """``/Pause@MyBot agent_fx`` -> ``ParsedCommand('pause', ('agent_fx',))``; None if not a command."""
    if not isinstance(text, str):
        return None
    parts = text.strip().split()
    if not parts or not parts[0].startswith("/"):
        return None
    name = parts[0][1:].partition("@")[0].lower()
    if not _COMMAND_RE.fullmatch(name):
        return None
    return ParsedCommand(name=name, args=tuple(parts[1:]))


# ------------------------------------------------------------------------------ controller
def _signed(value: float) -> str:
    return f"{value:+.2f}%"


class ChatOpsController:
    """Turns a command string into a reply by driving the WorkerSupervisor. Pure and testable."""

    def __init__(self, supervisor: Any) -> None:
        self._supervisor = supervisor
        self._handlers: dict[str, Callable[[tuple[str, ...]], str]] = {
            "start": self._cmd_help,
            "help": self._cmd_help,
            "status": self._cmd_status,
            "workers": self._cmd_workers,
            "guardrails": self._cmd_guardrails,
            "pause": self._cmd_pause,
            "resume": self._cmd_resume,
            "council": self._cmd_council,
        }

    def handle_text(self, text: Any) -> str | None:
        """Reply for a message, or None when the message is not a command."""
        command = parse_command(text)
        if command is None:
            return None
        handler = self._handlers.get(command.name)
        if handler is None:
            return f"Unknown command /{command.name}.\n\n{HELP_TEXT}"
        try:
            return handler(command.args)
        except Exception as exc:  # noqa: BLE001 - a bad command must never kill the bot
            logger.exception("ChatOps command /%s failed", command.name)
            return f"Command /{command.name} failed: {type(exc).__name__}"

    # -------------------------------------------------------------------- read-only
    def _cmd_help(self, args: tuple[str, ...]) -> str:
        return HELP_TEXT

    def _cmd_status(self, args: tuple[str, ...]) -> str:
        supervisor = self._supervisor
        status = supervisor.engine.status()
        workers = supervisor.workers()
        alive = sum(1 for worker in workers if worker.is_alive())
        breakers = ", ".join(status["active_breakers"]) or "none"
        paused = ", ".join(status["paused_workers"]) or "none"
        latest = supervisor.council_service.latest()
        if latest is None:
            council = f"{supervisor.council.mode} (no audit yet)"
        else:
            council = f"{latest['mode']} - {latest['verdict']['market_regime']} (run #{latest['id']})"
        return "\n".join(
            [
                "AegisFlow status",
                f"Uptime: {supervisor.uptime_sec():.0f}s | Global pause: {'ON' if status['global_pause'] else 'OFF'}",
                f"Exposure: {status['portfolio_exposure_pct']:.2f}% | Daily PnL: {_signed(status['daily_pnl_pct'])}"
                f" | Open positions: {status['open_positions']}",
                f"Breakers: {breakers} | Paused workers: {paused}",
                f"Workers alive: {alive}/{len(workers)}",
                f"AI Council: {council}",
            ]
        )

    def _cmd_workers(self, args: tuple[str, ...]) -> str:
        lines = ["Workers"]
        for view in self._supervisor.worker_views():
            flag = " (paused)" if view["paused"] else ""
            lines.append(
                f"- {view['worker_name']}: {view['status']}{flag} | processed {view['processed_count']}"
                f" | errors {view['error_count']}"
            )
        return "\n".join(lines)

    def _cmd_guardrails(self, args: tuple[str, ...]) -> str:
        status = self._supervisor.engine.status()
        config = status["config"]
        breakers = ", ".join(status["active_breakers"]) or "none"
        paused = ", ".join(status["paused_workers"]) or "none"
        return "\n".join(
            [
                "Guardrails",
                f"Max total exposure: {config['max_total_exposure_pct']}% (now {status['portfolio_exposure_pct']:.2f}%)",
                f"Max single risk: {config['max_single_risk_pct']}% | Oversize policy: {config['oversize_policy']}",
                f"Max daily drawdown: {config['max_daily_drawdown_pct']}% (now {status['daily_drawdown_pct']:.2f}%)",
                f"Rate limit: {config['max_events_per_min']}/min (in window: {status['events_in_window']})",
                f"Global pause: {'ON' if status['global_pause'] else 'OFF'}",
                f"Active breakers: {breakers}",
                f"Paused workers: {paused}",
            ]
        )

    # ----------------------------------------------------------------------- control
    def _worker_arg(self, args: tuple[str, ...], command: str) -> tuple[str | None, str | None]:
        """Returns ``(worker, error)``; worker None means 'everything'."""
        if not args:
            return None, None
        if len(args) > 1:
            return None, f"Usage: /{command} [worker]"
        if not _NAME_RE.fullmatch(args[0]):
            return None, "Invalid worker name (letters, digits, _ and - only, max 64 chars)."
        return args[0], None

    def _cmd_pause(self, args: tuple[str, ...]) -> str:
        worker, error = self._worker_arg(args, "pause")
        if error:
            return error
        if worker is None:
            self._supervisor.set_global_pause(True)
            return "Global pause ON: every event is now rejected with GLOBAL_PAUSE."
        self._supervisor.pause_worker(worker, reason="chatops")
        return f"Worker {worker} paused."

    def _cmd_resume(self, args: tuple[str, ...]) -> str:
        worker, error = self._worker_arg(args, "resume")
        if error:
            return error
        if worker is None:
            self._supervisor.set_global_pause(False)
            return "Global pause OFF: events are being evaluated again."
        existed = self._supervisor.resume_worker(worker)
        return f"Worker {worker} resumed." if existed else f"Worker {worker} was not paused."

    def _cmd_council(self, args: tuple[str, ...]) -> str:
        service = self._supervisor.council_service
        if len(args) > 1 or (args and args[0].lower() != "run"):
            return "Usage: /council  or  /council run"
        if args:
            return self._format_council(service.run_audit(trigger="chatops"), prefix="Audit complete.\n")
        latest = service.latest()
        if latest is None:
            return f"No AI Council audit yet (mode: {self._supervisor.council.mode}). Send /council run to start one."
        return self._format_council(latest)

    @staticmethod
    def _format_council(record: Mapping[str, Any], prefix: str = "") -> str:
        verdict = record["verdict"]
        weights = record["update"]["weights"]
        weight_text = ", ".join(f"{name}={value:.2f}" for name, value in weights.items()) or "none yet"
        summary = str(verdict["debate_summary"])
        if len(summary) > 1200:
            summary = summary[:1197] + "..."
        return (
            f"{prefix}AI Council run #{record['id']} ({verdict['provider_used']}, {record['mode']})\n"
            f"Regime: {verdict['market_regime']} | Risk multiplier: {record['update']['risk_multiplier']:.2f}x\n"
            f"Weights: {weight_text}\n"
            f"{summary}"
        )


# ----------------------------------------------------------------------------------- bot
class ChatOpsBot:
    """Long-polls Telegram and answers commands from the one authorised chat."""

    def __init__(
        self,
        controller: ChatOpsController,
        client: TelegramClient,
        chat_id: str,
        *,
        poll_timeout_sec: int = 20,
        idle_sleep_sec: float = 0.05,
        skip_backlog: bool = False,
    ) -> None:
        self._controller = controller
        self._client = client
        self.chat_id = str(chat_id)
        self._poll_timeout = poll_timeout_sec
        self._idle_sleep = idle_sleep_sec
        self._skip_backlog = skip_backlog
        self._drained = not skip_backlog
        self._offset: int | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    # -------------------------------------------------------------------- one poll
    def _drain_backlog(self) -> None:
        """Ignore commands queued while the bot was offline (e.g. a stale /pause)."""
        updates = self._client.get_updates(offset=-1, timeout_sec=0)
        if updates:
            last = max(int(item.get("update_id", 0)) for item in updates)
            self._offset = last + 1
        self._drained = True

    def poll_once(self) -> int:
        """Fetch and handle one batch of updates; returns how many commands were executed."""
        if not self._drained:
            self._drain_backlog()
        updates = self._client.get_updates(offset=self._offset, timeout_sec=self._poll_timeout)
        handled = 0
        for update in updates:
            update_id = update.get("update_id")
            if isinstance(update_id, int):
                self._offset = update_id + 1
            message = update.get("message")
            if not isinstance(message, dict):
                continue
            chat = message.get("chat")
            sender_chat = str(chat.get("id")) if isinstance(chat, dict) else ""
            if sender_chat != self.chat_id:
                logger.warning("ChatOps ignored a message from an unauthorised chat")
                continue
            reply = self._controller.handle_text(message.get("text"))
            if reply is None:
                continue
            handled += 1
            try:
                self._client.send_message(self.chat_id, reply)
            except TelegramAPIError as exc:
                logger.warning("ChatOps could not send a reply: %s", exc)
        return handled

    # ---------------------------------------------------------------------- thread
    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="aegisflow-chatops", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout)

    def is_alive(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def _run(self) -> None:
        failures = 0
        while not self._stop.is_set():
            try:
                self.poll_once()
                failures = 0
                delay = self._idle_sleep
            except Exception as exc:  # noqa: BLE001 - the poller must survive any API hiccup
                failures += 1
                delay = min(30.0, float(2 ** min(failures, 5)))
                logger.warning("ChatOps poll failed (%s); retrying in %.0fs", exc, delay)
            if self._stop.wait(delay):
                break


def start_chatops_if_configured(
    supervisor: Any,
    env: Mapping[str, str] | None = None,
    *,
    post: TelegramPost | None = None,
    skip_backlog: bool = True,
) -> ChatOpsBot | None:
    """Start the Telegram bot iff both env vars are set; otherwise log a note and return None."""
    source = os.environ if env is None else env
    token = (source.get("TELEGRAM_BOT_TOKEN") or "").strip()
    chat_id = (source.get("TELEGRAM_CHAT_ID") or "").strip()
    if not token or not chat_id:
        logger.info("ChatOps disabled: set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID to enable the Telegram controller")
        return None
    if not _TOKEN_RE.fullmatch(token) or not _CHAT_ID_RE.fullmatch(chat_id):
        logger.warning("ChatOps disabled: TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID has an invalid format")
        return None
    bot = ChatOpsBot(
        ChatOpsController(supervisor),
        TelegramClient(token, post=post or default_telegram_post),
        chat_id,
        skip_backlog=skip_backlog,
    )
    bot.start()
    logger.info("ChatOps started (authorised chat id %s)", chat_id)
    return bot
