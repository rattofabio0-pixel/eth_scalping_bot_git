"""Entrypoint for the ETH/USDT scalping bot backend."""

from __future__ import annotations

from datetime import datetime, timezone
from threading import Thread
from typing import Any
import signal
import sys

import config
from api.server import run_api_server, set_bot
from strategy.scalper import ETHScalper
from storage import database
from training.scheduler import start_scheduler
from utils import alerts
from utils.logger import get_logger


log = get_logger()
BOT: ETHScalper | None = None
SCHEDULER: Any | None = None


def save_runtime_state(bot: ETHScalper | None) -> None:
    """Persist a final equity snapshot during shutdown."""
    if bot is None:
        return
    try:
        report = bot.risk_manager.get_risk_report()
        database.log_equity_snapshot(report["current_equity"], 0, report["current_equity"])
    except Exception as exc:
        log.warning("Unable to save shutdown equity snapshot: {}", exc)


def shutdown(signum: int | None = None, frame: Any | None = None) -> None:
    """Handle SIGTERM/SIGINT with a graceful bot and scheduler stop."""
    log.info("Shutdown requested by signal {}", signum)
    if BOT is not None:
        BOT.stop()
        save_runtime_state(BOT)
    if SCHEDULER is not None:
        try:
            SCHEDULER.shutdown(wait=False)
        except Exception as exc:
            log.warning("Scheduler shutdown failed: {}", exc)


def install_signal_handlers() -> None:
    """Install SIGINT and SIGTERM handlers."""
    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)


def main() -> None:
    """Start database, scheduler, strategy loop, and REST API server."""
    global BOT, SCHEDULER
    install_signal_handlers()
    try:
        config.ensure_directories()
        database.init_db()
        BOT = ETHScalper()
        set_bot(BOT)
        try:
            SCHEDULER = start_scheduler(blocking=False)
        except Exception as exc:
            log.warning("Retraining scheduler not started: {}", exc)
        bot_thread = Thread(target=BOT.start, name="eth-scalper", daemon=True)
        bot_thread.start()
        log.info(
            "Backend started at {} ENV={} DRY_RUN={} LIVE_TRADING_ENABLED={}",
            datetime.now(timezone.utc).isoformat(),
            config.ENV,
            config.DRY_RUN,
            config.LIVE_TRADING_ENABLED,
        )
        run_api_server(BOT, host="0.0.0.0", port=8080)
    except SystemExit:
        raise
    except Exception as exc:
        log.exception("Fatal backend error: {}", exc)
        alerts.alert_crash(exc)
        raise
    finally:
        shutdown()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        shutdown()
        sys.exit(0)
