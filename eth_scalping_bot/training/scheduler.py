"""Weekly APScheduler retraining workflow."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
from backtesting.engine import BacktestEngine
from storage import database
from training.train_ml import download_ohlcv_history
from utils import alerts
from utils.logger import get_logger

try:
    from apscheduler.schedulers.background import BackgroundScheduler
    from apscheduler.schedulers.blocking import BlockingScheduler
except ImportError:  # pragma: no cover
    BackgroundScheduler = None  # type: ignore[assignment]
    BlockingScheduler = None  # type: ignore[assignment]


log = get_logger()


def _run_script(script: str) -> subprocess.CompletedProcess[str]:
    """Run a training script and return the completed process."""
    command = [sys.executable, script]
    log.info("Running training script: {}", command)
    completed = subprocess.run(
        command,
        cwd=str(config.PROJECT_ROOT),
        check=True,
        capture_output=True,
        text=True,
    )
    if completed.stdout:
        log.info("{} stdout: {}", script, completed.stdout[-2000:])
    if completed.stderr:
        log.info("{} stderr: {}", script, completed.stderr[-2000:])
    return completed


def _backtest_recent_models(days: int = 30) -> dict[str, Any]:
    """Backtest active models on the most recent historical window."""
    df_1m = download_ohlcv_history(config.SYMBOL, config.TIMEFRAME_PRIMARY, days)
    df_5m = download_ohlcv_history(config.SYMBOL, config.TIMEFRAME_CONTEXT, days)
    df_15m = download_ohlcv_history(config.SYMBOL, config.TIMEFRAME_TREND, days)
    engine = BacktestEngine(initial_balance=10000)
    metrics = engine.run(df_1m, df_5m, df_15m)
    engine.plot_results()
    return metrics


def weekly_retraining_job() -> dict[str, Any]:
    """Run weekly retraining, backtest the new models, and send a report."""
    database.init_db()
    started = datetime.now(timezone.utc)
    old_rl = database.latest_active_model("rl")
    try:
        _run_script(str(config.PROJECT_ROOT / "training" / "train_ml.py"))
        _run_script(str(config.PROJECT_ROOT / "training" / "train_rl.py"))
        metrics = _backtest_recent_models(days=30)
        old_sharpe = float(old_rl.get("sharpe_ratio", 0.0)) if old_rl else 0.0
        metrics["deployed"] = float(metrics.get("sharpe_ratio", 0.0)) >= old_sharpe
        alerts.alert_retraining_complete(metrics, old_rl)
        log.info("Weekly retraining completed in {} seconds", (datetime.now(timezone.utc) - started).total_seconds())
        return metrics
    except subprocess.CalledProcessError as exc:
        log.exception("Weekly retraining command failed: {}", exc)
        alerts.alert_crash(exc)
        raise
    except Exception as exc:
        log.exception("Weekly retraining failed: {}", exc)
        alerts.alert_crash(exc)
        raise


def start_scheduler(blocking: bool = False) -> Any:
    """Start the Sunday 02:00 UTC retraining scheduler.

    Args:
        blocking: Whether to block the current thread.

    Returns:
        Started APScheduler instance.
    """
    if BackgroundScheduler is None or BlockingScheduler is None:
        raise RuntimeError("APScheduler is not installed.")
    scheduler_cls = BlockingScheduler if blocking else BackgroundScheduler
    scheduler = scheduler_cls(timezone="UTC")
    scheduler.add_job(
        weekly_retraining_job,
        trigger="cron",
        day_of_week="sun",
        hour=2,
        minute=0,
        id="weekly_model_retraining",
        replace_existing=True,
        max_instances=1,
        coalesce=True,
    )
    scheduler.start()
    log.info("Weekly retraining scheduler started.")
    return scheduler


if __name__ == "__main__":
    start_scheduler(blocking=True)
