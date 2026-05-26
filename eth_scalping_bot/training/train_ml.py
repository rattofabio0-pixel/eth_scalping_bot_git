"""XGBoost training pipeline for the ETH scalping classifier."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from time import sleep
from typing import Any
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd

import config
from exchange import client
from features.engineer import build_features
from models.ml_classifier import MLSignalClassifier
from storage import database
from utils import alerts
from utils.logger import get_logger


log = get_logger()


def timeframe_to_milliseconds(timeframe: str) -> int:
    """Convert a Binance timeframe string to milliseconds."""
    unit = timeframe[-1]
    value = int(timeframe[:-1])
    multipliers = {"m": 60_000, "h": 3_600_000, "d": 86_400_000}
    if unit not in multipliers:
        raise ValueError(f"Unsupported timeframe: {timeframe}")
    return value * multipliers[unit]


def download_ohlcv_history(symbol: str, timeframe: str, days: int) -> pd.DataFrame:
    """Download historical OHLCV data from Binance with pagination.

    Args:
        symbol: Trading pair.
        timeframe: ccxt timeframe.
        days: Number of days to download.

    Returns:
        Clean OHLCV DataFrame.
    """
    exchange = client.connect()
    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    since_ms = int((datetime.now(timezone.utc) - timedelta(days=days)).timestamp() * 1000)
    step_ms = timeframe_to_milliseconds(timeframe)
    rows: list[list[Any]] = []
    limit = 1000
    log.info("Downloading {} days of {} {} data", days, symbol, timeframe)
    while since_ms < now_ms:
        batch_since = since_ms

        def operation() -> list[list[Any]]:
            """Fetch one paginated OHLCV batch."""
            return exchange.fetch_ohlcv(symbol, timeframe=timeframe, since=batch_since, limit=limit)

        batch = client._with_retries(operation, f"download OHLCV {symbol} {timeframe}")
        if not batch:
            break
        rows.extend(batch)
        last_ts = int(batch[-1][0])
        next_since = last_ts + step_ms
        if next_since <= since_ms:
            break
        since_ms = next_since
        log.info("Downloaded {} candles for {} through {}", len(rows), timeframe, pd.to_datetime(last_ts, unit="ms", utc=True))
        sleep(max(exchange.rateLimit / 1000, 0.2))
        if len(batch) < limit:
            break

    df = pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close", "volume"])
    if df.empty:
        raise RuntimeError(f"No OHLCV data downloaded for {symbol} {timeframe}.")
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    numeric_cols = ["open", "high", "low", "close", "volume"]
    df[numeric_cols] = df[numeric_cols].apply(pd.to_numeric, errors="coerce")
    df = df.dropna().drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)
    return df


def train_pipeline() -> dict[str, float]:
    """Download data, build features, train the ML classifier, and log metadata."""
    database.init_db()
    df_1m = download_ohlcv_history(config.SYMBOL, config.TIMEFRAME_PRIMARY, config.LOOKBACK_DAYS_TRAINING)
    df_5m = download_ohlcv_history(config.SYMBOL, config.TIMEFRAME_CONTEXT, config.LOOKBACK_DAYS_TRAINING)
    df_15m = download_ohlcv_history(config.SYMBOL, config.TIMEFRAME_TREND, config.LOOKBACK_DAYS_TRAINING)
    features = build_features(df_1m, df_5m, df_15m, fit_scaler=True, include_targets=True)
    classifier = MLSignalClassifier()
    metrics = classifier.train(features)
    database.log_model_version(
        model_type="ml",
        file_path=str(config.ML_MODEL_PATH),
        sharpe_ratio=None,
        win_rate=None,
        total_trades=None,
        is_active=True,
    )
    log.info("ML training complete: {}", metrics)
    return metrics


def main() -> None:
    """Run the ML training pipeline from the command line."""
    try:
        metrics = train_pipeline()
        print(metrics)
    except Exception as exc:
        log.exception("ML training failed: {}", exc)
        alerts.alert_crash(exc)
        raise


if __name__ == "__main__":
    main()
