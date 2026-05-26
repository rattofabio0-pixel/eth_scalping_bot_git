"""Polling-based market data feed for OHLCV and order book snapshots."""

from __future__ import annotations

from collections.abc import Callable
from threading import Event
from time import sleep, time
from typing import Any

import pandas as pd

import config
from exchange import client
from utils.logger import get_logger


log = get_logger()


def fetch_ohlcv_bundle(symbol: str = config.SYMBOL, limit: int = 500) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Fetch primary, context, and trend timeframe OHLCV data.

    Args:
        symbol: Trading pair.
        limit: Candle count per timeframe.

    Returns:
        Tuple of 1m, 5m, and 15m OHLCV DataFrames.
    """
    df_1m = client.get_ohlcv(symbol, config.TIMEFRAME_PRIMARY, limit=limit)
    df_5m = client.get_ohlcv(symbol, config.TIMEFRAME_CONTEXT, limit=limit)
    df_15m = client.get_ohlcv(symbol, config.TIMEFRAME_TREND, limit=limit)
    return df_1m, df_5m, df_15m


def get_orderbook(symbol: str = config.SYMBOL, limit: int = 20) -> dict[str, Any]:
    """Fetch the current order book for a symbol.

    Args:
        symbol: Trading pair.
        limit: Order book depth.

    Returns:
        ccxt order book dictionary.
    """
    exchange = client.connect()

    def operation() -> dict[str, Any]:
        """Fetch one order book snapshot."""
        return exchange.fetch_order_book(symbol, limit=limit)

    return client._with_retries(operation, f"fetch orderbook {symbol}")


class MarketDataFeed:
    """Simple candle-close polling feed for live strategy execution."""

    def __init__(self, symbol: str = config.SYMBOL, poll_seconds: int = 5) -> None:
        """Initialize a market data feed.

        Args:
            symbol: Trading pair to poll.
            poll_seconds: Sleep interval between clock checks.
        """
        self.symbol = symbol
        self.poll_seconds = poll_seconds
        self._last_candle_timestamp: pd.Timestamp | None = None

    def fetch_latest(self, limit: int = 500) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Fetch the latest OHLCV bundle.

        Args:
            limit: Number of candles to request.

        Returns:
            Tuple of OHLCV DataFrames for all configured timeframes.
        """
        return fetch_ohlcv_bundle(self.symbol, limit=limit)

    def stream_ohlcv(
        self,
        callback: Callable[[pd.DataFrame, pd.DataFrame, pd.DataFrame], None],
        stop_event: Event,
    ) -> None:
        """Poll for new closed 1m candles and invoke a callback.

        Args:
            callback: Function called with 1m, 5m, and 15m DataFrames.
            stop_event: Event used to stop the blocking loop.
        """
        log.info("Starting market data feed for {}", self.symbol)
        while not stop_event.is_set():
            try:
                now = time()
                if int(now) % 60 <= self.poll_seconds:
                    df_1m, df_5m, df_15m = self.fetch_latest()
                    if len(df_1m) >= 2:
                        closed_candle_ts = pd.Timestamp(df_1m.iloc[-2]["timestamp"])
                        if self._last_candle_timestamp != closed_candle_ts:
                            self._last_candle_timestamp = closed_candle_ts
                            callback(df_1m.iloc[:-1].copy(), df_5m.copy(), df_15m.copy())
                stop_event.wait(self.poll_seconds)
            except Exception as exc:
                log.exception("Market data feed loop error: {}", exc)
                sleep(min(30, self.poll_seconds * 2))
