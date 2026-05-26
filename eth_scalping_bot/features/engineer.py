"""Feature engineering for ETH/USDT scalping model inputs."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

import config
from utils.logger import get_logger

try:
    import joblib
    from sklearn.preprocessing import RobustScaler
except ImportError:  # pragma: no cover - only used before dependencies are installed
    joblib = None  # type: ignore[assignment]
    RobustScaler = None  # type: ignore[assignment]

try:
    from ta.momentum import RSIIndicator, ROCIndicator, StochasticOscillator
    from ta.trend import EMAIndicator, MACD
    from ta.volatility import AverageTrueRange, BollingerBands
    from ta.volume import MFIIndicator, OnBalanceVolumeIndicator
except ImportError:  # pragma: no cover
    RSIIndicator = ROCIndicator = StochasticOscillator = None  # type: ignore[assignment]
    EMAIndicator = MACD = None  # type: ignore[assignment]
    AverageTrueRange = BollingerBands = None  # type: ignore[assignment]
    MFIIndicator = OnBalanceVolumeIndicator = None  # type: ignore[assignment]


log = get_logger()
RAW_COLUMNS = {"timestamp", "open", "high", "low", "close", "volume", "target", "target_return"}


def _prepare_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    """Return a sorted, typed OHLCV DataFrame with UTC timestamps."""
    required = ["timestamp", "open", "high", "low", "close", "volume"]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"OHLCV data is missing required columns: {missing}")
    output = df[required].copy()
    output["timestamp"] = pd.to_datetime(output["timestamp"], utc=True)
    numeric_cols = ["open", "high", "low", "close", "volume"]
    output[numeric_cols] = output[numeric_cols].apply(pd.to_numeric, errors="coerce")
    output = output.dropna(subset=required).drop_duplicates("timestamp").sort_values("timestamp")
    return output.reset_index(drop=True)


def _safe_divide(numerator: pd.Series, denominator: pd.Series | float) -> pd.Series:
    """Divide while replacing infinite values with NaN for later cleaning."""
    result = numerator / denominator
    return result.replace([np.inf, -np.inf], np.nan)


def _manual_rsi(close: pd.Series, window: int) -> pd.Series:
    """Compute RSI without third-party TA helpers."""
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / window, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / window, adjust=False).mean()
    rs = _safe_divide(gain, loss)
    return 100 - (100 / (1 + rs))


def _rsi(close: pd.Series, window: int) -> pd.Series:
    """Compute RSI using ta when available, otherwise a manual implementation."""
    if RSIIndicator is not None:
        return RSIIndicator(close=close, window=window).rsi()
    return _manual_rsi(close, window)


def _ema(close: pd.Series, window: int) -> pd.Series:
    """Compute an exponential moving average."""
    if EMAIndicator is not None:
        return EMAIndicator(close=close, window=window).ema_indicator()
    return close.ewm(span=window, adjust=False).mean()


def _macd(close: pd.Series) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Compute MACD line, signal line, and histogram."""
    if MACD is not None:
        indicator = MACD(close=close, window_slow=26, window_fast=12, window_sign=9)
        return indicator.macd(), indicator.macd_signal(), indicator.macd_diff()
    fast = close.ewm(span=12, adjust=False).mean()
    slow = close.ewm(span=26, adjust=False).mean()
    line = fast - slow
    signal = line.ewm(span=9, adjust=False).mean()
    return line, signal, line - signal


def _atr(df: pd.DataFrame, window: int = 14) -> pd.Series:
    """Compute Average True Range."""
    if AverageTrueRange is not None:
        return AverageTrueRange(high=df["high"], low=df["low"], close=df["close"], window=window).average_true_range()
    high_low = df["high"] - df["low"]
    high_close = (df["high"] - df["close"].shift()).abs()
    low_close = (df["low"] - df["close"].shift()).abs()
    true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    return true_range.rolling(window).mean()


def _stochastic(df: pd.DataFrame, window: int = 14, smooth_window: int = 3) -> tuple[pd.Series, pd.Series]:
    """Compute stochastic oscillator K and D."""
    if StochasticOscillator is not None:
        indicator = StochasticOscillator(
            high=df["high"],
            low=df["low"],
            close=df["close"],
            window=window,
            smooth_window=smooth_window,
        )
        return indicator.stoch(), indicator.stoch_signal()
    lowest_low = df["low"].rolling(window).min()
    highest_high = df["high"].rolling(window).max()
    k = 100 * _safe_divide(df["close"] - lowest_low, highest_high - lowest_low)
    return k, k.rolling(smooth_window).mean()


def _mfi(df: pd.DataFrame, window: int = 14) -> pd.Series:
    """Compute Money Flow Index."""
    if MFIIndicator is not None:
        return MFIIndicator(
            high=df["high"],
            low=df["low"],
            close=df["close"],
            volume=df["volume"],
            window=window,
        ).money_flow_index()
    typical = (df["high"] + df["low"] + df["close"]) / 3
    money_flow = typical * df["volume"]
    direction = np.sign(typical.diff()).fillna(0)
    positive = money_flow.where(direction > 0, 0.0).rolling(window).sum()
    negative = money_flow.where(direction < 0, 0.0).rolling(window).sum().abs()
    ratio = _safe_divide(positive, negative)
    return 100 - (100 / (1 + ratio))


def _obv(df: pd.DataFrame) -> pd.Series:
    """Compute on-balance volume."""
    if OnBalanceVolumeIndicator is not None:
        return OnBalanceVolumeIndicator(close=df["close"], volume=df["volume"]).on_balance_volume()
    direction = np.sign(df["close"].diff()).fillna(0)
    return (direction * df["volume"]).cumsum()


def _consecutive_direction(close: pd.Series, open_: pd.Series) -> pd.Series:
    """Compute signed consecutive green/red candle streak length."""
    direction = np.sign(close - open_).replace(0, np.nan).ffill().fillna(0)
    streak_values: list[int] = []
    streak = 0
    previous = 0
    for value in direction.astype(int):
        if value == previous:
            streak += value
        else:
            streak = value
            previous = value
        streak_values.append(streak)
    return pd.Series(streak_values, index=close.index)


def _add_primary_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add 1-minute price, momentum, volume, and microstructure features."""
    output = df.copy()
    output["log_return_1"] = np.log(output["close"] / output["close"].shift(1))
    for period in (3, 5, 10, 20):
        output[f"log_return_{period}"] = np.log(output["close"] / output["close"].shift(period))
    for window in (5, 10, 20):
        output[f"volatility_{window}"] = output["log_return_1"].rolling(window).std()

    if BollingerBands is not None:
        bb = BollingerBands(close=output["close"], window=20, window_dev=2)
        lower = bb.bollinger_lband()
        upper = bb.bollinger_hband()
    else:
        middle = output["close"].rolling(20).mean()
        std = output["close"].rolling(20).std()
        lower = middle - 2 * std
        upper = middle + 2 * std
    output["bb_position_20_2"] = _safe_divide(output["close"] - lower, upper - lower)

    typical_price = (output["high"] + output["low"] + output["close"]) / 3
    rolling_vwap = _safe_divide((typical_price * output["volume"]).rolling(20).sum(), output["volume"].rolling(20).sum())
    output["distance_from_vwap"] = _safe_divide(output["close"] - rolling_vwap, rolling_vwap)
    output["high_low_range_pct"] = _safe_divide(output["high"] - output["low"], output["close"])

    for window in (7, 14, 21):
        output[f"rsi_{window}"] = _rsi(output["close"], window)
    macd_line, macd_signal, macd_hist = _macd(output["close"])
    output["macd_line"] = macd_line
    output["macd_signal"] = macd_signal
    output["macd_hist"] = macd_hist
    output["stoch_k"], output["stoch_d"] = _stochastic(output)
    if ROCIndicator is not None:
        output["roc_5"] = ROCIndicator(close=output["close"], window=5).roc()
        output["roc_10"] = ROCIndicator(close=output["close"], window=10).roc()
    else:
        output["roc_5"] = output["close"].pct_change(5) * 100
        output["roc_10"] = output["close"].pct_change(10) * 100
    output["mfi_14"] = _mfi(output)

    output["volume_ratio_20"] = _safe_divide(output["volume"], output["volume"].rolling(20).mean())
    obv = _obv(output)
    output["obv_normalized"] = _safe_divide(obv - obv.rolling(50).median(), obv.rolling(50).quantile(0.75) - obv.rolling(50).quantile(0.25))
    body = output["close"] - output["open"]
    candle_range = (output["high"] - output["low"]).replace(0, np.nan)
    output["volume_delta"] = output["volume"] * np.sign(body) * _safe_divide(body.abs(), candle_range)

    output["candle_body_ratio"] = _safe_divide(body.abs(), candle_range)
    output["upper_wick_ratio"] = _safe_divide(output["high"] - output[["open", "close"]].max(axis=1), candle_range)
    output["lower_wick_ratio"] = _safe_divide(output[["open", "close"]].min(axis=1) - output["low"], candle_range)
    output["direction_streak"] = _consecutive_direction(output["close"], output["open"])
    return output


def _context_features(df_5m: pd.DataFrame) -> pd.DataFrame:
    """Compute 5-minute context features."""
    context = _prepare_ohlcv(df_5m)
    context["5m_rsi_14"] = _rsi(context["close"], 14)
    ema20 = _ema(context["close"], 20)
    context["5m_ema20_slope"] = ema20.pct_change(3)
    _, signal, _ = _macd(context["close"])
    context["5m_macd_signal"] = signal
    return context[["timestamp", "5m_rsi_14", "5m_ema20_slope", "5m_macd_signal"]]


def _trend_features(df_15m: pd.DataFrame) -> pd.DataFrame:
    """Compute 15-minute trend and volatility features."""
    trend = _prepare_ohlcv(df_15m)
    ema50 = _ema(trend["close"], 50)
    trend["15m_trend_direction"] = np.where(trend["close"] >= ema50, 1.0, -1.0)
    trend["15m_atr_normalized"] = _safe_divide(_atr(trend, 14), trend["close"])
    trend["15m_return_3"] = trend["close"].pct_change(3)
    return trend[["timestamp", "15m_trend_direction", "15m_atr_normalized", "15m_return_3"]]


def _merge_timeframes(primary: pd.DataFrame, context: pd.DataFrame, trend: pd.DataFrame) -> pd.DataFrame:
    """Merge higher-timeframe features into the primary timeframe without lookahead."""
    output = pd.merge_asof(
        primary.sort_values("timestamp"),
        context.sort_values("timestamp"),
        on="timestamp",
        direction="backward",
    )
    output = pd.merge_asof(
        output.sort_values("timestamp"),
        trend.sort_values("timestamp"),
        on="timestamp",
        direction="backward",
    )
    return output


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    """Return model feature columns, excluding raw market and target columns."""
    return [column for column in df.columns if column not in RAW_COLUMNS and pd.api.types.is_numeric_dtype(df[column])]


def _load_or_fit_scaler(
    df: pd.DataFrame,
    feature_columns: Iterable[str],
    fit_scaler: bool,
    scaler_path: Path,
) -> pd.DataFrame:
    """Scale feature columns with RobustScaler and persist the scaler when fitted."""
    if RobustScaler is None or joblib is None:
        raise RuntimeError("scikit-learn and joblib are required for feature scaling.")

    output = df.copy()
    columns = list(feature_columns)
    if fit_scaler or not scaler_path.exists():
        scaler = RobustScaler()
        output[columns] = scaler.fit_transform(output[columns])
        scaler_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"scaler": scaler, "feature_columns": columns}, scaler_path)
        log.info("Feature scaler fitted and saved to {}", scaler_path)
    else:
        payload = joblib.load(scaler_path)
        scaler = payload["scaler"]
        saved_columns = payload["feature_columns"]
        for column in saved_columns:
            if column not in output.columns:
                output[column] = 0.0
        output[saved_columns] = scaler.transform(output[saved_columns])
        missing_from_scaler = [column for column in columns if column not in saved_columns]
        if missing_from_scaler:
            log.warning("Leaving new feature columns unscaled because they are absent from saved scaler: {}", missing_from_scaler)
    return output


def build_features(
    df_1m: pd.DataFrame,
    df_5m: pd.DataFrame,
    df_15m: pd.DataFrame,
    fit_scaler: bool = False,
    include_targets: bool = True,
    scaler_path: Path = config.FEATURE_SCALER_PATH,
) -> pd.DataFrame:
    """Build normalized model features from 1m, 5m, and 15m OHLCV data.

    Args:
        df_1m: Primary execution timeframe candles.
        df_5m: Context timeframe candles.
        df_15m: Trend/regime timeframe candles.
        fit_scaler: Whether to fit and save a RobustScaler on this dataset.
        include_targets: Whether to add future-return target columns for training.
        scaler_path: Path to the persisted RobustScaler.

    Returns:
        Clean DataFrame containing raw OHLCV columns, normalized feature columns,
        and optional target columns.
    """
    primary = _add_primary_features(_prepare_ohlcv(df_1m))
    context = _context_features(df_5m)
    trend = _trend_features(df_15m)
    features = _merge_timeframes(primary, context, trend)

    if include_targets:
        future_close = features["close"].shift(-5)
        target_return = future_close / features["close"] - 1
        features["target"] = (target_return > 0.0025).astype(int)
        features["target_return"] = target_return
    else:
        features["target"] = 0
        features["target_return"] = 0.0

    features = features.replace([np.inf, -np.inf], np.nan)
    drop_columns = get_feature_columns(features) + (["target_return"] if include_targets else [])
    features = features.dropna(subset=drop_columns).reset_index(drop=True)
    feature_columns = get_feature_columns(features)
    if not feature_columns:
        raise ValueError("No feature columns were produced.")
    features = _load_or_fit_scaler(features, feature_columns, fit_scaler, scaler_path)
    return features.reset_index(drop=True)
