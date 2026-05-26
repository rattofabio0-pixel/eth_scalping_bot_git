"""Hidden Markov Model market regime detector."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

import config
from features.engineer import _ema
from utils.logger import get_logger

try:
    import joblib
    from hmmlearn.hmm import GaussianHMM
    from sklearn.preprocessing import RobustScaler
except ImportError:  # pragma: no cover
    joblib = None  # type: ignore[assignment]
    GaussianHMM = None  # type: ignore[assignment]
    RobustScaler = None  # type: ignore[assignment]


log = get_logger()
TRENDING_UP = "TRENDING_UP"
TRENDING_DOWN = "TRENDING_DOWN"
CHOPPY = "CHOPPY"


@dataclass
class RegimeDetector:
    """Classify market state into trending up, trending down, or choppy."""

    model: Any | None = None
    scaler: Any | None = None
    state_mapping: dict[int, str] = field(default_factory=dict)
    confidence: float = 0.0

    def _features(self, df_15m: pd.DataFrame) -> pd.DataFrame:
        """Build HMM inputs from 15-minute candles."""
        df = df_15m.copy()
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        for column in ["open", "high", "low", "close", "volume"]:
            df[column] = pd.to_numeric(df[column], errors="coerce")
        df = df.dropna().sort_values("timestamp")
        df["return"] = np.log(df["close"] / df["close"].shift(1))
        df["volatility"] = df["return"].rolling(20).std()
        df["volume_ratio"] = df["volume"] / df["volume"].rolling(20).mean()
        return df.dropna(subset=["return", "volatility", "volume_ratio"]).reset_index(drop=True)

    def _heuristic_predict(self, df_15m: pd.DataFrame) -> str:
        """Return a regime with a deterministic fallback when HMM is unavailable."""
        df = df_15m.copy().sort_values("timestamp")
        ema20 = _ema(df["close"], 20)
        ema50 = _ema(df["close"], 50)
        recent_return = df["close"].pct_change(8).iloc[-1]
        atr_pct = ((df["high"] - df["low"]).rolling(14).mean() / df["close"]).iloc[-1]
        if recent_return > 0.004 and ema20.iloc[-1] > ema50.iloc[-1]:
            self.confidence = min(0.85, 0.55 + abs(float(recent_return)) * 20)
            return TRENDING_UP
        if recent_return < -0.004 and ema20.iloc[-1] < ema50.iloc[-1]:
            self.confidence = min(0.85, 0.55 + abs(float(recent_return)) * 20)
            return TRENDING_DOWN
        self.confidence = max(0.45, min(0.75, float(1 - atr_pct * 80)))
        return CHOPPY

    def fit(self, df_15m: pd.DataFrame) -> None:
        """Fit a 3-state Gaussian HMM on 15-minute return, volatility, and volume ratio."""
        if GaussianHMM is None or RobustScaler is None or joblib is None:
            log.warning("hmmlearn/sklearn unavailable; regime detector will use heuristic mode.")
            return
        features = self._features(df_15m)
        if len(features) < 100:
            log.warning("Not enough 15m rows to fit HMM; got {}", len(features))
            return
        x = features[["return", "volatility", "volume_ratio"]].to_numpy(dtype=float)
        self.scaler = RobustScaler()
        x_scaled = self.scaler.fit_transform(x)
        self.model = GaussianHMM(n_components=3, covariance_type="diag", n_iter=300, random_state=42)
        self.model.fit(x_scaled)
        states = self.model.predict(x_scaled)
        state_stats = (
            pd.DataFrame({"state": states, "return": features["return"], "volatility": features["volatility"]})
            .groupby("state")
            .agg(mean_return=("return", "mean"), mean_volatility=("volatility", "mean"))
            .sort_values("mean_return")
        )
        ordered_states = list(state_stats.index)
        self.state_mapping = {
            int(ordered_states[0]): TRENDING_DOWN,
            int(ordered_states[1]): CHOPPY,
            int(ordered_states[2]): TRENDING_UP,
        }
        self.save()
        log.info("Regime detector fitted with mapping {}", self.state_mapping)

    def predict(self, df_15m: pd.DataFrame) -> str:
        """Predict the current market regime.

        Args:
            df_15m: Recent 15-minute OHLCV candles.

        Returns:
            Regime string.
        """
        if self.model is None or self.scaler is None or not self.state_mapping:
            self.load()
        if self.model is None or self.scaler is None or not self.state_mapping:
            return self._heuristic_predict(df_15m)
        features = self._features(df_15m)
        if features.empty:
            self.confidence = 0.0
            return CHOPPY
        latest = features[["return", "volatility", "volume_ratio"]].tail(1).to_numpy(dtype=float)
        x_scaled = self.scaler.transform(latest)
        state = int(self.model.predict(x_scaled)[0])
        try:
            probabilities = self.model.predict_proba(x_scaled)[0]
            self.confidence = float(np.max(probabilities))
        except (ValueError, AttributeError):
            self.confidence = 0.5
        return self.state_mapping.get(state, CHOPPY)

    def get_confidence(self) -> float:
        """Return confidence in the most recent regime call."""
        return float(self.confidence)

    def save(self) -> None:
        """Persist the fitted HMM, scaler, and state mapping."""
        if joblib is None or self.model is None:
            return
        config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {"model": self.model, "scaler": self.scaler, "state_mapping": self.state_mapping},
            config.REGIME_MODEL_PATH,
        )

    def load(self) -> None:
        """Load a persisted regime detector if one exists."""
        if joblib is None or not config.REGIME_MODEL_PATH.exists():
            return
        payload = joblib.load(config.REGIME_MODEL_PATH)
        self.model = payload.get("model")
        self.scaler = payload.get("scaler")
        self.state_mapping = payload.get("state_mapping", {})
