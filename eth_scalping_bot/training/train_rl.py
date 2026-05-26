"""Stable-Baselines3 PPO training pipeline for the ETH scalping agent."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd

import config
from backtesting.engine import BacktestEngine
from features.engineer import build_features
from models.rl_agent import RLAgent, TradingEnvironment
from storage import database
from training.train_ml import download_ohlcv_history
from utils import alerts
from utils.logger import get_logger


log = get_logger()


def split_time_series(df: pd.DataFrame, train_fraction: float = 0.7) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split a DataFrame into chronological train and test sets."""
    if not 0.1 < train_fraction < 0.9:
        raise ValueError("train_fraction must be between 0.1 and 0.9.")
    split_index = int(len(df) * train_fraction)
    return df.iloc[:split_index].reset_index(drop=True), df.iloc[split_index:].reset_index(drop=True)


def evaluate_agent(agent: RLAgent, test_df: pd.DataFrame) -> dict[str, Any]:
    """Evaluate a trained PPO agent on held-out data."""
    env = TradingEnvironment(test_df)
    observation, _ = env.reset()
    done = False
    while not done:
        action, _ = agent.predict(observation)
        observation, _, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
    engine = BacktestEngine(initial_balance=env.initial_balance)
    metrics = engine.calculate_metrics(env.trades, env.equity_curve)
    log.info("RL evaluation metrics: {}", metrics)
    return metrics


def train_pipeline(total_timesteps: int | None = None) -> dict[str, Any]:
    """Download data, train PPO, evaluate, and save only if validation passes."""
    database.init_db()
    timesteps = total_timesteps or config.RL_TOTAL_TIMESTEPS
    df_1m = download_ohlcv_history(config.SYMBOL, config.TIMEFRAME_PRIMARY, config.LOOKBACK_DAYS_TRAINING)
    df_5m = download_ohlcv_history(config.SYMBOL, config.TIMEFRAME_CONTEXT, config.LOOKBACK_DAYS_TRAINING)
    df_15m = download_ohlcv_history(config.SYMBOL, config.TIMEFRAME_TREND, config.LOOKBACK_DAYS_TRAINING)
    features = build_features(df_1m, df_5m, df_15m, fit_scaler=not config.FEATURE_SCALER_PATH.exists(), include_targets=True)
    train_df, test_df = split_time_series(features, 0.7)
    agent = RLAgent()
    training_metrics = agent.train(train_df, total_timesteps=timesteps)
    test_metrics = evaluate_agent(agent, test_df)
    output = {"training": training_metrics, "test": test_metrics}
    if float(test_metrics.get("sharpe_ratio", 0.0)) > 1.2:
        agent.save()
        database.log_model_version(
            model_type="rl",
            file_path=str(config.RL_MODEL_PATH),
            sharpe_ratio=test_metrics.get("sharpe_ratio", 0.0),
            win_rate=test_metrics.get("win_rate", 0.0),
            total_trades=test_metrics.get("total_trades", 0),
            is_active=True,
        )
        output["deployed"] = True
        log.info("RL model accepted and saved.")
    else:
        output["deployed"] = False
        message = {
            "sharpe_ratio": test_metrics.get("sharpe_ratio", 0.0),
            "win_rate": test_metrics.get("win_rate", 0.0),
            "total_trades": test_metrics.get("total_trades", 0),
            "deployed": False,
        }
        alerts.alert_retraining_complete(message)
        log.warning("RL model rejected because test Sharpe <= 1.2")
    return output


def main() -> None:
    """Run the RL training pipeline from the command line."""
    try:
        result = train_pipeline()
        print(result)
    except Exception as exc:
        log.exception("RL training failed: {}", exc)
        alerts.alert_crash(exc)
        raise


if __name__ == "__main__":
    main()
