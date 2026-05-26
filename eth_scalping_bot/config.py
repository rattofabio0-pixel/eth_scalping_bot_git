"""Central configuration for the ETH/USDT scalping backend."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path
from typing import Final
import os

from dotenv import load_dotenv


PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parent
load_dotenv(PROJECT_ROOT / ".env")


def _get_bool(name: str, default: bool = False) -> bool:
    """Read a boolean environment variable using common true/false strings."""
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


def _get_decimal(name: str, default: str) -> Decimal:
    """Read a Decimal environment variable with a string default."""
    return Decimal(os.getenv(name, default))


def _get_int(name: str, default: int) -> int:
    """Read an integer environment variable with a fallback."""
    return int(os.getenv(name, str(default)))


def _get_float(name: str, default: float) -> float:
    """Read a float environment variable with a fallback."""
    return float(os.getenv(name, str(default)))


ENV: Final[str] = os.getenv("ENV", "test").strip().lower()
EXCHANGE: Final[str] = "binance"
SYMBOL: Final[str] = os.getenv("SYMBOL", "ETH/USDT")
TIMEFRAME_PRIMARY: Final[str] = "1m"
TIMEFRAME_CONTEXT: Final[str] = "5m"
TIMEFRAME_TREND: Final[str] = "15m"

RISK_PER_TRADE_PCT: Final[Decimal] = _get_decimal("RISK_PER_TRADE_PCT", "0.02")
MAX_OPEN_POSITIONS: Final[int] = _get_int("MAX_OPEN_POSITIONS", 3)
MAX_DAILY_DRAWDOWN_PCT: Final[Decimal] = _get_decimal("MAX_DAILY_DRAWDOWN_PCT", "0.06")
MAX_TOTAL_DRAWDOWN_PCT: Final[Decimal] = _get_decimal("MAX_TOTAL_DRAWDOWN_PCT", "0.15")

TAKE_PROFIT_PCT: Final[Decimal] = _get_decimal("TAKE_PROFIT_PCT", "0.004")
STOP_LOSS_PCT: Final[Decimal] = _get_decimal("STOP_LOSS_PCT", "0.003")
MAX_TRADE_DURATION_MINUTES: Final[int] = _get_int("MAX_TRADE_DURATION_MINUTES", 8)
MIN_SIGNAL_CONFIDENCE: Final[float] = _get_float("MIN_SIGNAL_CONFIDENCE", 0.62)
MIN_RL_Q_VALUE: Final[float] = _get_float("MIN_RL_Q_VALUE", 0.0)

RETRAIN_INTERVAL_DAYS: Final[int] = _get_int("RETRAIN_INTERVAL_DAYS", 7)
LOOKBACK_DAYS_TRAINING: Final[int] = _get_int("TRAINING_LOOKBACK_DAYS", 180)

BINANCE_API_KEY: Final[str] = os.getenv("BINANCE_API_KEY", "")
BINANCE_SECRET: Final[str] = os.getenv("BINANCE_SECRET", "")
ANTHROPIC_API_KEY: Final[str] = os.getenv("ANTHROPIC_API_KEY", "")
TELEGRAM_BOT_TOKEN: Final[str] = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID: Final[str] = os.getenv("TELEGRAM_CHAT_ID", "")
DATABASE_URL: Final[str] = os.getenv(
    "DATABASE_URL",
    f"sqlite:///{(PROJECT_ROOT / 'data' / 'eth_scalping_bot.sqlite').as_posix()}",
)
API_BEARER_TOKEN: Final[str] = os.getenv("API_BEARER_TOKEN", "change-me-before-use")

SANDBOX_MODE: Final[bool] = ENV == "test"
DRY_RUN: Final[bool] = _get_bool("DRY_RUN", default=not bool(BINANCE_API_KEY and BINANCE_SECRET))
LIVE_TRADING_ENABLED: Final[bool] = _get_bool("LIVE_TRADING_ENABLED", default=False)
ALLOW_REAL_ORDERS: Final[bool] = SANDBOX_MODE or (LIVE_TRADING_ENABLED and not DRY_RUN)

LOG_LEVEL: Final[str] = os.getenv("LOG_LEVEL", "INFO")
OPTUNA_TRIALS: Final[int] = _get_int("OPTUNA_TRIALS", 50)
ML_MIN_ROWS: Final[int] = _get_int("ML_MIN_ROWS", 1000)
RL_TOTAL_TIMESTEPS: Final[int] = _get_int("RL_TOTAL_TIMESTEPS", 500000)

FEE_RATE_PER_SIDE: Final[Decimal] = _get_decimal("FEE_RATE_PER_SIDE", "0.001")
ROUND_TRIP_FEE_PCT: Final[Decimal] = FEE_RATE_PER_SIDE * Decimal("2")
POSITION_NOTIONAL_CAP_PCT: Final[Decimal] = _get_decimal("POSITION_NOTIONAL_CAP_PCT", "0.25")

LOG_DIR: Final[Path] = PROJECT_ROOT / "logs"
DATA_DIR: Final[Path] = PROJECT_ROOT / "data"
MODEL_DIR: Final[Path] = PROJECT_ROOT / "models" / "saved"
BACKTEST_RESULTS_DIR: Final[Path] = PROJECT_ROOT / "backtesting" / "results"
ML_MODEL_PATH: Final[Path] = MODEL_DIR / "ml_classifier.pkl"
RL_MODEL_PATH: Final[Path] = MODEL_DIR / "ppo_agent.zip"
RL_VECNORM_PATH: Final[Path] = MODEL_DIR / "ppo_vecnormalize.pkl"
RL_META_PATH: Final[Path] = MODEL_DIR / "ppo_agent_meta.json"
FEATURE_SCALER_PATH: Final[Path] = MODEL_DIR / "feature_scaler.pkl"
REGIME_MODEL_PATH: Final[Path] = MODEL_DIR / "regime_detector.pkl"


def ensure_directories() -> None:
    """Create runtime directories needed by logging, models, data, and reports."""
    for path in (LOG_DIR, DATA_DIR, MODEL_DIR, BACKTEST_RESULTS_DIR):
        path.mkdir(parents=True, exist_ok=True)


ensure_directories()
