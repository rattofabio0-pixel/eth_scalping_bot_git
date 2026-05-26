"""PPO reinforcement learning agent and trading environment."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import config
from features.engineer import RAW_COLUMNS, get_feature_columns
from utils.logger import get_logger

try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError:  # pragma: no cover
    gym = None  # type: ignore[assignment]
    spaces = None  # type: ignore[assignment]

try:
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback, EvalCallback
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
except ImportError:  # pragma: no cover
    PPO = None  # type: ignore[assignment]
    BaseCallback = object  # type: ignore[assignment]
    EvalCallback = None  # type: ignore[assignment]
    Monitor = None  # type: ignore[assignment]
    DummyVecEnv = None  # type: ignore[assignment]
    VecNormalize = None  # type: ignore[assignment]


log = get_logger()


class TradingEnvironment(gym.Env if gym is not None else object):
    """Custom Gymnasium environment for ETH scalping with discrete actions."""

    metadata = {"render_modes": ["human"]}

    def __init__(self, df: pd.DataFrame, initial_balance: float = 10000) -> None:
        """Initialize the trading environment.

        Args:
            df: Engineered feature DataFrame containing raw close/high/low columns.
            initial_balance: Starting USDT balance.
        """
        if gym is None or spaces is None:
            raise RuntimeError("gymnasium is required for TradingEnvironment.")
        if len(df) < 50:
            raise ValueError("TradingEnvironment requires at least 50 rows.")
        self.df = df.reset_index(drop=True).copy()
        self.initial_balance = float(initial_balance)
        self.feature_columns = [column for column in get_feature_columns(self.df) if column != "ml_confidence"]
        self.raw_returns = self.df["close"].pct_change().fillna(0.0)
        self.raw_volatility = self.raw_returns.rolling(20).std().fillna(self.raw_returns.std() or 0.001)
        self.action_space = spaces.Discrete(3)
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(len(self.feature_columns) + 6,),
            dtype=np.float32,
        )
        self.current_step = 0
        self.balance = self.initial_balance
        self.position_qty = 0.0
        self.entry_price = 0.0
        self.entry_notional = 0.0
        self.position_open_step: int | None = None
        self.last_trade_step = -10_000
        self.equity_curve: list[float] = []
        self.trades: list[dict[str, Any]] = []

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Reset the environment to the first bar.

        Args:
            seed: Optional random seed.
            options: Optional Gymnasium reset options.

        Returns:
            Observation and info dictionary.
        """
        super().reset(seed=seed)
        self.current_step = 0
        self.balance = self.initial_balance
        self.position_qty = 0.0
        self.entry_price = 0.0
        self.entry_notional = 0.0
        self.position_open_step = None
        self.last_trade_step = -10_000
        self.equity_curve = [self.initial_balance]
        self.trades = []
        return self._get_observation(), {}

    def reset_legacy(self) -> np.ndarray:
        """Return only the observation for callers expecting the older Gym API."""
        observation, _ = self.reset()
        return observation

    def _row(self) -> pd.Series:
        """Return the current market row."""
        return self.df.iloc[self.current_step]

    def _price(self) -> float:
        """Return the current close price."""
        return float(self._row()["close"])

    def _time_features(self) -> tuple[float, float]:
        """Return cyclical time-of-day features."""
        timestamp = pd.to_datetime(self._row().get("timestamp", pd.Timestamp.utcnow()), utc=True)
        minute_of_day = timestamp.hour * 60 + timestamp.minute
        angle = 2 * np.pi * minute_of_day / 1440
        return float(np.sin(angle)), float(np.cos(angle))

    def _unrealized_pnl_pct(self, price: float | None = None) -> float:
        """Return unrealized P&L as a fraction of capital."""
        if self.position_qty <= 0 or self.entry_notional <= 0:
            return 0.0
        current_price = price if price is not None else self._price()
        gross_value = self.position_qty * current_price
        pnl = gross_value - self.entry_notional
        return float(pnl / max(self.initial_balance, 1e-9))

    def _equity(self, price: float | None = None) -> float:
        """Return current total equity."""
        current_price = price if price is not None else self._price()
        return float(self.balance + self.position_qty * current_price)

    def _get_observation(self) -> np.ndarray:
        """Build the current observation vector."""
        row = self._row()
        feature_values = row.reindex(self.feature_columns, fill_value=0.0).astype(float).to_numpy()
        position_flag = 1.0 if self.position_qty > 0 else 0.0
        unrealized = self._unrealized_pnl_pct()
        held_minutes = 0.0 if self.position_open_step is None else (self.current_step - self.position_open_step)
        held_normalized = held_minutes / max(config.MAX_TRADE_DURATION_MINUTES, 1)
        sin_time, cos_time = self._time_features()
        ml_confidence = float(row.get("ml_confidence", 0.0))
        observation = np.concatenate(
            [
                feature_values,
                np.array([position_flag, unrealized, held_normalized, sin_time, cos_time, ml_confidence], dtype=float),
            ]
        )
        return observation.astype(np.float32)

    def _open_position(self, price: float) -> None:
        """Open a long position using a capped fraction of current balance."""
        notional = min(self.balance * float(config.POSITION_NOTIONAL_CAP_PCT), self.balance)
        fee = notional * float(config.FEE_RATE_PER_SIDE)
        self.position_qty = notional / max(price, 1e-9)
        self.entry_price = price
        self.entry_notional = notional
        self.balance -= notional + fee
        self.position_open_step = self.current_step
        self.last_trade_step = self.current_step

    def _close_position(self, price: float, reason: str) -> tuple[float, dict[str, Any]]:
        """Close the active long position and return reward contribution and trade info."""
        if self.position_qty <= 0:
            return 0.0, {}
        gross_exit = self.position_qty * price
        exit_fee = gross_exit * float(config.FEE_RATE_PER_SIDE)
        net_exit = gross_exit - exit_fee
        pnl_usdt = net_exit - self.entry_notional
        pnl_pct = pnl_usdt / max(self.entry_notional, 1e-9)
        self.balance += net_exit
        duration = 0 if self.position_open_step is None else self.current_step - self.position_open_step
        volatility = max(float(self.raw_volatility.iloc[self.current_step]), 0.0005)
        reward = float((pnl_pct - float(config.ROUND_TRIP_FEE_PCT)) / volatility)
        reward = float(np.clip(reward, -5.0, 5.0))
        trade = {
            "entry_price": self.entry_price,
            "exit_price": price,
            "quantity": self.position_qty,
            "duration_minutes": duration,
            "pnl_usdt": pnl_usdt,
            "pnl_pct": pnl_pct,
            "exit_reason": reason,
            "step": self.current_step,
        }
        self.trades.append(trade)
        self.position_qty = 0.0
        self.entry_price = 0.0
        self.entry_notional = 0.0
        self.position_open_step = None
        self.last_trade_step = self.current_step
        return reward, trade

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """Advance the environment one bar.

        Args:
            action: 0 hold, 1 open long, or 2 close.

        Returns:
            Observation, reward, terminated, truncated, and info.
        """
        price = self._price()
        row = self._row()
        reward = 0.0
        info: dict[str, Any] = {"equity": self._equity(price), "closed_trade": None}
        terminated = False

        if action == 1 and self.position_qty <= 0:
            if self.current_step - self.last_trade_step < 2:
                reward -= 0.0005
            self._open_position(price)
        elif action == 1 and self.position_qty > 0:
            reward -= 0.0002

        if self.position_qty > 0:
            stop_price = self.entry_price * (1 - float(config.STOP_LOSS_PCT))
            take_profit_price = self.entry_price * (1 + float(config.TAKE_PROFIT_PCT))
            held_minutes = 0 if self.position_open_step is None else self.current_step - self.position_open_step
            high = float(row.get("high", price))
            low = float(row.get("low", price))
            if low <= stop_price:
                close_reward, trade = self._close_position(stop_price, "sl")
                reward += close_reward - 0.05
                info["closed_trade"] = trade
            elif high >= take_profit_price:
                close_reward, trade = self._close_position(take_profit_price, "tp")
                reward += close_reward
                info["closed_trade"] = trade
            elif action == 2:
                close_reward, trade = self._close_position(price, "rl_close")
                reward += close_reward
                info["closed_trade"] = trade
            elif held_minutes >= config.MAX_TRADE_DURATION_MINUTES:
                close_reward, trade = self._close_position(price, "timeout")
                reward += close_reward - 0.005
                info["closed_trade"] = trade
            elif held_minutes > 5:
                reward -= 0.001 * (held_minutes - 5)

        current_equity = self._equity(price)
        self.equity_curve.append(current_equity)
        daily_drawdown = (current_equity - self.initial_balance) / max(self.initial_balance, 1e-9)
        if daily_drawdown <= -float(config.MAX_DAILY_DRAWDOWN_PCT):
            reward -= 0.5
            terminated = True
            info["drawdown_breach"] = True

        self.current_step += 1
        truncated = self.current_step >= len(self.df) - 1
        observation = self._get_observation() if not truncated else np.zeros(self.observation_space.shape, dtype=np.float32)
        return observation, float(reward), terminated, truncated, info

    def step_legacy(self, action: int) -> tuple[np.ndarray, float, bool, dict[str, Any]]:
        """Return the older four-item Gym step tuple for compatibility helpers."""
        observation, reward, terminated, truncated, info = self.step(action)
        return observation, reward, terminated or truncated, info

    def render(self) -> None:
        """Log the current environment state."""
        log.info(
            "step={} balance={:.2f} equity={:.2f} position_qty={:.6f}",
            self.current_step,
            self.balance,
            self._equity(),
            self.position_qty,
        )


class ProgressLoggerCallback(BaseCallback if PPO is not None else object):
    """Stable-Baselines3 callback that logs progress every N calls."""

    def __init__(self, log_interval: int = 10_000) -> None:
        """Initialize the progress logger callback."""
        if PPO is not None:
            super().__init__()
        self.log_interval = log_interval

    def _on_step(self) -> bool:
        """Log current timestep and continue training."""
        if self.num_timesteps % self.log_interval == 0:
            log.info("PPO training progress: {} timesteps", self.num_timesteps)
        return True


class _PredictionEnv(gym.Env if gym is not None else object):
    """Minimal environment used only to load VecNormalize statistics for inference."""

    def __init__(self, observation_dim: int) -> None:
        """Initialize the prediction environment."""
        if spaces is None:
            raise RuntimeError("gymnasium is required for prediction normalization.")
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(observation_dim,), dtype=np.float32)
        self.action_space = spaces.Discrete(3)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Return a zero observation."""
        return np.zeros(self.observation_space.shape, dtype=np.float32), {}

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """Return a zero transition for VecNormalize compatibility."""
        return np.zeros(self.observation_space.shape, dtype=np.float32), 0.0, False, False, {}


class RLAgent:
    """Train, save, load, and run a Stable-Baselines3 PPO trading agent."""

    def __init__(self) -> None:
        """Initialize empty PPO state."""
        self.model: Any | None = None
        self.vec_normalize: Any | None = None
        self.feature_columns: list[str] = []
        self.observation_dim = 0
        self._load_attempted = False

    def _require_dependencies(self) -> None:
        """Raise a clear error when RL dependencies are missing."""
        if any(dep is None for dep in (PPO, DummyVecEnv, VecNormalize, EvalCallback, Monitor)):
            raise RuntimeError("Stable-Baselines3 dependencies are missing. Run `pip install -r requirements.txt` first.")

    def train(self, df: pd.DataFrame, total_timesteps: int = 500000) -> dict[str, Any]:
        """Train a PPO agent on engineered market data.

        Args:
            df: Engineered training DataFrame.
            total_timesteps: Number of PPO training timesteps.

        Returns:
            Training metrics dictionary.
        """
        self._require_dependencies()
        env_probe = TradingEnvironment(df)
        self.feature_columns = env_probe.feature_columns
        self.observation_dim = env_probe.observation_space.shape[0]

        train_env = DummyVecEnv([lambda: Monitor(TradingEnvironment(df))])
        train_env = VecNormalize(train_env, norm_obs=True, norm_reward=False, clip_obs=10.0)
        eval_env = DummyVecEnv([lambda: Monitor(TradingEnvironment(df.tail(max(200, len(df) // 5)).reset_index(drop=True)))])
        eval_env = VecNormalize(eval_env, norm_obs=True, norm_reward=False, clip_obs=10.0, training=False)

        self.model = PPO(
            "MlpPolicy",
            train_env,
            learning_rate=3e-4,
            n_steps=2048,
            batch_size=64,
            n_epochs=10,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.01,
            verbose=0,
            seed=42,
        )
        best_dir = config.MODEL_DIR / "rl_best"
        best_dir.mkdir(parents=True, exist_ok=True)
        callbacks = [
            ProgressLoggerCallback(log_interval=10_000),
            EvalCallback(
                eval_env,
                best_model_save_path=str(best_dir),
                log_path=str(best_dir),
                eval_freq=10_000,
                deterministic=True,
                render=False,
            ),
        ]
        self.model.learn(total_timesteps=total_timesteps, callback=callbacks)
        self.vec_normalize = train_env
        metrics = {
            "total_timesteps": total_timesteps,
            "trained_at": datetime.now(timezone.utc).isoformat(),
            "observation_dim": self.observation_dim,
        }
        log.info("PPO training complete: {}", metrics)
        return metrics

    def build_live_observation(
        self,
        feature_row: pd.Series,
        current_position: int,
        unrealized_pnl_pct: float,
        time_since_position_minutes: float,
        ml_confidence: float,
    ) -> np.ndarray:
        """Build a live observation vector that matches the training environment."""
        if not self.feature_columns:
            self.load()
        if not self.feature_columns:
            inferred_columns = []
            for column in feature_row.index:
                if column in RAW_COLUMNS or column == "ml_confidence":
                    continue
                try:
                    float(feature_row[column])
                except (TypeError, ValueError):
                    continue
                inferred_columns.append(column)
            self.feature_columns = inferred_columns
        feature_values = pd.DataFrame([feature_row]).reindex(columns=self.feature_columns, fill_value=0.0).astype(float).iloc[0].to_numpy()
        timestamp = pd.to_datetime(feature_row.get("timestamp", pd.Timestamp.utcnow()), utc=True)
        minute_of_day = timestamp.hour * 60 + timestamp.minute
        angle = 2 * np.pi * minute_of_day / 1440
        tail = np.array(
            [
                float(current_position),
                float(unrealized_pnl_pct),
                float(time_since_position_minutes) / max(config.MAX_TRADE_DURATION_MINUTES, 1),
                float(np.sin(angle)),
                float(np.cos(angle)),
                float(ml_confidence),
            ],
            dtype=float,
        )
        return np.concatenate([feature_values, tail]).astype(np.float32)

    def predict(self, observation: np.ndarray) -> tuple[int, float]:
        """Predict an action and action confidence for one observation.

        Args:
            observation: Environment observation vector.

        Returns:
            Tuple of action and normalized policy confidence.
        """
        if self.model is None:
            self.load()
        if self.model is None:
            log.warning("RL model unavailable; returning hold action.")
            return 0, 0.0
        obs = np.asarray(observation, dtype=np.float32)
        if obs.ndim == 1:
            obs = obs.reshape(1, -1)
        model_obs = self.vec_normalize.normalize_obs(obs) if self.vec_normalize is not None else obs
        action_array, _ = self.model.predict(model_obs, deterministic=True)
        action = int(np.asarray(action_array).flatten()[0])
        confidence = 0.0
        try:
            obs_tensor, _ = self.model.policy.obs_to_tensor(model_obs)
            distribution = self.model.policy.get_distribution(obs_tensor)
            probabilities = distribution.distribution.probs.detach().cpu().numpy()[0]
            confidence = float(probabilities[action])
        except (AttributeError, IndexError, ValueError, RuntimeError) as exc:
            log.debug("Unable to derive PPO action probability: {}", exc)
            confidence = 1.0 if action == 1 else 0.0
        return action, confidence

    def load(self) -> None:
        """Load the PPO model, VecNormalize stats, and metadata from disk."""
        self._require_dependencies()
        if not config.RL_MODEL_PATH.exists():
            if not self._load_attempted:
                log.warning("No saved RL agent found at {}", config.RL_MODEL_PATH)
            self._load_attempted = True
            return
        if config.RL_META_PATH.exists():
            metadata = json.loads(config.RL_META_PATH.read_text(encoding="utf-8"))
            self.feature_columns = metadata.get("feature_columns", [])
            self.observation_dim = int(metadata.get("observation_dim", len(self.feature_columns) + 6))
        else:
            self.observation_dim = len(self.feature_columns) + 6
        self.model = PPO.load(config.RL_MODEL_PATH)
        if config.RL_VECNORM_PATH.exists() and self.observation_dim > 0:
            dummy_env = DummyVecEnv([lambda: _PredictionEnv(self.observation_dim)])
            self.vec_normalize = VecNormalize.load(config.RL_VECNORM_PATH, dummy_env)
            self.vec_normalize.training = False
            self.vec_normalize.norm_reward = False
        self._load_attempted = True

    def save(self) -> None:
        """Save the PPO model, VecNormalize stats, and metadata."""
        if self.model is None:
            raise RuntimeError("Cannot save RL agent before training or loading a model.")
        config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
        self.model.save(config.RL_MODEL_PATH)
        if self.vec_normalize is not None:
            self.vec_normalize.save(config.RL_VECNORM_PATH)
        metadata = {
            "feature_columns": self.feature_columns,
            "observation_dim": self.observation_dim,
            "saved_at": datetime.now(timezone.utc).isoformat(),
        }
        config.RL_META_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        version_path = Path(config.MODEL_DIR) / f"ppo_agent_{timestamp}.zip"
        self.model.save(version_path)
        log.info("RL agent saved to {} and {}", config.RL_MODEL_PATH, version_path)
