"""Step-by-step backtesting engine for the full scalping decision loop."""

from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any
import random

import numpy as np
import pandas as pd

import config
from features.engineer import build_features
from models.ml_classifier import MLSignalClassifier
from models.regime_detector import RegimeDetector, TRENDING_DOWN
from models.rl_agent import RLAgent
from utils.logger import get_logger


log = get_logger()


class BacktestEngine:
    """Run a realistic bar-by-bar strategy simulation with fees and slippage."""

    def __init__(self, initial_balance: float = 10000) -> None:
        """Initialize the backtest engine.

        Args:
            initial_balance: Starting USDT balance.
        """
        self.initial_balance = Decimal(str(initial_balance))
        self.trades: list[dict[str, Any]] = []
        self.equity_curve: list[float] = []
        self.timestamps: list[pd.Timestamp] = []
        self.last_metrics: dict[str, Any] = {}
        self.random = random.Random(42)

    def _heuristic_ml_signal(self, row: pd.Series) -> tuple[int, float]:
        """Return a fallback momentum signal when no trained ML model is available."""
        score = 0.0
        score += float(row.get("log_return_3", 0.0))
        score += float(row.get("macd_hist", 0.0)) * 0.25
        score += float(row.get("15m_trend_direction", 0.0)) * 0.1
        confidence = max(0.0, min(1.0, 0.5 + score))
        return (1 if confidence >= config.MIN_SIGNAL_CONFIDENCE else 0), confidence

    def _load_models(self) -> tuple[MLSignalClassifier, RLAgent]:
        """Load saved ML and RL models if they exist."""
        ml = MLSignalClassifier()
        try:
            ml.load()
        except Exception as exc:
            log.warning("Backtest ML model load skipped: {}", exc)
        rl = RLAgent()
        try:
            rl.load()
        except Exception as exc:
            log.warning("Backtest RL model load skipped: {}", exc)
        return ml, rl

    def _close_position(
        self,
        position: dict[str, Any],
        exit_price: Decimal,
        exit_time: pd.Timestamp,
        reason: str,
        balance: Decimal,
    ) -> tuple[Decimal, dict[str, Any]]:
        """Close a simulated position and return updated balance plus trade record."""
        quantity = Decimal(str(position["quantity"]))
        gross_exit = quantity * exit_price
        exit_fee = gross_exit * config.FEE_RATE_PER_SIDE
        net_exit = gross_exit - exit_fee
        pnl_usdt = net_exit - Decimal(str(position["entry_notional"]))
        pnl_pct = pnl_usdt / Decimal(str(position["entry_notional"]))
        updated_balance = balance + net_exit
        duration = (exit_time - position["entry_time"]).total_seconds() / 60
        trade = {
            "symbol": config.SYMBOL,
            "side": "long",
            "entry_price": float(position["entry_price"]),
            "exit_price": float(exit_price),
            "quantity": float(quantity),
            "entry_time": position["entry_time"],
            "exit_time": exit_time,
            "duration_minutes": duration,
            "pnl_usdt": float(pnl_usdt),
            "pnl_pct": float(pnl_pct),
            "exit_reason": reason,
            "ml_confidence": position.get("ml_confidence", 0.0),
            "rl_action": position.get("rl_action", 0),
            "regime": position.get("regime", "UNKNOWN"),
            "sentiment": "NEUTRAL",
        }
        return updated_balance, trade

    def run(self, df_1m: pd.DataFrame, df_5m: pd.DataFrame, df_15m: pd.DataFrame) -> dict[str, Any]:
        """Run the complete strategy loop on historical candles.

        Args:
            df_1m: 1-minute OHLCV.
            df_5m: 5-minute OHLCV.
            df_15m: 15-minute OHLCV.

        Returns:
            Full metrics dictionary.
        """
        fit_scaler = not config.FEATURE_SCALER_PATH.exists()
        features = build_features(df_1m, df_5m, df_15m, fit_scaler=fit_scaler, include_targets=False)
        ml, rl = self._load_models()
        regime_detector = RegimeDetector()
        try:
            regime_detector.fit(df_15m)
        except Exception as exc:
            log.warning("Regime detector fit skipped in backtest: {}", exc)

        balance = self.initial_balance
        open_positions: list[dict[str, Any]] = []
        self.trades = []
        self.equity_curve = []
        self.timestamps = []
        peak_equity = self.initial_balance
        consecutive_losses = 0

        for _, row in features.iterrows():
            timestamp = pd.Timestamp(row["timestamp"])
            close = Decimal(str(row["close"]))
            high = Decimal(str(row["high"]))
            low = Decimal(str(row["low"]))
            remaining_positions: list[dict[str, Any]] = []

            for position in open_positions:
                entry = Decimal(str(position["entry_price"]))
                stop_price = entry * (Decimal("1") - config.STOP_LOSS_PCT)
                tp_price = entry * (Decimal("1") + config.TAKE_PROFIT_PCT)
                held_minutes = (timestamp - position["entry_time"]).total_seconds() / 60
                exit_reason = None
                exit_price = close
                if low <= stop_price:
                    exit_reason = "sl"
                    exit_price = stop_price * (Decimal("1") - Decimal(str(self.random.uniform(0.0001, 0.0003))))
                elif high >= tp_price:
                    exit_reason = "tp"
                    exit_price = tp_price * (Decimal("1") - Decimal(str(self.random.uniform(0.0001, 0.0003))))
                elif held_minutes >= config.MAX_TRADE_DURATION_MINUTES:
                    exit_reason = "timeout"
                    exit_price = close * (Decimal("1") - Decimal(str(self.random.uniform(0.0001, 0.0003))))

                if exit_reason:
                    balance, trade = self._close_position(position, exit_price, timestamp, exit_reason, balance)
                    self.trades.append(trade)
                    consecutive_losses = consecutive_losses + 1 if trade["pnl_pct"] < 0 else 0
                else:
                    remaining_positions.append(position)
            open_positions = remaining_positions

            recent_15m = df_15m[pd.to_datetime(df_15m["timestamp"], utc=True) <= timestamp].tail(200)
            regime = regime_detector.predict(recent_15m) if len(recent_15m) >= 60 else "CHOPPY"
            try:
                ml_signal, ml_confidence = ml.predict(row)
            except Exception:
                ml_signal, ml_confidence = self._heuristic_ml_signal(row)

            current_position = 1 if open_positions else 0
            unrealized = 0.0
            if open_positions:
                entry_value = sum(Decimal(str(pos["entry_notional"])) for pos in open_positions)
                mark_value = sum(Decimal(str(pos["quantity"])) * close for pos in open_positions)
                unrealized = float((mark_value - entry_value) / max(entry_value, Decimal("1")))
            try:
                observation = rl.build_live_observation(row, current_position, unrealized, 0.0, ml_confidence)
                rl_action, rl_confidence = rl.predict(observation)
            except Exception:
                rl_action, rl_confidence = (1 if ml_signal else 0), ml_confidence

            for position in list(open_positions):
                if rl_action == 2 or regime == TRENDING_DOWN:
                    slippage = Decimal(str(self.random.uniform(0.0001, 0.0003)))
                    balance, trade = self._close_position(position, close * (Decimal("1") - slippage), timestamp, "rl_close", balance)
                    open_positions.remove(position)
                    self.trades.append(trade)

            if (
                regime != TRENDING_DOWN
                and ml_signal == 1
                and ml_confidence >= config.MIN_SIGNAL_CONFIDENCE
                and rl_action == 1
                and rl_confidence >= config.MIN_RL_Q_VALUE
                and len(open_positions) < config.MAX_OPEN_POSITIONS
                and consecutive_losses < 5
            ):
                notional = min(balance * config.POSITION_NOTIONAL_CAP_PCT, balance)
                if notional > Decimal("20"):
                    entry_slippage = Decimal(str(self.random.uniform(0.0001, 0.0003)))
                    entry_price = close * (Decimal("1") + entry_slippage)
                    entry_fee = notional * config.FEE_RATE_PER_SIDE
                    quantity = notional / entry_price
                    balance -= notional + entry_fee
                    open_positions.append(
                        {
                            "entry_price": entry_price,
                            "quantity": quantity,
                            "entry_notional": notional,
                            "entry_time": timestamp,
                            "ml_confidence": ml_confidence,
                            "rl_action": rl_action,
                            "regime": regime,
                        }
                    )

            open_value = sum(Decimal(str(position["quantity"])) * close for position in open_positions)
            equity = balance + open_value
            peak_equity = max(peak_equity, equity)
            self.equity_curve.append(float(equity))
            self.timestamps.append(timestamp)
            drawdown = (peak_equity - equity) / max(peak_equity, Decimal("1"))
            if drawdown >= config.MAX_TOTAL_DRAWDOWN_PCT:
                for position in list(open_positions):
                    balance, trade = self._close_position(position, close, timestamp, "kill_switch", balance)
                    self.trades.append(trade)
                open_positions.clear()
                log.warning("Backtest stopped by drawdown kill switch at {}", timestamp)
                break

        self.last_metrics = self.calculate_metrics(self.trades, self.equity_curve)
        return self.last_metrics

    def calculate_metrics(self, trades: list[dict[str, Any]], equity_curve: list[float]) -> dict[str, Any]:
        """Calculate comprehensive performance metrics.

        Args:
            trades: Closed trade records.
            equity_curve: Equity values over time.

        Returns:
            Metrics dictionary for dashboard and reporting.
        """
        if not equity_curve:
            equity_curve = [float(self.initial_balance)]
        equity = pd.Series(equity_curve, dtype=float)
        returns = equity.pct_change().dropna()
        total_return_pct = float(equity.iloc[-1] / equity.iloc[0] - 1)
        periods_per_year = 365 * 24 * 60
        sharpe = float((returns.mean() / returns.std()) * np.sqrt(periods_per_year)) if returns.std() > 0 else 0.0
        downside = returns[returns < 0]
        sortino = float((returns.mean() / downside.std()) * np.sqrt(periods_per_year)) if downside.std() > 0 else 0.0
        running_peak = equity.cummax()
        drawdowns = equity / running_peak - 1
        max_drawdown_pct = float(abs(drawdowns.min())) if len(drawdowns) else 0.0
        if self.timestamps:
            days = max((self.timestamps[-1] - self.timestamps[0]).total_seconds() / 86400, 1 / 24)
        else:
            days = 1.0
        annual_return = (1 + total_return_pct) ** (365 / max(days, 1e-9)) - 1
        calmar = float(annual_return / max(max_drawdown_pct, 1e-9)) if max_drawdown_pct > 0 else 0.0

        pnl_values = [float(trade.get("pnl_pct", 0.0)) for trade in trades]
        wins = [value for value in pnl_values if value > 0]
        losses = [value for value in pnl_values if value < 0]
        gross_profit = sum(float(trade.get("pnl_usdt", 0.0)) for trade in trades if float(trade.get("pnl_usdt", 0.0)) > 0)
        gross_loss = abs(sum(float(trade.get("pnl_usdt", 0.0)) for trade in trades if float(trade.get("pnl_usdt", 0.0)) < 0))
        max_consecutive_losses = 0
        current_losses = 0
        for value in pnl_values:
            if value < 0:
                current_losses += 1
                max_consecutive_losses = max(max_consecutive_losses, current_losses)
            else:
                current_losses = 0

        monthly_returns: dict[str, float] = {}
        if self.timestamps and len(self.timestamps) == len(equity_curve):
            equity_by_time = pd.Series(equity_curve, index=pd.to_datetime(self.timestamps))
            monthly = equity_by_time.resample("M").last().pct_change().dropna()
            monthly_returns = {index.strftime("%Y-%m"): float(value) for index, value in monthly.items()}

        if gross_loss > 0:
            profit_factor = float(gross_profit / gross_loss)
        elif gross_profit > 0:
            profit_factor = 999.0
        else:
            profit_factor = 0.0

        metrics = {
            "total_return_pct": total_return_pct,
            "sharpe_ratio": sharpe,
            "sortino_ratio": sortino,
            "max_drawdown_pct": max_drawdown_pct,
            "calmar_ratio": calmar,
            "win_rate": float(len(wins) / len(pnl_values)) if pnl_values else 0.0,
            "avg_win_pct": float(np.mean(wins)) if wins else 0.0,
            "avg_loss_pct": float(np.mean(losses)) if losses else 0.0,
            "profit_factor": profit_factor,
            "avg_trade_duration_minutes": float(np.mean([trade.get("duration_minutes", 0.0) for trade in trades])) if trades else 0.0,
            "total_trades": len(trades),
            "trades_per_day": float(len(trades) / max(days, 1e-9)),
            "max_consecutive_losses": max_consecutive_losses,
            "equity_curve": [float(value) for value in equity_curve],
            "monthly_returns": monthly_returns,
        }
        return metrics

    def plot_results(self) -> None:
        """Generate and save equity, monthly return, and duration charts."""
        import matplotlib.pyplot as plt

        if not self.equity_curve:
            raise RuntimeError("No backtest results available. Run the engine first.")
        config.BACKTEST_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        output_path = Path(config.BACKTEST_RESULTS_DIR) / f"backtest_{timestamp}.png"

        equity = pd.Series(self.equity_curve, index=pd.to_datetime(self.timestamps) if self.timestamps else None)
        drawdown = equity / equity.cummax() - 1
        fig, axes = plt.subplots(3, 1, figsize=(14, 12), constrained_layout=True)
        equity.plot(ax=axes[0], title="Equity Curve", color="#1f77b4")
        axes[0].fill_between(range(len(equity)), equity.cummax(), equity, color="#d62728", alpha=0.15)
        drawdown.plot(ax=axes[1], title="Drawdown", color="#d62728")
        monthly = pd.Series(self.last_metrics.get("monthly_returns", {}), dtype=float)
        if not monthly.empty:
            monthly.plot(kind="bar", ax=axes[2], title="Monthly Returns", color=np.where(monthly >= 0, "#2ca02c", "#d62728"))
        else:
            durations = [trade.get("duration_minutes", 0) for trade in self.trades]
            axes[2].hist(durations, bins=20, color="#9467bd")
            axes[2].set_title("Trade Duration Distribution")
        fig.savefig(output_path, dpi=150)
        plt.close(fig)
        log.info("Backtest plot saved to {}", output_path)
