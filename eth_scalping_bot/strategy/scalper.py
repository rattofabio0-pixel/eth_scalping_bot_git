"""Core ETH scalping strategy orchestrator."""

from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
from threading import Event, Lock
from time import sleep, time
from typing import Any

import pandas as pd

import config
from exchange import client
from exchange.data_feed import fetch_ohlcv_bundle
from features.engineer import build_features
from models.ml_classifier import MLSignalClassifier
from models.regime_detector import RegimeDetector, TRENDING_DOWN
from models.rl_agent import RLAgent
from models.sentiment import SentimentFilter
from risk.manager import RiskManager
from storage import database
from utils import alerts
from utils.logger import get_logger


log = get_logger()


class ETHScalper:
    """One-minute ETH/USDT scalping strategy combining ML, RL, regime, and sentiment filters."""

    def __init__(self) -> None:
        """Initialize exchange, models, risk manager, and runtime state."""
        self.exchange_client = client
        self.risk_manager = RiskManager(client)
        self.ml_classifier = MLSignalClassifier()
        self.rl_agent = RLAgent()
        self.regime_detector = RegimeDetector()
        self.sentiment_filter = SentimentFilter()
        self.stop_event = Event()
        self.state_lock = Lock()
        self.running = False
        self.current_regime = "UNKNOWN"
        self.current_sentiment: dict[str, Any] = {"sentiment": "UNKNOWN", "confidence": 0.0}
        self.last_decision: dict[str, Any] = {}
        self.last_entry_timestamp: pd.Timestamp | None = None
        self.performance_metrics: dict[str, Any] = {}
        self._load_models()

    def _load_models(self) -> None:
        """Load saved ML, RL, and regime models if present."""
        try:
            self.ml_classifier.load()
        except Exception as exc:
            log.warning("ML classifier not loaded: {}", exc)
        try:
            self.rl_agent.load()
        except Exception as exc:
            log.warning("RL agent not loaded: {}", exc)
        try:
            self.regime_detector.load()
        except Exception as exc:
            log.warning("Regime detector not loaded: {}", exc)

    def _position_time_minutes(self, positions: list[dict[str, Any]]) -> float:
        """Return the age in minutes of the oldest tracked position."""
        if not positions:
            return 0.0
        opened_at = min(pd.Timestamp(position.get("opened_at")) for position in positions)
        return (pd.Timestamp.now(tz="UTC") - opened_at).total_seconds() / 60

    def _combined_unrealized_pct(self, positions: list[dict[str, Any]]) -> float:
        """Return the average unrealized P&L percentage across open positions."""
        if not positions:
            return 0.0
        values = [float(position.get("unrealized_pnl_pct", 0.0)) for position in positions]
        return sum(values) / len(values)

    def _mark_oco_exit(self, position: dict[str, Any], exit_price: Decimal, reason: str) -> None:
        """Mark a tracked position closed because its OCO protection should have filled."""
        position_id = str(position["id"])
        removed = self.risk_manager.remove_position(position_id)
        if not removed:
            return
        entry_price = Decimal(str(removed["entry_price"]))
        quantity = Decimal(str(removed["quantity"]))
        entry_notional = entry_price * quantity
        gross_exit = exit_price * quantity
        pnl_usdt = gross_exit - entry_notional
        pnl_pct = pnl_usdt / max(entry_notional, Decimal("1"))
        exit_time = datetime.now(timezone.utc)
        opened_at = removed.get("opened_at", exit_time)
        duration = (exit_time - opened_at).total_seconds() / 60 if isinstance(opened_at, datetime) else 0.0
        trade_id = removed.get("trade_id")
        if trade_id:
            database.update_trade_exit(
                trade_id,
                exit_price=exit_price,
                exit_time=exit_time,
                duration_minutes=duration,
                pnl_usdt=pnl_usdt,
                pnl_pct=pnl_pct,
                exit_reason=reason,
            )
        self.risk_manager.record_trade_result(pnl_pct)
        alerts.alert_trade_closed(config.SYMBOL, pnl_usdt, pnl_pct, duration, reason)

    def _market_close_position(self, position: dict[str, Any], reason: str) -> None:
        """Close a tracked position immediately using a market sell."""
        position_id = str(position["id"])
        current_price = Decimal(str(client.get_current_price(config.SYMBOL)))
        quantity = Decimal(str(position["quantity"]))
        amount_usdt = quantity * current_price
        order = client.place_market_order(config.SYMBOL, "sell", amount_usdt)
        fill_price = Decimal(str(order.get("fill_price") or current_price))
        try:
            oco_id = position.get("oco_order_list_id")
            if oco_id:
                client.cancel_oco_order(config.SYMBOL, oco_id)
        except Exception as exc:
            log.warning("Unable to cancel OCO while closing position {}: {}", position_id, exc)
        removed = self.risk_manager.remove_position(position_id)
        if not removed:
            return
        entry_price = Decimal(str(removed["entry_price"]))
        entry_notional = entry_price * quantity
        pnl_usdt = (fill_price - entry_price) * quantity
        pnl_pct = pnl_usdt / max(entry_notional, Decimal("1"))
        exit_time = datetime.now(timezone.utc)
        opened_at = removed.get("opened_at", exit_time)
        duration = (exit_time - opened_at).total_seconds() / 60 if isinstance(opened_at, datetime) else 0.0
        trade_id = removed.get("trade_id")
        if trade_id:
            database.update_trade_exit(
                trade_id,
                exit_price=fill_price,
                exit_time=exit_time,
                duration_minutes=duration,
                pnl_usdt=pnl_usdt,
                pnl_pct=pnl_pct,
                exit_reason=reason,
            )
        self.risk_manager.record_trade_result(pnl_pct)
        alerts.alert_trade_closed(config.SYMBOL, pnl_usdt, pnl_pct, duration, reason)
        log.info("Closed position {} reason={} pnl_pct={:.4%}", position_id, reason, float(pnl_pct))

    def _take_partial_profit(self, position: dict[str, Any], current_price: Decimal) -> None:
        """Take 50% profit and move remaining stop to breakeven."""
        position_id = str(position["id"])
        quantity = Decimal(str(position["quantity"]))
        half_quantity = quantity / Decimal("2")
        if half_quantity <= Decimal("0.000001"):
            return
        try:
            oco_id = position.get("oco_order_list_id")
            if oco_id:
                client.cancel_oco_order(config.SYMBOL, oco_id)
            client.place_market_order(config.SYMBOL, "sell", half_quantity * current_price)
            remaining_quantity = quantity - half_quantity
            entry_price = Decimal(str(position["entry_price"]))
            take_profit_price = entry_price * (Decimal("1") + config.TAKE_PROFIT_PCT)
            oco = client.place_oco_order(config.SYMBOL, "sell", remaining_quantity, take_profit_price, entry_price)
            self.risk_manager.update_position(
                position_id,
                quantity=remaining_quantity,
                partial_taken=True,
                stop_loss_price=entry_price,
                oco_order_list_id=oco.get("orderListId"),
            )
            log.info("Partial profit taken for position {}", position_id)
        except Exception as exc:
            log.exception("Partial-profit management failed for {}: {}", position_id, exc)
            self.risk_manager.trigger_kill_switch("partial profit protection failed")

    def _manage_open_positions(self, latest_row: pd.Series, rl_action: int, regime: str) -> None:
        """Evaluate all exit conditions for tracked open positions."""
        positions = self.risk_manager.get_open_positions()
        if not positions:
            return
        close = Decimal(str(latest_row["close"]))
        high = Decimal(str(latest_row.get("high", close)))
        low = Decimal(str(latest_row.get("low", close)))
        now = datetime.now(timezone.utc)
        for position in positions:
            entry = Decimal(str(position["entry_price"]))
            tp = Decimal(str(position.get("take_profit_price", entry * (Decimal("1") + config.TAKE_PROFIT_PCT))))
            sl = Decimal(str(position.get("stop_loss_price", entry * (Decimal("1") - config.STOP_LOSS_PCT))))
            opened_at = position.get("opened_at", now)
            duration = (now - opened_at).total_seconds() / 60 if isinstance(opened_at, datetime) else 0.0
            if low <= sl:
                self._mark_oco_exit(position, sl, "sl")
            elif high >= tp:
                self._mark_oco_exit(position, tp, "tp")
            elif not position.get("partial_taken") and close >= entry * (Decimal("1") + config.TAKE_PROFIT_PCT / Decimal("2")):
                self._take_partial_profit(position, close)
            elif rl_action == 2:
                self._market_close_position(position, "rl_close")
            elif duration >= config.MAX_TRADE_DURATION_MINUTES:
                self._market_close_position(position, "timeout")
            elif regime == TRENDING_DOWN:
                self._market_close_position(position, "regime_flip")

    def _open_long(self, latest_row: pd.Series, ml_confidence: float, rl_action: int, regime: str, sentiment: str) -> None:
        """Open a long market position and immediately attach OCO protection."""
        current_price = Decimal(str(client.get_current_price(config.SYMBOL)))
        balance = Decimal(str(client.get_balance("USDT")))
        quantity = Decimal(
            str(self.risk_manager.calculate_position_size(float(balance), float(current_price), float(config.STOP_LOSS_PCT)))
        )
        if quantity <= Decimal("0.000001"):
            log.warning("Calculated position size too small; skipping entry.")
            return
        amount_usdt = quantity * current_price
        order = client.place_market_order(config.SYMBOL, "buy", amount_usdt)
        fill_price = Decimal(str(order.get("fill_price") or current_price))
        filled_quantity = Decimal(str(order.get("amount") or quantity))
        tp_price = fill_price * (Decimal("1") + config.TAKE_PROFIT_PCT)
        sl_price = fill_price * (Decimal("1") - config.STOP_LOSS_PCT)
        try:
            oco = client.place_oco_order(config.SYMBOL, "sell", filled_quantity, tp_price, sl_price)
        except Exception as exc:
            log.exception("OCO placement failed after entry; closing immediately: {}", exc)
            client.place_market_order(config.SYMBOL, "sell", filled_quantity * fill_price)
            self.risk_manager.trigger_kill_switch("failed to place protective OCO after entry")
            raise
        entry_time = datetime.now(timezone.utc)
        trade_id = database.log_trade(
            symbol=config.SYMBOL,
            side="long",
            entry_price=fill_price,
            quantity=filled_quantity,
            entry_time=entry_time,
            ml_confidence=ml_confidence,
            rl_action=rl_action,
            regime=regime,
            sentiment=sentiment,
        )
        position_id = self.risk_manager.register_position(
            {
                "symbol": config.SYMBOL,
                "side": "long",
                "entry_price": fill_price,
                "quantity": filled_quantity,
                "take_profit_price": tp_price,
                "stop_loss_price": sl_price,
                "oco_order_list_id": oco.get("orderListId"),
                "opened_at": entry_time,
                "ml_confidence": ml_confidence,
                "rl_action": rl_action,
                "regime": regime,
                "sentiment": sentiment,
                "trade_id": trade_id,
                "partial_taken": False,
            }
        )
        self.last_entry_timestamp = pd.Timestamp(latest_row["timestamp"])
        alerts.alert_trade_opened(config.SYMBOL, fill_price, filled_quantity, "long", ml_confidence, regime)
        log.info("Opened long position {} at {} qty={}", position_id, fill_price, filled_quantity)

    def run_once(self) -> None:
        """Execute one strategy decision cycle on the latest closed 1-minute candle."""
        if self.risk_manager.check_kill_switch():
            self.risk_manager.trigger_kill_switch()
            return
        df_1m, df_5m, df_15m = fetch_ohlcv_bundle(config.SYMBOL, limit=500)
        features = build_features(df_1m.iloc[:-1].copy(), df_5m, df_15m, fit_scaler=False, include_targets=False)
        if features.empty:
            log.warning("No features available for decision cycle.")
            return
        latest = features.iloc[-1]
        regime = self.regime_detector.predict(df_15m)
        sentiment_data = self.sentiment_filter.classify()
        sentiment = str(sentiment_data.get("sentiment", "NEUTRAL"))
        ml_signal, ml_confidence = self.ml_classifier.predict(latest)
        positions = self.risk_manager.get_open_positions()
        observation = self.rl_agent.build_live_observation(
            latest,
            current_position=1 if positions else 0,
            unrealized_pnl_pct=self._combined_unrealized_pct(positions),
            time_since_position_minutes=self._position_time_minutes(positions),
            ml_confidence=ml_confidence,
        )
        rl_action, rl_confidence = self.rl_agent.predict(observation)
        self._manage_open_positions(latest, rl_action, regime)
        allowed, reason = self.risk_manager.can_open_position()
        same_candle = self.last_entry_timestamp is not None and self.last_entry_timestamp == pd.Timestamp(latest["timestamp"])
        entry_allowed = (
            regime != TRENDING_DOWN
            and sentiment != "RISK_OFF"
            and ml_signal == 1
            and ml_confidence > config.MIN_SIGNAL_CONFIDENCE
            and rl_action == 1
            and rl_confidence >= config.MIN_RL_Q_VALUE
            and allowed
            and not same_candle
        )
        decision = {
            "timestamp": pd.Timestamp(latest["timestamp"]).isoformat(),
            "regime": regime,
            "sentiment": sentiment,
            "ml_signal": ml_signal,
            "ml_confidence": ml_confidence,
            "rl_action": rl_action,
            "rl_confidence": rl_confidence,
            "risk_allowed": allowed,
            "risk_reason": reason,
            "entry_allowed": entry_allowed,
        }
        with self.state_lock:
            self.current_regime = regime
            self.current_sentiment = sentiment_data
            self.last_decision = decision
        log.info("Trade decision: {}", decision)
        if entry_allowed:
            self._open_long(latest, ml_confidence, rl_action, regime, sentiment)
        try:
            report = self.risk_manager.get_risk_report()
            database.log_equity_snapshot(report["current_equity"], 0, report["current_equity"])
        except Exception as exc:
            log.debug("Equity snapshot skipped: {}", exc)

    def start(self) -> None:
        """Start the blocking one-minute strategy loop."""
        self.running = True
        log.info("ETH scalper started. ENV={} DRY_RUN={} SANDBOX={}", config.ENV, config.DRY_RUN, config.SANDBOX_MODE)
        while not self.stop_event.is_set():
            cycle_started = time()
            try:
                self.run_once()
            except Exception as exc:
                log.exception("Strategy cycle failed: {}", exc)
                alerts.alert_crash(exc)
            elapsed = time() - cycle_started
            sleep_seconds = max(1.0, 60.0 - elapsed)
            self.stop_event.wait(sleep_seconds)
        self.running = False
        log.info("ETH scalper stopped.")

    def stop(self) -> None:
        """Request graceful shutdown of the strategy loop."""
        self.stop_event.set()

    def get_status(self) -> dict[str, Any]:
        """Return current strategy status for the API."""
        with self.state_lock:
            return {
                "running": self.running,
                "current_regime": self.current_regime,
                "sentiment": self.current_sentiment,
                "trading_halted": self.risk_manager.trading_halted,
                "last_decision": self.last_decision,
                "dry_run": config.DRY_RUN,
                "sandbox": config.SANDBOX_MODE,
            }
