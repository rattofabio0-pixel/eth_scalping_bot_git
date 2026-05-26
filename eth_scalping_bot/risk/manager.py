"""Risk management and kill-switch enforcement."""

from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
from threading import Lock
from typing import Any
from uuid import uuid4

import config
from storage import database
from utils import alerts
from utils.logger import get_logger


log = get_logger()


class RiskManager:
    """Enforce position sizing, drawdown limits, and emergency shutdown rules."""

    def __init__(self, exchange_client: Any) -> None:
        """Initialize risk state.

        Args:
            exchange_client: Module or object exposing exchange client functions.
        """
        self.exchange_client = exchange_client
        self.lock = Lock()
        self.open_positions: dict[str, dict[str, Any]] = {}
        self.peak_equity = Decimal("10000")
        self.start_of_day_equity = Decimal("10000")
        self.current_equity = Decimal("10000")
        self.current_day = datetime.now(timezone.utc).date()
        self.consecutive_losses = 0
        self.trading_halted = False
        self.kill_switch_triggered = False
        self.kill_switch_reason = ""
        self.last_trade_loss_pct = Decimal("0")

    def _decimal(self, value: Any) -> Decimal:
        """Convert a value to Decimal."""
        return Decimal(str(value))

    def _refresh_day(self) -> None:
        """Reset daily equity baseline when UTC date changes."""
        today = datetime.now(timezone.utc).date()
        if today != self.current_day:
            self.current_day = today
            self.start_of_day_equity = self.current_equity
            self.consecutive_losses = 0

    def refresh_equity(self) -> Decimal:
        """Refresh current equity from exchange balance and tracked open P&L."""
        with self.lock:
            try:
                balance = self._decimal(self.exchange_client.get_balance("USDT"))
            except Exception as exc:
                log.warning("Unable to refresh exchange balance, using cached equity: {}", exc)
                balance = self.current_equity
            open_value = Decimal("0")
            try:
                current_price = self._decimal(self.exchange_client.get_current_price(config.SYMBOL))
                for position in self.open_positions.values():
                    open_value += self._decimal(position["quantity"]) * current_price
            except Exception as exc:
                log.debug("Unable to value open positions during equity refresh: {}", exc)
            self.current_equity = balance + open_value
            if self.current_equity > self.peak_equity:
                self.peak_equity = self.current_equity
            self._refresh_day()
            return self.current_equity

    def calculate_position_size(self, balance: float, current_price: float, stop_loss_pct: float) -> float:
        """Calculate Kelly-inspired position quantity capped at 25% of balance.

        Args:
            balance: Available USDT balance.
            current_price: Current ETH/USDT price.
            stop_loss_pct: Stop-loss distance as a decimal fraction.

        Returns:
            ETH quantity.
        """
        balance_dec = self._decimal(balance)
        price_dec = self._decimal(current_price)
        stop_dec = max(self._decimal(stop_loss_pct), Decimal("0.0001"))
        risk_notional = (balance_dec * config.RISK_PER_TRADE_PCT) / stop_dec
        capped_notional = min(risk_notional, balance_dec * config.POSITION_NOTIONAL_CAP_PCT)
        quantity = capped_notional / price_dec
        return float(quantity.quantize(Decimal("0.000001")))

    def can_open_position(self) -> tuple[bool, str]:
        """Check whether a new position is allowed.

        Returns:
            Tuple of allowed flag and reason.
        """
        with self.lock:
            if self.trading_halted:
                return False, f"trading halted: {self.kill_switch_reason or 'manual halt'}"
            if len(self.open_positions) >= config.MAX_OPEN_POSITIONS:
                return False, "max open positions reached"
        equity = self.refresh_equity()
        with self.lock:
            daily_pnl_pct = (equity - self.start_of_day_equity) / max(self.start_of_day_equity, Decimal("1"))
            total_drawdown_pct = (self.peak_equity - equity) / max(self.peak_equity, Decimal("1"))
            if daily_pnl_pct <= -config.MAX_DAILY_DRAWDOWN_PCT:
                return False, "daily drawdown limit breached"
            if total_drawdown_pct >= config.MAX_TOTAL_DRAWDOWN_PCT:
                return False, "total drawdown limit breached"
            return True, "allowed"

    def check_kill_switch(self) -> bool:
        """Return True when kill-switch conditions are met."""
        equity = self.refresh_equity()
        with self.lock:
            daily_pnl_pct = (equity - self.start_of_day_equity) / max(self.start_of_day_equity, Decimal("1"))
            total_drawdown_pct = (self.peak_equity - equity) / max(self.peak_equity, Decimal("1"))
            if daily_pnl_pct <= -config.MAX_DAILY_DRAWDOWN_PCT:
                self.kill_switch_reason = "daily drawdown exceeds limit"
                return True
            if total_drawdown_pct >= config.MAX_TOTAL_DRAWDOWN_PCT:
                self.kill_switch_reason = "total drawdown exceeds limit"
                return True
            if self.consecutive_losses >= 5:
                self.kill_switch_reason = "five consecutive losing trades"
                return True
            if self.last_trade_loss_pct <= -(config.STOP_LOSS_PCT * Decimal("2")):
                self.kill_switch_reason = "single trade loss exceeded 2x expected stop"
                return True
            return False

    def trigger_kill_switch(self, reason: str | None = None) -> None:
        """Cancel orders, close positions, halt trading, alert, and log the event."""
        reason_text = reason or self.kill_switch_reason or "risk limit breached"
        with self.lock:
            self.trading_halted = True
            self.kill_switch_triggered = True
            self.kill_switch_reason = reason_text
        try:
            self.exchange_client.cancel_all_orders(config.SYMBOL)
        except Exception as exc:
            log.exception("Failed to cancel all orders during kill switch: {}", exc)
        try:
            self.exchange_client.close_all_positions(config.SYMBOL)
        except Exception as exc:
            log.exception("Failed to close positions during kill switch: {}", exc)
        current_drawdown = self.get_risk_report()["current_drawdown_pct"]
        alerts.alert_kill_switch(reason_text, current_drawdown)
        try:
            database.log_risk_event("kill_switch", reason_text)
        except Exception as exc:
            log.warning("Failed to log kill switch event: {}", exc)
        log.critical("Kill switch triggered: {}", reason_text)

    def register_position(self, position: dict[str, Any]) -> str:
        """Register a logical open position and return its id."""
        position_id = str(position.get("id") or uuid4())
        with self.lock:
            position["id"] = position_id
            position.setdefault("opened_at", datetime.now(timezone.utc))
            self.open_positions[position_id] = position
        return position_id

    def update_position(self, position_id: str, **updates: Any) -> None:
        """Update a tracked open position."""
        with self.lock:
            if position_id in self.open_positions:
                self.open_positions[position_id].update(updates)

    def remove_position(self, position_id: str) -> dict[str, Any] | None:
        """Remove and return a tracked position."""
        with self.lock:
            return self.open_positions.pop(position_id, None)

    def get_open_positions(self) -> list[dict[str, Any]]:
        """Return tracked open positions with current unrealized P&L when possible."""
        with self.lock:
            positions = [position.copy() for position in self.open_positions.values()]
        try:
            price = self._decimal(self.exchange_client.get_current_price(config.SYMBOL))
        except Exception:
            price = Decimal("0")
        for position in positions:
            entry = self._decimal(position.get("entry_price", 0))
            quantity = self._decimal(position.get("quantity", 0))
            if price > 0 and entry > 0:
                unrealized = (price - entry) * quantity
                position["unrealized_pnl_usdt"] = float(unrealized)
                position["unrealized_pnl_pct"] = float((price - entry) / entry)
            else:
                position["unrealized_pnl_usdt"] = 0.0
                position["unrealized_pnl_pct"] = 0.0
        return positions

    def record_trade_result(self, pnl_pct: Decimal | float) -> None:
        """Update loss streak state after a trade closes."""
        pnl = self._decimal(pnl_pct)
        with self.lock:
            if pnl < 0:
                self.consecutive_losses += 1
                self.last_trade_loss_pct = pnl
            else:
                self.consecutive_losses = 0
                self.last_trade_loss_pct = Decimal("0")

    def reset_halt(self) -> None:
        """Clear a manual or kill-switch halt so trading can resume."""
        with self.lock:
            self.trading_halted = False
            self.kill_switch_triggered = False
            self.kill_switch_reason = ""
            self.last_trade_loss_pct = Decimal("0")

    def get_risk_report(self) -> dict[str, Any]:
        """Return current risk metrics for the dashboard API."""
        equity = self.refresh_equity()
        with self.lock:
            daily_pnl_pct = (equity - self.start_of_day_equity) / max(self.start_of_day_equity, Decimal("1"))
            current_drawdown_pct = (self.peak_equity - equity) / max(self.peak_equity, Decimal("1"))
            return {
                "open_positions": len(self.open_positions),
                "daily_pnl_pct": float(daily_pnl_pct),
                "peak_equity": float(self.peak_equity),
                "current_equity": float(equity),
                "current_drawdown_pct": float(current_drawdown_pct),
                "consecutive_losses": self.consecutive_losses,
                "trading_halted": self.trading_halted,
                "kill_switch_triggered": self.kill_switch_triggered,
                "kill_switch_reason": self.kill_switch_reason,
            }
