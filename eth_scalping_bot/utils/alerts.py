"""Telegram alert helpers for trades, retraining, kill switches, and crashes."""

from __future__ import annotations

import traceback
from decimal import Decimal
from typing import Any

import requests
from requests import RequestException

import config
from utils.logger import get_logger


log = get_logger()


def _telegram_url() -> str:
    """Build the Telegram Bot API URL for sending messages."""
    return f"https://api.telegram.org/bot{config.TELEGRAM_BOT_TOKEN}/sendMessage"


def send_telegram_message(message: str, parse_mode: str | None = None) -> bool:
    """Send a Telegram message when credentials are configured.

    Args:
        message: Text payload to send.
        parse_mode: Optional Telegram parse mode such as HTML or Markdown.

    Returns:
        True when Telegram accepted the message, otherwise False.
    """
    if not config.TELEGRAM_BOT_TOKEN or not config.TELEGRAM_CHAT_ID:
        log.debug("Telegram alert skipped because credentials are not configured.")
        return False

    payload: dict[str, Any] = {
        "chat_id": config.TELEGRAM_CHAT_ID,
        "text": message,
        "disable_web_page_preview": True,
    }
    if parse_mode:
        payload["parse_mode"] = parse_mode

    try:
        response = requests.post(_telegram_url(), json=payload, timeout=10)
        response.raise_for_status()
        return True
    except RequestException as exc:
        log.warning("Telegram alert failed: {}", exc)
        return False


def format_money(value: Decimal | float | int, currency: str = "USDT") -> str:
    """Format a monetary value for compact mobile alerts."""
    amount = Decimal(str(value))
    return f"{amount.quantize(Decimal('0.01'))} {currency}"


def alert_trade_opened(
    symbol: str,
    entry_price: Decimal | float,
    quantity: Decimal | float,
    direction: str,
    ml_confidence: float,
    regime: str,
) -> bool:
    """Send an alert when a new trade is opened.

    Args:
        symbol: Trading pair.
        entry_price: Average entry price.
        quantity: Base asset quantity.
        direction: Trade direction.
        ml_confidence: ML classifier confidence.
        regime: Current market regime.

    Returns:
        True if the alert was sent successfully.
    """
    message = (
        "📈 Trade opened\n"
        f"Pair: {symbol}\n"
        f"Side: {direction.upper()}\n"
        f"Entry: {Decimal(str(entry_price)).quantize(Decimal('0.01'))}\n"
        f"Size: {Decimal(str(quantity)).quantize(Decimal('0.000001'))} ETH\n"
        f"ML confidence: {ml_confidence:.2%}\n"
        f"Regime: {regime}"
    )
    return send_telegram_message(message)


def alert_trade_closed(
    symbol: str,
    pnl_usdt: Decimal | float,
    pnl_pct: Decimal | float,
    duration_minutes: float,
    exit_reason: str,
) -> bool:
    """Send an alert when a trade closes.

    Args:
        symbol: Trading pair.
        pnl_usdt: Realized P&L in USDT.
        pnl_pct: Realized percentage P&L.
        duration_minutes: Trade duration.
        exit_reason: Exit trigger.

    Returns:
        True if the alert was sent successfully.
    """
    emoji = "✅" if Decimal(str(pnl_usdt)) >= 0 else "🔻"
    message = (
        f"{emoji} Trade closed\n"
        f"Pair: {symbol}\n"
        f"P&L: {format_money(pnl_usdt)} ({Decimal(str(pnl_pct)):.4%})\n"
        f"Duration: {duration_minutes:.1f} min\n"
        f"Reason: {exit_reason}"
    )
    return send_telegram_message(message)


def alert_kill_switch(reason: str, current_drawdown: Decimal | float) -> bool:
    """Send an urgent alert when the kill switch is triggered.

    Args:
        reason: Human-readable trigger reason.
        current_drawdown: Current drawdown percentage.

    Returns:
        True if the alert was sent successfully.
    """
    message = (
        "🚨 KILL SWITCH TRIGGERED\n"
        f"Reason: {reason}\n"
        f"Drawdown: {Decimal(str(current_drawdown)):.2%}\n"
        "All orders are being cancelled and open positions closed."
    )
    return send_telegram_message(message)


def alert_retraining_complete(new_metrics: dict[str, Any], old_metrics: dict[str, Any] | None = None) -> bool:
    """Send a weekly retraining report.

    Args:
        new_metrics: Metrics for the newly trained models.
        old_metrics: Optional previous production metrics.

    Returns:
        True if the alert was sent successfully.
    """
    old_sharpe = "n/a" if not old_metrics else f"{old_metrics.get('sharpe_ratio', 0):.2f}"
    message = (
        "🧠 Weekly retraining complete\n"
        f"New Sharpe: {new_metrics.get('sharpe_ratio', 0):.2f}\n"
        f"Old Sharpe: {old_sharpe}\n"
        f"Win rate: {new_metrics.get('win_rate', 0):.2%}\n"
        f"Trades: {new_metrics.get('total_trades', 0)}\n"
        f"Deployed: {bool(new_metrics.get('deployed', False))}"
    )
    return send_telegram_message(message)


def alert_crash(error: BaseException) -> bool:
    """Send a crash alert with a compact traceback snippet.

    Args:
        error: Exception that caused the crash.

    Returns:
        True if the alert was sent successfully.
    """
    tb = "".join(traceback.format_exception(type(error), error, error.__traceback__))[-1500:]
    message = f"💥 Bot crash\nError: {error}\n\nTraceback:\n{tb}"
    return send_telegram_message(message)
