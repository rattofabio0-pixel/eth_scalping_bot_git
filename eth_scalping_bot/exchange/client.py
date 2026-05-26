"""Binance exchange client functions using ccxt with retries and safeguards."""

from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal, ROUND_DOWN
from threading import Lock
from time import sleep
from typing import Any, Callable, TypeVar

import pandas as pd

import config
from utils.logger import get_logger

try:
    import ccxt
except ImportError:  # pragma: no cover - exercised only before dependencies are installed
    ccxt = None  # type: ignore[assignment]


log = get_logger()
_exchange: Any | None = None
_exchange_lock = Lock()
T = TypeVar("T")


def _require_ccxt() -> Any:
    """Return the ccxt module or raise a clear dependency error."""
    if ccxt is None:
        raise RuntimeError("ccxt is not installed. Run `pip install -r requirements.txt` first.")
    return ccxt


def _with_retries(operation: Callable[[], T], action_name: str, max_attempts: int = 3) -> T:
    """Run an exchange operation with exponential backoff on transient failures."""
    module = _require_ccxt()
    retryable = (
        module.NetworkError,
        module.DDoSProtection,
        module.ExchangeNotAvailable,
        module.RequestTimeout,
    )
    for attempt in range(1, max_attempts + 1):
        try:
            return operation()
        except retryable as exc:
            if attempt == max_attempts:
                log.error("{} failed after {} attempts: {}", action_name, attempt, exc)
                raise
            delay = 2 ** (attempt - 1)
            log.warning("{} transient failure on attempt {}: {}; retrying in {}s", action_name, attempt, exc, delay)
            sleep(delay)
        except module.AuthenticationError as exc:
            log.error("{} authentication failed: {}", action_name, exc)
            raise
        except module.ExchangeError as exc:
            log.error("{} exchange error: {}", action_name, exc)
            raise
    raise RuntimeError(f"{action_name} failed without returning a result.")


def _market_id(exchange: Any, symbol: str) -> str:
    """Return the exchange-native market id for a symbol."""
    exchange.load_markets()
    market = exchange.market(symbol)
    return str(market["id"])


def _decimal(value: Any) -> Decimal:
    """Convert exchange numeric output to Decimal safely."""
    return Decimal(str(value))


def _base_asset(symbol: str) -> str:
    """Extract the base asset from a ccxt symbol."""
    return symbol.split("/")[0]


def _quantize_amount(amount: Decimal) -> Decimal:
    """Quantize a crypto amount to a conservative precision."""
    return amount.quantize(Decimal("0.000001"), rounding=ROUND_DOWN)


def connect() -> Any:
    """Connect to Binance, verify credentials, and cache the exchange instance.

    Returns:
        A configured ccxt Binance exchange object.
    """
    global _exchange
    module = _require_ccxt()
    with _exchange_lock:
        if _exchange is not None:
            return _exchange

        exchange = module.binance(
            {
                "apiKey": config.BINANCE_API_KEY,
                "secret": config.BINANCE_SECRET,
                "enableRateLimit": True,
                "options": {
                    "defaultType": "spot",
                    "adjustForTimeDifference": True,
                },
            }
        )

        if config.SANDBOX_MODE:
            exchange.set_sandbox_mode(True)
            log.info("Binance sandbox mode enabled.")

        try:
            exchange.load_markets()
            if config.BINANCE_API_KEY and config.BINANCE_SECRET and not config.DRY_RUN:
                exchange.fetch_balance()
                log.info("Binance credentials verified.")
            elif config.DRY_RUN:
                log.warning("Exchange running in DRY_RUN mode; orders will be simulated.")
            else:
                log.warning("Binance credentials are missing; public market data only.")
        except module.AuthenticationError as exc:
            log.error("Binance credential verification failed: {}", exc)
            raise
        except (module.NetworkError, module.ExchangeError) as exc:
            log.error("Binance connection failed: {}", exc)
            raise

        _exchange = exchange
        return exchange


def get_current_price(symbol: str) -> float:
    """Fetch the current bid/ask midpoint for a symbol.

    Args:
        symbol: Trading pair such as ETH/USDT.

    Returns:
        Midpoint price as a float.
    """
    exchange = connect()

    def operation() -> float:
        """Fetch one ticker and derive a usable midpoint price."""
        ticker = exchange.fetch_ticker(symbol)
        bid = ticker.get("bid")
        ask = ticker.get("ask")
        if bid and ask:
            return float((Decimal(str(bid)) + Decimal(str(ask))) / Decimal("2"))
        last = ticker.get("last")
        if last is None:
            raise RuntimeError(f"No usable price in ticker for {symbol}: {ticker}")
        return float(last)

    return _with_retries(operation, f"fetch ticker {symbol}")


def place_market_order(symbol: str, side: str, amount_usdt: Decimal | float) -> dict[str, Any]:
    """Place a market order sized by quote notional.

    Args:
        symbol: Trading pair.
        side: buy or sell.
        amount_usdt: Quote notional to convert into base quantity.

    Returns:
        Exchange order dictionary enriched with fill_price and dry_run fields.
    """
    if side.lower() not in {"buy", "sell"}:
        raise ValueError("side must be 'buy' or 'sell'.")

    exchange = connect()
    price = Decimal(str(get_current_price(symbol)))
    notional = Decimal(str(amount_usdt))
    if notional <= 0:
        raise ValueError("amount_usdt must be positive.")
    quantity = _quantize_amount(notional / price)

    if config.DRY_RUN or not config.ALLOW_REAL_ORDERS:
        log.warning("DRY_RUN market order simulated: {} {} {} at {}", side, quantity, symbol, price)
        return {
            "id": f"dry-run-{datetime.now(timezone.utc).timestamp()}",
            "symbol": symbol,
            "side": side.lower(),
            "type": "market",
            "amount": float(quantity),
            "average": float(price),
            "fill_price": float(price),
            "status": "closed",
            "dry_run": True,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

    def operation() -> dict[str, Any]:
        """Submit one market order to Binance."""
        order = exchange.create_order(symbol=symbol, type="market", side=side.lower(), amount=float(quantity))
        filled = Decimal(str(order.get("filled") or quantity))
        cost = Decimal(str(order.get("cost") or notional))
        average = order.get("average")
        fill_price = Decimal(str(average)) if average else (cost / filled if filled else price)
        order["fill_price"] = float(fill_price)
        return order

    return _with_retries(operation, f"place market {side} {symbol}")


def place_oco_order(
    symbol: str,
    side: str,
    quantity: Decimal | float,
    take_profit_price: Decimal | float,
    stop_loss_price: Decimal | float,
) -> dict[str, Any]:
    """Place a Binance OCO order for simultaneous take-profit and stop-loss protection.

    Args:
        symbol: Trading pair.
        side: OCO side, usually sell after a long entry.
        quantity: Base asset quantity.
        take_profit_price: Limit take-profit price.
        stop_loss_price: Stop trigger price.

    Returns:
        Raw OCO order response.
    """
    if side.lower() not in {"buy", "sell"}:
        raise ValueError("side must be 'buy' or 'sell'.")

    exchange = connect()
    amount = Decimal(str(quantity))
    tp = Decimal(str(take_profit_price))
    sl = Decimal(str(stop_loss_price))
    if amount <= 0 or tp <= 0 or sl <= 0:
        raise ValueError("quantity, take_profit_price, and stop_loss_price must be positive.")

    stop_limit_multiplier = Decimal("0.999") if side.lower() == "sell" else Decimal("1.001")
    stop_limit_price = sl * stop_limit_multiplier

    if config.DRY_RUN or not config.ALLOW_REAL_ORDERS:
        log.warning("DRY_RUN OCO simulated: {} {} qty={} tp={} sl={}", side, symbol, amount, tp, sl)
        return {
            "orderListId": f"dry-run-oco-{datetime.now(timezone.utc).timestamp()}",
            "symbol": symbol,
            "side": side.lower(),
            "quantity": float(amount),
            "take_profit_price": float(tp),
            "stop_loss_price": float(sl),
            "status": "EXECUTING",
            "dry_run": True,
        }

    def operation() -> dict[str, Any]:
        """Submit one OCO order list to Binance."""
        market_id = _market_id(exchange, symbol)
        params = {
            "symbol": market_id,
            "side": side.upper(),
            "quantity": exchange.amount_to_precision(symbol, float(amount)),
            "price": exchange.price_to_precision(symbol, float(tp)),
            "stopPrice": exchange.price_to_precision(symbol, float(sl)),
            "stopLimitPrice": exchange.price_to_precision(symbol, float(stop_limit_price)),
            "stopLimitTimeInForce": "GTC",
        }
        return exchange.private_post_order_oco(params)

    return _with_retries(operation, f"place OCO {side} {symbol}")


def cancel_oco_order(symbol: str, order_list_id: str | int) -> dict[str, Any]:
    """Cancel a Binance OCO order list by id.

    Args:
        symbol: Trading pair.
        order_list_id: Binance orderListId returned by OCO placement.

    Returns:
        Raw exchange cancellation response.
    """
    exchange = connect()
    if config.DRY_RUN or not config.ALLOW_REAL_ORDERS:
        log.warning("DRY_RUN OCO cancel simulated for {} order_list_id={}", symbol, order_list_id)
        return {"symbol": symbol, "orderListId": order_list_id, "status": "ALL_DONE", "dry_run": True}

    def operation() -> dict[str, Any]:
        """Cancel one OCO order list on Binance."""
        params = {"symbol": _market_id(exchange, symbol), "orderListId": order_list_id}
        return exchange.private_delete_orderlist(params)

    return _with_retries(operation, f"cancel OCO {symbol}")


def cancel_all_orders(symbol: str) -> None:
    """Cancel every open order for a symbol.

    Args:
        symbol: Trading pair whose open orders should be cancelled.
    """
    exchange = connect()
    if config.DRY_RUN or not config.ALLOW_REAL_ORDERS:
        log.warning("DRY_RUN cancel_all_orders simulated for {}", symbol)
        return

    def operation() -> None:
        """Cancel all open orders for the configured symbol."""
        exchange.cancel_all_orders(symbol)

    _with_retries(operation, f"cancel all orders {symbol}")


def close_all_positions(symbol: str) -> None:
    """Market-sell all available base-asset balance for a symbol.

    Args:
        symbol: Trading pair whose base asset should be liquidated.
    """
    exchange = connect()
    base = _base_asset(symbol)

    if config.DRY_RUN or not config.ALLOW_REAL_ORDERS:
        log.warning("DRY_RUN close_all_positions simulated for {}", symbol)
        return

    def operation() -> None:
        """Fetch base balance and close it with a market sell."""
        balance = exchange.fetch_balance()
        free_amount = Decimal(str(balance.get(base, {}).get("free", "0")))
        if free_amount <= Decimal("0.000001"):
            log.info("No {} balance to close.", base)
            return
        exchange.create_order(symbol=symbol, type="market", side="sell", amount=float(_quantize_amount(free_amount)))

    _with_retries(operation, f"close all positions {symbol}")


def get_balance(asset: str = "USDT") -> float:
    """Return available balance for an asset.

    Args:
        asset: Asset code such as USDT or ETH.

    Returns:
        Available free balance.
    """
    exchange = connect()
    if config.DRY_RUN and asset.upper() == "USDT":
        return 10000.0

    def operation() -> float:
        """Fetch free balance for one asset."""
        balance = exchange.fetch_balance()
        asset_balance = balance.get(asset.upper(), {})
        return float(asset_balance.get("free", 0.0))

    return _with_retries(operation, f"fetch balance {asset}")


def get_ohlcv(symbol: str, timeframe: str, limit: int = 500) -> pd.DataFrame:
    """Fetch OHLCV candles as a clean DataFrame.

    Args:
        symbol: Trading pair.
        timeframe: ccxt timeframe string.
        limit: Maximum number of candles.

    Returns:
        DataFrame with timestamp, open, high, low, close, and volume columns.
    """
    exchange = connect()

    def operation() -> pd.DataFrame:
        """Fetch and normalize one OHLCV response."""
        rows = exchange.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)
        df = pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close", "volume"])
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
        numeric_cols = ["open", "high", "low", "close", "volume"]
        df[numeric_cols] = df[numeric_cols].apply(pd.to_numeric, errors="coerce")
        df = df.dropna(subset=["timestamp", *numeric_cols]).drop_duplicates("timestamp").sort_values("timestamp")
        return df.reset_index(drop=True)

    return _with_retries(operation, f"fetch OHLCV {symbol} {timeframe}")
