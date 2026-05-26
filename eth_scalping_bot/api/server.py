"""FastAPI REST server for dashboard connectivity."""

from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException, Query, status
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

import config
from backtesting.engine import BacktestEngine
from storage import database
from utils.logger import get_logger


log = get_logger()
START_TIME = datetime.now(timezone.utc)
BOT: Any | None = None

app = FastAPI(title="ETH Scalping Bot API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def set_bot(bot: Any | None) -> None:
    """Attach a running bot instance to the API module."""
    global BOT
    BOT = bot


def _json_safe(value: Any) -> Any:
    """Convert Decimal and datetime values to JSON-safe primitives."""
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    return value


def require_bearer(authorization: str | None = Header(default=None)) -> None:
    """Validate Bearer token authentication for mutating endpoints."""
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Missing Bearer token.")
    token = authorization.removeprefix("Bearer ").strip()
    if token != config.API_BEARER_TOKEN:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Invalid Bearer token.")


def _performance_from_database() -> dict[str, Any]:
    """Calculate dashboard performance metrics from stored trades and equity snapshots."""
    trades = database.list_trades(limit=10_000, offset=0)
    snapshots = database.list_equity_snapshots(limit=10_000)
    equity_curve = [float(row["total_equity"]) for row in snapshots] or [10000.0]
    engine = BacktestEngine(initial_balance=equity_curve[0])
    return engine.calculate_metrics(trades, equity_curve)


@app.get("/status")
def status_endpoint() -> dict[str, Any]:
    """Return bot runtime status."""
    if BOT is None:
        return {"running": False, "current_regime": "UNKNOWN", "sentiment": None, "trading_halted": True}
    return _json_safe(BOT.get_status())


@app.get("/positions")
def positions_endpoint() -> list[dict[str, Any]]:
    """Return tracked open positions with unrealized P&L."""
    if BOT is None:
        return []
    return _json_safe(BOT.risk_manager.get_open_positions())


@app.get("/trades")
def trades_endpoint(limit: int = Query(default=100, ge=1, le=1000), offset: int = Query(default=0, ge=0)) -> list[dict[str, Any]]:
    """Return paginated trade history."""
    return _json_safe(database.list_trades(limit=limit, offset=offset))


@app.get("/performance")
def performance_endpoint() -> dict[str, Any]:
    """Return aggregate strategy performance metrics."""
    if BOT is not None and getattr(BOT, "performance_metrics", None):
        return _json_safe(BOT.performance_metrics)
    return _json_safe(_performance_from_database())


@app.get("/equity-curve")
def equity_curve_endpoint() -> dict[str, list[Any]]:
    """Return equity curve timestamps and values for charting."""
    rows = database.list_equity_snapshots(limit=10_000)
    return {
        "timestamps": [row["timestamp"] for row in rows],
        "values": [row["total_equity"] for row in rows],
    }


@app.get("/risk")
def risk_endpoint() -> dict[str, Any]:
    """Return current risk metrics."""
    if BOT is None:
        return {
            "open_positions": 0,
            "daily_pnl_pct": 0.0,
            "peak_equity": 0.0,
            "current_drawdown_pct": 0.0,
            "consecutive_losses": 0,
            "trading_halted": True,
            "kill_switch_triggered": False,
        }
    return _json_safe(BOT.risk_manager.get_risk_report())


@app.get("/feature-importance")
def feature_importance_endpoint() -> list[dict[str, Any]]:
    """Return top ML feature importances for dashboard display."""
    if BOT is None:
        return []
    df = BOT.ml_classifier.get_feature_importance()
    return _json_safe(df.to_dict(orient="records"))


@app.post("/kill-switch", dependencies=[Depends(require_bearer)])
def kill_switch_endpoint() -> dict[str, Any]:
    """Trigger the emergency kill switch."""
    if BOT is None:
        raise HTTPException(status_code=503, detail="Bot is not attached.")
    BOT.risk_manager.trigger_kill_switch("manual API kill switch")
    return {"status": "ok", "trading_halted": True}


@app.post("/restart", dependencies=[Depends(require_bearer)])
def restart_endpoint() -> dict[str, Any]:
    """Clear a kill-switch halt after manual review."""
    if BOT is None:
        raise HTTPException(status_code=503, detail="Bot is not attached.")
    BOT.risk_manager.reset_halt()
    return {"status": "ok", "trading_halted": False}


@app.get("/health")
def health_endpoint() -> dict[str, Any]:
    """Return health and uptime data."""
    uptime = (datetime.now(timezone.utc) - START_TIME).total_seconds()
    return {"status": "ok", "uptime_seconds": int(uptime)}


def run_api_server(bot: Any | None = None, host: str = "0.0.0.0", port: int = 8080) -> None:
    """Start the FastAPI server with Uvicorn.

    Args:
        bot: Optional bot instance to attach before serving.
        host: Bind host.
        port: Bind port.
    """
    if bot is not None:
        set_bot(bot)
    uvicorn.run(app, host=host, port=port, log_level=config.LOG_LEVEL.lower())
