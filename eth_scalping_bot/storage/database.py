"""SQLAlchemy storage layer for trades, model versions, equity, and risk events."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
from decimal import Decimal
from typing import Any, Generator

from sqlalchemy import Boolean, DateTime, Integer, Numeric, String, Text, create_engine, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, scoped_session, sessionmaker

import config
from utils.logger import get_logger


log = get_logger()


class Base(DeclarativeBase):
    """Base class for all ORM models."""


class Trade(Base):
    """Executed trade record for dashboard history and analytics."""

    __tablename__ = "trades"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    symbol: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    side: Mapped[str] = mapped_column(String(16), nullable=False)
    entry_price: Mapped[Decimal] = mapped_column(Numeric(28, 12), nullable=False)
    exit_price: Mapped[Decimal | None] = mapped_column(Numeric(28, 12), nullable=True)
    quantity: Mapped[Decimal] = mapped_column(Numeric(28, 12), nullable=False)
    entry_time: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    exit_time: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    duration_minutes: Mapped[Decimal | None] = mapped_column(Numeric(18, 6), nullable=True)
    pnl_usdt: Mapped[Decimal | None] = mapped_column(Numeric(28, 12), nullable=True)
    pnl_pct: Mapped[Decimal | None] = mapped_column(Numeric(18, 10), nullable=True)
    exit_reason: Mapped[str | None] = mapped_column(String(32), nullable=True)
    ml_confidence: Mapped[Decimal | None] = mapped_column(Numeric(10, 8), nullable=True)
    rl_action: Mapped[int | None] = mapped_column(Integer, nullable=True)
    regime: Mapped[str | None] = mapped_column(String(32), nullable=True)
    sentiment: Mapped[str | None] = mapped_column(String(32), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))


class ModelVersion(Base):
    """Versioned ML and RL model metadata."""

    __tablename__ = "model_versions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    model_type: Mapped[str] = mapped_column(String(16), nullable=False, index=True)
    trained_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    sharpe_ratio: Mapped[Decimal | None] = mapped_column(Numeric(18, 8), nullable=True)
    win_rate: Mapped[Decimal | None] = mapped_column(Numeric(18, 8), nullable=True)
    total_trades: Mapped[int | None] = mapped_column(Integer, nullable=True)
    file_path: Mapped[str] = mapped_column(Text, nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)


class EquitySnapshot(Base):
    """Equity snapshot for charting balances and drawdowns."""

    __tablename__ = "equity_snapshots"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, index=True)
    balance_usdt: Mapped[Decimal] = mapped_column(Numeric(28, 12), nullable=False)
    open_pnl_usdt: Mapped[Decimal] = mapped_column(Numeric(28, 12), nullable=False)
    total_equity: Mapped[Decimal] = mapped_column(Numeric(28, 12), nullable=False)


class RiskEvent(Base):
    """Risk event and kill-switch audit log."""

    __tablename__ = "risk_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    event_type: Mapped[str] = mapped_column(String(64), nullable=False)
    description: Mapped[str] = mapped_column(Text, nullable=False)
    triggered_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    resolved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


engine = create_engine(config.DATABASE_URL, pool_pre_ping=True, future=True)
SessionLocal = scoped_session(sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False))


def init_db() -> None:
    """Create all configured database tables if they do not exist."""
    try:
        Base.metadata.create_all(bind=engine)
        log.info("Database initialized at {}", config.DATABASE_URL)
    except SQLAlchemyError as exc:
        log.error("Database initialization failed: {}", exc)
        raise


@contextmanager
def session_scope() -> Generator[Session, None, None]:
    """Provide a transactional SQLAlchemy session scope."""
    session = SessionLocal()
    try:
        yield session
        session.commit()
    except SQLAlchemyError:
        session.rollback()
        log.exception("Database transaction failed.")
        raise
    finally:
        session.close()


def _decimal_or_none(value: Any) -> Decimal | None:
    """Convert a value to Decimal unless it is None."""
    if value is None:
        return None
    return Decimal(str(value))


def _to_dict(model: Any) -> dict[str, Any]:
    """Convert a SQLAlchemy model instance to a JSON-friendly dictionary."""
    output: dict[str, Any] = {}
    for column in model.__table__.columns:
        value = getattr(model, column.name)
        if isinstance(value, Decimal):
            output[column.name] = float(value)
        elif isinstance(value, datetime):
            output[column.name] = value.isoformat()
        else:
            output[column.name] = value
    return output


def log_trade(**kwargs: Any) -> int:
    """Insert a trade row and return its database id."""
    init_db()
    trade = Trade(
        symbol=kwargs["symbol"],
        side=kwargs["side"],
        entry_price=_decimal_or_none(kwargs["entry_price"]) or Decimal("0"),
        exit_price=_decimal_or_none(kwargs.get("exit_price")),
        quantity=_decimal_or_none(kwargs["quantity"]) or Decimal("0"),
        entry_time=kwargs.get("entry_time") or datetime.now(timezone.utc),
        exit_time=kwargs.get("exit_time"),
        duration_minutes=_decimal_or_none(kwargs.get("duration_minutes")),
        pnl_usdt=_decimal_or_none(kwargs.get("pnl_usdt")),
        pnl_pct=_decimal_or_none(kwargs.get("pnl_pct")),
        exit_reason=kwargs.get("exit_reason"),
        ml_confidence=_decimal_or_none(kwargs.get("ml_confidence")),
        rl_action=kwargs.get("rl_action"),
        regime=kwargs.get("regime"),
        sentiment=kwargs.get("sentiment"),
    )
    with session_scope() as session:
        session.add(trade)
        session.flush()
        trade_id = trade.id
    return trade_id


def update_trade_exit(trade_id: int, **kwargs: Any) -> None:
    """Update an open trade with exit details."""
    with session_scope() as session:
        trade = session.get(Trade, trade_id)
        if trade is None:
            raise ValueError(f"Trade id {trade_id} was not found.")
        trade.exit_price = _decimal_or_none(kwargs.get("exit_price"))
        trade.exit_time = kwargs.get("exit_time") or datetime.now(timezone.utc)
        trade.duration_minutes = _decimal_or_none(kwargs.get("duration_minutes"))
        trade.pnl_usdt = _decimal_or_none(kwargs.get("pnl_usdt"))
        trade.pnl_pct = _decimal_or_none(kwargs.get("pnl_pct"))
        trade.exit_reason = kwargs.get("exit_reason")


def log_model_version(
    model_type: str,
    file_path: str,
    sharpe_ratio: float | Decimal | None = None,
    win_rate: float | Decimal | None = None,
    total_trades: int | None = None,
    is_active: bool = False,
) -> int:
    """Insert a model version record and optionally mark it active."""
    init_db()
    with session_scope() as session:
        if is_active:
            session.query(ModelVersion).filter(ModelVersion.model_type == model_type).update({"is_active": False})
        version = ModelVersion(
            model_type=model_type,
            trained_at=datetime.now(timezone.utc),
            sharpe_ratio=_decimal_or_none(sharpe_ratio),
            win_rate=_decimal_or_none(win_rate),
            total_trades=total_trades,
            file_path=file_path,
            is_active=is_active,
        )
        session.add(version)
        session.flush()
        version_id = version.id
    return version_id


def log_equity_snapshot(balance_usdt: Decimal | float, open_pnl_usdt: Decimal | float, total_equity: Decimal | float) -> int:
    """Insert an equity snapshot and return its id."""
    init_db()
    snapshot = EquitySnapshot(
        timestamp=datetime.now(timezone.utc),
        balance_usdt=Decimal(str(balance_usdt)),
        open_pnl_usdt=Decimal(str(open_pnl_usdt)),
        total_equity=Decimal(str(total_equity)),
    )
    with session_scope() as session:
        session.add(snapshot)
        session.flush()
        snapshot_id = snapshot.id
    return snapshot_id


def log_risk_event(event_type: str, description: str) -> int:
    """Insert a risk event row and return its id."""
    init_db()
    event = RiskEvent(
        event_type=event_type,
        description=description,
        triggered_at=datetime.now(timezone.utc),
    )
    with session_scope() as session:
        session.add(event)
        session.flush()
        event_id = event.id
    return event_id


def resolve_risk_event(event_id: int) -> None:
    """Mark a risk event as resolved."""
    with session_scope() as session:
        event = session.get(RiskEvent, event_id)
        if event is None:
            raise ValueError(f"Risk event id {event_id} was not found.")
        event.resolved_at = datetime.now(timezone.utc)


def list_trades(limit: int = 100, offset: int = 0) -> list[dict[str, Any]]:
    """Return paginated trades in reverse creation order."""
    init_db()
    with session_scope() as session:
        rows = session.scalars(select(Trade).order_by(Trade.entry_time.desc()).limit(limit).offset(offset)).all()
        return [_to_dict(row) for row in rows]


def list_equity_snapshots(limit: int = 2000) -> list[dict[str, Any]]:
    """Return recent equity snapshots for charting."""
    init_db()
    with session_scope() as session:
        rows = session.scalars(select(EquitySnapshot).order_by(EquitySnapshot.timestamp.asc()).limit(limit)).all()
        return [_to_dict(row) for row in rows]


def latest_active_model(model_type: str) -> dict[str, Any] | None:
    """Return the active model metadata for a model type."""
    init_db()
    with session_scope() as session:
        row = session.scalars(
            select(ModelVersion)
            .where(ModelVersion.model_type == model_type, ModelVersion.is_active.is_(True))
            .order_by(ModelVersion.trained_at.desc())
            .limit(1)
        ).first()
        return _to_dict(row) if row else None
