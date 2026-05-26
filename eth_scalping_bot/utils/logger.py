"""Structured logging setup with rotation and JSON-friendly context."""

from __future__ import annotations

import sys
from typing import Any

from loguru import logger

import config


def setup_logging() -> None:
    """Configure console and rotating file sinks for the bot."""
    config.ensure_directories()
    logger.remove()
    logger.add(
        sys.stderr,
        level=config.LOG_LEVEL,
        colorize=True,
        enqueue=True,
        backtrace=False,
        diagnose=False,
        format="<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | <level>{level}</level> | {message}",
    )
    logger.add(
        config.LOG_DIR / "bot.log",
        level=config.LOG_LEVEL,
        rotation="20 MB",
        retention="30 days",
        compression="zip",
        enqueue=True,
        serialize=True,
        backtrace=True,
        diagnose=False,
    )


def get_logger() -> Any:
    """Return the configured Loguru logger instance."""
    return logger


def bind_context(**kwargs: Any) -> Any:
    """Return a logger bound to structured context fields."""
    return logger.bind(**kwargs)


setup_logging()
