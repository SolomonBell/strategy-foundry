"""Backtesting engine abstraction layer for Strategy Foundry."""

from .base import BacktestEngine
from .registry import (
    BacktestRegistry,
    PythonTemplateEngine,
    available_engines,
    get_engine,
    register_engine,
)
from .results import BacktestExecutionResult, BacktestStatus

__all__ = [
    "BacktestEngine",
    "BacktestExecutionResult",
    "BacktestRegistry",
    "BacktestStatus",
    "PythonTemplateEngine",
    "available_engines",
    "get_engine",
    "register_engine",
]
