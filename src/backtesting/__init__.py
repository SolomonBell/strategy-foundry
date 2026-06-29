"""Backtesting engine abstraction layer for Strategy Foundry."""

from .base import BacktestEngine
from .lean_engine import (
    LeanBacktestEngine,
    ensure_lean_workspace,
    is_lean_workspace_initialized,
    lean_cli_available,
)
from .lean_runner import LeanBacktestRunner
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
    "LeanBacktestEngine",
    "PythonTemplateEngine",
    "available_engines",
    "ensure_lean_workspace",
    "get_engine",
    "is_lean_workspace_initialized",
    "lean_cli_available",
    "LeanBacktestRunner",
    "register_engine",
]
