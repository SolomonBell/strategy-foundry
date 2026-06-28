"""Abstract BacktestEngine — the interface all execution engines must implement.

The backtesting layer sits between code generation and results:

    StrategyIR + GeneratedCode
           |
    BacktestEngine.prepare(ir, gc)   ← configure the engine
           |
    BacktestEngine.run()              ← execute the backtest
           |
    BacktestEngine.collect_results()  ← retrieve the outcome
           |
    BacktestEngine.cleanup()          ← release resources
           |
    BacktestExecutionResult

Every concrete engine (LEANEngine, BacktraderEngine, etc.) inherits from
BacktestEngine.  This module contains no trading logic and no market data.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from src.backtesting.results import BacktestExecutionResult
from src.compiler.ir import StrategyIR
from src.generators.base import GeneratedCode


class BacktestEngine(ABC):
    """Abstract base for all backtesting execution engines.

    Concrete engines must implement:
      - engine_name   (property) — unique identifier
      - is_executable (property) — False for stub/template engines
      - prepare(ir, gc)          — load strategy and configure the run
      - run()                    — execute the backtest
      - collect_results()        — return a BacktestExecutionResult
      - cleanup()                — release any resources acquired in prepare()

    Lifecycle contract:
      1. Call prepare() exactly once before run().
      2. Call run() exactly once after prepare().
      3. Call collect_results() after run() completes (success or failure).
      4. Always call cleanup() as the final step, even if run() raised.

    Non-executable engines (is_executable=False) raise NotImplementedError
    from every lifecycle method — they exist to register a named target and
    communicate that it requires attachment to a real engine.
    """

    @property
    @abstractmethod
    def engine_name(self) -> str:
        """Unique identifier for this engine (e.g. 'lean', 'backtrader')."""

    @property
    @abstractmethod
    def is_executable(self) -> bool:
        """True if this engine can actually run a backtest; False for stubs."""

    @abstractmethod
    def prepare(self, ir: StrategyIR, gc: GeneratedCode) -> None:
        """Load the strategy and configure the engine for a run.

        Args:
            ir: The compiled StrategyIR (symbols, dates, risk controls).
            gc: The generated code artifact to execute.
        """

    @abstractmethod
    def run(self) -> None:
        """Execute the backtest.  Must be called after prepare()."""

    @abstractmethod
    def collect_results(self) -> BacktestExecutionResult:
        """Return the execution result.  Must be called after run()."""

    @abstractmethod
    def cleanup(self) -> None:
        """Release any resources acquired during prepare().  Always call this."""
