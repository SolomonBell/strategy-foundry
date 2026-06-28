"""BacktestRegistry and built-in engine stubs.

The registry maps engine names to concrete BacktestEngine classes.  It is
the single place where new backends are registered.  Currently registered:

    python_template  — non-executable skeleton; connect to a real engine to run
    lean             — LEAN / QuantConnect engine (executable via Docker)

Planned:
    backtrader       — Backtrader engine
    vectorbt         — vectorbt signal-array engine
"""

from __future__ import annotations

from src.backtesting.base import BacktestEngine
from src.backtesting.lean_engine import LeanBacktestEngine
from src.backtesting.results import BacktestExecutionResult
from src.compiler.ir import StrategyIR
from src.generators.base import GeneratedCode


# ---------------------------------------------------------------------------
# Non-executable stub engines
# ---------------------------------------------------------------------------


class PythonTemplateEngine(BacktestEngine):
    """Non-executable stub for the python_template generator target.

    PythonTemplateGenerator produces a strategy skeleton whose methods all
    raise NotImplementedError.  This engine records that target in the
    registry so it appears in 'backtest-engines' output, but every lifecycle
    method raises NotImplementedError with a clear message directing the user
    to attach the skeleton to a real backtesting engine.
    """

    @property
    def engine_name(self) -> str:
        return "python_template"

    @property
    def is_executable(self) -> bool:
        return False

    def prepare(self, ir: StrategyIR, gc: GeneratedCode) -> None:
        raise NotImplementedError(
            "python_template is not executable. "
            "Attach the generated skeleton to a backtesting engine (e.g., LEAN) to run it."
        )

    def run(self) -> None:
        raise NotImplementedError(
            "python_template is not executable. "
            "Attach the generated skeleton to a backtesting engine (e.g., LEAN) to run it."
        )

    def collect_results(self) -> BacktestExecutionResult:
        raise NotImplementedError(
            "python_template is not executable. "
            "Attach the generated skeleton to a backtesting engine (e.g., LEAN) to run it."
        )

    def cleanup(self) -> None:
        raise NotImplementedError(
            "python_template is not executable. "
            "Attach the generated skeleton to a backtesting engine (e.g., LEAN) to run it."
        )


# ---------------------------------------------------------------------------
# Registry class
# ---------------------------------------------------------------------------

_BUILTIN_ENGINES: dict[str, type[BacktestEngine]] = {
    "python_template": PythonTemplateEngine,
    "lean": LeanBacktestEngine,
}


class BacktestRegistry:
    """Mutable registry mapping engine names to BacktestEngine classes.

    Each instance starts with a copy of the built-in engine table.  Call
    register() to add custom or integration engines at runtime.

    Usage::

        registry = BacktestRegistry()
        engine = registry.get_engine("python_template")

        # Register a new backend:
        registry.register("lean", LEANEngine)
        engine = registry.get_engine("lean")
    """

    def __init__(self) -> None:
        self._engines: dict[str, type[BacktestEngine]] = dict(_BUILTIN_ENGINES)

    def register(self, name: str, cls: type[BacktestEngine]) -> None:
        """Add or replace an engine in the registry.

        Args:
            name: The engine identifier (e.g. 'lean').
            cls:  A concrete BacktestEngine subclass (not an instance).
        """
        self._engines[name] = cls

    def get_engine(self, name: str) -> BacktestEngine:
        """Return a fresh instance of the named engine.

        Raises:
            ValueError: If ``name`` is not registered.
        """
        if name not in self._engines:
            available = sorted(self._engines)
            raise ValueError(
                f"Unknown engine '{name}'. Available engines: {available}"
            )
        return self._engines[name]()

    def available_engines(self) -> list[str]:
        """Return a sorted list of all registered engine names."""
        return sorted(self._engines)

    def is_executable(self, name: str) -> bool:
        """Return True if the named engine can run a backtest.

        Raises:
            ValueError: If ``name`` is not registered.
        """
        return self.get_engine(name).is_executable


# ---------------------------------------------------------------------------
# Module-level default registry and convenience functions
# ---------------------------------------------------------------------------

_default_registry = BacktestRegistry()


def get_engine(name: str) -> BacktestEngine:
    """Return a fresh instance of the named engine from the default registry."""
    return _default_registry.get_engine(name)


def available_engines() -> list[str]:
    """Return a sorted list of all engine names in the default registry."""
    return _default_registry.available_engines()


def register_engine(name: str, cls: type[BacktestEngine]) -> None:
    """Register a new engine in the default registry."""
    _default_registry.register(name, cls)
