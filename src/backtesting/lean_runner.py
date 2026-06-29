"""LeanBacktestRunner — BacktestRunner adapter for LeanBacktestEngine.

Adapts the multi-step BacktestEngine lifecycle (prepare / run / collect /
cleanup) to the single-method BacktestRunner interface so that AI experiment
commands can use the real LEAN engine the same way they use the simulated one.

Requires lean CLI (pip install lean) and Docker to be available.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from src.backtesting.results import BacktestExecutionResult
from src.pipeline.interfaces import BacktestRunner

if TYPE_CHECKING:
    from src.core.models import StrategySpec


class LeanBacktestRunner(BacktestRunner):
    """Runs a StrategySpec through the full LEAN pipeline.

    Compiles the spec to StrategyIR, generates the LEAN project, invokes
    ``lean backtest`` via the existing LeanBacktestEngine, and returns the
    BacktestExecutionResult.  Requires the lean CLI and Docker.

    Args:
        workspace_dir: LEAN workspace root containing (or to contain) lean.json.
        no_pull:       Pass ``--no-update`` to lean so Docker skips the image
                       pull.  Useful offline or when the image is already cached.
        timeout:       Maximum seconds to wait for the subprocess (default 600).
    """

    def __init__(
        self,
        workspace_dir: Path,
        *,
        no_pull: bool = False,
        timeout: int | None = 600,
    ) -> None:
        self._workspace_dir = workspace_dir
        self._no_pull = no_pull
        self._timeout = timeout

    def run(self, spec: "StrategySpec") -> BacktestExecutionResult:
        """Compile *spec* and run it via LeanBacktestEngine.

        Runs a static executability check before invoking LEAN so that
        strategies whose signals are not supported by the current generator
        fail fast without consuming Docker resources.
        """
        from src.backtesting.results import BacktestStatus
        from src.strategy.executability_validator import StrategyExecutabilityValidator

        ev = StrategyExecutabilityValidator().validate(spec)
        if not ev.executable:
            return BacktestExecutionResult(
                engine_name="lean",
                strategy_name=spec.name,
                status=BacktestStatus.FAILED,
                errors=[f"Executability: {e}" for e in ev.errors],
                warnings=ev.warnings,
            )

        from src.backtesting.lean_engine import LeanBacktestEngine
        from src.compiler.compiler import StrategyCompiler
        from src.generators.lean import LeanProjectGenerator

        ir = StrategyCompiler().compile(spec)
        gc = LeanProjectGenerator().generate(ir)

        engine = LeanBacktestEngine(
            workspace_dir=self._workspace_dir,
            no_pull=self._no_pull,
            timeout=self._timeout,
        )
        engine.prepare(ir, gc)
        engine.run()
        result = engine.collect_results()
        engine.cleanup()
        return result
