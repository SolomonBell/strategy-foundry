"""ExperimentRunner — full single-experiment pipeline.

Phase 6B: coordinates BacktestRunner + ImprovementCycleOrchestrator.
No autonomous looping, no LLMs, no repeated cycles.

Pipeline:

    StrategySpec
        ↓  BacktestRunner.run()
    BacktestExecutionResult
        ↓  ImprovementCycleOrchestrator.run_cycle()
    ImprovementCycleResult
        ↓
    ExperimentRunResult

The runner does not duplicate scoring, analysis, planning, or mutation
logic; it only coordinates the two existing components.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from src.backtesting.results import BacktestExecutionResult
from src.orchestration.improvement_cycle import (
    ImprovementCycleOrchestrator,
    ImprovementCycleResult,
)
from src.pipeline.interfaces import BacktestRunner

if TYPE_CHECKING:
    from src.core.models import StrategySpec


@dataclass
class ExperimentRunResult:
    """All artifacts produced by a single experiment run.

    Attributes:
        spec:                    The source StrategySpec (unmodified).
        backtest_result:         BacktestExecutionResult from the BacktestRunner.
        improvement_cycle_result: Full ImprovementCycleResult from the orchestrator.
        mutated_spec:            The improved StrategySpec (convenience alias).
        warnings:                Aggregated warnings from all stages.
    """

    spec: "StrategySpec"
    backtest_result: BacktestExecutionResult
    improvement_cycle_result: ImprovementCycleResult
    mutated_spec: "StrategySpec"
    warnings: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "spec": self.spec.to_dict(),
            "backtest_result": self.backtest_result.to_dict(),
            "improvement_cycle_result": self.improvement_cycle_result.to_dict(),
            "mutated_spec": self.mutated_spec.to_dict(),
            "warnings": list(self.warnings),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ExperimentRunResult:
        from src.backtesting.results import BacktestExecutionResult
        from src.orchestration.improvement_cycle import ImprovementCycleResult
        from src.strategies.spec_io import _dict_to_strategy_spec

        return cls(
            spec=_dict_to_strategy_spec(data["spec"]),
            backtest_result=BacktestExecutionResult.from_dict(data["backtest_result"]),
            improvement_cycle_result=ImprovementCycleResult.from_dict(
                data["improvement_cycle_result"]
            ),
            mutated_spec=_dict_to_strategy_spec(data["mutated_spec"]),
            warnings=list(data.get("warnings", [])),
        )


class ExperimentRunner:
    """Runs a complete single experiment: backtest → improve.

    Accepts a BacktestRunner and an optional ImprovementCycleOrchestrator.
    When no orchestrator is supplied the default rule-based pipeline is used.

    The runner does not loop, does not call LLMs, and does not mutate the
    original StrategySpec.

    Usage::

        runner = ExperimentRunner(backtest_runner=my_runner)
        result = runner.run(spec, benchmark_symbol="SPY", benchmark_return=46.0)
        print(result.mutated_spec.version)
    """

    def __init__(
        self,
        backtest_runner: BacktestRunner,
        improvement_cycle_orchestrator: ImprovementCycleOrchestrator | None = None,
    ) -> None:
        self._backtest_runner = backtest_runner
        self._orchestrator = (
            improvement_cycle_orchestrator
            if improvement_cycle_orchestrator is not None
            else ImprovementCycleOrchestrator()
        )

    def run(
        self,
        spec: "StrategySpec",
        *,
        benchmark_symbol: str | None = None,
        benchmark_return: float | None = None,
    ) -> ExperimentRunResult:
        """Run backtest then improvement cycle for *spec*.

        Args:
            spec:             Source StrategySpec (never mutated).
            benchmark_symbol: Ticker for benchmark comparison (e.g. "SPY").
            benchmark_return:  Pre-computed benchmark total return %.

        Returns:
            ExperimentRunResult with all pipeline artifacts and warnings.
        """
        warnings: list[str] = []

        # 1. Backtest
        backtest_result = self._backtest_runner.run(spec)
        warnings.extend(backtest_result.warnings)

        # 2. Improvement cycle (score → analyze → plan → mutate)
        cycle_result = self._orchestrator.run_cycle(
            spec=spec,
            backtest_result=backtest_result,
            benchmark_symbol=benchmark_symbol,
            benchmark_return_pct=benchmark_return,
        )
        warnings.extend(cycle_result.warnings)

        # Deduplicate while preserving insertion order
        seen: set[str] = set()
        unique_warnings: list[str] = []
        for w in warnings:
            if w not in seen:
                seen.add(w)
                unique_warnings.append(w)

        return ExperimentRunResult(
            spec=spec,
            backtest_result=backtest_result,
            improvement_cycle_result=cycle_result,
            mutated_spec=cycle_result.mutated_spec,
            warnings=unique_warnings,
        )
