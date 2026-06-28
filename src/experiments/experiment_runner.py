"""ExperimentRunner — full single-experiment pipeline.

Phase 6B: coordinates BacktestRunner + ImprovementCycleOrchestrator.
Phase 6E: optional ExperimentHistoryStore for lineage persistence.

No autonomous looping, no LLMs, no repeated cycles.

Pipeline:

    StrategySpec
        ↓  BacktestRunner.run()
    BacktestExecutionResult
        ↓  ImprovementCycleOrchestrator.run_cycle()
    ImprovementCycleResult
        ↓  (ExperimentHistory.add_experiment_result — when store provided)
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
    from src.experiments.experiment_history_store import ExperimentHistoryStore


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

    Accepts a BacktestRunner, an optional ImprovementCycleOrchestrator, and an
    optional ExperimentHistoryStore. When no orchestrator is supplied the
    default rule-based pipeline is used. When no history store is supplied
    no lineage is persisted.

    When a history store is provided, each call to ``run()`` will:
      1. Load the existing history from disk.
      2. Register the source spec as a root node if not already present.
      3. Run the backtest and improvement cycle.
      4. Append the run result to the history.
      5. Persist the updated history atomically.

    The runner does not loop, does not call LLMs, and does not mutate the
    original StrategySpec.

    Usage (without history)::

        runner = ExperimentRunner(backtest_runner=my_runner)
        result = runner.run(spec, benchmark_symbol="SPY", benchmark_return=46.0)

    Usage (with history persistence)::

        store = ExperimentHistoryStore("data/history.json")
        runner = ExperimentRunner(backtest_runner=my_runner, history_store=store)
        result = runner.run(spec)
        # history.json is updated automatically
    """

    def __init__(
        self,
        backtest_runner: BacktestRunner,
        improvement_cycle_orchestrator: ImprovementCycleOrchestrator | None = None,
        history_store: "ExperimentHistoryStore | None" = None,
    ) -> None:
        self._backtest_runner = backtest_runner
        self._orchestrator = (
            improvement_cycle_orchestrator
            if improvement_cycle_orchestrator is not None
            else ImprovementCycleOrchestrator()
        )
        self._history_store = history_store

    def run(
        self,
        spec: "StrategySpec",
        *,
        benchmark_symbol: str | None = None,
        benchmark_return: float | None = None,
    ) -> ExperimentRunResult:
        """Run backtest then improvement cycle for *spec*.

        When a history store was provided at construction, the run is recorded
        in the lineage graph and the graph is persisted before returning.

        Args:
            spec:             Source StrategySpec (never mutated).
            benchmark_symbol: Ticker for benchmark comparison (e.g. "SPY").
            benchmark_return:  Pre-computed benchmark total return %.

        Returns:
            ExperimentRunResult with all pipeline artifacts and warnings.
        """
        # Load history before running so any exception during the pipeline
        # leaves the on-disk history unchanged.
        history = None
        if self._history_store is not None:
            history = self._history_store.load()
            if not history.is_registered(spec.id):
                history.add_root(spec)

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

        run_result = ExperimentRunResult(
            spec=spec,
            backtest_result=backtest_result,
            improvement_cycle_result=cycle_result,
            mutated_spec=cycle_result.mutated_spec,
            warnings=unique_warnings,
        )

        # 3. Record and persist lineage (only reached if pipeline succeeded)
        if history is not None and self._history_store is not None:
            history.add_experiment_result(run_result)
            self._history_store.save(history)

        return run_result
