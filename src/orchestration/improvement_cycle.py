"""ImprovementCycleOrchestrator — one-cycle deterministic improvement pipeline.

Phase 5E: coordinates existing components in a single pass.
No backtesting, no LLM calls, no repeated loops.

Pipeline (starting from an already-completed backtest):

    BacktestExecutionResult
        ↓  ScoringEngine.score()
    ScoringResult
        ↓  AnalysisAgent.analyze()
    AnalysisReport
        ↓  ImprovementPlanner.plan()
    ImprovementPlan
        ↓  StrategyMutator.mutate()
    MutationResult → mutated StrategySpec

The orchestrator accepts a pre-run BacktestExecutionResult so it remains
deterministic, fast, and testable without any external dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from src.analysis.analysis_agent import AnalysisAgent
from src.analysis.analysis_report import AnalysisReport
from src.backtesting.results import BacktestExecutionResult
from src.improvement.improvement_plan import ImprovementPlan
from src.improvement.improvement_planner import ImprovementPlanner
from src.improvement.strategy_mutator import MutationResult, StrategyMutator
from src.scoring.score_engine import ScoringEngine, ScoringResult

if TYPE_CHECKING:
    from src.core.models import StrategySpec


@dataclass
class ImprovementCycleResult:
    """All artifacts produced by a single improvement cycle.

    Attributes:
        original_spec:    The source StrategySpec (unmodified).
        backtest_result:  BacktestExecutionResult passed into the cycle.
        scoring_result:   ScoringResult from ScoringEngine.
        analysis_report:  AnalysisReport from AnalysisAgent.
        improvement_plan: ImprovementPlan from ImprovementPlanner.
        mutation_result:  MutationResult from StrategyMutator.
        mutated_spec:     The new StrategySpec with applied improvements.
        warnings:         Aggregated warnings from all pipeline stages.
    """

    original_spec: "StrategySpec"
    backtest_result: BacktestExecutionResult
    scoring_result: ScoringResult
    analysis_report: AnalysisReport
    improvement_plan: ImprovementPlan
    mutation_result: MutationResult
    mutated_spec: "StrategySpec"
    warnings: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "original_spec": self.original_spec.to_dict(),
            "backtest_result": self.backtest_result.to_dict(),
            "scoring_result": self.scoring_result.to_dict(),
            "analysis_report": self.analysis_report.to_dict(),
            "improvement_plan": self.improvement_plan.to_dict(),
            "mutation_result": self.mutation_result.to_dict(),
            "mutated_spec": self.mutated_spec.to_dict(),
            "warnings": list(self.warnings),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ImprovementCycleResult:
        from src.analysis.analysis_report import AnalysisReport
        from src.backtesting.results import BacktestExecutionResult
        from src.improvement.improvement_plan import ImprovementPlan
        from src.improvement.strategy_mutator import MutationResult
        from src.scoring.score_engine import ScoringResult
        from src.strategies.spec_io import _dict_to_strategy_spec

        return cls(
            original_spec=_dict_to_strategy_spec(data["original_spec"]),
            backtest_result=BacktestExecutionResult.from_dict(data["backtest_result"]),
            scoring_result=ScoringResult.from_dict(data["scoring_result"]),
            analysis_report=AnalysisReport.from_dict(data["analysis_report"]),
            improvement_plan=ImprovementPlan.from_dict(data["improvement_plan"]),
            mutation_result=MutationResult.from_dict(data["mutation_result"]),
            mutated_spec=_dict_to_strategy_spec(data["mutated_spec"]),
            warnings=list(data.get("warnings", [])),
        )


class ImprovementCycleOrchestrator:
    """Runs one complete improvement cycle over an existing backtest result.

    Each component is called once in fixed order:
      score → analyze → plan → mutate

    The orchestrator does not execute backtests, call LLMs, or modify
    files. It is a pure in-memory coordinator.

    Usage::

        orchestrator = ImprovementCycleOrchestrator()
        result = orchestrator.run_cycle(
            spec=my_spec,
            backtest_result=completed_result,
            benchmark_symbol="SPY",
            benchmark_return_pct=46.0,
        )
        print(result.scoring_result.score)
        print(result.mutated_spec.version)
    """

    def run_cycle(
        self,
        spec: "StrategySpec",
        backtest_result: BacktestExecutionResult,
        benchmark_symbol: str | None = "SPY",
        benchmark_return_pct: float | None = None,
    ) -> ImprovementCycleResult:
        """Execute score → analyze → plan → mutate in one pass.

        Args:
            spec:                 Source StrategySpec (never mutated).
            backtest_result:      Completed BacktestExecutionResult.
            benchmark_symbol:     Ticker used for benchmark labelling (e.g. "SPY").
            benchmark_return_pct: Pre-computed benchmark total return %. Pass None
                                  to skip benchmark comparison (neutral score awarded).

        Returns:
            ImprovementCycleResult containing all pipeline artifacts.
        """
        warnings: list[str] = []

        # 1. Score
        scoring_result = ScoringEngine().score(
            backtest_result,
            benchmark_symbol=benchmark_symbol,
            benchmark_return_pct=benchmark_return_pct,
        )
        warnings.extend(scoring_result.warnings)

        # 2. Analyze
        analysis_report = AnalysisAgent().analyze(
            strategy_spec=spec,
            backtest_result=backtest_result,
            scoring_result=scoring_result,
        )
        warnings.extend(analysis_report.warnings)

        # 3. Plan improvements
        improvement_plan = ImprovementPlanner().plan(
            strategy_spec=spec,
            backtest_result=backtest_result,
            scoring_result=scoring_result,
            analysis_report=analysis_report,
        )
        warnings.extend(improvement_plan.warnings)

        # 4. Mutate
        mutation_result = StrategyMutator().mutate(
            spec=spec,
            plan=improvement_plan,
        )
        warnings.extend(mutation_result.warnings)

        # Deduplicate while preserving order
        seen: set[str] = set()
        unique_warnings: list[str] = []
        for w in warnings:
            if w not in seen:
                seen.add(w)
                unique_warnings.append(w)

        return ImprovementCycleResult(
            original_spec=spec,
            backtest_result=backtest_result,
            scoring_result=scoring_result,
            analysis_report=analysis_report,
            improvement_plan=improvement_plan,
            mutation_result=mutation_result,
            mutated_spec=mutation_result.mutated_spec,
            warnings=unique_warnings,
        )
