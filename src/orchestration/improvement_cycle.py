"""ImprovementCycleOrchestrator — one-cycle deterministic improvement pipeline.

Coordinates score → analyze → plan → mutate in a single pass.
Accepts injectable pipeline providers for testing and extension.

No backtesting, no LLM calls, no repeated loops.

Pipeline (starting from an already-completed backtest):

    BacktestExecutionResult
        ↓  ScoreProvider.score()
    ScoringResult
        ↓  AnalysisProvider.analyze()
    AnalysisReport
        ↓  ImprovementPlanProvider.plan()
    ImprovementPlan
        ↓  MutationProvider.mutate()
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
from src.pipeline.interfaces import (
    AnalysisProvider,
    ImprovementPlanProvider,
    MutationProvider,
    ScoreProvider,
)
from src.scoring.score_engine import ScoringEngine, ScoringResult

if TYPE_CHECKING:
    from src.core.models import StrategySpec


@dataclass
class ImprovementCycleResult:
    """All artifacts produced by a single improvement cycle.

    Attributes:
        original_spec:    The source StrategySpec (unmodified).
        backtest_result:  BacktestExecutionResult passed into the cycle.
        scoring_result:   ScoringResult from the score stage.
        analysis_report:  AnalysisReport from the analysis stage.
        improvement_plan: ImprovementPlan from the planning stage.
        mutation_result:  MutationResult from the mutation stage.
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


class DefaultScoreProvider(ScoreProvider):
    """Wraps ScoringEngine to satisfy the ScoreProvider interface.

    Benchmark params can be pre-configured at construction time so the
    caller does not need to pass them on every score() call.  When
    benchmark params are provided both at construction and call time, the
    constructor values take precedence.

    Args:
        benchmark_symbol:     Ticker used for benchmark comparison labelling.
        benchmark_return_pct: Pre-computed benchmark total return %; None
                              to skip benchmark comparison.
    """

    def __init__(
        self,
        benchmark_symbol: str | None = None,
        benchmark_return_pct: float | None = None,
    ) -> None:
        self._benchmark_symbol = benchmark_symbol
        self._benchmark_return_pct = benchmark_return_pct

    def score(
        self,
        backtest_result: BacktestExecutionResult,
        *,
        benchmark_symbol: str | None = None,
        benchmark_return_pct: float | None = None,
    ) -> ScoringResult:
        # Call-time params take precedence over constructor-configured defaults.
        return ScoringEngine().score(
            backtest_result,
            benchmark_symbol=(
                benchmark_symbol if benchmark_symbol is not None else self._benchmark_symbol
            ),
            benchmark_return_pct=(
                benchmark_return_pct if benchmark_return_pct is not None else self._benchmark_return_pct
            ),
        )


_DefaultScoreProvider = DefaultScoreProvider


class _DefaultAnalysisProvider(AnalysisProvider):
    """Wraps AnalysisAgent to satisfy the AnalysisProvider interface."""

    def analyze(
        self,
        strategy_spec: "StrategySpec | None",
        backtest_result: BacktestExecutionResult,
        scoring_result: ScoringResult,
    ) -> AnalysisReport:
        return AnalysisAgent().analyze(
            strategy_spec=strategy_spec,
            backtest_result=backtest_result,
            scoring_result=scoring_result,
        )


class _DefaultImprovementPlanProvider(ImprovementPlanProvider):
    """Wraps ImprovementPlanner to satisfy the ImprovementPlanProvider interface."""

    def plan(
        self,
        strategy_spec: "StrategySpec | None",
        backtest_result: BacktestExecutionResult,
        scoring_result: ScoringResult,
        analysis_report: AnalysisReport,
    ) -> ImprovementPlan:
        return ImprovementPlanner().plan(
            strategy_spec=strategy_spec,
            backtest_result=backtest_result,
            scoring_result=scoring_result,
            analysis_report=analysis_report,
        )


class _DefaultMutationProvider(MutationProvider):
    """Wraps StrategyMutator to satisfy the MutationProvider interface."""

    def mutate(
        self,
        spec: "StrategySpec",
        plan: ImprovementPlan,
    ) -> MutationResult:
        return StrategyMutator().mutate(spec=spec, plan=plan)


class ImprovementCycleOrchestrator:
    """Runs one complete improvement cycle over an existing backtest result.

    Each provider is called once in fixed order:
      score → analyze → plan → mutate

    The orchestrator does not execute backtests, call LLMs, or modify
    files. It is a pure in-memory coordinator.

    Providers are injected via the constructor; pass None to use the
    built-in rule-based defaults. Injecting custom providers enables
    testing with fakes and future swapping of implementations.

    Usage (default)::

        orchestrator = ImprovementCycleOrchestrator()
        result = orchestrator.run_cycle(
            spec=my_spec,
            backtest_result=completed_result,
            benchmark_symbol="SPY",
            benchmark_return_pct=46.0,
        )

    Usage (custom providers)::

        orchestrator = ImprovementCycleOrchestrator(
            score_provider=MyCustomScorer(),
            analysis_provider=MyCustomAnalyser(),
        )
    """

    def __init__(
        self,
        score_provider: ScoreProvider | None = None,
        analysis_provider: AnalysisProvider | None = None,
        improvement_plan_provider: ImprovementPlanProvider | None = None,
        mutation_provider: MutationProvider | None = None,
    ) -> None:
        self._score_provider: ScoreProvider = (
            score_provider if score_provider is not None else _DefaultScoreProvider()
        )
        self._analysis_provider: AnalysisProvider = (
            analysis_provider
            if analysis_provider is not None
            else _DefaultAnalysisProvider()
        )
        self._improvement_plan_provider: ImprovementPlanProvider = (
            improvement_plan_provider
            if improvement_plan_provider is not None
            else _DefaultImprovementPlanProvider()
        )
        self._mutation_provider: MutationProvider = (
            mutation_provider
            if mutation_provider is not None
            else _DefaultMutationProvider()
        )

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
        scoring_result = self._score_provider.score(
            backtest_result,
            benchmark_symbol=benchmark_symbol,
            benchmark_return_pct=benchmark_return_pct,
        )
        warnings.extend(scoring_result.warnings)

        # 2. Analyze
        analysis_report = self._analysis_provider.analyze(
            strategy_spec=spec,
            backtest_result=backtest_result,
            scoring_result=scoring_result,
        )
        warnings.extend(analysis_report.warnings)

        # 3. Plan improvements
        improvement_plan = self._improvement_plan_provider.plan(
            strategy_spec=spec,
            backtest_result=backtest_result,
            scoring_result=scoring_result,
            analysis_report=analysis_report,
        )
        warnings.extend(improvement_plan.warnings)

        # 4. Mutate
        mutation_result = self._mutation_provider.mutate(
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
