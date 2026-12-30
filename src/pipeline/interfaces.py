"""Abstract pipeline interfaces for Strategy Foundry.

Each interface captures the contract for one pipeline stage. Concrete
implementations (rule-based, LLM-backed, remote, etc.) subclass these and
can be swapped in the orchestrator without changing any calling code.

Interfaces defined here:

    BacktestRunner          StrategySpec → BacktestExecutionResult
    ScoreProvider           BacktestExecutionResult → ScoringResult
    AnalysisProvider        (Spec, BacktestResult, Score) → AnalysisReport
    ImprovementPlanProvider (Spec, BacktestResult, Score, Analysis) → ImprovementPlan
    MutationProvider        (Spec, Plan) → MutationResult
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.analysis.analysis_report import AnalysisReport
    from src.backtesting.results import BacktestExecutionResult
    from src.improvement.improvement_plan import ImprovementPlan
    from src.improvement.strategy_mutator import MutationResult
    from src.scoring.score_engine import ScoringResult
    from src.core.models import StrategySpec


class BacktestRunner(ABC):
    """Turns a StrategySpec into a BacktestExecutionResult.

    Implementations may delegate to LEAN, Backtrader, a simulation engine,
    or any other execution back-end.  This interface is intentionally *not*
    injected into ImprovementCycleOrchestrator, because that orchestrator
    always starts from an already-completed BacktestExecutionResult.
    """

    @abstractmethod
    def run(self, spec: "StrategySpec") -> BacktestExecutionResult:
        """Execute a backtest for *spec* and return the result.

        Args:
            spec: The StrategySpec to run.

        Returns:
            A BacktestExecutionResult (status may be COMPLETED or FAILED).
        """


class ScoreProvider(ABC):
    """Turns a BacktestExecutionResult into a ScoringResult.

    Implementations may use rule-based piecewise linear scoring, ML models,
    or any other scoring strategy.
    """

    @abstractmethod
    def score(
        self,
        backtest_result: BacktestExecutionResult,
        *,
        benchmark_symbol: str | None = None,
        benchmark_return_pct: float | None = None,
    ) -> ScoringResult:
        """Score *backtest_result* and return a structured ScoringResult.

        Args:
            backtest_result:      The completed BacktestExecutionResult.
            benchmark_symbol:     Ticker used for benchmark comparison labelling.
            benchmark_return_pct: Pre-computed benchmark total return %; None
                                  to skip benchmark comparison.

        Returns:
            A ScoringResult with score in [0, 100] and pass/fail flag.
        """


class AnalysisProvider(ABC):
    """Turns (StrategySpec, BacktestExecutionResult, ScoringResult) into an AnalysisReport.

    Implementations may use rule-based heuristics, LLMs, or statistical tests.
    """

    @abstractmethod
    def analyze(
        self,
        strategy_spec: "StrategySpec | None",
        backtest_result: BacktestExecutionResult,
        scoring_result: ScoringResult,
    ) -> AnalysisReport:
        """Analyse a completed backtest and return a structured AnalysisReport.

        Args:
            strategy_spec:   Source spec providing signal and universe context
                             (may be None when unavailable).
            backtest_result: The completed BacktestExecutionResult.
            scoring_result:  The ScoringResult from the score stage.

        Returns:
            An AnalysisReport with strengths, weaknesses, and recommendations.
        """


class ImprovementPlanProvider(ABC):
    """Turns pipeline artifacts into a structured ImprovementPlan.

    Implementations may use deterministic rules, LLMs, or hybrid approaches.
    """

    @abstractmethod
    def plan(
        self,
        strategy_spec: "StrategySpec | None",
        backtest_result: BacktestExecutionResult,
        scoring_result: ScoringResult,
        analysis_report: AnalysisReport,
    ) -> ImprovementPlan:
        """Generate an improvement plan from the full pipeline context.

        Args:
            strategy_spec:   Source spec (may be None when unavailable).
            backtest_result: The completed BacktestExecutionResult.
            scoring_result:  The ScoringResult from the score stage.
            analysis_report: The AnalysisReport from the analysis stage.

        Returns:
            An ImprovementPlan with one or more proposed StrategySpec changes.
        """


class MutationProvider(ABC):
    """Applies an ImprovementPlan to a StrategySpec, producing a MutationResult.

    Implementations carry out the actual field mutations, validate the result,
    and record applied vs. skipped changes.
    """

    @abstractmethod
    def mutate(
        self,
        spec: "StrategySpec",
        plan: ImprovementPlan,
    ) -> MutationResult:
        """Apply *plan* to *spec* and return a MutationResult.

        The original *spec* must never be modified.

        Args:
            spec: The source StrategySpec to mutate from.
            plan: The ImprovementPlan whose changes should be applied.

        Returns:
            A MutationResult containing the new StrategySpec and change records.
        """
