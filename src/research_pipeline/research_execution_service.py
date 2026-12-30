"""ResearchExecutionService — orchestrates the full research-to-analysis pipeline.

Composes ResearchPipelineRunner, BacktestRunner, ScoreProvider, and
AnalysisProvider into a single execute() call without duplicating any
execution logic.  All deterministic work (backtest, scoring, analysis)
is delegated to injected services.  No LLM call is made after
ResearchPipelineRunner completes.

Pipeline (LLM path via execute()):
    StrategyGenerationInput
        ↓  ResearchPipelineRunner.run()
    ResearchPipelineRun  (persisted, contains StrategySpec)
        ↓  BacktestRunner.run()
    BacktestExecutionResult
        ↓  ScoreProvider.score()
    ScoringResult
        ↓  AnalysisProvider.analyze()
    AnalysisReport
        ↓  ResearchExecutionResult

Deterministic path via execute_candidate() — no LLM:
    ResearchCandidate
        ↓  ResearchCandidateToStrategySpecAdapter.to_strategy_spec()
    StrategySpec  (synthetic ResearchPipelineRun, no pipeline runner)
        ↓  BacktestRunner.run() → ScoreProvider.score() → AnalysisProvider.analyze()
        ↓  ResearchExecutionResult

Classes:
    ResearchExecutionResult
    ResearchExecutionService
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from typing import TYPE_CHECKING, Any

from src.research_pipeline.research_pipeline_run import ResearchPipelineRun

if TYPE_CHECKING:
    from src.analysis.analysis_report import AnalysisReport
    from src.backtesting.results import BacktestExecutionResult
    from src.core.models import StrategySpec
    from src.llm.contracts import StrategyGenerationInput
    from src.pipeline.interfaces import AnalysisProvider, BacktestRunner, ScoreProvider
    from src.research_candidate.model import ResearchCandidate
    from src.research_pipeline.campaign_constraints import CampaignConstraints
    from src.research_pipeline.research_pipeline_runner import ResearchPipelineRunner
    from src.scoring.score_engine import ScoringResult


@dataclass
class ResearchExecutionResult:
    """All artifacts from one complete research-to-analysis execution.

    Attributes:
        pipeline_run:     Persisted record from the research pipeline stage.
        execution_result: Backtest output; None if the backtest did not run.
        score_result:     Scoring output; None if scoring did not run.
        analysis_report:  Analysis output; None if analysis did not run.
        errors:           Accumulated errors from any failed stage.
        warnings:         Accumulated warnings from all completed stages.
    """

    pipeline_run: ResearchPipelineRun
    execution_result: BacktestExecutionResult | None
    score_result: ScoringResult | None
    analysis_report: AnalysisReport | None
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    @property
    def valid(self) -> bool:
        """True when no blocking errors occurred in any stage."""
        return len(self.errors) == 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "created_at": self.created_at.isoformat(),
            "pipeline_run": self.pipeline_run.to_dict(),
            "execution_result": (
                self.execution_result.to_dict()
                if self.execution_result is not None
                else None
            ),
            "score_result": (
                self.score_result.to_dict()
                if self.score_result is not None
                else None
            ),
            "analysis_report": (
                self.analysis_report.to_dict()
                if self.analysis_report is not None
                else None
            ),
            "errors": list(self.errors),
            "warnings": list(self.warnings),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ResearchExecutionResult:
        from src.analysis.analysis_report import AnalysisReport
        from src.backtesting.results import BacktestExecutionResult
        from src.scoring.score_engine import ScoringResult

        er_data = data.get("execution_result")
        sr_data = data.get("score_result")
        ar_data = data.get("analysis_report")

        return cls(
            pipeline_run=ResearchPipelineRun.from_dict(data["pipeline_run"]),
            execution_result=(
                BacktestExecutionResult.from_dict(er_data) if er_data is not None else None
            ),
            score_result=(
                ScoringResult.from_dict(sr_data) if sr_data is not None else None
            ),
            analysis_report=(
                AnalysisReport.from_dict(ar_data) if ar_data is not None else None
            ),
            errors=list(data.get("errors", [])),
            warnings=list(data.get("warnings", [])),
            id=data["id"],
            created_at=datetime.fromisoformat(data["created_at"]),
        )


class ResearchExecutionService:
    """Orchestrate research hypothesis → backtest → score → analysis in one call.

    All execution logic is delegated to injected services.  This class only
    coordinates stage sequencing, collects results, and propagates errors and
    warnings.  It never calls an LLM after ResearchPipelineRunner completes.

    Args:
        pipeline_runner:   Generates and persists a ResearchPipelineRun.
        backtest_runner:   Executes a StrategySpec (e.g. via LEAN).
        score_provider:    Scores a BacktestExecutionResult.
        analysis_provider: Produces an AnalysisReport from backtest + score.
    """

    def __init__(
        self,
        pipeline_runner: ResearchPipelineRunner,
        backtest_runner: BacktestRunner,
        score_provider: ScoreProvider,
        analysis_provider: AnalysisProvider,
        campaign_constraints: CampaignConstraints | None = None,
        cache_dir: str = "data/cache",
        benchmark_symbol: str = "SPY",
    ) -> None:
        self._pipeline_runner = pipeline_runner
        self._backtest_runner = backtest_runner
        self._score_provider = score_provider
        self._analysis_provider = analysis_provider
        self._campaign_constraints = campaign_constraints
        self._cache_dir = cache_dir
        self._benchmark_symbol = benchmark_symbol

    def execute(
        self,
        input: StrategyGenerationInput,
        metadata: dict[str, Any] | None = None,
    ) -> ResearchExecutionResult:
        """Run all four stages and return one structured result.

        Stops at the first failed stage and returns a partial result with
        accumulated errors and warnings.  Never invokes the LLM after stage 1.

        Args:
            input:    Research context, universe, and constraints.
            metadata: Optional key/value pairs forwarded to the pipeline run.

        Returns:
            ResearchExecutionResult with all available artifacts.

        Raises:
            Any exception from ResearchPipelineRunner.run() (e.g. store I/O
            errors) propagates without modification.
        """
        warnings: list[str] = []

        # Stage 1 — research pipeline (LLM → ResearchCandidate → StrategySpec)
        pipeline_run = self._pipeline_runner.run(input, metadata=metadata)
        warnings.extend(pipeline_run.warnings)

        if not pipeline_run.valid:
            return ResearchExecutionResult(
                pipeline_run=pipeline_run,
                execution_result=None,
                score_result=None,
                analysis_report=None,
                errors=list(pipeline_run.errors),
                warnings=warnings,
            )

        strategy_spec = pipeline_run.result.strategy_spec
        if strategy_spec is None:
            return ResearchExecutionResult(
                pipeline_run=pipeline_run,
                execution_result=None,
                score_result=None,
                analysis_report=None,
                errors=["pipeline produced no StrategySpec"],
                warnings=warnings,
            )

        # Stage 1b — campaign constraint validation (fast; no backtest wasted)
        candidate = pipeline_run.result.research_candidate
        if candidate is not None and self._campaign_constraints is not None:
            from src.research_pipeline.campaign_constraints import validate_candidate
            violations = validate_candidate(candidate, self._campaign_constraints)
            if violations:
                return ResearchExecutionResult(
                    pipeline_run=pipeline_run,
                    execution_result=None,
                    score_result=None,
                    analysis_report=None,
                    errors=violations,
                    warnings=warnings,
                )

        # Stages 2–4 — deterministic (shared with execute_candidate)
        return self._run_stages_2_to_4(pipeline_run, strategy_spec, warnings)

    def execute_candidate(
        self,
        candidate: ResearchCandidate,
        metadata: dict[str, Any] | None = None,
        start_date: date | None = None,
        end_date: date | None = None,
    ) -> ResearchExecutionResult:
        """Execute a ResearchCandidate deterministically — no LLM call.

        Converts *candidate* to a StrategySpec via ResearchCandidateToStrategySpecAdapter,
        wraps it in a synthetic ResearchPipelineRun (provenance only, no LLM pipeline
        was run), then delegates to stages 2–4 (backtest → score → analysis).

        When *start_date* and *end_date* are both provided, the StrategySpec date
        fields are overridden for the requested evaluation window.  Dates are split
        80/20 into in-sample and out-of-sample sub-periods (required by StrategySpec
        validation).

        Args:
            candidate:   The research candidate to execute.
            metadata:    Optional key/value pairs forwarded to the pipeline run.
            start_date:  Override: inclusive start of the evaluation window.
            end_date:    Override: inclusive end of the evaluation window.

        Returns:
            ResearchExecutionResult.  If adapter conversion fails, an error
            result is returned with no backtest, score, or analysis artifacts.
        """
        from src.llm.contracts import StrategyGenerationInput
        from src.research_candidate.adapter import ResearchCandidateToStrategySpecAdapter
        from src.research_pipeline.research_pipeline_service import ResearchPipelineResult

        warnings: list[str] = []
        synthetic_input = StrategyGenerationInput(
            hypothesis=candidate.description or candidate.name,
            hypothesis_id=candidate.id,
        )

        try:
            strategy_spec = ResearchCandidateToStrategySpecAdapter().to_strategy_spec(candidate)
        except ValueError as exc:
            pipeline_result = ResearchPipelineResult(
                hypothesis=None,
                research_candidate=candidate,
                strategy_spec=None,
                errors=[f"candidate-to-spec conversion failed: {exc}"],
            )
            pipeline_run = ResearchPipelineRun.create(
                input=synthetic_input,
                result=pipeline_result,
                metadata=metadata,
            )
            return ResearchExecutionResult(
                pipeline_run=pipeline_run,
                execution_result=None,
                score_result=None,
                analysis_report=None,
                errors=[f"candidate-to-spec conversion failed: {exc}"],
                warnings=warnings,
            )

        if start_date is not None and end_date is not None:
            strategy_spec = _override_spec_dates(strategy_spec, start_date, end_date)

        pipeline_result = ResearchPipelineResult(
            hypothesis=None,
            research_candidate=candidate,
            strategy_spec=strategy_spec,
        )
        pipeline_run = ResearchPipelineRun.create(
            input=synthetic_input,
            result=pipeline_result,
            metadata=metadata,
        )
        return self._run_stages_2_to_4(pipeline_run, strategy_spec, warnings)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _run_stages_2_to_4(
        self,
        pipeline_run: ResearchPipelineRun,
        strategy_spec: StrategySpec,
        warnings: list[str],
    ) -> ResearchExecutionResult:
        """Run backtest → score → analysis and return a ResearchExecutionResult.

        Shared by execute() and execute_candidate().  Mutates *warnings* in place
        (extends it with per-stage warnings before returning).
        """
        # Stage 2 — deterministic backtest
        try:
            execution_result = self._backtest_runner.run(strategy_spec)
        except Exception as exc:
            return ResearchExecutionResult(
                pipeline_run=pipeline_run,
                execution_result=None,
                score_result=None,
                analysis_report=None,
                errors=[f"backtest stage failed: {exc}"],
                warnings=warnings,
            )

        warnings.extend(execution_result.warnings)

        if not _backtest_completed(execution_result):
            bt_errors = list(execution_result.errors) or [
                f"backtest ended with status '{execution_result.status}'"
            ]
            return ResearchExecutionResult(
                pipeline_run=pipeline_run,
                execution_result=execution_result,
                score_result=None,
                analysis_report=None,
                errors=bt_errors,
                warnings=warnings,
            )

        # Stage 3 — scoring with auto-computed benchmark return from cache.
        # The ScoreProvider ABC accepts benchmark_symbol / benchmark_return_pct
        # kwargs; DefaultScoreProvider and all production implementations pass
        # them through to ScoringEngine.score().
        benchmark_return_pct: float | None = None
        if execution_result.engine_name == "simulated":
            warnings.append("Synthetic metrics. Automatic benchmark comparison disabled.")
        elif strategy_spec is not None and self._cache_dir:
            from src.scoring.score_engine import compute_benchmark_return
            benchmark_return_pct = compute_benchmark_return(
                self._benchmark_symbol,
                self._cache_dir,
                strategy_spec.in_sample_start,
                strategy_spec.in_sample_end,
            )
        try:
            score_result = self._score_provider.score(
                execution_result,
                benchmark_symbol=self._benchmark_symbol,
                benchmark_return_pct=benchmark_return_pct,
            )
        except Exception as exc:
            return ResearchExecutionResult(
                pipeline_run=pipeline_run,
                execution_result=execution_result,
                score_result=None,
                analysis_report=None,
                errors=[f"scoring stage failed: {exc}"],
                warnings=warnings,
            )

        warnings.extend(score_result.warnings)

        # Stage 4 — analysis
        try:
            analysis_report = self._analysis_provider.analyze(
                strategy_spec, execution_result, score_result
            )
        except Exception as exc:
            return ResearchExecutionResult(
                pipeline_run=pipeline_run,
                execution_result=execution_result,
                score_result=score_result,
                analysis_report=None,
                errors=[f"analysis stage failed: {exc}"],
                warnings=warnings,
            )

        warnings.extend(analysis_report.warnings)

        return ResearchExecutionResult(
            pipeline_run=pipeline_run,
            execution_result=execution_result,
            score_result=score_result,
            analysis_report=analysis_report,
            errors=[],
            warnings=warnings,
        )


def _backtest_completed(result: BacktestExecutionResult) -> bool:
    """Return True when *result* carries a COMPLETED status."""
    from src.backtesting.results import BacktestStatus

    return result.status == BacktestStatus.COMPLETED


def _override_spec_dates(
    spec: StrategySpec,
    start_date: date,
    end_date: date,
) -> StrategySpec:
    """Return a copy of *spec* with date fields overridden for one evaluation window.

    Splits the window 80/20 into in-sample and out-of-sample sub-periods,
    satisfying StrategySpec's requirement that out_of_sample_start > in_sample_end.
    """
    from dataclasses import replace as _dc_replace

    period_days = (end_date - start_date).days
    split_days = max(1, (period_days * 4) // 5)
    in_sample_end = start_date + timedelta(days=split_days)
    out_of_sample_start = in_sample_end + timedelta(days=1)
    return _dc_replace(
        spec,
        in_sample_start=start_date,
        in_sample_end=in_sample_end,
        out_of_sample_start=out_of_sample_start,
        out_of_sample_end=end_date,
    )
