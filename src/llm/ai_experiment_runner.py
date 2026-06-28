"""AI experiment runner — AI research pipeline → deterministic experiment.

Connects AIResearchPipeline and ExperimentRunner into a single sequential
workflow:

    ResearchCorpus + universe + constraints + prior_failures
        ↓  AIResearchPipeline.run()
    AIResearchPipelineResult
        ↓  (skip if research result is invalid)
    validated StrategySpec
        ↓  ExperimentRunner.run()
    ExperimentRunResult
        ↓  AIExperimentRunResult

If the research pipeline does not produce a valid StrategySpec, ExperimentRunner
is never called and the structured errors are returned immediately.

No autonomous loop, no repeated generations, no provider-specific logic, no
duplicated backtest or scoring logic.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from src.experiments.experiment_runner import ExperimentRunResult, ExperimentRunner
from src.llm.ai_research_pipeline import AIResearchPipeline, AIResearchPipelineResult
from src.research.document import ResearchCorpus

if TYPE_CHECKING:
    from src.core.models import StrategySpec


@dataclass
class AIExperimentRunResult:
    """Outcome of a single AI-driven research-to-experiment run.

    Attributes:
        research_result:   Full result from the AI research pipeline stage.
        experiment_result: Full result from ExperimentRunner, or None if the
                           research pipeline did not produce a valid StrategySpec.
        strategy_spec:     The validated StrategySpec that was run, or None.
        errors:            Blocking errors from the research pipeline.
        warnings:          Combined non-blocking warnings from both stages.
    """

    research_result: AIResearchPipelineResult
    experiment_result: ExperimentRunResult | None
    strategy_spec: "StrategySpec | None"
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def valid(self) -> bool:
        """True when the research pipeline produced a validated StrategySpec."""
        return self.research_result.valid

    def to_dict(self) -> dict[str, Any]:
        return {
            "research_result": self.research_result.to_dict(),
            "experiment_result": (
                self.experiment_result.to_dict()
                if self.experiment_result is not None
                else None
            ),
            "strategy_spec": (
                self.strategy_spec.to_dict() if self.strategy_spec is not None else None
            ),
            "errors": list(self.errors),
            "warnings": list(self.warnings),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AIExperimentRunResult:
        research_result = AIResearchPipelineResult.from_dict(data["research_result"])
        exp_data = data.get("experiment_result")
        experiment_result = (
            ExperimentRunResult.from_dict(exp_data) if exp_data is not None else None
        )
        return cls(
            research_result=research_result,
            experiment_result=experiment_result,
            strategy_spec=research_result.strategy_spec,
            errors=list(data.get("errors", [])),
            warnings=list(data.get("warnings", [])),
        )


class AIExperimentRunner:
    """Runs a single AI-driven research-to-experiment workflow.

    Calls AIResearchPipeline to generate and validate a StrategySpec, then
    passes it to ExperimentRunner if valid.  ExperimentRunner is never called
    when the research pipeline does not produce a valid spec.

    Args:
        research_pipeline: AIResearchPipeline wired to any LLMProvider.
        experiment_runner: ExperimentRunner wired to any BacktestRunner.

    Usage::

        runner = AIExperimentRunner(
            research_pipeline=pipeline,
            experiment_runner=exp_runner,
        )
        result = runner.run(corpus, universe=["SPY"])
        if result.valid:
            print(result.experiment_result.mutated_spec.name)
        else:
            for err in result.errors:
                print(f"  ERROR: {err}")
    """

    def __init__(
        self,
        research_pipeline: AIResearchPipeline,
        experiment_runner: ExperimentRunner,
    ) -> None:
        self._research_pipeline = research_pipeline
        self._experiment_runner = experiment_runner

    def run(
        self,
        corpus: ResearchCorpus,
        *,
        universe: list[str],
        constraints: dict[str, Any] | None = None,
        prior_failures: list[str] | None = None,
        benchmark_symbol: str | None = None,
        benchmark_return: float | None = None,
    ) -> AIExperimentRunResult:
        """Generate a strategy from *corpus* and run a deterministic experiment.

        If the research pipeline returns an invalid result, ExperimentRunner is
        not called and structured errors are returned immediately.

        Args:
            corpus:           ResearchCorpus to derive research context from.
            universe:         Ticker symbols defining the strategy universe.
            constraints:      Hard constraints forwarded to the research pipeline.
            prior_failures:   Previously rejected hypotheses to avoid repeating.
            benchmark_symbol: Ticker for benchmark comparison passed to ExperimentRunner.
            benchmark_return: Pre-computed benchmark total return % for ExperimentRunner.

        Returns:
            An AIExperimentRunResult.  When valid, experiment_result is set.
            When invalid, errors describes the blocking research pipeline issues.
        """
        research_result = self._research_pipeline.run(
            corpus,
            universe=universe,
            constraints=constraints,
            prior_failures=prior_failures,
        )

        if not research_result.valid:
            return AIExperimentRunResult(
                research_result=research_result,
                experiment_result=None,
                strategy_spec=None,
                errors=list(research_result.errors),
                warnings=list(research_result.warnings),
            )

        experiment_result = self._experiment_runner.run(
            research_result.strategy_spec,
            benchmark_symbol=benchmark_symbol,
            benchmark_return=benchmark_return,
        )

        warnings = list(research_result.warnings) + list(experiment_result.warnings)

        return AIExperimentRunResult(
            research_result=research_result,
            experiment_result=experiment_result,
            strategy_spec=research_result.strategy_spec,
            errors=[],
            warnings=warnings,
        )
