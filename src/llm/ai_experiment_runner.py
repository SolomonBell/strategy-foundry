"""AI experiment runner — result data type for AI-driven research-to-experiment runs."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from src.experiments.experiment_runner import ExperimentRunResult
from src.llm.ai_research_pipeline import AIResearchPipelineResult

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
