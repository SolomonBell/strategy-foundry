"""AI research pipeline — result data type for ResearchCorpus → StrategySpec pipeline runs."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from src.core.models import StrategySpec
from src.llm.ai_hypothesis_service import AIHypothesisGenerationResult
from src.llm.ai_strategy_service import AIStrategyGenerationResult


@dataclass
class AIResearchPipelineResult:
    """Outcome of a single end-to-end AI research pipeline run.

    Attributes:
        hypothesis_result: Full result from the hypothesis generation stage.
        strategy_result:   Full result from the strategy generation and validation stage.
        strategy_spec:     The validated StrategySpec, or None if validation failed.
        errors:            Blocking validation errors. Always empty when valid.
        warnings:          Combined non-blocking warnings from both stages.
    """

    hypothesis_result: AIHypothesisGenerationResult
    strategy_result: AIStrategyGenerationResult
    strategy_spec: StrategySpec | None
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def valid(self) -> bool:
        """True when the generated strategy candidate passed validation."""
        return self.strategy_result.valid

    def to_dict(self) -> dict[str, Any]:
        return {
            "hypothesis_result": self.hypothesis_result.to_dict(),
            "strategy_result": self.strategy_result.to_dict(),
            "strategy_spec": (
                self.strategy_spec.to_dict() if self.strategy_spec is not None else None
            ),
            "errors": list(self.errors),
            "warnings": list(self.warnings),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AIResearchPipelineResult:
        hypothesis_result = AIHypothesisGenerationResult.from_dict(data["hypothesis_result"])
        strategy_result = AIStrategyGenerationResult.from_dict(data["strategy_result"])
        return cls(
            hypothesis_result=hypothesis_result,
            strategy_result=strategy_result,
            strategy_spec=strategy_result.strategy_spec,
            errors=list(data.get("errors", [])),
            warnings=list(data.get("warnings", [])),
        )
