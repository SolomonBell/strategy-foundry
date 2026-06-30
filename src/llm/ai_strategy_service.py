"""AI strategy generation — result data type for LLM-based strategy generation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from src.core.models import StrategySpec
from src.llm.contracts import StrategyGenerationOutput
from src.llm.strategy_candidate_validator import StrategyCandidateValidationResult


@dataclass
class AIStrategyGenerationResult:
    """Outcome of a single AI strategy generation attempt (with optional retry).

    Attributes:
        llm_output:        Raw output from the final LLM strategy-generation call.
        validation_result: Structural validation result for the final LLM output.
        strategy_spec:     The validated StrategySpec, or None if any validation failed.
        errors:            Blocking errors from structural or executability validation.
                           Always empty when valid.
        warnings:          Non-blocking concerns. May be present even when valid.
    """

    llm_output: StrategyGenerationOutput
    validation_result: StrategyCandidateValidationResult
    strategy_spec: StrategySpec | None
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def valid(self) -> bool:
        """True when the generated candidate passed all validation."""
        return len(self.errors) == 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "llm_output": self.llm_output.to_dict(),
            "validation_result": self.validation_result.to_dict(),
            "strategy_spec": (
                self.strategy_spec.to_dict() if self.strategy_spec is not None else None
            ),
            "errors": list(self.errors),
            "warnings": list(self.warnings),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AIStrategyGenerationResult:
        llm_output = StrategyGenerationOutput.from_dict(data["llm_output"])
        validation_result = StrategyCandidateValidationResult.from_dict(
            data["validation_result"]
        )
        return cls(
            llm_output=llm_output,
            validation_result=validation_result,
            strategy_spec=validation_result.strategy_spec,
            errors=list(data.get("errors", [])),
            warnings=list(data.get("warnings", [])),
        )
