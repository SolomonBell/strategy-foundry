"""AI strategy generation service.

Orchestrates a single-shot LLM-based strategy generation request:

    StrategyGenerationInput
        ↓  LLMTaskService.generate_strategy()
    StrategyGenerationOutput  (raw LLM candidate)
        ↓  StrategyCandidateValidator.validate()
    AIStrategyGenerationResult
        ↓  .strategy_spec  (only if valid)

Raw LLM output never bypasses the validator.  No autonomous loop, no
backtest, no scoring, no mutation.  Works with any LLMProvider through
LLMTaskService.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from src.core.models import StrategySpec
from src.llm.contracts import StrategyGenerationInput, StrategyGenerationOutput
from src.llm.strategy_candidate_validator import (
    StrategyCandidateValidationResult,
    StrategyCandidateValidator,
)
from src.llm.task_service import LLMTaskService


@dataclass
class AIStrategyGenerationResult:
    """Outcome of a single AI strategy generation attempt.

    Attributes:
        llm_output:        Raw output from the LLM strategy-generation call.
        validation_result: Structured result from StrategyCandidateValidator.
        strategy_spec:     The validated StrategySpec, or None if validation failed.
        errors:            Blocking validation errors. Always empty when valid.
        warnings:          Non-blocking concerns. May be present even when valid.
    """

    llm_output: StrategyGenerationOutput
    validation_result: StrategyCandidateValidationResult
    strategy_spec: StrategySpec | None
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def valid(self) -> bool:
        """True when the generated candidate passed validation."""
        return self.validation_result.valid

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


class AIStrategyGenerationService:
    """Single-shot AI strategy generation with mandatory validation.

    Generates a strategy candidate via LLMTaskService, then unconditionally
    validates it through StrategyCandidateValidator before exposing the result.
    Raw LLM output is never passed to the compiler or backtester.

    Args:
        task_service: LLMTaskService wired to any LLMProvider.
        validator:    StrategyCandidateValidator to use; a default instance is
                      created when not supplied.

    Usage::

        service = AIStrategyGenerationService(task_service=task_service)
        result = service.generate_strategy(inp)
        if result.valid:
            spec = result.strategy_spec
        else:
            for err in result.errors:
                print(f"  ERROR: {err}")
    """

    def __init__(
        self,
        task_service: LLMTaskService,
        validator: StrategyCandidateValidator | None = None,
    ) -> None:
        self._task_service = task_service
        self._validator = (
            validator if validator is not None else StrategyCandidateValidator()
        )

    def generate_strategy(
        self, input: StrategyGenerationInput
    ) -> AIStrategyGenerationResult:
        """Generate and validate a strategy candidate from *input*.

        The validator is always called — there is no fast path that bypasses it.

        Args:
            input: Hypothesis and constraints for the strategy generation call.

        Returns:
            An AIStrategyGenerationResult.  When valid, strategy_spec is set.
            When invalid, errors describes the blocking issues.
        """
        llm_output: StrategyGenerationOutput = self._task_service.generate_strategy(
            input
        )
        validation_result: StrategyCandidateValidationResult = (
            self._validator.validate(llm_output)
        )
        return AIStrategyGenerationResult(
            llm_output=llm_output,
            validation_result=validation_result,
            strategy_spec=validation_result.strategy_spec,
            errors=list(validation_result.errors),
            warnings=list(validation_result.warnings),
        )
