"""AI strategy generation service.

Orchestrates LLM-based strategy generation with optional executability retry:

    StrategyGenerationInput
        ↓  LLMTaskService.generate_strategy()
    StrategyGenerationOutput  (raw LLM candidate)
        ↓  StrategyCandidateValidator.validate()
    [ExecutabilityValidationResult]  (if executability_validator supplied)
        ↓  retry once on executability failure (if max_executability_retries > 0)
    AIStrategyGenerationResult
        ↓  .strategy_spec  (only if structurally and executability valid)

Raw LLM output never bypasses the structural validator.  No autonomous loop, no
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
from src.strategy.executability_validator import (
    ExecutabilityValidationResult,
    StrategyExecutabilityValidator,
)


def _build_retry_input(
    original: StrategyGenerationInput,
    executability_errors: list[str],
) -> StrategyGenerationInput:
    """Return a retry StrategyGenerationInput with executability error feedback."""
    error_summary = "; ".join(executability_errors)
    retry_constraints = dict(original.constraints)
    retry_constraints["executability_retry_feedback"] = (
        f"Your previous candidate was rejected because: {error_summary}. "
        "Generate a new candidate using exactly one supported strategy family."
    )
    return StrategyGenerationInput(
        hypothesis=original.hypothesis,
        universe=list(original.universe),
        constraints=retry_constraints,
        hypothesis_id=original.hypothesis_id,
    )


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


class AIStrategyGenerationService:
    """AI strategy generation with mandatory structural validation and optional
    executability retry.

    Generates a strategy candidate via LLMTaskService, unconditionally validates
    it through StrategyCandidateValidator, and — when an executability_validator
    is supplied — runs a static executability check.  If the spec passes
    structural validation but fails executability, one retry is attempted (up to
    max_executability_retries times) with the executability errors fed back as
    constraints.

    Args:
        task_service:              LLMTaskService wired to any LLMProvider.
        validator:                 StrategyCandidateValidator; default instance
                                   created if not supplied.
        executability_validator:   StrategyExecutabilityValidator; no executability
                                   check when None (default).
        max_executability_retries: Maximum retry attempts on executability failure.
                                   Default 1.  Set to 0 to disable retries.

    Usage::

        service = AIStrategyGenerationService(
            task_service=task_service,
            executability_validator=StrategyExecutabilityValidator(),
        )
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
        executability_validator: StrategyExecutabilityValidator | None = None,
        max_executability_retries: int = 1,
    ) -> None:
        self._task_service = task_service
        self._validator = (
            validator if validator is not None else StrategyCandidateValidator()
        )
        self._executability_validator = executability_validator
        self._max_executability_retries = max_executability_retries

    def generate_strategy(
        self, input: StrategyGenerationInput
    ) -> AIStrategyGenerationResult:
        """Generate and validate a strategy candidate from *input*.

        The structural validator is always called.  The executability validator
        is called only when configured and only after structural validation
        passes.  One retry is attempted on executability failure when
        max_executability_retries > 0.

        Args:
            input: Hypothesis and constraints for the strategy generation call.

        Returns:
            An AIStrategyGenerationResult.  When valid, strategy_spec is set and
            errors is empty.  When invalid, errors describes all blocking issues.
        """
        llm_output: StrategyGenerationOutput = self._task_service.generate_strategy(
            input
        )
        validation_result: StrategyCandidateValidationResult = (
            self._validator.validate(llm_output)
        )

        if not validation_result.valid:
            return AIStrategyGenerationResult(
                llm_output=llm_output,
                validation_result=validation_result,
                strategy_spec=None,
                errors=list(validation_result.errors),
                warnings=list(validation_result.warnings),
            )

        spec = validation_result.strategy_spec

        if self._executability_validator is None:
            return AIStrategyGenerationResult(
                llm_output=llm_output,
                validation_result=validation_result,
                strategy_spec=spec,
                errors=[],
                warnings=list(validation_result.warnings),
            )

        exec_result: ExecutabilityValidationResult = (
            self._executability_validator.validate(spec)
        )
        if exec_result.executable:
            return AIStrategyGenerationResult(
                llm_output=llm_output,
                validation_result=validation_result,
                strategy_spec=spec,
                errors=[],
                warnings=list(validation_result.warnings) + list(exec_result.warnings),
            )

        initial_exec_errors = list(exec_result.errors)

        if self._max_executability_retries < 1:
            return AIStrategyGenerationResult(
                llm_output=llm_output,
                validation_result=validation_result,
                strategy_spec=None,
                errors=initial_exec_errors,
                warnings=list(validation_result.warnings) + list(exec_result.warnings),
            )

        retry_input = _build_retry_input(input, initial_exec_errors)
        retry_output = self._task_service.generate_strategy(retry_input)
        retry_validation = self._validator.validate(retry_output)

        if not retry_validation.valid:
            return AIStrategyGenerationResult(
                llm_output=retry_output,
                validation_result=retry_validation,
                strategy_spec=None,
                errors=(
                    [f"Initial candidate: {e}" for e in initial_exec_errors]
                    + [f"Retry candidate: {e}" for e in retry_validation.errors]
                ),
                warnings=list(retry_validation.warnings),
            )

        retry_spec = retry_validation.strategy_spec
        retry_exec: ExecutabilityValidationResult = (
            self._executability_validator.validate(retry_spec)
        )

        if retry_exec.executable:
            return AIStrategyGenerationResult(
                llm_output=retry_output,
                validation_result=retry_validation,
                strategy_spec=retry_spec,
                errors=[],
                warnings=list(retry_validation.warnings) + list(retry_exec.warnings),
            )

        return AIStrategyGenerationResult(
            llm_output=retry_output,
            validation_result=retry_validation,
            strategy_spec=None,
            errors=(
                [f"Initial candidate: {e}" for e in initial_exec_errors]
                + [f"Retry candidate: {e}" for e in retry_exec.errors]
            ),
            warnings=list(retry_validation.warnings) + list(retry_exec.warnings),
        )
