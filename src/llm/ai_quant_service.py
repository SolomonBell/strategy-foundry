"""AI quant DSL strategy generation service — Phase 11C.

Orchestrates LLM-based QuantStrategyDSL generation followed by DSL validation
and StrategySpec conversion:

    StrategyGenerationInput
        ↓  LLMTaskService.generate_quant_dsl()
    QuantStrategyDSL  (raw LLM candidate)
        ↓  QuantStrategyDSLValidator.validate()
    [valid]
        ↓  QuantDSLToStrategySpecAdapter.to_strategy_spec()
    StrategySpec
        ↓  AIQuantStrategyGenerationResult

Raw LLM output never bypasses DSL validation.  No AI, no autonomous loop,
no backtest, no LEAN wiring in this phase.  Works with any LLMProvider.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from src.core.models import StrategySpec
from src.llm.contracts import StrategyGenerationInput
from src.llm.task_service import LLMTaskService
from src.quant.adapter import QuantDSLToStrategySpecAdapter
from src.quant.dsl import QuantStrategyDSL, QuantStrategyDSLValidator


@dataclass
class AIQuantStrategyGenerationResult:
    """Outcome of a single AI quant DSL strategy generation attempt.

    Attributes:
        quant_dsl:     The parsed QuantStrategyDSL, or None if LLM output could
                       not be parsed.  Set even when DSL validation fails.
        strategy_spec: The converted StrategySpec, or None if any step failed.
        errors:        Blocking errors from parsing, DSL validation, or adapter.
                       Always empty when valid.
        warnings:      Non-blocking concerns. May be present even when valid.
    """

    quant_dsl: QuantStrategyDSL | None
    strategy_spec: StrategySpec | None
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def valid(self) -> bool:
        """True when the generated candidate passed all validation steps."""
        return len(self.errors) == 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "quant_dsl": (
                self.quant_dsl.to_dict() if self.quant_dsl is not None else None
            ),
            "strategy_spec": (
                self.strategy_spec.to_dict() if self.strategy_spec is not None else None
            ),
            "errors": list(self.errors),
            "warnings": list(self.warnings),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AIQuantStrategyGenerationResult:
        quant_dsl_data = data.get("quant_dsl")
        quant_dsl = (
            QuantStrategyDSL.from_dict(quant_dsl_data)
            if quant_dsl_data is not None
            else None
        )
        return cls(
            quant_dsl=quant_dsl,
            strategy_spec=None,  # StrategySpec has no from_dict
            errors=list(data.get("errors", [])),
            warnings=list(data.get("warnings", [])),
        )


class AIQuantStrategyGenerationService:
    """AI quant strategy generation via structured DSL with mandatory validation.

    Generates a QuantStrategyDSL from an LLM, validates it structurally, then
    converts it to a StrategySpec through the adapter.  Each step is a hard gate:
    parse failure returns immediately; DSL validation failure returns with errors;
    adapter failure (unsupported factor type or multiple factors) returns with errors.

    Args:
        task_service: LLMTaskService wired to any LLMProvider.
        adapter:      QuantDSLToStrategySpecAdapter; default instance created if
                      not supplied.

    Usage::

        service = AIQuantStrategyGenerationService(task_service=task_service)
        result = service.generate_quant_strategy(inp)
        if result.valid:
            spec = result.strategy_spec
        else:
            for err in result.errors:
                print(f"  ERROR: {err}")
    """

    def __init__(
        self,
        task_service: LLMTaskService,
        adapter: QuantDSLToStrategySpecAdapter | None = None,
    ) -> None:
        self._task_service = task_service
        self._adapter = (
            adapter if adapter is not None else QuantDSLToStrategySpecAdapter()
        )

    def generate_quant_strategy(
        self, input: StrategyGenerationInput
    ) -> AIQuantStrategyGenerationResult:
        """Generate, validate, and convert a quant strategy DSL from *input*.

        Args:
            input: Hypothesis and universe for the LLM quant DSL call.

        Returns:
            An AIQuantStrategyGenerationResult.  When valid, both quant_dsl and
            strategy_spec are set and errors is empty.  When invalid, errors
            describes all blocking issues.
        """
        # Step 1 — parse LLM output as QuantStrategyDSL
        try:
            dsl: QuantStrategyDSL = self._task_service.generate_quant_dsl(input)
        except ValueError as exc:
            return AIQuantStrategyGenerationResult(
                quant_dsl=None,
                strategy_spec=None,
                errors=[str(exc)],
                warnings=[],
            )

        # Step 2 — validate DSL structure
        validation = QuantStrategyDSLValidator().validate(dsl)
        if not validation.valid:
            return AIQuantStrategyGenerationResult(
                quant_dsl=dsl,
                strategy_spec=None,
                errors=list(validation.errors),
                warnings=[],
            )

        # Step 3 — convert to StrategySpec via adapter
        try:
            spec: StrategySpec = self._adapter.to_strategy_spec(dsl)
        except ValueError as exc:
            return AIQuantStrategyGenerationResult(
                quant_dsl=dsl,
                strategy_spec=None,
                errors=[str(exc)],
                warnings=[],
            )

        return AIQuantStrategyGenerationResult(
            quant_dsl=dsl,
            strategy_spec=spec,
            errors=[],
            warnings=[],
        )
