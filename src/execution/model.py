"""Execution Model v1 — structured representation of trade execution parameters.

Answers the question: given a desired portfolio, how should trades actually be
executed?

Separates execution concerns from alpha generation, portfolio construction, risk
management, and the LEAN compiler.  v1 scope: execution style, frequency, cost
model, partial-fill handling, and minimum holding period.

No LEAN integration in this phase.  No AlphaModel, PortfolioModel, or RiskModel
coupling.  No StrategySpec modification.  No CLI wiring.  This module only
defines the data model.

Classes:
    ExecutionStyle             Enum of order execution algorithms.
    ExecutionFrequency         Enum of rebalance/execution cadences.
    ExecutionCostModel         Enum of transaction cost models.
    ExecutionCost              Transaction cost specification.
    ExecutionModel             Complete execution specification.
    ExecutionValidationResult  Outcome of a validation run.
    ExecutionModelValidator    Validates an ExecutionModel instance.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_MAX_FIXED_BPS: float = 1000.0
_MAX_HOLDING_DAYS_WARNING: int = 252


# ---------------------------------------------------------------------------
# ExecutionStyle
# ---------------------------------------------------------------------------


class ExecutionStyle(str, Enum):
    """Order execution algorithm.

    Values:
        MARKET_OPEN:  Execute at the next market open price.
        MARKET_CLOSE: Execute at the market close (MOC order).
        VWAP:         Volume-weighted average price over the trading session.
        TWAP:         Time-weighted average price over a defined time window.
        LIMIT:        Execute only at or better than a specified price limit.
    """

    MARKET_OPEN = "market_open"
    MARKET_CLOSE = "market_close"
    VWAP = "vwap"
    TWAP = "twap"
    LIMIT = "limit"


# ---------------------------------------------------------------------------
# ExecutionFrequency
# ---------------------------------------------------------------------------


class ExecutionFrequency(str, Enum):
    """How often the execution engine checks for and submits orders.

    Values:
        DAILY:        Orders generated and submitted once per trading day.
        WEEKLY:       Orders generated once per week at the configured session.
        MONTHLY:      Orders generated once per month at the configured session.
        EVENT_DRIVEN: Orders generated on every data bar (intraday or daily).
    """

    DAILY = "daily"
    WEEKLY = "weekly"
    MONTHLY = "monthly"
    EVENT_DRIVEN = "event_driven"


# ---------------------------------------------------------------------------
# ExecutionCostModel
# ---------------------------------------------------------------------------


class ExecutionCostModel(str, Enum):
    """Transaction cost model applied when simulating fills.

    Values:
        NONE:                 No transaction costs modelled.
        FIXED_BPS:            Fixed cost in basis points per side per trade.
                              value is in bps (0–1000).
        PERCENT_OF_NOTIONAL:  Cost as a fraction of trade notional value.
                              value is a fraction in [0, 1].
    """

    NONE = "none"
    FIXED_BPS = "fixed_bps"
    PERCENT_OF_NOTIONAL = "percent_of_notional"


# ---------------------------------------------------------------------------
# ExecutionCost
# ---------------------------------------------------------------------------


@dataclass
class ExecutionCost:
    """Transaction cost specification.

    Attributes:
        model: The cost model family.
        value: The cost parameter.  Interpretation depends on model:
               NONE → must be 0; FIXED_BPS → basis points (0–1000);
               PERCENT_OF_NOTIONAL → fraction (0–1).
    """

    model: ExecutionCostModel
    value: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model.value,
            "value": self.value,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ExecutionCost:
        return cls(
            model=ExecutionCostModel(data["model"]),
            value=float(data["value"]),
        )


# ---------------------------------------------------------------------------
# ExecutionModel
# ---------------------------------------------------------------------------


@dataclass
class ExecutionModel:
    """Structured trade execution specification.

    Describes how portfolio rebalance orders should be generated, sized, and
    submitted to the execution engine or simulator.

    Attributes:
        name:                 Model identifier (required, non-empty).
        description:          Human-readable description of the execution policy.
        style:                Order execution algorithm.
        frequency:            How often rebalance orders are generated.
        cost:                 Transaction cost model and parameter.
        allow_partial_fills:  When False, reject orders that cannot be filled in
                              full.  When True, accept partial fills and adjust
                              the target portfolio accordingly.
        minimum_holding_days: Minimum number of trading days a position must be
                              held before it can be closed.  Must be >= 1.
    """

    name: str
    description: str
    style: ExecutionStyle
    frequency: ExecutionFrequency
    cost: ExecutionCost
    allow_partial_fills: bool
    minimum_holding_days: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "style": self.style.value,
            "frequency": self.frequency.value,
            "cost": self.cost.to_dict(),
            "allow_partial_fills": self.allow_partial_fills,
            "minimum_holding_days": self.minimum_holding_days,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ExecutionModel:
        return cls(
            name=str(data["name"]),
            description=str(data.get("description", "")),
            style=ExecutionStyle(data["style"]),
            frequency=ExecutionFrequency(data["frequency"]),
            cost=ExecutionCost.from_dict(data["cost"]),
            allow_partial_fills=bool(data["allow_partial_fills"]),
            minimum_holding_days=int(data["minimum_holding_days"]),
        )


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


@dataclass
class ExecutionValidationResult:
    """Outcome of an ExecutionModel validation run.

    Attributes:
        valid:    True when no errors were found.
        errors:   Blocking issues.  Always empty when valid.
        warnings: Non-blocking concerns.  May be present even when valid.
    """

    valid: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "errors": list(self.errors),
            "warnings": list(self.warnings),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ExecutionValidationResult:
        return cls(
            valid=bool(data["valid"]),
            errors=list(data.get("errors", [])),
            warnings=list(data.get("warnings", [])),
        )


class ExecutionModelValidator:
    """Validates an ExecutionModel against v1 structural rules.

    All checks are stateless and operate only on field values.  No external
    calls, no filesystem access.

    Errors block use of the model.  Warnings are advisory and do not prevent
    use, but flag conditions worth reviewing before production use.

    Usage::

        result = ExecutionModelValidator().validate(model)
        if not result.valid:
            for err in result.errors:
                print(f"  ERROR: {err}")
        for warn in result.warnings:
            print(f"  WARN:  {warn}")
    """

    def validate(self, model: ExecutionModel) -> ExecutionValidationResult:
        """Validate *model* against Execution Model v1 rules.

        Returns:
            ExecutionValidationResult with valid=True only when all structural
            rules pass.
        """
        errors: list[str] = []
        warnings: list[str] = []

        # Name required and non-empty
        if not model.name or not model.name.strip():
            errors.append("'name' is required and cannot be empty")

        # minimum_holding_days >= 1
        if model.minimum_holding_days < 1:
            errors.append(
                f"minimum_holding_days must be >= 1, "
                f"got {model.minimum_holding_days}"
            )

        # General: cost.value >= 0
        if model.cost.value < 0:
            errors.append(
                f"cost.value must be >= 0, got {model.cost.value}"
            )

        # Cost model-specific bounds
        cm = model.cost.model
        if cm == ExecutionCostModel.FIXED_BPS:
            if model.cost.value > _MAX_FIXED_BPS:
                errors.append(
                    f"FIXED_BPS cost.value must be <= {_MAX_FIXED_BPS:.0f} bps, "
                    f"got {model.cost.value}"
                )
        elif cm == ExecutionCostModel.PERCENT_OF_NOTIONAL:
            if model.cost.value > 1:
                errors.append(
                    f"PERCENT_OF_NOTIONAL cost.value must be <= 1.0, "
                    f"got {model.cost.value}"
                )
        elif cm == ExecutionCostModel.NONE:
            if model.cost.value != 0:
                errors.append(
                    f"ExecutionCostModel.NONE requires cost.value == 0, "
                    f"got {model.cost.value}"
                )

        # --- Warnings ---

        if model.style == ExecutionStyle.VWAP:
            warnings.append(
                "VWAP execution requires intraday volume data and real-time "
                "order splitting; verify the execution engine supports VWAP "
                "before use."
            )

        if model.style == ExecutionStyle.TWAP:
            warnings.append(
                "TWAP execution requires scheduled order slicing over a defined "
                "time window; verify the execution engine supports TWAP before use."
            )

        if model.minimum_holding_days > _MAX_HOLDING_DAYS_WARNING:
            warnings.append(
                f"minimum_holding_days is {model.minimum_holding_days} "
                f"(> {_MAX_HOLDING_DAYS_WARNING} trading days / ~1 year); "
                "verify this matches the intended strategy holding period."
            )

        if model.cost.model == ExecutionCostModel.NONE:
            warnings.append(
                "cost model is NONE; transaction costs are not modelled. "
                "Real-world performance will be lower than simulated results."
            )

        if not model.allow_partial_fills:
            warnings.append(
                "allow_partial_fills=False; orders that cannot be filled in full "
                "will be rejected entirely, which may result in under-execution "
                "during low-liquidity conditions."
            )

        return ExecutionValidationResult(
            valid=len(errors) == 0,
            errors=errors,
            warnings=warnings,
        )


# ---------------------------------------------------------------------------
# Deterministic serialization helper
# ---------------------------------------------------------------------------


def execution_model_to_json(model: ExecutionModel) -> str:
    """Return a deterministic, sorted JSON string for *model*."""
    return json.dumps(model.to_dict(), sort_keys=True)
