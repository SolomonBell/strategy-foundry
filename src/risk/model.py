"""Risk Model v1 — structured representation of portfolio risk constraints.

Answers the question: given a proposed portfolio, what risk constraints must
always be respected?

Separates risk management concerns from the alpha signal layer, portfolio
construction, and execution engine.  v1 scope: six constraint types covering
drawdown, volatility, position sizing, turnover, leverage, and market exposure.

No LEAN integration in this phase.  No AlphaModel or PortfolioModel coupling.
No StrategySpec modification.  No CLI wiring.  This module only defines the
data model.

Classes:
    RiskConstraintType     Enum of supported risk constraint families.
    RiskConstraint         A single risk constraint with type, value, and state.
    RiskModel              Complete risk management specification.
    RiskValidationResult   Outcome of a validation run.
    RiskModelValidator     Validates a RiskModel instance.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_MAX_CONSTRAINTS_V1: int = 6
_MAX_POSITION_SIZE_WARNING_THRESHOLD: float = 0.50


# ---------------------------------------------------------------------------
# RiskConstraintType
# ---------------------------------------------------------------------------


class RiskConstraintType(str, Enum):
    """Supported risk constraint families in Risk Model v1.

    Values:
        MAX_DRAWDOWN:       Maximum allowable peak-to-trough portfolio drawdown.
                            Value is a fraction in (0, 1].
        TARGET_VOLATILITY:  Target annualised portfolio volatility.
                            Value is a fraction in (0, 1].
        MAX_POSITION_SIZE:  Maximum portfolio fraction allocated to any single
                            position.  Value is a fraction in (0, 1].
        MAX_TURNOVER:       Maximum allowable portfolio turnover as a fraction
                            of portfolio value per rebalance.  Value is > 0.
        MAX_LEVERAGE:       Maximum gross leverage ratio.  Value is >= 1.
        BETA_LIMIT:         Maximum absolute portfolio beta relative to a
                            benchmark.  Value is in (0, 5].
    """

    MAX_DRAWDOWN = "max_drawdown"
    TARGET_VOLATILITY = "target_volatility"
    MAX_POSITION_SIZE = "max_position_size"
    MAX_TURNOVER = "max_turnover"
    MAX_LEVERAGE = "max_leverage"
    BETA_LIMIT = "beta_limit"


# ---------------------------------------------------------------------------
# RiskConstraint
# ---------------------------------------------------------------------------


@dataclass
class RiskConstraint:
    """A single risk constraint.

    Attributes:
        constraint_type: The risk constraint family.
        value:           Numeric limit for the constraint.  Must be > 0; further
                         bounds depend on constraint_type.
        enabled:         When False the constraint is defined but not enforced.
                         Useful for documenting intent without activating it.
        description:     Optional human-readable note explaining the rationale.
    """

    constraint_type: RiskConstraintType
    value: float
    enabled: bool = True
    description: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "constraint_type": self.constraint_type.value,
            "value": self.value,
            "enabled": self.enabled,
            "description": self.description,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RiskConstraint:
        return cls(
            constraint_type=RiskConstraintType(data["constraint_type"]),
            value=float(data["value"]),
            enabled=bool(data.get("enabled", True)),
            description=data.get("description"),
        )


# ---------------------------------------------------------------------------
# RiskModel
# ---------------------------------------------------------------------------


@dataclass
class RiskModel:
    """Structured risk management specification.

    Defines the hard constraints that any candidate portfolio must satisfy
    before it is sent to the execution engine.

    Attributes:
        name:           Model identifier (required, non-empty).
        description:    Human-readable description of the risk policy.
        constraints:    Ordered list of risk constraint definitions.
        allow_margin:   When True, the strategy is permitted to use margin.
        allow_shorting: When True, the strategy is permitted to hold short
                        positions.
    """

    name: str
    description: str
    constraints: list[RiskConstraint]
    allow_margin: bool
    allow_shorting: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "constraints": [c.to_dict() for c in self.constraints],
            "allow_margin": self.allow_margin,
            "allow_shorting": self.allow_shorting,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RiskModel:
        return cls(
            name=str(data["name"]),
            description=str(data.get("description", "")),
            constraints=[RiskConstraint.from_dict(c) for c in data["constraints"]],
            allow_margin=bool(data["allow_margin"]),
            allow_shorting=bool(data["allow_shorting"]),
        )


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


@dataclass
class RiskValidationResult:
    """Outcome of a RiskModel validation run.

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
    def from_dict(cls, data: dict[str, Any]) -> RiskValidationResult:
        return cls(
            valid=bool(data["valid"]),
            errors=list(data.get("errors", [])),
            warnings=list(data.get("warnings", [])),
        )


class RiskModelValidator:
    """Validates a RiskModel against v1 structural rules.

    All checks are stateless and operate only on field values.  No external
    calls, no filesystem access.

    Errors block use of the model.  Warnings are advisory and do not prevent
    use, but flag conditions worth reviewing before production use.

    Usage::

        result = RiskModelValidator().validate(model)
        if not result.valid:
            for err in result.errors:
                print(f"  ERROR: {err}")
        for warn in result.warnings:
            print(f"  WARN:  {warn}")
    """

    def validate(self, model: RiskModel) -> RiskValidationResult:
        """Validate *model* against Risk Model v1 rules.

        Returns:
            RiskValidationResult with valid=True only when all structural
            rules pass.
        """
        errors: list[str] = []
        warnings: list[str] = []

        # Name required and non-empty
        if not model.name or not model.name.strip():
            errors.append("'name' is required and cannot be empty")

        # At least one constraint
        if not model.constraints:
            errors.append("at least one risk constraint is required")

        # Duplicate constraint types
        seen: set[RiskConstraintType] = set()
        for c in model.constraints:
            if c.constraint_type in seen:
                errors.append(
                    f"duplicate constraint type '{c.constraint_type.value}'; "
                    "each constraint type may appear at most once"
                )
            seen.add(c.constraint_type)

        # Per-constraint validation
        for i, c in enumerate(model.constraints):
            tag = f"constraint[{i}] ({c.constraint_type.value})"

            # General: value must be > 0
            if c.value <= 0:
                errors.append(f"{tag}: value must be > 0, got {c.value}")

            # Type-specific bounds
            ct = c.constraint_type
            if ct == RiskConstraintType.MAX_DRAWDOWN:
                if c.value > 1:
                    errors.append(
                        f"{tag}: MAX_DRAWDOWN value must be <= 1 "
                        f"(fraction), got {c.value}"
                    )
            elif ct == RiskConstraintType.TARGET_VOLATILITY:
                if c.value > 1:
                    errors.append(
                        f"{tag}: TARGET_VOLATILITY value must be <= 1 "
                        f"(fraction), got {c.value}"
                    )
            elif ct == RiskConstraintType.MAX_POSITION_SIZE:
                if c.value > 1:
                    errors.append(
                        f"{tag}: MAX_POSITION_SIZE value must be <= 1 "
                        f"(fraction), got {c.value}"
                    )
            elif ct == RiskConstraintType.MAX_LEVERAGE:
                if c.value < 1:
                    errors.append(
                        f"{tag}: MAX_LEVERAGE value must be >= 1 "
                        f"(ratio), got {c.value}"
                    )
            elif ct == RiskConstraintType.BETA_LIMIT:
                if c.value > 5:
                    errors.append(
                        f"{tag}: BETA_LIMIT value must be <= 5, got {c.value}"
                    )
            # MAX_TURNOVER: only value > 0 (general rule); no upper bound in v1

        # --- Warnings ---

        if model.allow_shorting:
            warnings.append(
                "allow_shorting=True; verify the execution engine supports "
                "short positions before use."
            )

        if model.allow_margin:
            warnings.append(
                "allow_margin=True; verify the execution engine supports "
                "margin trading before use."
            )

        if len(model.constraints) > _MAX_CONSTRAINTS_V1:
            warnings.append(
                f"{len(model.constraints)} constraints defined; models with more "
                f"than {_MAX_CONSTRAINTS_V1} constraints may be over-constrained "
                "and difficult to optimise."
            )

        for c in model.constraints:
            if (
                c.constraint_type == RiskConstraintType.MAX_POSITION_SIZE
                and c.value > _MAX_POSITION_SIZE_WARNING_THRESHOLD
            ):
                warnings.append(
                    f"MAX_POSITION_SIZE is {c.value:.0%}; positions larger than "
                    f"{_MAX_POSITION_SIZE_WARNING_THRESHOLD:.0%} of the portfolio "
                    "create concentrated single-asset risk."
                )

        return RiskValidationResult(
            valid=len(errors) == 0,
            errors=errors,
            warnings=warnings,
        )


# ---------------------------------------------------------------------------
# Deterministic serialization helper
# ---------------------------------------------------------------------------


def risk_model_to_json(model: RiskModel) -> str:
    """Return a deterministic, sorted JSON string for *model*."""
    return json.dumps(model.to_dict(), sort_keys=True)
