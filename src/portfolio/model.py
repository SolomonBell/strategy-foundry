"""Portfolio Model v1 — structured representation of portfolio construction rules.

Answers the question: given alpha scores, how do we construct a portfolio?

Separates portfolio construction concerns from the alpha signal layer, risk model,
and execution engine.  v1 scope: single-universe, long-only or long/cash,
daily/weekly/monthly rebalancing.

No LEAN integration in this phase.  No AlphaModel coupling.  No StrategySpec
modification.  No CLI wiring.  This module only defines the data model.

Classes:
    PortfolioSelectionMethod    Enum of how assets are selected from the universe.
    PortfolioWeightingMethod    Enum of how positions are sized.
    PortfolioConstraints        Hard constraints on individual and aggregate positions.
    PortfolioModel              Complete portfolio construction specification.
    PortfolioValidationResult   Outcome of a validation run.
    PortfolioModelValidator     Validates a PortfolioModel instance.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_SUPPORTED_REBALANCE_FREQUENCIES: frozenset[str] = frozenset(
    {"daily", "weekly", "monthly"}
)
_MAX_POSITIONS_WARNING_THRESHOLD: int = 100
_MIN_POSITION_PCT_WARNING_THRESHOLD: float = 0.001


# ---------------------------------------------------------------------------
# PortfolioSelectionMethod
# ---------------------------------------------------------------------------


class PortfolioSelectionMethod(str, Enum):
    """How assets are selected from the scored universe.

    Values:
        TOP_N:       Select the N highest-scoring assets.
                     selection_value = N (must be >= 1).
        TOP_PERCENT: Select the top P% of assets by score.
                     selection_value = P (must be in (0, 100]).
        THRESHOLD:   Select all assets whose score exceeds a threshold.
                     selection_value = threshold (must be in (0, 1]).
    """

    TOP_N = "top_n"
    TOP_PERCENT = "top_percent"
    THRESHOLD = "threshold"


# ---------------------------------------------------------------------------
# PortfolioWeightingMethod
# ---------------------------------------------------------------------------


class PortfolioWeightingMethod(str, Enum):
    """How selected assets are weighted in the portfolio.

    Values:
        EQUAL_WEIGHT:      Each selected asset receives the same weight.
        ALPHA_WEIGHT:      Weights are proportional to the asset's alpha score.
        VOLATILITY_WEIGHT: Weights are inversely proportional to realised
                           volatility (risk parity at the position level).
    """

    EQUAL_WEIGHT = "equal_weight"
    ALPHA_WEIGHT = "alpha_weight"
    VOLATILITY_WEIGHT = "volatility_weight"


# ---------------------------------------------------------------------------
# PortfolioConstraints
# ---------------------------------------------------------------------------


@dataclass
class PortfolioConstraints:
    """Hard constraints on individual and aggregate portfolio positions.

    Attributes:
        max_positions:    Maximum number of positions held simultaneously.
                          Must be >= 1.
        max_position_pct: Maximum portfolio fraction per position.
                          Must be in (0, 1].
        min_position_pct: Minimum portfolio fraction per position.
                          Must be in (0, max_position_pct].
        allow_cash:       When True, the portfolio may hold cash (not fully
                          invested).  When False, capital is always deployed.
        long_only:        When True, only long positions are permitted.
                          When False, short positions are also allowed.
    """

    max_positions: int
    max_position_pct: float
    min_position_pct: float
    allow_cash: bool
    long_only: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_positions": self.max_positions,
            "max_position_pct": self.max_position_pct,
            "min_position_pct": self.min_position_pct,
            "allow_cash": self.allow_cash,
            "long_only": self.long_only,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PortfolioConstraints:
        return cls(
            max_positions=int(data["max_positions"]),
            max_position_pct=float(data["max_position_pct"]),
            min_position_pct=float(data["min_position_pct"]),
            allow_cash=bool(data["allow_cash"]),
            long_only=bool(data["long_only"]),
        )


# ---------------------------------------------------------------------------
# PortfolioModel
# ---------------------------------------------------------------------------


@dataclass
class PortfolioModel:
    """Structured portfolio construction specification.

    Describes how to translate a vector of alpha scores into a set of weighted
    positions, subject to explicit constraints.

    Attributes:
        name:               Model identifier (required, non-empty).
        description:        Human-readable description of the portfolio logic.
        selection_method:   How assets are chosen from the scored universe.
        selection_value:    Parameter for the selection method (N, %, or score
                            threshold).  Must be > 0.
        weighting_method:   How selected assets are sized.
        constraints:        Hard position-level and portfolio-level constraints.
        rebalance_frequency: How often the portfolio is reconstructed.
                             v1: "daily", "weekly", or "monthly".
    """

    name: str
    description: str
    selection_method: PortfolioSelectionMethod
    selection_value: float
    weighting_method: PortfolioWeightingMethod
    constraints: PortfolioConstraints
    rebalance_frequency: str
    universe: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "selection_method": self.selection_method.value,
            "selection_value": self.selection_value,
            "weighting_method": self.weighting_method.value,
            "constraints": self.constraints.to_dict(),
            "rebalance_frequency": self.rebalance_frequency,
            "universe": list(self.universe),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PortfolioModel:
        return cls(
            name=str(data["name"]),
            description=str(data.get("description", "")),
            selection_method=PortfolioSelectionMethod(data["selection_method"]),
            selection_value=float(data["selection_value"]),
            weighting_method=PortfolioWeightingMethod(data["weighting_method"]),
            constraints=PortfolioConstraints.from_dict(data["constraints"]),
            rebalance_frequency=str(data["rebalance_frequency"]),
            universe=list(data.get("universe", [])),
        )


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


@dataclass
class PortfolioValidationResult:
    """Outcome of a PortfolioModel validation run.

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
    def from_dict(cls, data: dict[str, Any]) -> PortfolioValidationResult:
        return cls(
            valid=bool(data["valid"]),
            errors=list(data.get("errors", [])),
            warnings=list(data.get("warnings", [])),
        )


class PortfolioModelValidator:
    """Validates a PortfolioModel against v1 structural rules.

    All checks are stateless and operate only on field values.  No external
    calls, no filesystem access.

    Errors block use of the model.  Warnings are advisory and do not prevent
    use, but flag conditions worth reviewing before production use.

    Usage::

        result = PortfolioModelValidator().validate(model)
        if not result.valid:
            for err in result.errors:
                print(f"  ERROR: {err}")
        for warn in result.warnings:
            print(f"  WARN:  {warn}")
    """

    def validate(self, model: PortfolioModel) -> PortfolioValidationResult:
        """Validate *model* against Portfolio Model v1 rules.

        Returns:
            PortfolioValidationResult with valid=True only when all
            structural rules pass.
        """
        errors: list[str] = []
        warnings: list[str] = []
        c = model.constraints

        # Name required and non-empty
        if not model.name or not model.name.strip():
            errors.append("'name' is required and cannot be empty")

        # selection_value must be > 0 for all methods
        if model.selection_value <= 0:
            errors.append(
                f"selection_value must be > 0, got {model.selection_value}"
            )
        else:
            # Method-specific bounds (only checked when selection_value > 0)
            if model.selection_method == PortfolioSelectionMethod.TOP_PERCENT:
                if model.selection_value > 100:
                    errors.append(
                        f"TOP_PERCENT: selection_value must be <= 100 "
                        f"(percentage), got {model.selection_value}"
                    )
            elif model.selection_method == PortfolioSelectionMethod.TOP_N:
                if model.selection_value < 1:
                    errors.append(
                        f"TOP_N: selection_value must be >= 1, "
                        f"got {model.selection_value}"
                    )
            elif model.selection_method == PortfolioSelectionMethod.THRESHOLD:
                if model.selection_value > 1:
                    errors.append(
                        f"THRESHOLD: selection_value must be <= 1 "
                        f"(normalised score), got {model.selection_value}"
                    )

        # max_positions >= 1
        if c.max_positions < 1:
            errors.append(
                f"constraints.max_positions must be >= 1, "
                f"got {c.max_positions}"
            )

        # min_position_pct > 0
        if c.min_position_pct <= 0:
            errors.append(
                f"constraints.min_position_pct must be > 0, "
                f"got {c.min_position_pct}"
            )

        # max_position_pct <= 1
        if c.max_position_pct > 1:
            errors.append(
                f"constraints.max_position_pct must be <= 1, "
                f"got {c.max_position_pct}"
            )

        # min_position_pct <= max_position_pct
        if c.min_position_pct > c.max_position_pct:
            errors.append(
                f"constraints.min_position_pct ({c.min_position_pct}) "
                f"must be <= max_position_pct ({c.max_position_pct})"
            )

        # rebalance_frequency
        if model.rebalance_frequency not in _SUPPORTED_REBALANCE_FREQUENCIES:
            errors.append(
                f"rebalance_frequency must be one of "
                f"{sorted(_SUPPORTED_REBALANCE_FREQUENCIES)}, "
                f"got '{model.rebalance_frequency}'"
            )

        # --- Warnings ---

        # TOP_N selection_value larger than max_positions
        if (
            model.selection_method == PortfolioSelectionMethod.TOP_N
            and model.selection_value > c.max_positions
        ):
            warnings.append(
                f"TOP_N selection_value ({model.selection_value:.0f}) is larger "
                f"than max_positions ({c.max_positions}); the selection will be "
                "capped at max_positions."
            )

        # max_positions > 100
        if c.max_positions > _MAX_POSITIONS_WARNING_THRESHOLD:
            warnings.append(
                f"max_positions is {c.max_positions}; portfolios with more than "
                f"{_MAX_POSITIONS_WARNING_THRESHOLD} positions may be difficult "
                "to rebalance and interpret."
            )

        # min_position_pct very small
        if 0 < c.min_position_pct < _MIN_POSITION_PCT_WARNING_THRESHOLD:
            warnings.append(
                f"min_position_pct ({c.min_position_pct}) is very small "
                f"(< {_MIN_POSITION_PCT_WARNING_THRESHOLD}); positions this "
                "small may be impractical after transaction costs."
            )

        # allow_cash=False with long_only=False
        if not c.allow_cash and not c.long_only:
            warnings.append(
                "allow_cash=False with long_only=False requires the portfolio "
                "to always be fully invested in long and short positions; "
                "verify this matches the intended strategy design."
            )

        return PortfolioValidationResult(
            valid=len(errors) == 0,
            errors=errors,
            warnings=warnings,
        )


# ---------------------------------------------------------------------------
# Deterministic serialization helper
# ---------------------------------------------------------------------------


def portfolio_model_to_json(model: PortfolioModel) -> str:
    """Return a deterministic, sorted JSON string for *model*."""
    return json.dumps(model.to_dict(), sort_keys=True)
