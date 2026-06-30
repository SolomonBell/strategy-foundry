"""Alpha Model DSL v1 — structured representation of quantitative alpha models.

Separates the alpha signal layer from portfolio construction, risk, and execution.
v1 scope: weighted-sum composite factor score with entry and exit thresholds.

Phase 18B adds HISTORICAL_VOLATILITY and ATR to the executable type set,
promotes RSI to executable, and validates per-factor parameters.

No LEAN integration in this phase.  No StrategySpec coupling.  No CLI wiring.
No Claude prompts modified.  This module only defines the data model.

Classes:
    AlphaFactorType            Enum of supported factor families.
    AlphaFactor                Single factor in a composite alpha model.
    AlphaModel                 Complete composite alpha model.
    AlphaModelValidationResult Outcome of a validation run.
    AlphaModelValidator        Validates an AlphaModel instance.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_VALID_DIRECTIONS: frozenset[str] = frozenset({"positive", "negative"})
_SUPPORTED_SCORE_METHODS: frozenset[str] = frozenset({"weighted_sum"})

# Factor types the current execution engine can compile.
# Types outside this set produce a warning, not an error, in v1.
_EXECUTABLE_FACTOR_TYPES: frozenset[str] = frozenset({
    "momentum",
    "return_lookback",
    "sma_distance",
    "rsi",
    "historical_volatility",
    "atr",
})

_MAX_FACTORS_V1: int = 5
_WEIGHT_SUM_TOLERANCE: float = 0.05


# ---------------------------------------------------------------------------
# AlphaFactorType
# ---------------------------------------------------------------------------


class AlphaFactorType(str, Enum):
    """Supported factor families in Alpha Model v1.

    Executable types (compile through QuantDSL → StrategySpec):
        MOMENTUM, RETURN_LOOKBACK, SMA_DISTANCE  (trend)
        RSI                                       (mean reversion)
        HISTORICAL_VOLATILITY, ATR                (volatility)

    Research-only types (validate and mutate but do not compile):
        VOLATILITY, MEAN_REVERSION, VOLUME_SURPRISE

    Values:
        MOMENTUM:             N-bar price momentum (recent return vs. N bars ago).
        RETURN_LOOKBACK:      Cumulative return over a fixed lookback window.
        SMA_DISTANCE:         Distance of price from its N-bar simple moving average.
        VOLATILITY:           Generic realised volatility concept (research only).
        MEAN_REVERSION:       Generic mean-reversion concept (research only).
        RSI:                  Relative Strength Index over N bars.
        VOLUME_SURPRISE:      Deviation of current volume from its rolling average.
        HISTORICAL_VOLATILITY: Standard deviation of log-returns over N bars (executable).
        ATR:                  Average True Range over N bars (executable).
    """

    MOMENTUM = "momentum"
    RETURN_LOOKBACK = "return_lookback"
    SMA_DISTANCE = "sma_distance"
    VOLATILITY = "volatility"
    MEAN_REVERSION = "mean_reversion"
    RSI = "rsi"
    VOLUME_SURPRISE = "volume_surprise"
    HISTORICAL_VOLATILITY = "historical_volatility"
    ATR = "atr"


# ---------------------------------------------------------------------------
# AlphaFactor
# ---------------------------------------------------------------------------


@dataclass
class AlphaFactor:
    """A single factor in a composite alpha model.

    Attributes:
        name:        Human-readable identifier (e.g. "12m-momentum").
        factor_type: Factor family from AlphaFactorType.
        lookback:    Number of bars in the lookback window.  Must be > 0.
        weight:      Contribution to the composite score.  Must not be 0.
        direction:   "positive" if higher scores are bullish, "negative" if
                     lower scores are bullish.
        parameters:  Optional extra parameters specific to the factor type
                     (e.g. RSI overbought/oversold thresholds).
    """

    name: str
    factor_type: AlphaFactorType
    lookback: int
    weight: float
    direction: str
    parameters: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "factor_type": self.factor_type.value,
            "lookback": self.lookback,
            "weight": self.weight,
            "direction": self.direction,
            "parameters": dict(self.parameters),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AlphaFactor:
        return cls(
            name=str(data["name"]),
            factor_type=AlphaFactorType(data["factor_type"]),
            lookback=int(data["lookback"]),
            weight=float(data["weight"]),
            direction=str(data["direction"]),
            parameters=dict(data.get("parameters", {})),
        )


# ---------------------------------------------------------------------------
# AlphaModel
# ---------------------------------------------------------------------------


@dataclass
class AlphaModel:
    """Composite alpha model defined by a weighted set of factors.

    The composite score is the weighted sum of individual factor signals.
    A long position is entered when the score exceeds entry_threshold and
    exited when it falls below exit_threshold.

    Attributes:
        name:             Model identifier (required, non-empty).
        description:      Human-readable description of the model's thesis.
        factors:          Ordered list of factor definitions.
        score_method:     How factor scores are combined.  v1: "weighted_sum".
        entry_threshold:  Enter long when composite score exceeds this value.
        exit_threshold:   Exit when composite score falls below this value.
                          Must be strictly less than entry_threshold.
    """

    name: str
    description: str
    factors: list[AlphaFactor]
    score_method: str
    entry_threshold: float
    exit_threshold: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "factors": [f.to_dict() for f in self.factors],
            "score_method": self.score_method,
            "entry_threshold": self.entry_threshold,
            "exit_threshold": self.exit_threshold,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AlphaModel:
        return cls(
            name=str(data["name"]),
            description=str(data.get("description", "")),
            factors=[AlphaFactor.from_dict(f) for f in data["factors"]],
            score_method=str(data["score_method"]),
            entry_threshold=float(data["entry_threshold"]),
            exit_threshold=float(data["exit_threshold"]),
        )


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


@dataclass
class AlphaModelValidationResult:
    """Outcome of an AlphaModel validation run.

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
    def from_dict(cls, data: dict[str, Any]) -> AlphaModelValidationResult:
        return cls(
            valid=bool(data["valid"]),
            errors=list(data.get("errors", [])),
            warnings=list(data.get("warnings", [])),
        )


class AlphaModelValidator:
    """Validates an AlphaModel against the v1 structural rules.

    All rules are stateless checks against the model's field values.
    No external calls, no filesystem access.

    Errors block use of the model.  Warnings are advisory and do not
    prevent use, but indicate conditions worth investigating.

    Usage::

        result = AlphaModelValidator().validate(model)
        if not result.valid:
            for err in result.errors:
                print(f"  ERROR: {err}")
        for warn in result.warnings:
            print(f"  WARNING: {warn}")
    """

    def validate(self, model: AlphaModel) -> AlphaModelValidationResult:
        """Validate *model* against Alpha Model v1 rules.

        Returns:
            AlphaModelValidationResult with valid=True only when all
            structural rules pass.
        """
        errors: list[str] = []
        warnings: list[str] = []

        # Name required and non-empty
        if not model.name or not model.name.strip():
            errors.append("'name' is required and cannot be empty")

        # At least one factor
        if not model.factors:
            errors.append("at least one factor is required")

        # Per-factor validation
        for i, factor in enumerate(model.factors):
            prefix = f"factor[{i}]"
            if not factor.name or not factor.name.strip():
                errors.append(f"{prefix}: 'name' is required and cannot be empty")
            if factor.lookback <= 0:
                errors.append(
                    f"{prefix} '{factor.name}': lookback must be > 0, "
                    f"got {factor.lookback}"
                )
            if factor.weight == 0:
                errors.append(f"{prefix} '{factor.name}': weight cannot be 0")
            if factor.direction not in _VALID_DIRECTIONS:
                errors.append(
                    f"{prefix} '{factor.name}': direction must be 'positive' or "
                    f"'negative', got '{factor.direction}'"
                )

        # score_method must be "weighted_sum" in v1
        if model.score_method not in _SUPPORTED_SCORE_METHODS:
            errors.append(
                f"score_method must be 'weighted_sum' in v1, "
                f"got '{model.score_method}'"
            )

        # entry_threshold strictly greater than exit_threshold
        if model.entry_threshold <= model.exit_threshold:
            errors.append(
                f"entry_threshold ({model.entry_threshold}) must be strictly "
                f"greater than exit_threshold ({model.exit_threshold})"
            )

        # Per-factor parameter validation for types that have known parameter schemas
        for i, factor in enumerate(model.factors):
            prefix = f"factor[{i}] '{factor.name}'"
            p = factor.parameters
            if factor.factor_type == AlphaFactorType.RSI:
                ob = p.get("overbought")
                os_ = p.get("oversold")
                if ob is not None:
                    try:
                        ob_val = float(ob)
                        if not (50 < ob_val < 100):
                            errors.append(
                                f"{prefix}: RSI 'overbought' must be in (50, 100), got {ob_val}"
                            )
                    except (TypeError, ValueError):
                        errors.append(f"{prefix}: RSI 'overbought' must be a number")
                if os_ is not None:
                    try:
                        os_val = float(os_)
                        if not (0 < os_val < 50):
                            errors.append(
                                f"{prefix}: RSI 'oversold' must be in (0, 50), got {os_val}"
                            )
                    except (TypeError, ValueError):
                        errors.append(f"{prefix}: RSI 'oversold' must be a number")
                if ob is not None and os_ is not None:
                    try:
                        if float(ob) <= float(os_):
                            errors.append(
                                f"{prefix}: RSI 'overbought' must be greater than 'oversold'"
                            )
                    except (TypeError, ValueError):
                        pass
            elif factor.factor_type == AlphaFactorType.ATR:
                mult = p.get("multiplier")
                if mult is not None:
                    try:
                        if float(mult) <= 0:
                            errors.append(
                                f"{prefix}: ATR 'multiplier' must be > 0, got {mult}"
                            )
                    except (TypeError, ValueError):
                        errors.append(f"{prefix}: ATR 'multiplier' must be a number")

        # Duplicate factor check (same type AND same lookback = identical)
        if len(model.factors) > 1:
            seen_keys: set[tuple[AlphaFactorType, int]] = set()
            for i, factor in enumerate(model.factors):
                key = (factor.factor_type, factor.lookback)
                if key in seen_keys:
                    errors.append(
                        f"factor[{i}] '{factor.name}': duplicate factor "
                        f"(type={factor.factor_type.value}, lookback={factor.lookback}) "
                        "already defined"
                    )
                seen_keys.add(key)

        # --- Warnings ---

        # Warn if absolute weights do not sum close to 1.0
        if model.factors:
            weight_sum = sum(abs(f.weight) for f in model.factors)
            if abs(weight_sum - 1.0) > _WEIGHT_SUM_TOLERANCE:
                warnings.append(
                    f"Absolute factor weights sum to {weight_sum:.4f}; "
                    f"expected close to 1.0 (tolerance ±{_WEIGHT_SUM_TOLERANCE}). "
                    "Consider normalising weights."
                )

        # Warn if more than 5 factors in v1
        if len(model.factors) > _MAX_FACTORS_V1:
            warnings.append(
                f"{len(model.factors)} factors defined; v1 is optimised for "
                f"≤{_MAX_FACTORS_V1} factors. Performance and interpretability "
                "may degrade with more factors."
            )

        # Warn for factor types not yet supported by the execution engine
        unsupported = [
            f.name
            for f in model.factors
            if f.factor_type.value not in _EXECUTABLE_FACTOR_TYPES
        ]
        if unsupported:
            names = ", ".join(unsupported)
            warnings.append(
                f"Factor(s) {{{names}}} use type(s) not yet supported by the "
                "current execution engine. They will not produce executable code "
                "until compiler support is added."
            )

        return AlphaModelValidationResult(
            valid=len(errors) == 0,
            errors=errors,
            warnings=warnings,
        )


# ---------------------------------------------------------------------------
# Deterministic serialization helper
# ---------------------------------------------------------------------------


def alpha_model_to_json(model: AlphaModel) -> str:
    """Return a deterministic, sorted JSON string for *model*."""
    return json.dumps(model.to_dict(), sort_keys=True)
