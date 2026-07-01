"""Quant Strategy DSL v1 — structured primitives for daily factor strategies.

Replaces vague prose entry/exit rules with machine-readable factor definitions.
v1 scope: single-symbol, daily rebalance, composite factor score with entry and
exit thresholds.

No LEAN integration in this phase.  No StrategySpec coupling.  No AI prompts.
This module only defines the model.

Classes:
    QuantFactorType                  Enum of supported factor families.
    QuantFactor                      Single factor definition.
    QuantStrategyDSL                 Complete structured strategy.
    QuantStrategyDSLValidationResult Outcome of a validation run.
    QuantStrategyDSLValidator        Validates a QuantStrategyDSL instance.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from src.core.models import SignalCondition


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_VALID_DIRECTIONS: frozenset[str] = frozenset({"positive", "negative"})
_SUPPORTED_REBALANCE_FREQUENCIES: frozenset[str] = frozenset({"daily"})


# ---------------------------------------------------------------------------
# QuantFactorType
# ---------------------------------------------------------------------------


class QuantFactorType(str, Enum):
    """Supported factor families in DSL v1.

    Executable (compile to StrategySpec):
        MOMENTUM, RETURN_LOOKBACK, SMA_DISTANCE  (trend)
        RSI                                       (mean reversion)
        HISTORICAL_VOLATILITY, ATR                (volatility)

    Non-executable (research only, raises ValueError at compile time):
        VOLATILITY

    Values:
        MOMENTUM:             N-bar price momentum (recent return).
        SMA_DISTANCE:         Distance of price from its N-bar SMA.
        VOLATILITY:           Generic volatility concept (not yet compilable).
        RETURN_LOOKBACK:      Cumulative return over a fixed lookback window.
        RSI:                  Relative Strength Index over N bars.
        HISTORICAL_VOLATILITY: Standard deviation of log-returns over N bars.
        ATR:                  Average True Range over N bars.
    """

    MOMENTUM = "momentum"
    SMA_DISTANCE = "sma_distance"
    VOLATILITY = "volatility"
    RETURN_LOOKBACK = "return_lookback"
    RSI = "rsi"
    HISTORICAL_VOLATILITY = "historical_volatility"
    ATR = "atr"


# ---------------------------------------------------------------------------
# QuantFactor
# ---------------------------------------------------------------------------


@dataclass
class QuantFactor:
    """A single factor in a composite factor strategy.

    Attributes:
        name:        Human-readable identifier (e.g. "12m_momentum").
        factor_type: Factor family from QuantFactorType.
        lookback:    Number of bars in the lookback window.  Must be > 0.
        weight:      Contribution to the composite score.  Must not be 0.
        direction:   "positive" if higher scores are bullish, "negative" if
                     lower scores are bullish.
    """

    name: str
    factor_type: QuantFactorType
    lookback: int
    weight: float
    direction: str
    condition: SignalCondition | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dict."""
        return {
            "name": self.name,
            "factor_type": self.factor_type.value,
            "lookback": self.lookback,
            "weight": self.weight,
            "direction": self.direction,
            "condition": self.condition.to_dict() if self.condition is not None else None,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> QuantFactor:
        """Reconstruct a QuantFactor from its serialized dict."""
        cond_data = data.get("condition")
        return cls(
            name=str(data["name"]),
            factor_type=QuantFactorType(data["factor_type"]),
            lookback=int(data["lookback"]),
            weight=float(data["weight"]),
            direction=str(data["direction"]),
            condition=SignalCondition.from_dict(cond_data) if cond_data is not None else None,
        )


# ---------------------------------------------------------------------------
# QuantStrategyDSL
# ---------------------------------------------------------------------------


@dataclass
class QuantStrategyDSL:
    """Structured quantitative strategy defined by factor primitives.

    The composite factor score is the weighted sum of individual factor
    signals.  A position is entered when the score crosses entry_threshold
    and exited when it falls below exit_threshold.

    Attributes:
        name:                 Strategy identifier (required, non-empty).
        description:          Human-readable description.
        universe:             Ticker symbols.  v1: exactly one symbol.
        factors:              Ordered list of factor definitions.
        entry_threshold:      Enter long when composite score > this value.
        exit_threshold:       Exit when composite score falls below this value.
                              Must be strictly less than entry_threshold.
        max_position_pct:     Maximum portfolio fraction.  Must be in (0, 1].
        rebalance_frequency:  Rebalance cadence.  v1: "daily" only.
        holding_period_days:  Minimum bars to hold a position; None = no minimum.
        benchmark:            Benchmark ticker for comparison; None = no benchmark.
    """

    name: str
    description: str
    universe: list[str]
    factors: list[QuantFactor]
    entry_threshold: float
    exit_threshold: float
    max_position_pct: float
    rebalance_frequency: str
    holding_period_days: int | None = None
    benchmark: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dict.  Returns copies of all collections."""
        return {
            "name": self.name,
            "description": self.description,
            "universe": list(self.universe),
            "factors": [f.to_dict() for f in self.factors],
            "entry_threshold": self.entry_threshold,
            "exit_threshold": self.exit_threshold,
            "max_position_pct": self.max_position_pct,
            "rebalance_frequency": self.rebalance_frequency,
            "holding_period_days": self.holding_period_days,
            "benchmark": self.benchmark,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> QuantStrategyDSL:
        """Reconstruct a QuantStrategyDSL from its serialized dict."""
        holding = data.get("holding_period_days")
        benchmark = data.get("benchmark")
        return cls(
            name=str(data["name"]),
            description=str(data.get("description", "")),
            universe=list(data["universe"]),
            factors=[QuantFactor.from_dict(f) for f in data["factors"]],
            entry_threshold=float(data["entry_threshold"]),
            exit_threshold=float(data["exit_threshold"]),
            max_position_pct=float(data["max_position_pct"]),
            rebalance_frequency=str(data["rebalance_frequency"]),
            holding_period_days=int(holding) if holding is not None else None,
            benchmark=str(benchmark) if benchmark is not None else None,
        )


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


@dataclass
class QuantStrategyDSLValidationResult:
    """Outcome of a QuantStrategyDSL validation run.

    Attributes:
        valid:  True when no errors were found.
        errors: Blocking issues.  Always empty when valid.
    """

    valid: bool
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dict."""
        return {
            "valid": self.valid,
            "errors": list(self.errors),
        }


class QuantStrategyDSLValidator:
    """Validates a QuantStrategyDSL against the v1 structural rules.

    All rules are stateless checks against the strategy's field values.
    No external calls, no filesystem access.

    Usage::

        result = QuantStrategyDSLValidator().validate(strategy)
        if not result.valid:
            for err in result.errors:
                print(f"  ERROR: {err}")
    """

    def validate(self, strategy: QuantStrategyDSL) -> QuantStrategyDSLValidationResult:
        """Validate *strategy* against DSL v1 rules.

        Returns:
            QuantStrategyDSLValidationResult with valid=True only when all
            rules pass.
        """
        errors: list[str] = []

        # name required and non-empty
        if not strategy.name or not strategy.name.strip():
            errors.append("'name' is required and cannot be empty")

        # universe non-empty
        if not strategy.universe:
            errors.append("'universe' must contain at least one symbol")
        elif len(strategy.universe) > 1:
            errors.append(
                f"v1 supports single-symbol universe only; "
                f"{len(strategy.universe)} symbols provided "
                f"({', '.join(strategy.universe)})"
            )

        # at least one factor
        if not strategy.factors:
            errors.append("at least one factor is required")

        # per-factor validation
        for i, factor in enumerate(strategy.factors):
            prefix = f"factor[{i}] '{factor.name}'"
            if factor.lookback <= 0:
                errors.append(
                    f"{prefix}: lookback must be > 0, got {factor.lookback}"
                )
            if factor.weight == 0:
                errors.append(f"{prefix}: weight cannot be 0")
            if factor.direction not in _VALID_DIRECTIONS:
                errors.append(
                    f"{prefix}: direction must be 'positive' or 'negative', "
                    f"got '{factor.direction}'"
                )

        # entry_threshold strictly greater than exit_threshold
        if strategy.entry_threshold <= strategy.exit_threshold:
            errors.append(
                f"entry_threshold ({strategy.entry_threshold}) must be strictly "
                f"greater than exit_threshold ({strategy.exit_threshold})"
            )

        # max_position_pct in (0, 1]
        if not (0 < strategy.max_position_pct <= 1.0):
            errors.append(
                f"max_position_pct must be in (0, 1], "
                f"got {strategy.max_position_pct}"
            )

        # rebalance_frequency must be "daily" in v1
        if strategy.rebalance_frequency not in _SUPPORTED_REBALANCE_FREQUENCIES:
            errors.append(
                f"rebalance_frequency must be 'daily' in v1, "
                f"got '{strategy.rebalance_frequency}'"
            )

        # holding_period_days: if present must be > 0
        if strategy.holding_period_days is not None and strategy.holding_period_days <= 0:
            errors.append(
                f"holding_period_days must be > 0 if provided, "
                f"got {strategy.holding_period_days}"
            )

        return QuantStrategyDSLValidationResult(
            valid=len(errors) == 0,
            errors=errors,
        )
