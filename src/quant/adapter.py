"""Quant DSL to StrategySpec adapter — Phases 11B / 18B.

Translates a validated QuantStrategyDSL into a StrategySpec that is ready
for structural and executability validation.

Supported factor types (compile to signals + entry/exit rules):
  • MOMENTUM             → momentum_<lookback>  signal
  • RETURN_LOOKBACK      → return_<lookback>    signal
  • SMA_DISTANCE         → sma_<lookback>       signal
  • RSI                  → rsi_<lookback>       signal (mean-reversion: buy oversold)
  • HISTORICAL_VOLATILITY → hvol_<lookback>     signal (low-vol regime entry)
  • ATR                  → atr_<lookback>       signal (low-vol regime entry)

Unsupported (raises ValueError):
  • VOLATILITY (generic research concept — use HISTORICAL_VOLATILITY or ATR instead)

No LEAN integration.  No CLI wiring.  No Claude prompts.
"""

from __future__ import annotations

import uuid
from datetime import date

from src.core.models import SignalDefinition, StrategySpec
from src.quant.dsl import QuantFactorType, QuantStrategyDSL, QuantStrategyDSLValidator


# ---------------------------------------------------------------------------
# Date defaults
# ---------------------------------------------------------------------------

_DEFAULT_IN_SAMPLE_START: date = date(2015, 1, 5)
_DEFAULT_IN_SAMPLE_END: date = date(2020, 12, 31)
_DEFAULT_OUT_OF_SAMPLE_START: date = date(2021, 1, 1)
_DEFAULT_OUT_OF_SAMPLE_END: date = date(2023, 12, 31)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


_SUPPORTED_COMPILE_TYPES: frozenset[QuantFactorType] = frozenset({
    QuantFactorType.MOMENTUM,
    QuantFactorType.RETURN_LOOKBACK,
    QuantFactorType.SMA_DISTANCE,
    QuantFactorType.RSI,
    QuantFactorType.HISTORICAL_VOLATILITY,
    QuantFactorType.ATR,
})


def _signal_name(factor_type: QuantFactorType, lookback: int) -> str:
    if factor_type == QuantFactorType.MOMENTUM:
        return f"momentum_{lookback}"
    if factor_type == QuantFactorType.RETURN_LOOKBACK:
        return f"return_{lookback}"
    if factor_type == QuantFactorType.SMA_DISTANCE:
        return f"sma_{lookback}"
    if factor_type == QuantFactorType.RSI:
        return f"rsi_{lookback}"
    if factor_type == QuantFactorType.HISTORICAL_VOLATILITY:
        return f"hvol_{lookback}"
    if factor_type == QuantFactorType.ATR:
        return f"atr_{lookback}"
    raise ValueError(
        f"Factor type '{factor_type.value}' is not supported in v1; "
        f"supported: {', '.join(sorted(t.value for t in _SUPPORTED_COMPILE_TYPES))}."
    )


def _entry_rules(factor_type: QuantFactorType, lookback: int) -> str:
    if factor_type in (QuantFactorType.MOMENTUM, QuantFactorType.RETURN_LOOKBACK):
        return (
            f"Enter when {lookback}-bar return is positive "
            f"(close > close {lookback} bars ago)."
        )
    if factor_type == QuantFactorType.SMA_DISTANCE:
        return f"Enter when close price is above the {lookback}-bar SMA."
    if factor_type == QuantFactorType.RSI:
        return (
            f"Enter when {lookback}-bar RSI crosses below 30 "
            f"(oversold mean-reversion entry)."
        )
    if factor_type == QuantFactorType.HISTORICAL_VOLATILITY:
        return (
            f"Enter when {lookback}-bar historical volatility is below "
            f"its {lookback}-bar rolling average (low-volatility regime)."
        )
    if factor_type == QuantFactorType.ATR:
        return (
            f"Enter when {lookback}-bar ATR is below "
            f"its {lookback}-bar rolling average (low-volatility regime)."
        )
    raise ValueError(
        f"Factor type '{factor_type.value}' is not supported in v1."
    )


def _exit_rules(factor_type: QuantFactorType, lookback: int) -> str:
    if factor_type in (QuantFactorType.MOMENTUM, QuantFactorType.RETURN_LOOKBACK):
        return (
            f"Exit when {lookback}-bar return is non-positive "
            f"(close <= close {lookback} bars ago)."
        )
    if factor_type == QuantFactorType.SMA_DISTANCE:
        return f"Exit when close price is below the {lookback}-bar SMA."
    if factor_type == QuantFactorType.RSI:
        return (
            f"Exit when {lookback}-bar RSI rises above 70 "
            f"(overbought mean-reversion exit)."
        )
    if factor_type == QuantFactorType.HISTORICAL_VOLATILITY:
        return (
            f"Exit when {lookback}-bar historical volatility rises above "
            f"its {lookback}-bar rolling average (volatility spike)."
        )
    if factor_type == QuantFactorType.ATR:
        return (
            f"Exit when {lookback}-bar ATR rises above "
            f"its {lookback}-bar rolling average (volatility expansion)."
        )
    raise ValueError(
        f"Factor type '{factor_type.value}' is not supported in v1."
    )


# ---------------------------------------------------------------------------
# Adapter
# ---------------------------------------------------------------------------


class QuantDSLToStrategySpecAdapter:
    """Translates a QuantStrategyDSL into a StrategySpec.

    Usage::

        spec = QuantDSLToStrategySpecAdapter().to_strategy_spec(dsl)
    """

    def to_strategy_spec(self, dsl: QuantStrategyDSL) -> StrategySpec:
        """Convert *dsl* to a StrategySpec.

        Supports single-factor and multi-factor DSLs.  Single-factor output is
        byte-for-byte identical to the previous implementation (backward compat).

        Raises:
            ValueError: if the DSL is structurally invalid or uses an unsupported
                factor type (VOLATILITY).
        """
        validation = QuantStrategyDSLValidator().validate(dsl)
        if not validation.valid:
            raise ValueError(
                "DSL validation failed: " + "; ".join(validation.errors)
            )

        if len(dsl.factors) == 1:
            # Single-factor: original path (exact backward compatibility).
            factor = dsl.factors[0]
            sig_name = _signal_name(factor.factor_type, factor.lookback)
            entry = _entry_rules(factor.factor_type, factor.lookback)
            exit_ = _exit_rules(factor.factor_type, factor.lookback)
            signals = [SignalDefinition(
                name=sig_name,
                description=factor.name,
                lookback=factor.lookback,
                condition=factor.condition,
            )]
        else:
            # Multi-factor: one SignalDefinition per factor; compose rules.
            signals = [
                SignalDefinition(
                    name=_signal_name(f.factor_type, f.lookback),
                    description=f.name,
                    lookback=f.lookback,
                    condition=f.condition,
                )
                for f in dsl.factors
            ]
            factor_parts = ", ".join(
                f"{_signal_name(f.factor_type, f.lookback)} (weight={f.weight})"
                for f in dsl.factors
            )
            entry = (
                f"Enter when composite weighted score exceeds "
                f"{dsl.entry_threshold}. Factors: {factor_parts}."
            )
            exit_ = (
                f"Exit when composite weighted score falls below "
                f"{dsl.exit_threshold}. Factors: {factor_parts}."
            )

        return StrategySpec(
            hypothesis_id=str(uuid.uuid4()),
            name=dsl.name,
            description=dsl.description,
            universe=list(dsl.universe),
            in_sample_start=_DEFAULT_IN_SAMPLE_START,
            in_sample_end=_DEFAULT_IN_SAMPLE_END,
            out_of_sample_start=_DEFAULT_OUT_OF_SAMPLE_START,
            out_of_sample_end=_DEFAULT_OUT_OF_SAMPLE_END,
            entry_rules=entry,
            exit_rules=exit_,
            position_sizing=f"Fixed fraction: {dsl.max_position_pct:.0%} per position",
            max_position_pct=dsl.max_position_pct,
            benchmark=dsl.benchmark if dsl.benchmark is not None else "SPY",
            signals=signals,
            rebalance_frequency=dsl.rebalance_frequency,
        )
