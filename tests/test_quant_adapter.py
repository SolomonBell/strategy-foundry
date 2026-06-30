"""Tests for QuantDSLToStrategySpecAdapter (Phase 11B).

Coverage:
  • Happy-path translation for all supported factor types.
  • ValueError for invalid DSL, multiple factors, and VOLATILITY.
  • Correct field mapping from DSL → StrategySpec.
  • Date defaults.
  • Produced spec passes StrategySpecValidator.
  • Produced spec passes StrategyExecutabilityValidator.
  • Package-level import.
"""

from __future__ import annotations

import uuid
from datetime import date

from src.quant.adapter import QuantDSLToStrategySpecAdapter
from src.quant.dsl import QuantFactor, QuantFactorType, QuantStrategyDSL
from src.strategy.executability_validator import StrategyExecutabilityValidator
from src.strategies.spec_validator import StrategySpecValidator


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _factor(
    *,
    name: str = "test-factor",
    factor_type: QuantFactorType = QuantFactorType.MOMENTUM,
    lookback: int = 252,
    weight: float = 1.0,
    direction: str = "positive",
) -> QuantFactor:
    return QuantFactor(
        name=name,
        factor_type=factor_type,
        lookback=lookback,
        weight=weight,
        direction=direction,
    )


def _dsl(
    *,
    name: str = "test-strategy",
    description: str = "A test quant strategy.",
    universe: list[str] | None = None,
    factors: list[QuantFactor] | None = None,
    entry_threshold: float = 0.5,
    exit_threshold: float = 0.0,
    max_position_pct: float = 0.10,
    rebalance_frequency: str = "daily",
    holding_period_days: int | None = None,
    benchmark: str | None = None,
) -> QuantStrategyDSL:
    return QuantStrategyDSL(
        name=name,
        description=description,
        universe=universe if universe is not None else ["SPY"],
        factors=factors if factors is not None else [_factor()],
        entry_threshold=entry_threshold,
        exit_threshold=exit_threshold,
        max_position_pct=max_position_pct,
        rebalance_frequency=rebalance_frequency,
        holding_period_days=holding_period_days,
        benchmark=benchmark,
    )


_ADAPTER = QuantDSLToStrategySpecAdapter()


# ---------------------------------------------------------------------------
# Package-level import
# ---------------------------------------------------------------------------


def test_adapter_importable_from_package():
    from src.quant import QuantDSLToStrategySpecAdapter as Cls
    assert Cls is QuantDSLToStrategySpecAdapter


# ---------------------------------------------------------------------------
# MOMENTUM → momentum_<lookback>
# ---------------------------------------------------------------------------


def test_momentum_signal_name():
    dsl = _dsl(factors=[_factor(factor_type=QuantFactorType.MOMENTUM, lookback=252)])
    spec = _ADAPTER.to_strategy_spec(dsl)
    assert spec.signals[0].name == "momentum_252"


def test_momentum_signal_lookback():
    dsl = _dsl(factors=[_factor(factor_type=QuantFactorType.MOMENTUM, lookback=63)])
    spec = _ADAPTER.to_strategy_spec(dsl)
    assert spec.signals[0].lookback == 63


def test_momentum_entry_rules_positive_keyword():
    dsl = _dsl(factors=[_factor(factor_type=QuantFactorType.MOMENTUM, lookback=252)])
    spec = _ADAPTER.to_strategy_spec(dsl)
    assert "positive" in spec.entry_rules.lower()


def test_momentum_exit_rules_non_positive_keyword():
    dsl = _dsl(factors=[_factor(factor_type=QuantFactorType.MOMENTUM, lookback=252)])
    spec = _ADAPTER.to_strategy_spec(dsl)
    assert "non-positive" in spec.exit_rules.lower()


def test_momentum_spec_passes_executability():
    dsl = _dsl(factors=[_factor(factor_type=QuantFactorType.MOMENTUM, lookback=252)])
    spec = _ADAPTER.to_strategy_spec(dsl)
    result = StrategyExecutabilityValidator().validate(spec)
    assert result.executable, result.errors


# ---------------------------------------------------------------------------
# RETURN_LOOKBACK → return_<lookback>
# ---------------------------------------------------------------------------


def test_return_lookback_signal_name():
    dsl = _dsl(factors=[_factor(factor_type=QuantFactorType.RETURN_LOOKBACK, lookback=126)])
    spec = _ADAPTER.to_strategy_spec(dsl)
    assert spec.signals[0].name == "return_126"


def test_return_lookback_signal_lookback():
    dsl = _dsl(factors=[_factor(factor_type=QuantFactorType.RETURN_LOOKBACK, lookback=21)])
    spec = _ADAPTER.to_strategy_spec(dsl)
    assert spec.signals[0].lookback == 21


def test_return_lookback_entry_rules_positive_keyword():
    dsl = _dsl(factors=[_factor(factor_type=QuantFactorType.RETURN_LOOKBACK, lookback=126)])
    spec = _ADAPTER.to_strategy_spec(dsl)
    assert "positive" in spec.entry_rules.lower()


def test_return_lookback_exit_rules_non_positive_keyword():
    dsl = _dsl(factors=[_factor(factor_type=QuantFactorType.RETURN_LOOKBACK, lookback=126)])
    spec = _ADAPTER.to_strategy_spec(dsl)
    assert "non-positive" in spec.exit_rules.lower()


def test_return_lookback_spec_passes_executability():
    dsl = _dsl(factors=[_factor(factor_type=QuantFactorType.RETURN_LOOKBACK, lookback=126)])
    spec = _ADAPTER.to_strategy_spec(dsl)
    result = StrategyExecutabilityValidator().validate(spec)
    assert result.executable, result.errors


# ---------------------------------------------------------------------------
# SMA_DISTANCE → sma_<lookback>
# ---------------------------------------------------------------------------


def test_sma_distance_signal_name():
    dsl = _dsl(factors=[_factor(factor_type=QuantFactorType.SMA_DISTANCE, lookback=200)])
    spec = _ADAPTER.to_strategy_spec(dsl)
    assert spec.signals[0].name == "sma_200"


def test_sma_distance_signal_lookback():
    dsl = _dsl(factors=[_factor(factor_type=QuantFactorType.SMA_DISTANCE, lookback=50)])
    spec = _ADAPTER.to_strategy_spec(dsl)
    assert spec.signals[0].lookback == 50


def test_sma_distance_entry_rules_price_above_sma():
    dsl = _dsl(factors=[_factor(factor_type=QuantFactorType.SMA_DISTANCE, lookback=200)])
    spec = _ADAPTER.to_strategy_spec(dsl)
    entry_lower = spec.entry_rules.lower()
    assert "above" in entry_lower
    assert any(kw in entry_lower for kw in ("price", "close"))


def test_sma_distance_exit_rules_price_below_sma():
    dsl = _dsl(factors=[_factor(factor_type=QuantFactorType.SMA_DISTANCE, lookback=200)])
    spec = _ADAPTER.to_strategy_spec(dsl)
    exit_lower = spec.exit_rules.lower()
    assert "below" in exit_lower
    assert any(kw in exit_lower for kw in ("price", "close"))


def test_sma_distance_spec_passes_executability():
    dsl = _dsl(factors=[_factor(factor_type=QuantFactorType.SMA_DISTANCE, lookback=200)])
    spec = _ADAPTER.to_strategy_spec(dsl)
    result = StrategyExecutabilityValidator().validate(spec)
    assert result.executable, result.errors


# ---------------------------------------------------------------------------
# VOLATILITY → ValueError (generic type remains non-compilable)
# ---------------------------------------------------------------------------


def test_volatility_raises_value_error():
    import pytest
    dsl = _dsl(factors=[_factor(factor_type=QuantFactorType.VOLATILITY, lookback=20)])
    with pytest.raises(ValueError):
        _ADAPTER.to_strategy_spec(dsl)


def test_volatility_error_message_mentions_volatility():
    import pytest
    dsl = _dsl(factors=[_factor(factor_type=QuantFactorType.VOLATILITY, lookback=20)])
    with pytest.raises(ValueError, match=r"(?i)volatility"):
        _ADAPTER.to_strategy_spec(dsl)


# ---------------------------------------------------------------------------
# RSI → compiles (Phase 18B)
# ---------------------------------------------------------------------------


def test_rsi_converts_to_strategy_spec():
    dsl = _dsl(factors=[_factor(factor_type=QuantFactorType.RSI, lookback=14)])
    spec = _ADAPTER.to_strategy_spec(dsl)
    assert spec is not None


def test_rsi_signal_name_starts_with_rsi():
    dsl = _dsl(factors=[_factor(factor_type=QuantFactorType.RSI, lookback=14)])
    spec = _ADAPTER.to_strategy_spec(dsl)
    assert spec.signals[0].name.startswith("rsi_")


def test_rsi_entry_rules_mention_oversold():
    dsl = _dsl(factors=[_factor(factor_type=QuantFactorType.RSI, lookback=14)])
    spec = _ADAPTER.to_strategy_spec(dsl)
    assert "oversold" in spec.entry_rules.lower() or "30" in spec.entry_rules


def test_rsi_exit_rules_mention_overbought():
    dsl = _dsl(factors=[_factor(factor_type=QuantFactorType.RSI, lookback=14)])
    spec = _ADAPTER.to_strategy_spec(dsl)
    assert "overbought" in spec.exit_rules.lower() or "70" in spec.exit_rules


# ---------------------------------------------------------------------------
# HISTORICAL_VOLATILITY → compiles (Phase 18B)
# ---------------------------------------------------------------------------


def test_historical_volatility_converts_to_strategy_spec():
    dsl = _dsl(factors=[_factor(factor_type=QuantFactorType.HISTORICAL_VOLATILITY, lookback=20)])
    spec = _ADAPTER.to_strategy_spec(dsl)
    assert spec is not None


def test_historical_volatility_signal_name_starts_with_hvol():
    dsl = _dsl(factors=[_factor(factor_type=QuantFactorType.HISTORICAL_VOLATILITY, lookback=20)])
    spec = _ADAPTER.to_strategy_spec(dsl)
    assert spec.signals[0].name.startswith("hvol_")


def test_historical_volatility_entry_rules_mention_volatility():
    dsl = _dsl(factors=[_factor(factor_type=QuantFactorType.HISTORICAL_VOLATILITY, lookback=20)])
    spec = _ADAPTER.to_strategy_spec(dsl)
    assert "volatil" in spec.entry_rules.lower()


# ---------------------------------------------------------------------------
# ATR → compiles (Phase 18B)
# ---------------------------------------------------------------------------


def test_atr_converts_to_strategy_spec():
    dsl = _dsl(factors=[_factor(factor_type=QuantFactorType.ATR, lookback=14)])
    spec = _ADAPTER.to_strategy_spec(dsl)
    assert spec is not None


def test_atr_signal_name_starts_with_atr():
    dsl = _dsl(factors=[_factor(factor_type=QuantFactorType.ATR, lookback=14)])
    spec = _ADAPTER.to_strategy_spec(dsl)
    assert spec.signals[0].name.startswith("atr_")


def test_atr_entry_rules_mention_atr():
    dsl = _dsl(factors=[_factor(factor_type=QuantFactorType.ATR, lookback=14)])
    spec = _ADAPTER.to_strategy_spec(dsl)
    assert "atr" in spec.entry_rules.lower()


def test_new_types_produce_valid_strategy_spec():
    for ft in (QuantFactorType.RSI, QuantFactorType.HISTORICAL_VOLATILITY, QuantFactorType.ATR):
        dsl = _dsl(factors=[_factor(factor_type=ft, lookback=14)])
        spec = _ADAPTER.to_strategy_spec(dsl)
        from src.strategies.spec_validator import StrategySpecValidator
        result = StrategySpecValidator().validate(spec)
        assert result.is_valid, f"{ft.value}: {result.errors}"


# ---------------------------------------------------------------------------
# Multiple factors → supported (Phase 18A)
# ---------------------------------------------------------------------------


def test_two_factors_different_types_converts():
    dsl = _dsl(factors=[
        _factor(factor_type=QuantFactorType.MOMENTUM, lookback=252),
        _factor(name="f2", factor_type=QuantFactorType.RETURN_LOOKBACK, lookback=63),
    ])
    spec = _ADAPTER.to_strategy_spec(dsl)
    assert spec is not None


def test_two_factors_same_type_different_lookbacks_converts():
    dsl = _dsl(factors=[
        _factor(factor_type=QuantFactorType.MOMENTUM, lookback=252),
        _factor(name="f2", factor_type=QuantFactorType.MOMENTUM, lookback=63),
    ])
    spec = _ADAPTER.to_strategy_spec(dsl)
    assert len(spec.signals) == 2


# ---------------------------------------------------------------------------
# Invalid DSL → ValueError
# ---------------------------------------------------------------------------


def test_invalid_dsl_raises_value_error():
    import pytest
    dsl = _dsl(name="")  # empty name is invalid
    with pytest.raises(ValueError):
        _ADAPTER.to_strategy_spec(dsl)


def test_invalid_dsl_error_message_contains_errors():
    import pytest
    dsl = _dsl(name="")
    with pytest.raises(ValueError, match=r"(?i)name"):
        _ADAPTER.to_strategy_spec(dsl)


def test_invalid_dsl_multi_symbol_raises():
    import pytest
    dsl = _dsl(universe=["SPY", "QQQ"])  # v1 only allows single symbol
    with pytest.raises(ValueError):
        _ADAPTER.to_strategy_spec(dsl)


# ---------------------------------------------------------------------------
# Field mapping
# ---------------------------------------------------------------------------


def test_name_propagated():
    dsl = _dsl(name="my-momentum-strategy")
    spec = _ADAPTER.to_strategy_spec(dsl)
    assert spec.name == "my-momentum-strategy"


def test_description_propagated():
    dsl = _dsl(description="A detailed description of the strategy.")
    spec = _ADAPTER.to_strategy_spec(dsl)
    assert spec.description == "A detailed description of the strategy."


def test_universe_propagated():
    dsl = _dsl(universe=["AAPL"])
    spec = _ADAPTER.to_strategy_spec(dsl)
    assert spec.universe == ["AAPL"]


def test_max_position_pct_propagated():
    dsl = _dsl(max_position_pct=0.25)
    spec = _ADAPTER.to_strategy_spec(dsl)
    assert spec.max_position_pct == 0.25


def test_rebalance_frequency_propagated():
    dsl = _dsl(rebalance_frequency="daily")
    spec = _ADAPTER.to_strategy_spec(dsl)
    assert spec.rebalance_frequency == "daily"


def test_benchmark_propagated_when_set():
    dsl = _dsl(benchmark="QQQ")
    spec = _ADAPTER.to_strategy_spec(dsl)
    assert spec.benchmark == "QQQ"


def test_benchmark_defaults_to_spy_when_none():
    dsl = _dsl(benchmark=None)
    spec = _ADAPTER.to_strategy_spec(dsl)
    assert spec.benchmark == "SPY"


def test_signal_description_is_factor_name():
    dsl = _dsl(factors=[_factor(name="12m-momentum", factor_type=QuantFactorType.MOMENTUM, lookback=252)])
    spec = _ADAPTER.to_strategy_spec(dsl)
    assert spec.signals[0].description == "12m-momentum"


def test_position_sizing_includes_percentage():
    dsl = _dsl(max_position_pct=0.10)
    spec = _ADAPTER.to_strategy_spec(dsl)
    assert "10%" in spec.position_sizing


def test_hypothesis_id_is_uuid():
    dsl = _dsl()
    spec = _ADAPTER.to_strategy_spec(dsl)
    parsed = uuid.UUID(spec.hypothesis_id)
    assert str(parsed) == spec.hypothesis_id


def test_hypothesis_id_unique_per_call():
    dsl = _dsl()
    spec1 = _ADAPTER.to_strategy_spec(dsl)
    spec2 = _ADAPTER.to_strategy_spec(dsl)
    assert spec1.hypothesis_id != spec2.hypothesis_id


def test_exactly_one_signal_produced():
    dsl = _dsl()
    spec = _ADAPTER.to_strategy_spec(dsl)
    assert len(spec.signals) == 1


# ---------------------------------------------------------------------------
# Default dates
# ---------------------------------------------------------------------------


def test_in_sample_start_default():
    spec = _ADAPTER.to_strategy_spec(_dsl())
    assert spec.in_sample_start == date(2015, 1, 5)


def test_in_sample_end_default():
    spec = _ADAPTER.to_strategy_spec(_dsl())
    assert spec.in_sample_end == date(2020, 12, 31)


def test_out_of_sample_start_default():
    spec = _ADAPTER.to_strategy_spec(_dsl())
    assert spec.out_of_sample_start == date(2021, 1, 1)


def test_out_of_sample_end_default():
    spec = _ADAPTER.to_strategy_spec(_dsl())
    assert spec.out_of_sample_end == date(2023, 12, 31)


# ---------------------------------------------------------------------------
# StrategySpecValidator pass
# ---------------------------------------------------------------------------


def test_momentum_spec_passes_structural_validation():
    dsl = _dsl(factors=[_factor(factor_type=QuantFactorType.MOMENTUM, lookback=252)])
    spec = _ADAPTER.to_strategy_spec(dsl)
    result = StrategySpecValidator().validate(spec)
    assert result.is_valid, result.errors


def test_return_lookback_spec_passes_structural_validation():
    dsl = _dsl(factors=[_factor(factor_type=QuantFactorType.RETURN_LOOKBACK, lookback=63)])
    spec = _ADAPTER.to_strategy_spec(dsl)
    result = StrategySpecValidator().validate(spec)
    assert result.is_valid, result.errors


def test_sma_distance_spec_passes_structural_validation():
    dsl = _dsl(factors=[_factor(factor_type=QuantFactorType.SMA_DISTANCE, lookback=50)])
    spec = _ADAPTER.to_strategy_spec(dsl)
    result = StrategySpecValidator().validate(spec)
    assert result.is_valid, result.errors


# ---------------------------------------------------------------------------
# Lookback in entry/exit rules text
# ---------------------------------------------------------------------------


def test_momentum_entry_rules_mentions_lookback():
    dsl = _dsl(factors=[_factor(factor_type=QuantFactorType.MOMENTUM, lookback=252)])
    spec = _ADAPTER.to_strategy_spec(dsl)
    assert "252" in spec.entry_rules


def test_sma_distance_entry_rules_mentions_lookback():
    dsl = _dsl(factors=[_factor(factor_type=QuantFactorType.SMA_DISTANCE, lookback=200)])
    spec = _ADAPTER.to_strategy_spec(dsl)
    assert "200" in spec.entry_rules


def test_universe_list_is_copy():
    original = ["SPY"]
    dsl = _dsl(universe=original)
    spec = _ADAPTER.to_strategy_spec(dsl)
    original.append("QQQ")
    assert spec.universe == ["SPY"]
