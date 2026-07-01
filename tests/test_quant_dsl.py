"""Tests for src/quant/dsl.py — Quant Strategy DSL v1.

Coverage:
  - QuantFactorType enum values and serialization
  - QuantFactor construction, to_dict, from_dict round-trip
  - QuantStrategyDSL construction, to_dict, from_dict round-trip
  - QuantStrategyDSLValidator: valid path and every validation rule
  - Mutable defaults not shared between instances
  - Deterministic serialization
"""

from __future__ import annotations

import json

from src.quant.dsl import (
    QuantFactor,
    QuantFactorType,
    QuantStrategyDSL,
    QuantStrategyDSLValidationResult,
    QuantStrategyDSLValidator,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _factor(
    *,
    name: str = "momentum_factor",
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


def _strategy(
    *,
    name: str = "test-strategy-v1",
    description: str = "Test strategy.",
    universe: list[str] | None = None,
    factors: list[QuantFactor] | None = None,
    entry_threshold: float = 0.5,
    exit_threshold: float = 0.0,
    max_position_pct: float = 1.0,
    rebalance_frequency: str = "daily",
    holding_period_days: int | None = None,
    benchmark: str | None = "SPY",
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


def _validate(strategy: QuantStrategyDSL) -> QuantStrategyDSLValidationResult:
    return QuantStrategyDSLValidator().validate(strategy)


# ---------------------------------------------------------------------------
# QuantFactorType — enum values and serialization
# ---------------------------------------------------------------------------


def test_factor_type_momentum_value():
    assert QuantFactorType.MOMENTUM.value == "momentum"


def test_factor_type_sma_distance_value():
    assert QuantFactorType.SMA_DISTANCE.value == "sma_distance"


def test_factor_type_volatility_value():
    assert QuantFactorType.VOLATILITY.value == "volatility"


def test_factor_type_return_lookback_value():
    assert QuantFactorType.RETURN_LOOKBACK.value == "return_lookback"


def test_factor_type_is_string_enum():
    assert isinstance(QuantFactorType.MOMENTUM, str)
    assert QuantFactorType.MOMENTUM == "momentum"


def test_factor_type_round_trip_from_value():
    for ft in QuantFactorType:
        assert QuantFactorType(ft.value) is ft


def test_factor_type_includes_original_four():
    members = {ft.value for ft in QuantFactorType}
    assert {"momentum", "sma_distance", "volatility", "return_lookback"}.issubset(members)


def test_factor_type_includes_phase18b_types():
    members = {ft.value for ft in QuantFactorType}
    assert {"rsi", "historical_volatility", "atr"}.issubset(members)


# ---------------------------------------------------------------------------
# QuantFactor — construction
# ---------------------------------------------------------------------------


def test_quant_factor_stores_name():
    f = _factor(name="my_factor")
    assert f.name == "my_factor"


def test_quant_factor_stores_factor_type():
    f = _factor(factor_type=QuantFactorType.VOLATILITY)
    assert f.factor_type is QuantFactorType.VOLATILITY


def test_quant_factor_stores_lookback():
    f = _factor(lookback=63)
    assert f.lookback == 63


def test_quant_factor_stores_weight():
    f = _factor(weight=0.6)
    assert f.weight == 0.6


def test_quant_factor_stores_direction():
    f = _factor(direction="negative")
    assert f.direction == "negative"


# ---------------------------------------------------------------------------
# QuantFactor — to_dict
# ---------------------------------------------------------------------------


def test_quant_factor_to_dict_name():
    assert _factor(name="f1").to_dict()["name"] == "f1"


def test_quant_factor_to_dict_factor_type_is_string():
    d = _factor(factor_type=QuantFactorType.SMA_DISTANCE).to_dict()
    assert d["factor_type"] == "sma_distance"
    assert isinstance(d["factor_type"], str)


def test_quant_factor_to_dict_lookback():
    assert _factor(lookback=21).to_dict()["lookback"] == 21


def test_quant_factor_to_dict_weight():
    assert _factor(weight=-0.5).to_dict()["weight"] == -0.5


def test_quant_factor_to_dict_direction():
    assert _factor(direction="negative").to_dict()["direction"] == "negative"


def test_quant_factor_to_dict_all_keys_present():
    keys = set(_factor().to_dict().keys())
    assert keys == {"name", "factor_type", "lookback", "weight", "direction", "condition"}


# ---------------------------------------------------------------------------
# QuantFactor — from_dict round-trip
# ---------------------------------------------------------------------------


def test_quant_factor_from_dict_round_trip_name():
    f = _factor(name="rtf")
    assert QuantFactor.from_dict(f.to_dict()).name == "rtf"


def test_quant_factor_from_dict_round_trip_factor_type():
    f = _factor(factor_type=QuantFactorType.RETURN_LOOKBACK)
    assert QuantFactor.from_dict(f.to_dict()).factor_type is QuantFactorType.RETURN_LOOKBACK


def test_quant_factor_from_dict_round_trip_lookback():
    f = _factor(lookback=126)
    assert QuantFactor.from_dict(f.to_dict()).lookback == 126


def test_quant_factor_from_dict_round_trip_weight():
    f = _factor(weight=0.75)
    assert QuantFactor.from_dict(f.to_dict()).weight == 0.75


def test_quant_factor_from_dict_round_trip_direction():
    f = _factor(direction="negative")
    assert QuantFactor.from_dict(f.to_dict()).direction == "negative"


# ---------------------------------------------------------------------------
# QuantStrategyDSL — construction
# ---------------------------------------------------------------------------


def test_strategy_stores_name():
    s = _strategy(name="my-strat")
    assert s.name == "my-strat"


def test_strategy_stores_description():
    s = _strategy(description="A test.")
    assert s.description == "A test."


def test_strategy_stores_universe():
    s = _strategy(universe=["QQQ"])
    assert s.universe == ["QQQ"]


def test_strategy_stores_factors():
    f = _factor(name="f1")
    s = _strategy(factors=[f])
    assert len(s.factors) == 1
    assert s.factors[0].name == "f1"


def test_strategy_stores_entry_threshold():
    s = _strategy(entry_threshold=0.8)
    assert s.entry_threshold == 0.8


def test_strategy_stores_exit_threshold():
    s = _strategy(exit_threshold=-0.2)
    assert s.exit_threshold == -0.2


def test_strategy_stores_max_position_pct():
    s = _strategy(max_position_pct=0.5)
    assert s.max_position_pct == 0.5


def test_strategy_stores_rebalance_frequency():
    s = _strategy(rebalance_frequency="daily")
    assert s.rebalance_frequency == "daily"


def test_strategy_holding_period_none_by_default():
    s = _strategy()
    assert s.holding_period_days is None


def test_strategy_stores_holding_period():
    s = _strategy(holding_period_days=20)
    assert s.holding_period_days == 20


def test_strategy_stores_benchmark():
    s = _strategy(benchmark="SPY")
    assert s.benchmark == "SPY"


def test_strategy_benchmark_can_be_none():
    s = _strategy(benchmark=None)
    assert s.benchmark is None


# ---------------------------------------------------------------------------
# QuantStrategyDSL — to_dict
# ---------------------------------------------------------------------------


def test_strategy_to_dict_name():
    assert _strategy(name="s1").to_dict()["name"] == "s1"


def test_strategy_to_dict_universe_is_list():
    d = _strategy(universe=["SPY"]).to_dict()
    assert isinstance(d["universe"], list)
    assert d["universe"] == ["SPY"]


def test_strategy_to_dict_factors_are_dicts():
    d = _strategy().to_dict()
    assert isinstance(d["factors"], list)
    assert isinstance(d["factors"][0], dict)


def test_strategy_to_dict_holding_period_none():
    assert _strategy(holding_period_days=None).to_dict()["holding_period_days"] is None


def test_strategy_to_dict_holding_period_set():
    assert _strategy(holding_period_days=5).to_dict()["holding_period_days"] == 5


def test_strategy_to_dict_benchmark_none():
    assert _strategy(benchmark=None).to_dict()["benchmark"] is None


def test_strategy_to_dict_all_keys_present():
    keys = set(_strategy().to_dict().keys())
    expected = {
        "name", "description", "universe", "factors",
        "entry_threshold", "exit_threshold", "max_position_pct",
        "rebalance_frequency", "holding_period_days", "benchmark",
    }
    assert keys == expected


# ---------------------------------------------------------------------------
# QuantStrategyDSL — from_dict round-trip
# ---------------------------------------------------------------------------


def test_strategy_from_dict_round_trip_name():
    s = _strategy(name="rt-strat")
    assert QuantStrategyDSL.from_dict(s.to_dict()).name == "rt-strat"


def test_strategy_from_dict_round_trip_universe():
    s = _strategy(universe=["IWM"])
    assert QuantStrategyDSL.from_dict(s.to_dict()).universe == ["IWM"]


def test_strategy_from_dict_round_trip_factor_type():
    s = _strategy(factors=[_factor(factor_type=QuantFactorType.VOLATILITY)])
    restored = QuantStrategyDSL.from_dict(s.to_dict())
    assert restored.factors[0].factor_type is QuantFactorType.VOLATILITY


def test_strategy_from_dict_round_trip_entry_threshold():
    s = _strategy(entry_threshold=0.7)
    assert QuantStrategyDSL.from_dict(s.to_dict()).entry_threshold == 0.7


def test_strategy_from_dict_round_trip_exit_threshold():
    s = _strategy(exit_threshold=-0.1)
    assert QuantStrategyDSL.from_dict(s.to_dict()).exit_threshold == -0.1


def test_strategy_from_dict_round_trip_max_position_pct():
    s = _strategy(max_position_pct=0.25)
    assert QuantStrategyDSL.from_dict(s.to_dict()).max_position_pct == 0.25


def test_strategy_from_dict_round_trip_holding_period_none():
    s = _strategy(holding_period_days=None)
    assert QuantStrategyDSL.from_dict(s.to_dict()).holding_period_days is None


def test_strategy_from_dict_round_trip_holding_period_set():
    s = _strategy(holding_period_days=10)
    assert QuantStrategyDSL.from_dict(s.to_dict()).holding_period_days == 10


def test_strategy_from_dict_round_trip_benchmark_none():
    s = _strategy(benchmark=None)
    assert QuantStrategyDSL.from_dict(s.to_dict()).benchmark is None


def test_strategy_from_dict_round_trip_benchmark_set():
    s = _strategy(benchmark="QQQ")
    assert QuantStrategyDSL.from_dict(s.to_dict()).benchmark == "QQQ"


def test_strategy_from_dict_round_trip_multiple_factors():
    f1 = _factor(name="f1", lookback=63)
    f2 = _factor(name="f2", lookback=252, factor_type=QuantFactorType.SMA_DISTANCE)
    s = _strategy(factors=[f1, f2])
    restored = QuantStrategyDSL.from_dict(s.to_dict())
    assert len(restored.factors) == 2
    assert restored.factors[0].name == "f1"
    assert restored.factors[1].name == "f2"


# ---------------------------------------------------------------------------
# QuantStrategyDSLValidator — valid path
# ---------------------------------------------------------------------------


def test_valid_strategy_is_valid():
    result = _validate(_strategy())
    assert result.valid is True


def test_valid_strategy_no_errors():
    result = _validate(_strategy())
    assert result.errors == []


def test_valid_strategy_with_holding_period():
    result = _validate(_strategy(holding_period_days=21))
    assert result.valid is True


def test_valid_strategy_without_benchmark():
    result = _validate(_strategy(benchmark=None))
    assert result.valid is True


def test_valid_strategy_multiple_factors():
    factors = [
        _factor(name="mom", lookback=252),
        _factor(name="vol", factor_type=QuantFactorType.VOLATILITY, lookback=63, direction="negative"),
    ]
    result = _validate(_strategy(factors=factors))
    assert result.valid is True


def test_valid_strategy_max_position_pct_one():
    result = _validate(_strategy(max_position_pct=1.0))
    assert result.valid is True


def test_valid_strategy_max_position_pct_small():
    result = _validate(_strategy(max_position_pct=0.01))
    assert result.valid is True


def test_valid_strategy_negative_thresholds():
    result = _validate(_strategy(entry_threshold=-0.1, exit_threshold=-0.5))
    assert result.valid is True


# ---------------------------------------------------------------------------
# Validator — invalid: name
# ---------------------------------------------------------------------------


def test_empty_name_is_invalid():
    result = _validate(_strategy(name=""))
    assert result.valid is False


def test_empty_name_has_name_error():
    result = _validate(_strategy(name=""))
    assert any("name" in e for e in result.errors)


def test_whitespace_name_is_invalid():
    result = _validate(_strategy(name="   "))
    assert result.valid is False


# ---------------------------------------------------------------------------
# Validator — invalid: universe
# ---------------------------------------------------------------------------


def test_empty_universe_is_invalid():
    result = _validate(_strategy(universe=[]))
    assert result.valid is False


def test_empty_universe_has_universe_error():
    result = _validate(_strategy(universe=[]))
    assert any("universe" in e for e in result.errors)


def test_multi_symbol_universe_is_invalid():
    result = _validate(_strategy(universe=["SPY", "QQQ"]))
    assert result.valid is False


def test_multi_symbol_universe_has_error():
    result = _validate(_strategy(universe=["SPY", "QQQ", "IWM"]))
    assert any("single-symbol" in e or "3" in e for e in result.errors)


# ---------------------------------------------------------------------------
# Validator — invalid: factors
# ---------------------------------------------------------------------------


def test_no_factors_is_invalid():
    result = _validate(_strategy(factors=[]))
    assert result.valid is False


def test_no_factors_has_error():
    result = _validate(_strategy(factors=[]))
    assert any("factor" in e for e in result.errors)


def test_zero_lookback_is_invalid():
    result = _validate(_strategy(factors=[_factor(lookback=0)]))
    assert result.valid is False


def test_zero_lookback_error_mentions_lookback():
    result = _validate(_strategy(factors=[_factor(lookback=0)]))
    assert any("lookback" in e for e in result.errors)


def test_negative_lookback_is_invalid():
    result = _validate(_strategy(factors=[_factor(lookback=-5)]))
    assert result.valid is False


def test_zero_weight_is_invalid():
    result = _validate(_strategy(factors=[_factor(weight=0.0)]))
    assert result.valid is False


def test_zero_weight_error_mentions_weight():
    result = _validate(_strategy(factors=[_factor(weight=0.0)]))
    assert any("weight" in e for e in result.errors)


def test_invalid_direction_is_invalid():
    result = _validate(_strategy(factors=[_factor(direction="neutral")]))
    assert result.valid is False


def test_invalid_direction_error_mentions_direction():
    result = _validate(_strategy(factors=[_factor(direction="neutral")]))
    assert any("direction" in e for e in result.errors)


def test_invalid_direction_empty_string():
    result = _validate(_strategy(factors=[_factor(direction="")]))
    assert result.valid is False


def test_multiple_factor_errors_reported():
    bad = [_factor(lookback=0), _factor(weight=0.0)]
    result = _validate(_strategy(factors=bad))
    assert len(result.errors) >= 2


# ---------------------------------------------------------------------------
# Validator — invalid: thresholds
# ---------------------------------------------------------------------------


def test_equal_thresholds_is_invalid():
    result = _validate(_strategy(entry_threshold=0.5, exit_threshold=0.5))
    assert result.valid is False


def test_equal_thresholds_error():
    result = _validate(_strategy(entry_threshold=0.0, exit_threshold=0.0))
    assert any("entry_threshold" in e for e in result.errors)


def test_entry_below_exit_is_invalid():
    result = _validate(_strategy(entry_threshold=0.0, exit_threshold=0.5))
    assert result.valid is False


def test_entry_below_exit_error_mentions_threshold():
    result = _validate(_strategy(entry_threshold=0.1, exit_threshold=0.9))
    assert any("entry_threshold" in e for e in result.errors)


# ---------------------------------------------------------------------------
# Validator — invalid: max_position_pct
# ---------------------------------------------------------------------------


def test_zero_position_pct_is_invalid():
    result = _validate(_strategy(max_position_pct=0.0))
    assert result.valid is False


def test_zero_position_pct_error():
    result = _validate(_strategy(max_position_pct=0.0))
    assert any("max_position_pct" in e for e in result.errors)


def test_negative_position_pct_is_invalid():
    result = _validate(_strategy(max_position_pct=-0.1))
    assert result.valid is False


def test_over_one_position_pct_is_invalid():
    result = _validate(_strategy(max_position_pct=1.1))
    assert result.valid is False


def test_over_one_position_pct_error():
    result = _validate(_strategy(max_position_pct=2.0))
    assert any("max_position_pct" in e for e in result.errors)


# ---------------------------------------------------------------------------
# Validator — invalid: rebalance_frequency
# ---------------------------------------------------------------------------


def test_invalid_rebalance_frequency_is_invalid():
    result = _validate(_strategy(rebalance_frequency="monthly"))
    assert result.valid is False


def test_invalid_rebalance_frequency_error():
    result = _validate(_strategy(rebalance_frequency="weekly"))
    assert any("rebalance_frequency" in e for e in result.errors)


def test_rebalance_frequency_case_sensitive():
    result = _validate(_strategy(rebalance_frequency="Daily"))
    assert result.valid is False


def test_empty_rebalance_frequency_is_invalid():
    result = _validate(_strategy(rebalance_frequency=""))
    assert result.valid is False


# ---------------------------------------------------------------------------
# Validator — invalid: holding_period_days
# ---------------------------------------------------------------------------


def test_zero_holding_period_is_invalid():
    result = _validate(_strategy(holding_period_days=0))
    assert result.valid is False


def test_zero_holding_period_error():
    result = _validate(_strategy(holding_period_days=0))
    assert any("holding_period_days" in e for e in result.errors)


def test_negative_holding_period_is_invalid():
    result = _validate(_strategy(holding_period_days=-1))
    assert result.valid is False


def test_none_holding_period_is_valid():
    result = _validate(_strategy(holding_period_days=None))
    assert result.valid is True


# ---------------------------------------------------------------------------
# Mutable defaults not shared
# ---------------------------------------------------------------------------


def test_universe_lists_are_independent():
    s1 = _strategy(universe=["SPY"])
    s2 = _strategy(universe=["QQQ"])
    assert s1.universe is not s2.universe
    assert s1.universe != s2.universe


def test_factors_lists_are_independent():
    f1 = _factor(name="f1")
    f2 = _factor(name="f2")
    s1 = _strategy(factors=[f1])
    s2 = _strategy(factors=[f2])
    assert s1.factors is not s2.factors


def test_to_dict_universe_is_copy():
    s = _strategy(universe=["SPY"])
    d = s.to_dict()
    d["universe"].append("QQQ")
    assert s.universe == ["SPY"]


def test_to_dict_factors_is_copy():
    s = _strategy()
    d = s.to_dict()
    d["factors"].clear()
    assert len(s.factors) == 1


def test_from_dict_creates_independent_lists():
    s = _strategy(universe=["SPY"])
    d = s.to_dict()
    r = QuantStrategyDSL.from_dict(d)
    r.universe.append("QQQ")
    assert s.universe == ["SPY"]


# ---------------------------------------------------------------------------
# Deterministic serialization
# ---------------------------------------------------------------------------


def test_to_dict_is_deterministic():
    s = _strategy()
    assert s.to_dict() == s.to_dict()


def test_to_dict_is_json_serializable():
    s = _strategy()
    dumped = json.dumps(s.to_dict())
    assert isinstance(dumped, str)


def test_to_dict_json_round_trip():
    s = _strategy(
        factors=[
            _factor(name="f1", factor_type=QuantFactorType.MOMENTUM, lookback=252),
            _factor(name="f2", factor_type=QuantFactorType.SMA_DISTANCE, lookback=50, weight=0.5),
        ],
        entry_threshold=0.6,
        exit_threshold=0.1,
        holding_period_days=5,
        benchmark="SPY",
    )
    restored = QuantStrategyDSL.from_dict(json.loads(json.dumps(s.to_dict())))
    assert restored.name == s.name
    assert restored.entry_threshold == s.entry_threshold
    assert restored.exit_threshold == s.exit_threshold
    assert restored.holding_period_days == s.holding_period_days
    assert restored.factors[0].factor_type is QuantFactorType.MOMENTUM
    assert restored.factors[1].factor_type is QuantFactorType.SMA_DISTANCE


def test_two_equal_strategies_produce_same_dict():
    s1 = _strategy()
    s2 = _strategy()
    assert s1.to_dict() == s2.to_dict()


# ---------------------------------------------------------------------------
# QuantStrategyDSLValidationResult — to_dict
# ---------------------------------------------------------------------------


def test_validation_result_to_dict_valid_true():
    r = QuantStrategyDSLValidationResult(valid=True, errors=[])
    assert r.to_dict()["valid"] is True


def test_validation_result_to_dict_errors_empty():
    r = QuantStrategyDSLValidationResult(valid=True, errors=[])
    assert r.to_dict()["errors"] == []


def test_validation_result_to_dict_errors_list():
    r = QuantStrategyDSLValidationResult(valid=False, errors=["oops"])
    assert r.to_dict()["errors"] == ["oops"]


def test_validation_result_default_errors_is_empty_list():
    r = QuantStrategyDSLValidationResult(valid=True)
    assert r.errors == []


def test_validation_result_errors_not_shared():
    r1 = QuantStrategyDSLValidationResult(valid=True)
    r2 = QuantStrategyDSLValidationResult(valid=True)
    r1.errors.append("x")
    assert r2.errors == []


# ---------------------------------------------------------------------------
# Public API via __init__.py
# ---------------------------------------------------------------------------


def test_imports_from_package():
    from src.quant import QuantFactorType, QuantStrategyDSLValidator
    assert QuantFactorType.MOMENTUM.value == "momentum"
    assert callable(QuantStrategyDSLValidator().validate)
