"""Tests for Alpha Model DSL v1 (Phase 12A).

Coverage:
  • AlphaFactorType enum values (all 7).
  • AlphaFactor to_dict / from_dict round-trip and field defaults.
  • AlphaModel to_dict / from_dict round-trip.
  • AlphaModelValidationResult to_dict / from_dict.
  • AlphaModelValidator errors: name, factors, per-factor fields,
    score_method, entry/exit thresholds.
  • AlphaModelValidator warnings: weight sum, too many factors,
    unsupported execution types.
  • Mutable default isolation.
  • Deterministic JSON serialization.
  • Package-level imports.
"""

from __future__ import annotations

import json

from src.alpha.model import (
    AlphaFactor,
    AlphaFactorType,
    AlphaModel,
    AlphaModelValidationResult,
    AlphaModelValidator,
    alpha_model_to_json,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _factor(
    *,
    name: str = "test-factor",
    factor_type: AlphaFactorType = AlphaFactorType.MOMENTUM,
    lookback: int = 252,
    weight: float = 1.0,
    direction: str = "positive",
    parameters: dict | None = None,
) -> AlphaFactor:
    return AlphaFactor(
        name=name,
        factor_type=factor_type,
        lookback=lookback,
        weight=weight,
        direction=direction,
        parameters=parameters if parameters is not None else {},
    )


def _model(
    *,
    name: str = "test-alpha-model",
    description: str = "A test alpha model.",
    factors: list[AlphaFactor] | None = None,
    score_method: str = "weighted_sum",
    entry_threshold: float = 0.5,
    exit_threshold: float = 0.0,
) -> AlphaModel:
    return AlphaModel(
        name=name,
        description=description,
        factors=factors if factors is not None else [_factor()],
        score_method=score_method,
        entry_threshold=entry_threshold,
        exit_threshold=exit_threshold,
    )


_VALIDATOR = AlphaModelValidator()


# ---------------------------------------------------------------------------
# AlphaFactorType enum values
# ---------------------------------------------------------------------------


def test_enum_momentum_value():
    assert AlphaFactorType.MOMENTUM.value == "momentum"


def test_enum_return_lookback_value():
    assert AlphaFactorType.RETURN_LOOKBACK.value == "return_lookback"


def test_enum_sma_distance_value():
    assert AlphaFactorType.SMA_DISTANCE.value == "sma_distance"


def test_enum_volatility_value():
    assert AlphaFactorType.VOLATILITY.value == "volatility"


def test_enum_mean_reversion_value():
    assert AlphaFactorType.MEAN_REVERSION.value == "mean_reversion"


def test_enum_rsi_value():
    assert AlphaFactorType.RSI.value == "rsi"


def test_enum_volume_surprise_value():
    assert AlphaFactorType.VOLUME_SURPRISE.value == "volume_surprise"


def test_enum_historical_volatility_value():
    assert AlphaFactorType.HISTORICAL_VOLATILITY.value == "historical_volatility"


def test_enum_atr_value():
    assert AlphaFactorType.ATR.value == "atr"


def test_enum_is_str_subclass():
    assert isinstance(AlphaFactorType.MOMENTUM, str)


def test_enum_from_string():
    assert AlphaFactorType("rsi") is AlphaFactorType.RSI


def test_enum_historical_volatility_from_string():
    assert AlphaFactorType("historical_volatility") is AlphaFactorType.HISTORICAL_VOLATILITY


def test_enum_atr_from_string():
    assert AlphaFactorType("atr") is AlphaFactorType.ATR


# ---------------------------------------------------------------------------
# AlphaFactor — to_dict / from_dict
# ---------------------------------------------------------------------------


def test_alpha_factor_to_dict_has_name():
    d = _factor(name="my-factor").to_dict()
    assert d["name"] == "my-factor"


def test_alpha_factor_to_dict_has_factor_type_as_string():
    d = _factor(factor_type=AlphaFactorType.RSI).to_dict()
    assert d["factor_type"] == "rsi"


def test_alpha_factor_to_dict_has_lookback():
    d = _factor(lookback=63).to_dict()
    assert d["lookback"] == 63


def test_alpha_factor_to_dict_has_weight():
    d = _factor(weight=0.4).to_dict()
    assert d["weight"] == 0.4


def test_alpha_factor_to_dict_has_direction():
    d = _factor(direction="negative").to_dict()
    assert d["direction"] == "negative"


def test_alpha_factor_to_dict_has_parameters():
    d = _factor(parameters={"period": 14}).to_dict()
    assert d["parameters"] == {"period": 14}


def test_alpha_factor_to_dict_parameters_is_copy():
    params = {"a": 1}
    f = _factor(parameters=params)
    d = f.to_dict()
    d["parameters"]["b"] = 2
    assert "b" not in f.parameters


def test_alpha_factor_from_dict_round_trip():
    original = _factor(
        name="rsi-14",
        factor_type=AlphaFactorType.RSI,
        lookback=14,
        weight=0.5,
        direction="negative",
        parameters={"overbought": 70},
    )
    restored = AlphaFactor.from_dict(original.to_dict())
    assert restored.name == original.name
    assert restored.factor_type == original.factor_type
    assert restored.lookback == original.lookback
    assert restored.weight == original.weight
    assert restored.direction == original.direction
    assert restored.parameters == original.parameters


def test_alpha_factor_from_dict_parameters_defaults_to_empty():
    d = {
        "name": "f",
        "factor_type": "momentum",
        "lookback": 10,
        "weight": 1.0,
        "direction": "positive",
    }
    f = AlphaFactor.from_dict(d)
    assert f.parameters == {}


def test_alpha_factor_parameters_default_is_empty_dict():
    f = AlphaFactor(
        name="f",
        factor_type=AlphaFactorType.MOMENTUM,
        lookback=10,
        weight=1.0,
        direction="positive",
    )
    assert f.parameters == {}


# ---------------------------------------------------------------------------
# AlphaFactor — mutable default isolation
# ---------------------------------------------------------------------------


def test_alpha_factor_parameters_default_not_shared():
    f1 = AlphaFactor(
        name="f1",
        factor_type=AlphaFactorType.MOMENTUM,
        lookback=10,
        weight=1.0,
        direction="positive",
    )
    f2 = AlphaFactor(
        name="f2",
        factor_type=AlphaFactorType.MOMENTUM,
        lookback=20,
        weight=1.0,
        direction="positive",
    )
    f1.parameters["key"] = "value"
    assert "key" not in f2.parameters


# ---------------------------------------------------------------------------
# AlphaModel — to_dict / from_dict
# ---------------------------------------------------------------------------


def test_alpha_model_to_dict_has_name():
    d = _model(name="my-model").to_dict()
    assert d["name"] == "my-model"


def test_alpha_model_to_dict_has_description():
    d = _model(description="A description.").to_dict()
    assert d["description"] == "A description."


def test_alpha_model_to_dict_factors_is_list():
    d = _model().to_dict()
    assert isinstance(d["factors"], list)


def test_alpha_model_to_dict_factors_length_preserved():
    d = _model(factors=[_factor(), _factor(name="f2")]).to_dict()
    assert len(d["factors"]) == 2


def test_alpha_model_to_dict_has_score_method():
    d = _model(score_method="weighted_sum").to_dict()
    assert d["score_method"] == "weighted_sum"


def test_alpha_model_to_dict_has_entry_threshold():
    d = _model(entry_threshold=0.7).to_dict()
    assert d["entry_threshold"] == 0.7


def test_alpha_model_to_dict_has_exit_threshold():
    d = _model(exit_threshold=0.1).to_dict()
    assert d["exit_threshold"] == 0.1


def test_alpha_model_from_dict_round_trip():
    original = _model(
        name="round-trip-model",
        description="Testing serialization.",
        factors=[
            _factor(name="f1", factor_type=AlphaFactorType.SMA_DISTANCE, lookback=50),
            _factor(name="f2", factor_type=AlphaFactorType.MOMENTUM, lookback=252, weight=-0.5),
        ],
        score_method="weighted_sum",
        entry_threshold=0.6,
        exit_threshold=0.1,
    )
    restored = AlphaModel.from_dict(original.to_dict())
    assert restored.name == original.name
    assert restored.description == original.description
    assert len(restored.factors) == len(original.factors)
    assert restored.factors[0].name == original.factors[0].name
    assert restored.score_method == original.score_method
    assert restored.entry_threshold == original.entry_threshold
    assert restored.exit_threshold == original.exit_threshold


def test_alpha_model_from_dict_description_defaults_empty():
    d = {
        "name": "m",
        "factors": [{"name": "f", "factor_type": "momentum", "lookback": 10, "weight": 1.0, "direction": "positive"}],
        "score_method": "weighted_sum",
        "entry_threshold": 0.5,
        "exit_threshold": 0.0,
    }
    m = AlphaModel.from_dict(d)
    assert m.description == ""


# ---------------------------------------------------------------------------
# AlphaModel — mutable default isolation
# ---------------------------------------------------------------------------


def test_alpha_model_to_dict_factors_is_independent_of_source():
    # to_dict() must return a fresh list, not a reference to self.factors.
    m = _model(factors=[_factor()])
    d = m.to_dict()
    m.factors.append(_factor(name="extra"))
    assert len(d["factors"]) == 1


def test_alpha_model_to_dict_factors_is_copy():
    m = _model()
    d = m.to_dict()
    d["factors"].append({"name": "injected"})
    assert len(m.factors) == 1


# ---------------------------------------------------------------------------
# AlphaModelValidationResult — to_dict / from_dict
# ---------------------------------------------------------------------------


def test_validation_result_to_dict_has_valid():
    r = AlphaModelValidationResult(valid=True)
    assert r.to_dict()["valid"] is True


def test_validation_result_to_dict_has_errors():
    r = AlphaModelValidationResult(valid=False, errors=["err1"])
    assert r.to_dict()["errors"] == ["err1"]


def test_validation_result_to_dict_has_warnings():
    r = AlphaModelValidationResult(valid=True, warnings=["warn1"])
    assert r.to_dict()["warnings"] == ["warn1"]


def test_validation_result_from_dict_round_trip():
    original = AlphaModelValidationResult(
        valid=False, errors=["e1", "e2"], warnings=["w1"]
    )
    restored = AlphaModelValidationResult.from_dict(original.to_dict())
    assert restored.valid == original.valid
    assert restored.errors == original.errors
    assert restored.warnings == original.warnings


def test_validation_result_errors_default_not_shared():
    r1 = AlphaModelValidationResult(valid=True)
    r2 = AlphaModelValidationResult(valid=True)
    r1.errors.append("x")
    assert r2.errors == []


def test_validation_result_warnings_default_not_shared():
    r1 = AlphaModelValidationResult(valid=True)
    r2 = AlphaModelValidationResult(valid=True)
    r1.warnings.append("x")
    assert r2.warnings == []


# ---------------------------------------------------------------------------
# AlphaModelValidator — valid model
# ---------------------------------------------------------------------------


def test_valid_model_is_valid():
    result = _VALIDATOR.validate(_model())
    assert result.valid


def test_valid_model_has_no_errors():
    result = _VALIDATOR.validate(_model())
    assert result.errors == []


def test_valid_model_with_normalised_weights_no_weight_warning():
    m = _model(factors=[
        _factor(name="f1", weight=0.6),
        _factor(name="f2", weight=0.4),
    ])
    result = _VALIDATOR.validate(m)
    assert not any("weight" in w.lower() for w in result.warnings)


def test_valid_model_with_exactly_five_factors_no_count_warning():
    factors = [_factor(name=f"f{i}") for i in range(5)]
    # rebalance weights so abs sum ≈ 1
    for f in factors:
        f.weight = 0.2
    m = _model(factors=factors)
    result = _VALIDATOR.validate(m)
    assert not any("factor" in w.lower() and "v1" in w.lower() for w in result.warnings)


# ---------------------------------------------------------------------------
# AlphaModelValidator — errors: name
# ---------------------------------------------------------------------------


def test_empty_name_is_invalid():
    result = _VALIDATOR.validate(_model(name=""))
    assert not result.valid


def test_empty_name_error_message():
    result = _VALIDATOR.validate(_model(name=""))
    assert any("name" in e.lower() for e in result.errors)


def test_whitespace_only_name_is_invalid():
    result = _VALIDATOR.validate(_model(name="   "))
    assert not result.valid


# ---------------------------------------------------------------------------
# AlphaModelValidator — errors: factors
# ---------------------------------------------------------------------------


def test_no_factors_is_invalid():
    result = _VALIDATOR.validate(_model(factors=[]))
    assert not result.valid


def test_no_factors_error_message():
    result = _VALIDATOR.validate(_model(factors=[]))
    assert any("factor" in e.lower() for e in result.errors)


# ---------------------------------------------------------------------------
# AlphaModelValidator — errors: per-factor fields
# ---------------------------------------------------------------------------


def test_empty_factor_name_is_invalid():
    result = _VALIDATOR.validate(_model(factors=[_factor(name="")]))
    assert not result.valid


def test_empty_factor_name_error_message():
    result = _VALIDATOR.validate(_model(factors=[_factor(name="")]))
    assert any("name" in e.lower() for e in result.errors)


def test_zero_lookback_is_invalid():
    result = _VALIDATOR.validate(_model(factors=[_factor(lookback=0)]))
    assert not result.valid


def test_negative_lookback_is_invalid():
    result = _VALIDATOR.validate(_model(factors=[_factor(lookback=-5)]))
    assert not result.valid


def test_lookback_error_message_mentions_lookback():
    result = _VALIDATOR.validate(_model(factors=[_factor(lookback=0)]))
    assert any("lookback" in e.lower() for e in result.errors)


def test_zero_weight_is_invalid():
    result = _VALIDATOR.validate(_model(factors=[_factor(weight=0.0)]))
    assert not result.valid


def test_zero_weight_error_message():
    result = _VALIDATOR.validate(_model(factors=[_factor(weight=0)]))
    assert any("weight" in e.lower() for e in result.errors)


def test_invalid_direction_is_invalid():
    result = _VALIDATOR.validate(_model(factors=[_factor(direction="up")]))
    assert not result.valid


def test_invalid_direction_error_message():
    result = _VALIDATOR.validate(_model(factors=[_factor(direction="bullish")]))
    assert any("direction" in e.lower() for e in result.errors)


def test_multiple_factor_errors_accumulated():
    factors = [
        _factor(name="", lookback=0),  # two errors from one factor
    ]
    result = _VALIDATOR.validate(_model(factors=factors))
    assert len(result.errors) >= 2


# ---------------------------------------------------------------------------
# AlphaModelValidator — errors: score_method
# ---------------------------------------------------------------------------


def test_invalid_score_method_is_invalid():
    result = _VALIDATOR.validate(_model(score_method="mean"))
    assert not result.valid


def test_invalid_score_method_error_message():
    result = _VALIDATOR.validate(_model(score_method="geometric"))
    assert any("score_method" in e.lower() for e in result.errors)


# ---------------------------------------------------------------------------
# AlphaModelValidator — errors: thresholds
# ---------------------------------------------------------------------------


def test_entry_less_than_exit_is_invalid():
    result = _VALIDATOR.validate(_model(entry_threshold=0.0, exit_threshold=0.5))
    assert not result.valid


def test_entry_equal_exit_is_invalid():
    result = _VALIDATOR.validate(_model(entry_threshold=0.5, exit_threshold=0.5))
    assert not result.valid


def test_threshold_error_message_mentions_threshold():
    result = _VALIDATOR.validate(_model(entry_threshold=0.0, exit_threshold=0.5))
    assert any("threshold" in e.lower() for e in result.errors)


# ---------------------------------------------------------------------------
# AlphaModelValidator — warnings: weight sum
# ---------------------------------------------------------------------------


def test_weights_not_close_to_one_produces_warning():
    m = _model(factors=[_factor(weight=0.3)])  # abs sum = 0.3, far from 1.0
    result = _VALIDATOR.validate(m)
    assert any("weight" in w.lower() for w in result.warnings)


def test_weights_not_close_to_one_model_is_still_valid():
    m = _model(factors=[_factor(weight=0.3)])
    result = _VALIDATOR.validate(m)
    assert result.valid


def test_weights_summing_to_one_no_weight_warning():
    m = _model(factors=[_factor(weight=1.0)])
    result = _VALIDATOR.validate(m)
    assert not any("weight" in w.lower() for w in result.warnings)


def test_negative_weights_abs_sum_used():
    # Two factors with weights -0.5 and 0.5 → abs sum = 1.0 → no warning
    m = _model(factors=[
        _factor(name="f1", weight=-0.5),
        _factor(name="f2", weight=0.5),
    ])
    result = _VALIDATOR.validate(m)
    assert not any("weight" in w.lower() for w in result.warnings)


# ---------------------------------------------------------------------------
# AlphaModelValidator — warnings: too many factors
# ---------------------------------------------------------------------------


_SIX_FACTOR_LOOKBACKS = [20, 30, 50, 63, 100, 126]


def test_six_factors_produces_warning():
    factors = [
        _factor(name=f"f{i}", lookback=_SIX_FACTOR_LOOKBACKS[i], weight=1.0 / 6)
        for i in range(6)
    ]
    result = _VALIDATOR.validate(_model(factors=factors))
    assert any("v1" in w.lower() for w in result.warnings)


def test_six_factors_model_is_still_valid():
    factors = [
        _factor(name=f"f{i}", lookback=_SIX_FACTOR_LOOKBACKS[i], weight=1.0 / 6)
        for i in range(6)
    ]
    result = _VALIDATOR.validate(_model(factors=factors))
    assert result.valid


def test_five_factors_no_count_warning():
    factors = [_factor(name=f"f{i}", lookback=_SIX_FACTOR_LOOKBACKS[i], weight=0.2) for i in range(5)]
    result = _VALIDATOR.validate(_model(factors=factors))
    assert not any("v1" in w.lower() for w in result.warnings)


# ---------------------------------------------------------------------------
# AlphaModelValidator — warnings: unsupported execution types
# ---------------------------------------------------------------------------


def test_volatility_factor_produces_warning():
    m = _model(factors=[_factor(factor_type=AlphaFactorType.VOLATILITY)])
    result = _VALIDATOR.validate(m)
    assert any("execution" in w.lower() for w in result.warnings)


def test_mean_reversion_factor_produces_warning():
    m = _model(factors=[_factor(factor_type=AlphaFactorType.MEAN_REVERSION)])
    result = _VALIDATOR.validate(m)
    assert any("execution" in w.lower() for w in result.warnings)


def test_rsi_factor_produces_no_execution_warning():
    # RSI is now executable (Phase 18B) — no "not supported by execution engine" warning
    m = _model(factors=[_factor(factor_type=AlphaFactorType.RSI)])
    result = _VALIDATOR.validate(m)
    assert not any("execution" in w.lower() for w in result.warnings)


def test_volume_surprise_factor_produces_warning():
    m = _model(factors=[_factor(factor_type=AlphaFactorType.VOLUME_SURPRISE)])
    result = _VALIDATOR.validate(m)
    assert any("execution" in w.lower() for w in result.warnings)


def test_unsupported_type_model_is_still_valid():
    m = _model(factors=[_factor(factor_type=AlphaFactorType.RSI)])
    result = _VALIDATOR.validate(m)
    assert result.valid


def test_momentum_factor_no_execution_warning():
    m = _model(factors=[_factor(factor_type=AlphaFactorType.MOMENTUM)])
    result = _VALIDATOR.validate(m)
    assert not any("execution" in w.lower() for w in result.warnings)


def test_sma_distance_factor_no_execution_warning():
    m = _model(factors=[_factor(factor_type=AlphaFactorType.SMA_DISTANCE)])
    result = _VALIDATOR.validate(m)
    assert not any("execution" in w.lower() for w in result.warnings)


def test_return_lookback_factor_no_execution_warning():
    m = _model(factors=[_factor(factor_type=AlphaFactorType.RETURN_LOOKBACK)])
    result = _VALIDATOR.validate(m)
    assert not any("execution" in w.lower() for w in result.warnings)


# ---------------------------------------------------------------------------
# AlphaModelValidator — errors: duplicate factors (Phase 18A)
# ---------------------------------------------------------------------------


def test_duplicate_factor_same_type_and_lookback_is_error():
    m = _model(factors=[
        _factor(name="f1", factor_type=AlphaFactorType.MOMENTUM, lookback=252, weight=0.5),
        _factor(name="f2", factor_type=AlphaFactorType.MOMENTUM, lookback=252, weight=0.5),
    ])
    result = _VALIDATOR.validate(m)
    assert not result.valid


def test_duplicate_factor_error_mentions_duplicate():
    m = _model(factors=[
        _factor(name="f1", factor_type=AlphaFactorType.MOMENTUM, lookback=252, weight=0.5),
        _factor(name="f2", factor_type=AlphaFactorType.MOMENTUM, lookback=252, weight=0.5),
    ])
    result = _VALIDATOR.validate(m)
    assert any("duplicate" in e.lower() for e in result.errors)


def test_same_type_different_lookback_is_not_duplicate():
    m = _model(factors=[
        _factor(name="f1", factor_type=AlphaFactorType.MOMENTUM, lookback=126, weight=0.5),
        _factor(name="f2", factor_type=AlphaFactorType.MOMENTUM, lookback=252, weight=0.5),
    ])
    result = _VALIDATOR.validate(m)
    assert not any("duplicate" in e.lower() for e in result.errors)


def test_different_type_same_lookback_is_not_duplicate():
    m = _model(factors=[
        _factor(name="f1", factor_type=AlphaFactorType.MOMENTUM, lookback=252, weight=0.5),
        _factor(name="f2", factor_type=AlphaFactorType.SMA_DISTANCE, lookback=252, weight=0.5),
    ])
    result = _VALIDATOR.validate(m)
    assert not any("duplicate" in e.lower() for e in result.errors)


def test_three_factors_two_duplicates_produces_error():
    m = _model(factors=[
        _factor(name="f1", factor_type=AlphaFactorType.MOMENTUM, lookback=252, weight=0.34),
        _factor(name="f2", factor_type=AlphaFactorType.SMA_DISTANCE, lookback=50, weight=0.33),
        _factor(name="f3", factor_type=AlphaFactorType.MOMENTUM, lookback=252, weight=0.33),
    ])
    result = _VALIDATOR.validate(m)
    assert not result.valid


def test_single_factor_no_duplicate_error():
    m = _model(factors=[_factor(factor_type=AlphaFactorType.MOMENTUM, lookback=252)])
    result = _VALIDATOR.validate(m)
    assert not any("duplicate" in e.lower() for e in result.errors)


def test_duplicate_factor_error_is_error_not_warning():
    m = _model(factors=[
        _factor(name="f1", factor_type=AlphaFactorType.MOMENTUM, lookback=252, weight=0.5),
        _factor(name="f2", factor_type=AlphaFactorType.MOMENTUM, lookback=252, weight=0.5),
    ])
    result = _VALIDATOR.validate(m)
    assert any("duplicate" in e.lower() for e in result.errors)
    assert not any("duplicate" in w.lower() for w in result.warnings)


# ---------------------------------------------------------------------------
# Deterministic JSON serialization
# ---------------------------------------------------------------------------


def test_alpha_model_to_json_is_deterministic():
    m = _model(
        factors=[
            _factor(name="f1", factor_type=AlphaFactorType.MOMENTUM),
            _factor(name="f2", factor_type=AlphaFactorType.SMA_DISTANCE, weight=0.3),
        ]
    )
    assert alpha_model_to_json(m) == alpha_model_to_json(m)


def test_alpha_model_to_json_is_valid_json():
    m = _model()
    parsed = json.loads(alpha_model_to_json(m))
    assert isinstance(parsed, dict)


def test_alpha_model_to_json_keys_are_sorted():
    m = _model()
    raw = alpha_model_to_json(m)
    parsed = json.loads(raw)
    keys = list(parsed.keys())
    assert keys == sorted(keys)


# ---------------------------------------------------------------------------
# AlphaModelValidator — Phase 18B new executable types
# ---------------------------------------------------------------------------


def test_historical_volatility_factor_produces_no_execution_warning():
    m = _model(factors=[_factor(factor_type=AlphaFactorType.HISTORICAL_VOLATILITY)])
    result = _VALIDATOR.validate(m)
    assert not any("execution" in w.lower() for w in result.warnings)


def test_atr_factor_produces_no_execution_warning():
    m = _model(factors=[_factor(factor_type=AlphaFactorType.ATR)])
    result = _VALIDATOR.validate(m)
    assert not any("execution" in w.lower() for w in result.warnings)


def test_historical_volatility_model_is_valid():
    m = _model(factors=[_factor(factor_type=AlphaFactorType.HISTORICAL_VOLATILITY)])
    result = _VALIDATOR.validate(m)
    assert result.valid


def test_atr_model_is_valid():
    m = _model(factors=[_factor(factor_type=AlphaFactorType.ATR)])
    result = _VALIDATOR.validate(m)
    assert result.valid


# ---------------------------------------------------------------------------
# AlphaModelValidator — RSI parameter validation (Phase 18B)
# ---------------------------------------------------------------------------


def test_rsi_valid_overbought_passes():
    m = _model(factors=[_factor(
        factor_type=AlphaFactorType.RSI,
        parameters={"overbought": 70, "oversold": 30},
    )])
    result = _VALIDATOR.validate(m)
    assert result.valid


def test_rsi_overbought_below_50_is_error():
    m = _model(factors=[_factor(
        factor_type=AlphaFactorType.RSI,
        parameters={"overbought": 40},
    )])
    result = _VALIDATOR.validate(m)
    assert not result.valid
    assert any("overbought" in e.lower() for e in result.errors)


def test_rsi_overbought_above_100_is_error():
    m = _model(factors=[_factor(
        factor_type=AlphaFactorType.RSI,
        parameters={"overbought": 105},
    )])
    result = _VALIDATOR.validate(m)
    assert not result.valid


def test_rsi_oversold_above_50_is_error():
    m = _model(factors=[_factor(
        factor_type=AlphaFactorType.RSI,
        parameters={"oversold": 60},
    )])
    result = _VALIDATOR.validate(m)
    assert not result.valid
    assert any("oversold" in e.lower() for e in result.errors)


def test_rsi_overbought_must_exceed_oversold():
    m = _model(factors=[_factor(
        factor_type=AlphaFactorType.RSI,
        parameters={"overbought": 55, "oversold": 55},
    )])
    result = _VALIDATOR.validate(m)
    assert not result.valid


def test_rsi_no_parameters_is_valid():
    m = _model(factors=[_factor(factor_type=AlphaFactorType.RSI, parameters={})])
    result = _VALIDATOR.validate(m)
    assert result.valid


# ---------------------------------------------------------------------------
# AlphaModelValidator — ATR parameter validation (Phase 18B)
# ---------------------------------------------------------------------------


def test_atr_valid_multiplier_passes():
    m = _model(factors=[_factor(
        factor_type=AlphaFactorType.ATR,
        parameters={"multiplier": 2.0},
    )])
    result = _VALIDATOR.validate(m)
    assert result.valid


def test_atr_zero_multiplier_is_error():
    m = _model(factors=[_factor(
        factor_type=AlphaFactorType.ATR,
        parameters={"multiplier": 0},
    )])
    result = _VALIDATOR.validate(m)
    assert not result.valid
    assert any("multiplier" in e.lower() for e in result.errors)


def test_atr_negative_multiplier_is_error():
    m = _model(factors=[_factor(
        factor_type=AlphaFactorType.ATR,
        parameters={"multiplier": -1.5},
    )])
    result = _VALIDATOR.validate(m)
    assert not result.valid


def test_atr_no_parameters_is_valid():
    m = _model(factors=[_factor(factor_type=AlphaFactorType.ATR, parameters={})])
    result = _VALIDATOR.validate(m)
    assert result.valid


# ---------------------------------------------------------------------------
# Package-level imports
# ---------------------------------------------------------------------------


def test_all_names_importable_from_package():
    from src.alpha import (  # noqa: F401
        AlphaFactor,
        AlphaFactorType,
        AlphaModel,
        AlphaModelValidationResult,
        AlphaModelValidator,
        alpha_model_to_json,
    )
