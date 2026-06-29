"""Tests for Execution Model v1 (Phase 12D).

Coverage:
  • ExecutionStyle enum values (5).
  • ExecutionFrequency enum values (4).
  • ExecutionCostModel enum values (3).
  • ExecutionCost to_dict / from_dict round-trip.
  • ExecutionModel to_dict / from_dict round-trip.
  • ExecutionValidationResult to_dict / from_dict and mutable default isolation.
  • ExecutionModelValidator errors: name, minimum_holding_days < 1,
    cost.value < 0, FIXED_BPS > 1000, PERCENT_OF_NOTIONAL > 1, NONE != 0.
  • ExecutionModelValidator warnings: VWAP, TWAP, minimum_holding_days > 252,
    cost model NONE, allow_partial_fills=False.
  • Boundary values (FIXED_BPS = 1000, PERCENT_OF_NOTIONAL = 1.0, NONE = 0).
  • Mutable default isolation for ExecutionValidationResult.
  • Deterministic JSON serialization.
  • Package-level imports.
"""

from __future__ import annotations

import json

from src.execution.model import (
    ExecutionCost,
    ExecutionCostModel,
    ExecutionFrequency,
    ExecutionModel,
    ExecutionModelValidator,
    ExecutionStyle,
    ExecutionValidationResult,
    execution_model_to_json,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _cost(
    *,
    model: ExecutionCostModel = ExecutionCostModel.FIXED_BPS,
    value: float = 10.0,
) -> ExecutionCost:
    return ExecutionCost(model=model, value=value)


def _model(
    *,
    name: str = "test-execution-model",
    description: str = "A test execution model.",
    style: ExecutionStyle = ExecutionStyle.MARKET_OPEN,
    frequency: ExecutionFrequency = ExecutionFrequency.DAILY,
    cost: ExecutionCost | None = None,
    allow_partial_fills: bool = True,
    minimum_holding_days: int = 1,
) -> ExecutionModel:
    return ExecutionModel(
        name=name,
        description=description,
        style=style,
        frequency=frequency,
        cost=cost if cost is not None else _cost(),
        allow_partial_fills=allow_partial_fills,
        minimum_holding_days=minimum_holding_days,
    )


_VALIDATOR = ExecutionModelValidator()


# ---------------------------------------------------------------------------
# ExecutionStyle enum values
# ---------------------------------------------------------------------------


def test_style_market_open_value():
    assert ExecutionStyle.MARKET_OPEN.value == "market_open"


def test_style_market_close_value():
    assert ExecutionStyle.MARKET_CLOSE.value == "market_close"


def test_style_vwap_value():
    assert ExecutionStyle.VWAP.value == "vwap"


def test_style_twap_value():
    assert ExecutionStyle.TWAP.value == "twap"


def test_style_limit_value():
    assert ExecutionStyle.LIMIT.value == "limit"


def test_style_is_str_subclass():
    assert isinstance(ExecutionStyle.MARKET_OPEN, str)


def test_style_from_string():
    assert ExecutionStyle("twap") is ExecutionStyle.TWAP


# ---------------------------------------------------------------------------
# ExecutionFrequency enum values
# ---------------------------------------------------------------------------


def test_frequency_daily_value():
    assert ExecutionFrequency.DAILY.value == "daily"


def test_frequency_weekly_value():
    assert ExecutionFrequency.WEEKLY.value == "weekly"


def test_frequency_monthly_value():
    assert ExecutionFrequency.MONTHLY.value == "monthly"


def test_frequency_event_driven_value():
    assert ExecutionFrequency.EVENT_DRIVEN.value == "event_driven"


def test_frequency_is_str_subclass():
    assert isinstance(ExecutionFrequency.DAILY, str)


def test_frequency_from_string():
    assert ExecutionFrequency("event_driven") is ExecutionFrequency.EVENT_DRIVEN


# ---------------------------------------------------------------------------
# ExecutionCostModel enum values
# ---------------------------------------------------------------------------


def test_cost_model_none_value():
    assert ExecutionCostModel.NONE.value == "none"


def test_cost_model_fixed_bps_value():
    assert ExecutionCostModel.FIXED_BPS.value == "fixed_bps"


def test_cost_model_percent_of_notional_value():
    assert ExecutionCostModel.PERCENT_OF_NOTIONAL.value == "percent_of_notional"


def test_cost_model_is_str_subclass():
    assert isinstance(ExecutionCostModel.FIXED_BPS, str)


def test_cost_model_from_string():
    assert (
        ExecutionCostModel("percent_of_notional")
        is ExecutionCostModel.PERCENT_OF_NOTIONAL
    )


# ---------------------------------------------------------------------------
# ExecutionCost — to_dict / from_dict
# ---------------------------------------------------------------------------


def test_cost_to_dict_has_model_as_string():
    d = _cost(model=ExecutionCostModel.FIXED_BPS).to_dict()
    assert d["model"] == "fixed_bps"


def test_cost_to_dict_has_value():
    d = _cost(value=25.0).to_dict()
    assert d["value"] == 25.0


def test_cost_from_dict_round_trip():
    original = _cost(model=ExecutionCostModel.PERCENT_OF_NOTIONAL, value=0.001)
    restored = ExecutionCost.from_dict(original.to_dict())
    assert restored.model == original.model
    assert restored.value == original.value


def test_cost_from_dict_all_three_cost_models():
    for cm in ExecutionCostModel:
        value = 0.0 if cm == ExecutionCostModel.NONE else (
            10.0 if cm == ExecutionCostModel.FIXED_BPS else 0.001
        )
        restored = ExecutionCost.from_dict({"model": cm.value, "value": value})
        assert restored.model is cm


# ---------------------------------------------------------------------------
# ExecutionModel — to_dict / from_dict
# ---------------------------------------------------------------------------


def test_model_to_dict_has_name():
    d = _model(name="my-execution").to_dict()
    assert d["name"] == "my-execution"


def test_model_to_dict_has_description():
    d = _model(description="Daily VWAP execution.").to_dict()
    assert d["description"] == "Daily VWAP execution."


def test_model_to_dict_style_is_string():
    d = _model(style=ExecutionStyle.MARKET_CLOSE).to_dict()
    assert d["style"] == "market_close"


def test_model_to_dict_frequency_is_string():
    d = _model(frequency=ExecutionFrequency.WEEKLY).to_dict()
    assert d["frequency"] == "weekly"


def test_model_to_dict_has_cost_dict():
    d = _model().to_dict()
    assert isinstance(d["cost"], dict)
    assert "model" in d["cost"]
    assert "value" in d["cost"]


def test_model_to_dict_has_allow_partial_fills():
    d = _model(allow_partial_fills=False).to_dict()
    assert d["allow_partial_fills"] is False


def test_model_to_dict_has_minimum_holding_days():
    d = _model(minimum_holding_days=5).to_dict()
    assert d["minimum_holding_days"] == 5


def test_model_from_dict_round_trip():
    original = _model(
        name="rt-execution",
        description="Round-trip test.",
        style=ExecutionStyle.LIMIT,
        frequency=ExecutionFrequency.MONTHLY,
        cost=_cost(model=ExecutionCostModel.PERCENT_OF_NOTIONAL, value=0.002),
        allow_partial_fills=False,
        minimum_holding_days=10,
    )
    restored = ExecutionModel.from_dict(original.to_dict())
    assert restored.name == original.name
    assert restored.description == original.description
    assert restored.style == original.style
    assert restored.frequency == original.frequency
    assert restored.cost.model == original.cost.model
    assert restored.cost.value == original.cost.value
    assert restored.allow_partial_fills == original.allow_partial_fills
    assert restored.minimum_holding_days == original.minimum_holding_days


def test_model_from_dict_description_defaults_empty():
    d = {
        "name": "m",
        "style": "market_open",
        "frequency": "daily",
        "cost": {"model": "fixed_bps", "value": 5.0},
        "allow_partial_fills": True,
        "minimum_holding_days": 1,
    }
    m = ExecutionModel.from_dict(d)
    assert m.description == ""


def test_model_from_dict_all_styles():
    for style in ExecutionStyle:
        d = _model(style=style).to_dict()
        restored = ExecutionModel.from_dict(d)
        assert restored.style is style


def test_model_from_dict_all_frequencies():
    for freq in ExecutionFrequency:
        d = _model(frequency=freq).to_dict()
        restored = ExecutionModel.from_dict(d)
        assert restored.frequency is freq


# ---------------------------------------------------------------------------
# ExecutionValidationResult — to_dict / from_dict / mutable defaults
# ---------------------------------------------------------------------------


def test_validation_result_to_dict_has_valid():
    r = ExecutionValidationResult(valid=True)
    assert r.to_dict()["valid"] is True


def test_validation_result_to_dict_has_errors():
    r = ExecutionValidationResult(valid=False, errors=["e1"])
    assert r.to_dict()["errors"] == ["e1"]


def test_validation_result_to_dict_has_warnings():
    r = ExecutionValidationResult(valid=True, warnings=["w1"])
    assert r.to_dict()["warnings"] == ["w1"]


def test_validation_result_from_dict_round_trip():
    original = ExecutionValidationResult(
        valid=False, errors=["err1"], warnings=["warn1", "warn2"]
    )
    restored = ExecutionValidationResult.from_dict(original.to_dict())
    assert restored.valid == original.valid
    assert restored.errors == original.errors
    assert restored.warnings == original.warnings


def test_validation_result_errors_default_not_shared():
    r1 = ExecutionValidationResult(valid=True)
    r2 = ExecutionValidationResult(valid=True)
    r1.errors.append("x")
    assert r2.errors == []


def test_validation_result_warnings_default_not_shared():
    r1 = ExecutionValidationResult(valid=True)
    r2 = ExecutionValidationResult(valid=True)
    r1.warnings.append("x")
    assert r2.warnings == []


# ---------------------------------------------------------------------------
# ExecutionModelValidator — valid model
# ---------------------------------------------------------------------------


def test_valid_model_is_valid():
    result = _VALIDATOR.validate(_model())
    assert result.valid


def test_valid_model_has_no_errors():
    result = _VALIDATOR.validate(_model())
    assert result.errors == []


def test_valid_model_all_styles_with_cost():
    for style in (ExecutionStyle.MARKET_OPEN, ExecutionStyle.MARKET_CLOSE, ExecutionStyle.LIMIT):
        result = _VALIDATOR.validate(_model(style=style))
        assert result.valid, f"Expected valid for style {style}: {result.errors}"


def test_valid_model_all_frequencies():
    for freq in ExecutionFrequency:
        result = _VALIDATOR.validate(_model(frequency=freq))
        assert result.valid, f"Expected valid for frequency {freq}: {result.errors}"


def test_valid_model_percent_of_notional_cost():
    result = _VALIDATOR.validate(_model(
        cost=_cost(model=ExecutionCostModel.PERCENT_OF_NOTIONAL, value=0.001)
    ))
    assert result.valid


def test_valid_model_none_cost():
    result = _VALIDATOR.validate(_model(
        cost=_cost(model=ExecutionCostModel.NONE, value=0.0)
    ))
    assert result.valid


# ---------------------------------------------------------------------------
# ExecutionModelValidator — errors: name
# ---------------------------------------------------------------------------


def test_empty_name_is_invalid():
    result = _VALIDATOR.validate(_model(name=""))
    assert not result.valid


def test_empty_name_error_mentions_name():
    result = _VALIDATOR.validate(_model(name=""))
    assert any("name" in e.lower() for e in result.errors)


def test_whitespace_only_name_is_invalid():
    result = _VALIDATOR.validate(_model(name="   "))
    assert not result.valid


# ---------------------------------------------------------------------------
# ExecutionModelValidator — errors: minimum_holding_days
# ---------------------------------------------------------------------------


def test_minimum_holding_days_zero_is_invalid():
    result = _VALIDATOR.validate(_model(minimum_holding_days=0))
    assert not result.valid


def test_minimum_holding_days_negative_is_invalid():
    result = _VALIDATOR.validate(_model(minimum_holding_days=-5))
    assert not result.valid


def test_minimum_holding_days_one_is_valid():
    result = _VALIDATOR.validate(_model(minimum_holding_days=1))
    assert result.valid


def test_minimum_holding_days_error_mentions_field():
    result = _VALIDATOR.validate(_model(minimum_holding_days=0))
    assert any("minimum_holding_days" in e.lower() for e in result.errors)


# ---------------------------------------------------------------------------
# ExecutionModelValidator — errors: cost.value < 0
# ---------------------------------------------------------------------------


def test_negative_cost_value_is_invalid():
    result = _VALIDATOR.validate(_model(cost=_cost(value=-1.0)))
    assert not result.valid


def test_negative_cost_value_error_mentions_cost_value():
    result = _VALIDATOR.validate(_model(cost=_cost(value=-5.0)))
    assert any("cost.value" in e.lower() for e in result.errors)


def test_zero_fixed_bps_is_valid():
    result = _VALIDATOR.validate(_model(cost=_cost(model=ExecutionCostModel.FIXED_BPS, value=0.0)))
    assert result.valid


# ---------------------------------------------------------------------------
# ExecutionModelValidator — errors: FIXED_BPS bounds
# ---------------------------------------------------------------------------


def test_fixed_bps_above_1000_is_invalid():
    result = _VALIDATOR.validate(_model(
        cost=_cost(model=ExecutionCostModel.FIXED_BPS, value=1001.0)
    ))
    assert not result.valid


def test_fixed_bps_exactly_1000_is_valid():
    result = _VALIDATOR.validate(_model(
        cost=_cost(model=ExecutionCostModel.FIXED_BPS, value=1000.0)
    ))
    assert result.valid


def test_fixed_bps_error_mentions_fixed_bps():
    result = _VALIDATOR.validate(_model(
        cost=_cost(model=ExecutionCostModel.FIXED_BPS, value=2000.0)
    ))
    assert any("fixed_bps" in e.lower() for e in result.errors)


# ---------------------------------------------------------------------------
# ExecutionModelValidator — errors: PERCENT_OF_NOTIONAL bounds
# ---------------------------------------------------------------------------


def test_percent_of_notional_above_1_is_invalid():
    result = _VALIDATOR.validate(_model(
        cost=_cost(model=ExecutionCostModel.PERCENT_OF_NOTIONAL, value=1.1)
    ))
    assert not result.valid


def test_percent_of_notional_exactly_1_is_valid():
    result = _VALIDATOR.validate(_model(
        cost=_cost(model=ExecutionCostModel.PERCENT_OF_NOTIONAL, value=1.0)
    ))
    assert result.valid


def test_percent_of_notional_zero_is_valid():
    result = _VALIDATOR.validate(_model(
        cost=_cost(model=ExecutionCostModel.PERCENT_OF_NOTIONAL, value=0.0)
    ))
    assert result.valid


def test_percent_of_notional_error_mentions_type():
    result = _VALIDATOR.validate(_model(
        cost=_cost(model=ExecutionCostModel.PERCENT_OF_NOTIONAL, value=2.0)
    ))
    assert any("percent_of_notional" in e.lower() for e in result.errors)


# ---------------------------------------------------------------------------
# ExecutionModelValidator — errors: NONE cost model must have value 0
# ---------------------------------------------------------------------------


def test_none_cost_model_nonzero_value_is_invalid():
    result = _VALIDATOR.validate(_model(
        cost=_cost(model=ExecutionCostModel.NONE, value=5.0)
    ))
    assert not result.valid


def test_none_cost_model_zero_value_is_valid():
    result = _VALIDATOR.validate(_model(
        cost=_cost(model=ExecutionCostModel.NONE, value=0.0)
    ))
    assert result.valid


def test_none_cost_model_error_mentions_none():
    result = _VALIDATOR.validate(_model(
        cost=_cost(model=ExecutionCostModel.NONE, value=1.0)
    ))
    assert any("none" in e.lower() for e in result.errors)


# ---------------------------------------------------------------------------
# ExecutionModelValidator — warnings: VWAP
# ---------------------------------------------------------------------------


def test_vwap_style_produces_warning():
    result = _VALIDATOR.validate(_model(style=ExecutionStyle.VWAP))
    assert any("vwap" in w.lower() for w in result.warnings)


def test_vwap_style_model_still_valid():
    result = _VALIDATOR.validate(_model(style=ExecutionStyle.VWAP))
    assert result.valid


def test_market_open_style_no_vwap_warning():
    result = _VALIDATOR.validate(_model(style=ExecutionStyle.MARKET_OPEN))
    assert not any("vwap" in w.lower() for w in result.warnings)


# ---------------------------------------------------------------------------
# ExecutionModelValidator — warnings: TWAP
# ---------------------------------------------------------------------------


def test_twap_style_produces_warning():
    result = _VALIDATOR.validate(_model(style=ExecutionStyle.TWAP))
    assert any("twap" in w.lower() for w in result.warnings)


def test_twap_style_model_still_valid():
    result = _VALIDATOR.validate(_model(style=ExecutionStyle.TWAP))
    assert result.valid


def test_market_close_style_no_twap_warning():
    result = _VALIDATOR.validate(_model(style=ExecutionStyle.MARKET_CLOSE))
    assert not any("twap" in w.lower() for w in result.warnings)


# ---------------------------------------------------------------------------
# ExecutionModelValidator — warnings: minimum_holding_days > 252
# ---------------------------------------------------------------------------


def test_holding_days_above_252_produces_warning():
    result = _VALIDATOR.validate(_model(minimum_holding_days=253))
    assert any("252" in w for w in result.warnings)


def test_holding_days_above_252_model_still_valid():
    result = _VALIDATOR.validate(_model(minimum_holding_days=300))
    assert result.valid


def test_holding_days_exactly_252_no_holding_warning():
    result = _VALIDATOR.validate(_model(minimum_holding_days=252))
    assert not any("252" in w and "minimum_holding_days" in w.lower() for w in result.warnings)


# ---------------------------------------------------------------------------
# ExecutionModelValidator — warnings: cost model NONE
# ---------------------------------------------------------------------------


def test_cost_model_none_produces_warning():
    result = _VALIDATOR.validate(_model(
        cost=_cost(model=ExecutionCostModel.NONE, value=0.0)
    ))
    assert any("none" in w.lower() for w in result.warnings)


def test_cost_model_none_model_still_valid():
    result = _VALIDATOR.validate(_model(
        cost=_cost(model=ExecutionCostModel.NONE, value=0.0)
    ))
    assert result.valid


def test_fixed_bps_cost_no_none_warning():
    result = _VALIDATOR.validate(_model(
        cost=_cost(model=ExecutionCostModel.FIXED_BPS, value=10.0)
    ))
    assert not any("none" in w.lower() and "cost" in w.lower() for w in result.warnings)


# ---------------------------------------------------------------------------
# ExecutionModelValidator — warnings: allow_partial_fills=False
# ---------------------------------------------------------------------------


def test_no_partial_fills_produces_warning():
    result = _VALIDATOR.validate(_model(allow_partial_fills=False))
    assert any("allow_partial_fills" in w.lower() for w in result.warnings)


def test_no_partial_fills_model_still_valid():
    result = _VALIDATOR.validate(_model(allow_partial_fills=False))
    assert result.valid


def test_allow_partial_fills_true_no_warning():
    result = _VALIDATOR.validate(_model(allow_partial_fills=True))
    assert not any("allow_partial_fills" in w.lower() for w in result.warnings)


# ---------------------------------------------------------------------------
# Deterministic JSON serialization
# ---------------------------------------------------------------------------


def test_execution_model_to_json_is_deterministic():
    m = _model()
    assert execution_model_to_json(m) == execution_model_to_json(m)


def test_execution_model_to_json_is_valid_json():
    m = _model()
    parsed = json.loads(execution_model_to_json(m))
    assert isinstance(parsed, dict)


def test_execution_model_to_json_keys_sorted():
    m = _model()
    parsed = json.loads(execution_model_to_json(m))
    keys = list(parsed.keys())
    assert keys == sorted(keys)


def test_two_identical_models_produce_same_json():
    m1 = _model(name="same", minimum_holding_days=3)
    m2 = _model(name="same", minimum_holding_days=3)
    assert execution_model_to_json(m1) == execution_model_to_json(m2)


# ---------------------------------------------------------------------------
# Package-level imports
# ---------------------------------------------------------------------------


def test_all_names_importable_from_package():
    from src.execution import (  # noqa: F401
        ExecutionCost,
        ExecutionCostModel,
        ExecutionFrequency,
        ExecutionModel,
        ExecutionModelValidator,
        ExecutionStyle,
        ExecutionValidationResult,
        execution_model_to_json,
    )
