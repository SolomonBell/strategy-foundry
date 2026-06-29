"""Tests for Portfolio Model v1 (Phase 12B).

Coverage:
  • PortfolioSelectionMethod enum values (3).
  • PortfolioWeightingMethod enum values (3).
  • PortfolioConstraints to_dict / from_dict round-trip.
  • PortfolioModel to_dict / from_dict round-trip.
  • PortfolioValidationResult to_dict / from_dict.
  • PortfolioModelValidator errors: name, selection_value, method-specific
    bounds, max_positions, min/max_position_pct ordering, rebalance_frequency.
  • PortfolioModelValidator warnings: TOP_N > max_positions, max_positions > 100,
    min_position_pct very small, allow_cash=False + long_only=False.
  • Mutable default isolation.
  • Deterministic JSON serialization.
  • Package-level imports.
"""

from __future__ import annotations

import json

from src.portfolio.model import (
    PortfolioConstraints,
    PortfolioModel,
    PortfolioModelValidator,
    PortfolioSelectionMethod,
    PortfolioValidationResult,
    PortfolioWeightingMethod,
    portfolio_model_to_json,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _constraints(
    *,
    max_positions: int = 10,
    max_position_pct: float = 0.20,
    min_position_pct: float = 0.02,
    allow_cash: bool = True,
    long_only: bool = True,
) -> PortfolioConstraints:
    return PortfolioConstraints(
        max_positions=max_positions,
        max_position_pct=max_position_pct,
        min_position_pct=min_position_pct,
        allow_cash=allow_cash,
        long_only=long_only,
    )


def _model(
    *,
    name: str = "test-portfolio",
    description: str = "A test portfolio model.",
    selection_method: PortfolioSelectionMethod = PortfolioSelectionMethod.TOP_N,
    selection_value: float = 5.0,
    weighting_method: PortfolioWeightingMethod = PortfolioWeightingMethod.EQUAL_WEIGHT,
    constraints: PortfolioConstraints | None = None,
    rebalance_frequency: str = "monthly",
) -> PortfolioModel:
    return PortfolioModel(
        name=name,
        description=description,
        selection_method=selection_method,
        selection_value=selection_value,
        weighting_method=weighting_method,
        constraints=constraints if constraints is not None else _constraints(),
        rebalance_frequency=rebalance_frequency,
    )


_VALIDATOR = PortfolioModelValidator()


# ---------------------------------------------------------------------------
# PortfolioSelectionMethod enum values
# ---------------------------------------------------------------------------


def test_selection_method_top_n_value():
    assert PortfolioSelectionMethod.TOP_N.value == "top_n"


def test_selection_method_top_percent_value():
    assert PortfolioSelectionMethod.TOP_PERCENT.value == "top_percent"


def test_selection_method_threshold_value():
    assert PortfolioSelectionMethod.THRESHOLD.value == "threshold"


def test_selection_method_is_str_subclass():
    assert isinstance(PortfolioSelectionMethod.TOP_N, str)


def test_selection_method_from_string():
    assert PortfolioSelectionMethod("threshold") is PortfolioSelectionMethod.THRESHOLD


# ---------------------------------------------------------------------------
# PortfolioWeightingMethod enum values
# ---------------------------------------------------------------------------


def test_weighting_method_equal_weight_value():
    assert PortfolioWeightingMethod.EQUAL_WEIGHT.value == "equal_weight"


def test_weighting_method_alpha_weight_value():
    assert PortfolioWeightingMethod.ALPHA_WEIGHT.value == "alpha_weight"


def test_weighting_method_volatility_weight_value():
    assert PortfolioWeightingMethod.VOLATILITY_WEIGHT.value == "volatility_weight"


def test_weighting_method_is_str_subclass():
    assert isinstance(PortfolioWeightingMethod.ALPHA_WEIGHT, str)


def test_weighting_method_from_string():
    assert (
        PortfolioWeightingMethod("volatility_weight")
        is PortfolioWeightingMethod.VOLATILITY_WEIGHT
    )


# ---------------------------------------------------------------------------
# PortfolioConstraints — to_dict / from_dict
# ---------------------------------------------------------------------------


def test_constraints_to_dict_has_max_positions():
    d = _constraints(max_positions=15).to_dict()
    assert d["max_positions"] == 15


def test_constraints_to_dict_has_max_position_pct():
    d = _constraints(max_position_pct=0.25).to_dict()
    assert d["max_position_pct"] == 0.25


def test_constraints_to_dict_has_min_position_pct():
    d = _constraints(min_position_pct=0.05).to_dict()
    assert d["min_position_pct"] == 0.05


def test_constraints_to_dict_has_allow_cash():
    d = _constraints(allow_cash=False).to_dict()
    assert d["allow_cash"] is False


def test_constraints_to_dict_has_long_only():
    d = _constraints(long_only=True).to_dict()
    assert d["long_only"] is True


def test_constraints_from_dict_round_trip():
    original = _constraints(
        max_positions=20,
        max_position_pct=0.15,
        min_position_pct=0.03,
        allow_cash=False,
        long_only=True,
    )
    restored = PortfolioConstraints.from_dict(original.to_dict())
    assert restored.max_positions == original.max_positions
    assert restored.max_position_pct == original.max_position_pct
    assert restored.min_position_pct == original.min_position_pct
    assert restored.allow_cash == original.allow_cash
    assert restored.long_only == original.long_only


# ---------------------------------------------------------------------------
# PortfolioModel — to_dict / from_dict
# ---------------------------------------------------------------------------


def test_model_to_dict_has_name():
    d = _model(name="my-portfolio").to_dict()
    assert d["name"] == "my-portfolio"


def test_model_to_dict_has_description():
    d = _model(description="A momentum portfolio.").to_dict()
    assert d["description"] == "A momentum portfolio."


def test_model_to_dict_selection_method_is_string():
    d = _model(selection_method=PortfolioSelectionMethod.TOP_PERCENT).to_dict()
    assert d["selection_method"] == "top_percent"


def test_model_to_dict_has_selection_value():
    d = _model(selection_value=20.0).to_dict()
    assert d["selection_value"] == 20.0


def test_model_to_dict_weighting_method_is_string():
    d = _model(weighting_method=PortfolioWeightingMethod.ALPHA_WEIGHT).to_dict()
    assert d["weighting_method"] == "alpha_weight"


def test_model_to_dict_has_constraints_dict():
    d = _model().to_dict()
    assert isinstance(d["constraints"], dict)
    assert "max_positions" in d["constraints"]


def test_model_to_dict_has_rebalance_frequency():
    d = _model(rebalance_frequency="weekly").to_dict()
    assert d["rebalance_frequency"] == "weekly"


def test_model_from_dict_round_trip():
    original = _model(
        name="round-trip-portfolio",
        description="Testing round-trip.",
        selection_method=PortfolioSelectionMethod.TOP_PERCENT,
        selection_value=20.0,
        weighting_method=PortfolioWeightingMethod.VOLATILITY_WEIGHT,
        constraints=_constraints(max_positions=5, max_position_pct=0.30, min_position_pct=0.05),
        rebalance_frequency="weekly",
    )
    restored = PortfolioModel.from_dict(original.to_dict())
    assert restored.name == original.name
    assert restored.description == original.description
    assert restored.selection_method == original.selection_method
    assert restored.selection_value == original.selection_value
    assert restored.weighting_method == original.weighting_method
    assert restored.constraints.max_positions == original.constraints.max_positions
    assert restored.rebalance_frequency == original.rebalance_frequency


def test_model_from_dict_description_defaults_empty():
    d = {
        "name": "m",
        "selection_method": "top_n",
        "selection_value": 5.0,
        "weighting_method": "equal_weight",
        "constraints": _constraints().to_dict(),
        "rebalance_frequency": "monthly",
    }
    m = PortfolioModel.from_dict(d)
    assert m.description == ""


def test_model_from_dict_all_three_selection_methods():
    for method in PortfolioSelectionMethod:
        value = 5.0 if method == PortfolioSelectionMethod.TOP_N else (
            20.0 if method == PortfolioSelectionMethod.TOP_PERCENT else 0.5
        )
        d = _model(selection_method=method, selection_value=value).to_dict()
        restored = PortfolioModel.from_dict(d)
        assert restored.selection_method is method


# ---------------------------------------------------------------------------
# PortfolioValidationResult — to_dict / from_dict
# ---------------------------------------------------------------------------


def test_validation_result_to_dict_has_valid():
    r = PortfolioValidationResult(valid=True)
    assert r.to_dict()["valid"] is True


def test_validation_result_to_dict_has_errors():
    r = PortfolioValidationResult(valid=False, errors=["e1"])
    assert r.to_dict()["errors"] == ["e1"]


def test_validation_result_to_dict_has_warnings():
    r = PortfolioValidationResult(valid=True, warnings=["w1"])
    assert r.to_dict()["warnings"] == ["w1"]


def test_validation_result_from_dict_round_trip():
    original = PortfolioValidationResult(
        valid=False, errors=["err1"], warnings=["warn1"]
    )
    restored = PortfolioValidationResult.from_dict(original.to_dict())
    assert restored.valid == original.valid
    assert restored.errors == original.errors
    assert restored.warnings == original.warnings


def test_validation_result_errors_default_not_shared():
    r1 = PortfolioValidationResult(valid=True)
    r2 = PortfolioValidationResult(valid=True)
    r1.errors.append("x")
    assert r2.errors == []


def test_validation_result_warnings_default_not_shared():
    r1 = PortfolioValidationResult(valid=True)
    r2 = PortfolioValidationResult(valid=True)
    r1.warnings.append("x")
    assert r2.warnings == []


# ---------------------------------------------------------------------------
# PortfolioModelValidator — valid model
# ---------------------------------------------------------------------------


def test_valid_top_n_model_is_valid():
    result = _VALIDATOR.validate(_model(
        selection_method=PortfolioSelectionMethod.TOP_N, selection_value=5.0
    ))
    assert result.valid


def test_valid_top_percent_model_is_valid():
    result = _VALIDATOR.validate(_model(
        selection_method=PortfolioSelectionMethod.TOP_PERCENT, selection_value=20.0
    ))
    assert result.valid


def test_valid_threshold_model_is_valid():
    result = _VALIDATOR.validate(_model(
        selection_method=PortfolioSelectionMethod.THRESHOLD, selection_value=0.5
    ))
    assert result.valid


def test_valid_model_has_no_errors():
    result = _VALIDATOR.validate(_model())
    assert result.errors == []


def test_valid_model_daily_frequency():
    result = _VALIDATOR.validate(_model(rebalance_frequency="daily"))
    assert result.valid


def test_valid_model_weekly_frequency():
    result = _VALIDATOR.validate(_model(rebalance_frequency="weekly"))
    assert result.valid


# ---------------------------------------------------------------------------
# PortfolioModelValidator — errors: name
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
# PortfolioModelValidator — errors: selection_value
# ---------------------------------------------------------------------------


def test_zero_selection_value_is_invalid():
    result = _VALIDATOR.validate(_model(selection_value=0.0))
    assert not result.valid


def test_negative_selection_value_is_invalid():
    result = _VALIDATOR.validate(_model(selection_value=-1.0))
    assert not result.valid


def test_selection_value_error_mentions_selection_value():
    result = _VALIDATOR.validate(_model(selection_value=0.0))
    assert any("selection_value" in e.lower() for e in result.errors)


# ---------------------------------------------------------------------------
# PortfolioModelValidator — errors: TOP_PERCENT bounds
# ---------------------------------------------------------------------------


def test_top_percent_above_100_is_invalid():
    result = _VALIDATOR.validate(_model(
        selection_method=PortfolioSelectionMethod.TOP_PERCENT,
        selection_value=101.0,
    ))
    assert not result.valid


def test_top_percent_exactly_100_is_valid():
    result = _VALIDATOR.validate(_model(
        selection_method=PortfolioSelectionMethod.TOP_PERCENT,
        selection_value=100.0,
    ))
    assert result.valid


def test_top_percent_error_message():
    result = _VALIDATOR.validate(_model(
        selection_method=PortfolioSelectionMethod.TOP_PERCENT,
        selection_value=150.0,
    ))
    assert any("top_percent" in e.lower() for e in result.errors)


# ---------------------------------------------------------------------------
# PortfolioModelValidator — errors: TOP_N bounds
# ---------------------------------------------------------------------------


def test_top_n_below_1_is_invalid():
    result = _VALIDATOR.validate(_model(
        selection_method=PortfolioSelectionMethod.TOP_N,
        selection_value=0.5,
    ))
    assert not result.valid


def test_top_n_exactly_1_is_valid():
    result = _VALIDATOR.validate(_model(
        selection_method=PortfolioSelectionMethod.TOP_N,
        selection_value=1.0,
    ))
    assert result.valid


def test_top_n_error_message():
    result = _VALIDATOR.validate(_model(
        selection_method=PortfolioSelectionMethod.TOP_N,
        selection_value=0.5,
    ))
    assert any("top_n" in e.lower() for e in result.errors)


# ---------------------------------------------------------------------------
# PortfolioModelValidator — errors: THRESHOLD bounds
# ---------------------------------------------------------------------------


def test_threshold_above_1_is_invalid():
    result = _VALIDATOR.validate(_model(
        selection_method=PortfolioSelectionMethod.THRESHOLD,
        selection_value=1.5,
    ))
    assert not result.valid


def test_threshold_exactly_1_is_valid():
    result = _VALIDATOR.validate(_model(
        selection_method=PortfolioSelectionMethod.THRESHOLD,
        selection_value=1.0,
    ))
    assert result.valid


def test_threshold_error_message():
    result = _VALIDATOR.validate(_model(
        selection_method=PortfolioSelectionMethod.THRESHOLD,
        selection_value=2.0,
    ))
    assert any("threshold" in e.lower() for e in result.errors)


# ---------------------------------------------------------------------------
# PortfolioModelValidator — errors: max_positions
# ---------------------------------------------------------------------------


def test_max_positions_zero_is_invalid():
    result = _VALIDATOR.validate(_model(constraints=_constraints(max_positions=0)))
    assert not result.valid


def test_max_positions_negative_is_invalid():
    result = _VALIDATOR.validate(_model(constraints=_constraints(max_positions=-1)))
    assert not result.valid


def test_max_positions_one_is_valid():
    result = _VALIDATOR.validate(_model(constraints=_constraints(max_positions=1)))
    assert result.valid


def test_max_positions_error_mentions_max_positions():
    result = _VALIDATOR.validate(_model(constraints=_constraints(max_positions=0)))
    assert any("max_positions" in e.lower() for e in result.errors)


# ---------------------------------------------------------------------------
# PortfolioModelValidator — errors: position pct constraints
# ---------------------------------------------------------------------------


def test_min_position_pct_zero_is_invalid():
    result = _VALIDATOR.validate(_model(
        constraints=_constraints(min_position_pct=0.0, max_position_pct=0.20)
    ))
    assert not result.valid


def test_min_position_pct_negative_is_invalid():
    result = _VALIDATOR.validate(_model(
        constraints=_constraints(min_position_pct=-0.01, max_position_pct=0.20)
    ))
    assert not result.valid


def test_max_position_pct_above_1_is_invalid():
    result = _VALIDATOR.validate(_model(
        constraints=_constraints(min_position_pct=0.02, max_position_pct=1.1)
    ))
    assert not result.valid


def test_min_greater_than_max_is_invalid():
    result = _VALIDATOR.validate(_model(
        constraints=_constraints(min_position_pct=0.30, max_position_pct=0.20)
    ))
    assert not result.valid


def test_min_equal_to_max_is_valid():
    # min == max is fine (fixed-size positions)
    result = _VALIDATOR.validate(_model(
        constraints=_constraints(min_position_pct=0.10, max_position_pct=0.10)
    ))
    assert result.valid


def test_min_greater_than_max_error_message():
    result = _VALIDATOR.validate(_model(
        constraints=_constraints(min_position_pct=0.30, max_position_pct=0.20)
    ))
    assert any("min_position_pct" in e.lower() for e in result.errors)


# ---------------------------------------------------------------------------
# PortfolioModelValidator — errors: rebalance_frequency
# ---------------------------------------------------------------------------


def test_invalid_rebalance_frequency_is_invalid():
    result = _VALIDATOR.validate(_model(rebalance_frequency="quarterly"))
    assert not result.valid


def test_invalid_rebalance_frequency_error_message():
    result = _VALIDATOR.validate(_model(rebalance_frequency="yearly"))
    assert any("rebalance_frequency" in e.lower() for e in result.errors)


def test_all_valid_rebalance_frequencies_are_valid():
    for freq in ("daily", "weekly", "monthly"):
        result = _VALIDATOR.validate(_model(rebalance_frequency=freq))
        assert result.valid, f"Expected valid for frequency '{freq}', got errors: {result.errors}"


# ---------------------------------------------------------------------------
# PortfolioModelValidator — warnings: TOP_N > max_positions
# ---------------------------------------------------------------------------


def test_top_n_larger_than_max_positions_warns():
    result = _VALIDATOR.validate(_model(
        selection_method=PortfolioSelectionMethod.TOP_N,
        selection_value=20.0,
        constraints=_constraints(max_positions=10),
    ))
    assert any("max_positions" in w.lower() for w in result.warnings)


def test_top_n_larger_than_max_positions_still_valid():
    result = _VALIDATOR.validate(_model(
        selection_method=PortfolioSelectionMethod.TOP_N,
        selection_value=20.0,
        constraints=_constraints(max_positions=10),
    ))
    assert result.valid


def test_top_n_equal_to_max_positions_no_warning():
    result = _VALIDATOR.validate(_model(
        selection_method=PortfolioSelectionMethod.TOP_N,
        selection_value=10.0,
        constraints=_constraints(max_positions=10),
    ))
    assert not any("max_positions" in w.lower() for w in result.warnings)


def test_top_percent_does_not_trigger_top_n_warning():
    result = _VALIDATOR.validate(_model(
        selection_method=PortfolioSelectionMethod.TOP_PERCENT,
        selection_value=50.0,
        constraints=_constraints(max_positions=5),
    ))
    assert not any("capped" in w.lower() for w in result.warnings)


# ---------------------------------------------------------------------------
# PortfolioModelValidator — warnings: max_positions > 100
# ---------------------------------------------------------------------------


def test_max_positions_101_warns():
    result = _VALIDATOR.validate(_model(
        constraints=_constraints(max_positions=101, max_position_pct=0.01, min_position_pct=0.005)
    ))
    assert any("100" in w for w in result.warnings)


def test_max_positions_101_still_valid():
    result = _VALIDATOR.validate(_model(
        constraints=_constraints(max_positions=101, max_position_pct=0.01, min_position_pct=0.005)
    ))
    assert result.valid


def test_max_positions_exactly_100_no_count_warning():
    result = _VALIDATOR.validate(_model(
        constraints=_constraints(max_positions=100, max_position_pct=0.01, min_position_pct=0.005)
    ))
    assert not any("100" in w and "position" in w.lower() for w in result.warnings)


# ---------------------------------------------------------------------------
# PortfolioModelValidator — warnings: min_position_pct very small
# ---------------------------------------------------------------------------


def test_min_position_pct_very_small_warns():
    result = _VALIDATOR.validate(_model(
        constraints=_constraints(min_position_pct=0.0005, max_position_pct=0.20)
    ))
    assert any("min_position_pct" in w.lower() for w in result.warnings)


def test_min_position_pct_very_small_still_valid():
    result = _VALIDATOR.validate(_model(
        constraints=_constraints(min_position_pct=0.0005, max_position_pct=0.20)
    ))
    assert result.valid


def test_min_position_pct_at_threshold_no_small_warning():
    result = _VALIDATOR.validate(_model(
        constraints=_constraints(min_position_pct=0.001, max_position_pct=0.20)
    ))
    assert not any("min_position_pct" in w.lower() for w in result.warnings)


# ---------------------------------------------------------------------------
# PortfolioModelValidator — warnings: allow_cash=False + long_only=False
# ---------------------------------------------------------------------------


def test_no_cash_no_long_only_warns():
    result = _VALIDATOR.validate(_model(
        constraints=_constraints(allow_cash=False, long_only=False)
    ))
    assert any("allow_cash" in w.lower() for w in result.warnings)


def test_no_cash_no_long_only_still_valid():
    result = _VALIDATOR.validate(_model(
        constraints=_constraints(allow_cash=False, long_only=False)
    ))
    assert result.valid


def test_allow_cash_false_long_only_true_no_warning():
    result = _VALIDATOR.validate(_model(
        constraints=_constraints(allow_cash=False, long_only=True)
    ))
    assert not any("allow_cash" in w.lower() for w in result.warnings)


def test_allow_cash_true_long_only_false_no_warning():
    result = _VALIDATOR.validate(_model(
        constraints=_constraints(allow_cash=True, long_only=False)
    ))
    assert not any("allow_cash" in w.lower() for w in result.warnings)


# ---------------------------------------------------------------------------
# Deterministic JSON serialization
# ---------------------------------------------------------------------------


def test_portfolio_model_to_json_is_deterministic():
    m = _model()
    assert portfolio_model_to_json(m) == portfolio_model_to_json(m)


def test_portfolio_model_to_json_is_valid_json():
    m = _model()
    parsed = json.loads(portfolio_model_to_json(m))
    assert isinstance(parsed, dict)


def test_portfolio_model_to_json_keys_sorted():
    m = _model()
    parsed = json.loads(portfolio_model_to_json(m))
    keys = list(parsed.keys())
    assert keys == sorted(keys)


def test_two_identical_models_produce_same_json():
    m1 = _model(name="same", selection_value=5.0)
    m2 = _model(name="same", selection_value=5.0)
    assert portfolio_model_to_json(m1) == portfolio_model_to_json(m2)


# ---------------------------------------------------------------------------
# Package-level imports
# ---------------------------------------------------------------------------


def test_all_names_importable_from_package():
    from src.portfolio import (  # noqa: F401
        PortfolioConstraints,
        PortfolioModel,
        PortfolioModelValidator,
        PortfolioSelectionMethod,
        PortfolioValidationResult,
        PortfolioWeightingMethod,
        portfolio_model_to_json,
    )
