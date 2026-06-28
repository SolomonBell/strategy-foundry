"""Tests for src/llm/strategy_candidate_validator.py.

StrategyCandidateValidator is the safety layer between LLM output and the
deterministic pipeline.  Tests verify:

  - Valid candidates produce valid=True with a StrategySpec.
  - Invalid candidates produce valid=False with structured errors.
  - The validator never raises for ordinary validation failures.
  - StrategySpecValidator is reused (not duplicated).
  - Serialization round-trips work for both valid and invalid results.
"""

from __future__ import annotations

import copy
from datetime import date
from typing import Any

import pytest

from src.core.models import StrategySpec
from src.llm.contracts import StrategyGenerationOutput
from src.llm.strategy_candidate_validator import (
    StrategyCandidateValidationResult,
    StrategyCandidateValidator,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_candidate(**overrides: Any) -> dict[str, Any]:
    """Return a fully valid strategy_spec_candidate dict.

    Periods are deliberately long so StrategySpecValidator adds no period warnings.
    Signals and stop_loss_pct are included so no warnings are raised.
    """
    base: dict[str, Any] = {
        "hypothesis_id": "hyp-abc-123",
        "name": "momentum-v1",
        "description": "A momentum strategy based on 12-month returns.",
        "universe": ["SPY"],
        "in_sample_start": "2015-01-01",
        "in_sample_end": "2020-12-31",
        "out_of_sample_start": "2021-01-01",
        "out_of_sample_end": "2023-12-31",
        "entry_rules": "Buy when 12-month return exceeds cross-sectional median.",
        "exit_rules": "Sell when 12-month return falls below cross-sectional median.",
        "position_sizing": "Equal weight, max 5% per position.",
        "max_position_pct": 0.05,
        "stop_loss_pct": -0.10,
        "signals": [
            {"name": "momentum", "description": "12-month return", "lookback": 252}
        ],
        "benchmark": "SPY",
    }
    base.update(overrides)
    return base


def _make_output(**overrides: Any) -> StrategyGenerationOutput:
    """Wrap a candidate dict in a StrategyGenerationOutput."""
    return StrategyGenerationOutput(strategy_spec_candidate=_make_candidate(**overrides))


def _make_output_from_dict(candidate: dict[str, Any]) -> StrategyGenerationOutput:
    return StrategyGenerationOutput(strategy_spec_candidate=candidate)


# ---------------------------------------------------------------------------
# StrategyCandidateValidationResult — construction and defaults
# ---------------------------------------------------------------------------


def test_result_can_be_constructed_valid():
    spec = StrategySpec(
        hypothesis_id="h",
        name="n",
        description="d",
        universe=["SPY"],
        in_sample_start=date(2015, 1, 1),
        in_sample_end=date(2020, 12, 31),
        out_of_sample_start=date(2021, 1, 1),
        out_of_sample_end=date(2023, 12, 31),
        entry_rules="buy",
        exit_rules="sell",
        position_sizing="equal",
        max_position_pct=0.05,
    )
    result = StrategyCandidateValidationResult(valid=True, strategy_spec=spec)
    assert result.valid is True
    assert result.strategy_spec is spec


def test_result_can_be_constructed_invalid():
    result = StrategyCandidateValidationResult(
        valid=False, strategy_spec=None, errors=["bad field"]
    )
    assert result.valid is False
    assert result.strategy_spec is None
    assert "bad field" in result.errors


def test_result_errors_default_empty():
    result = StrategyCandidateValidationResult(valid=False, strategy_spec=None)
    assert result.errors == []


def test_result_warnings_default_empty():
    result = StrategyCandidateValidationResult(valid=False, strategy_spec=None)
    assert result.warnings == []


# ---------------------------------------------------------------------------
# StrategyCandidateValidationResult — to_dict
# ---------------------------------------------------------------------------


def test_to_dict_contains_all_keys():
    result = StrategyCandidateValidationResult(valid=False, strategy_spec=None, errors=["e"])
    d = result.to_dict()
    for key in ("valid", "strategy_spec", "errors", "warnings"):
        assert key in d


def test_to_dict_invalid_has_none_strategy_spec():
    result = StrategyCandidateValidationResult(valid=False, strategy_spec=None, errors=["e"])
    assert result.to_dict()["strategy_spec"] is None


def test_to_dict_valid_has_dict_strategy_spec():
    validator = StrategyCandidateValidator()
    result = validator.validate(_make_output())
    assert result.valid
    d = result.to_dict()
    assert isinstance(d["strategy_spec"], dict)


def test_to_dict_errors_is_copy():
    result = StrategyCandidateValidationResult(
        valid=False, strategy_spec=None, errors=["original"]
    )
    d = result.to_dict()
    d["errors"].append("injected")
    assert result.errors == ["original"]


def test_to_dict_warnings_is_copy():
    result = StrategyCandidateValidationResult(
        valid=True, strategy_spec=None, warnings=["warn"]
    )
    d = result.to_dict()
    d["warnings"].append("injected")
    assert result.warnings == ["warn"]


# ---------------------------------------------------------------------------
# StrategyCandidateValidationResult — from_dict / round-trip
# ---------------------------------------------------------------------------


def test_from_dict_round_trip_valid():
    validator = StrategyCandidateValidator()
    original = validator.validate(_make_output())
    assert original.valid
    restored = StrategyCandidateValidationResult.from_dict(original.to_dict())
    assert restored.valid is True
    assert restored.strategy_spec is not None
    assert restored.errors == []


def test_from_dict_round_trip_invalid():
    result = StrategyCandidateValidationResult(
        valid=False, strategy_spec=None, errors=["bad"], warnings=["warn"]
    )
    restored = StrategyCandidateValidationResult.from_dict(result.to_dict())
    assert restored.valid is False
    assert restored.strategy_spec is None
    assert restored.errors == ["bad"]
    assert restored.warnings == ["warn"]


def test_from_dict_round_trip_strategy_spec_name():
    validator = StrategyCandidateValidator()
    original = validator.validate(_make_output())
    restored = StrategyCandidateValidationResult.from_dict(original.to_dict())
    assert restored.strategy_spec.name == original.strategy_spec.name


# ---------------------------------------------------------------------------
# StrategyCandidateValidator — valid candidate
# ---------------------------------------------------------------------------


def test_valid_candidate_returns_valid_true():
    result = StrategyCandidateValidator().validate(_make_output())
    assert result.valid is True


def test_valid_candidate_has_strategy_spec():
    result = StrategyCandidateValidator().validate(_make_output())
    assert result.strategy_spec is not None
    assert isinstance(result.strategy_spec, StrategySpec)


def test_valid_candidate_has_no_errors():
    result = StrategyCandidateValidator().validate(_make_output())
    assert result.errors == []


def test_valid_candidate_errors_is_list():
    result = StrategyCandidateValidator().validate(_make_output())
    assert isinstance(result.errors, list)


def test_valid_candidate_warnings_is_list():
    result = StrategyCandidateValidator().validate(_make_output())
    assert isinstance(result.warnings, list)


def test_valid_candidate_strategy_spec_name_matches():
    result = StrategyCandidateValidator().validate(_make_output(name="test-name"))
    assert result.strategy_spec.name == "test-name"


def test_valid_candidate_strategy_spec_universe_matches():
    result = StrategyCandidateValidator().validate(_make_output(universe=["SPY", "QQQ"]))
    assert result.strategy_spec.universe == ["SPY", "QQQ"]


def test_valid_candidate_strategy_spec_stop_loss_matches():
    result = StrategyCandidateValidator().validate(_make_output(stop_loss_pct=-0.05))
    assert result.strategy_spec.stop_loss_pct == pytest.approx(-0.05)


# ---------------------------------------------------------------------------
# StrategyCandidateValidator — missing required fields
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("field_name", [
    "hypothesis_id", "name", "description",
    "entry_rules", "exit_rules", "position_sizing",
])
def test_missing_string_field_returns_invalid(field_name):
    candidate = _make_candidate()
    del candidate[field_name]
    result = StrategyCandidateValidator().validate(_make_output_from_dict(candidate))
    assert result.valid is False


@pytest.mark.parametrize("field_name", [
    "hypothesis_id", "name", "description",
    "entry_rules", "exit_rules", "position_sizing",
])
def test_missing_string_field_error_mentions_field_name(field_name):
    candidate = _make_candidate()
    del candidate[field_name]
    result = StrategyCandidateValidator().validate(_make_output_from_dict(candidate))
    assert any(field_name in e for e in result.errors)


def test_missing_universe_returns_invalid():
    candidate = _make_candidate()
    del candidate["universe"]
    result = StrategyCandidateValidator().validate(_make_output_from_dict(candidate))
    assert result.valid is False
    assert any("universe" in e for e in result.errors)


def test_missing_max_position_pct_returns_invalid():
    candidate = _make_candidate()
    del candidate["max_position_pct"]
    result = StrategyCandidateValidator().validate(_make_output_from_dict(candidate))
    assert result.valid is False
    assert any("max_position_pct" in e for e in result.errors)


@pytest.mark.parametrize("field_name", [
    "in_sample_start", "in_sample_end",
    "out_of_sample_start", "out_of_sample_end",
])
def test_missing_date_field_returns_invalid(field_name):
    candidate = _make_candidate()
    del candidate[field_name]
    result = StrategyCandidateValidator().validate(_make_output_from_dict(candidate))
    assert result.valid is False
    assert any(field_name in e for e in result.errors)


def test_missing_required_field_strategy_spec_is_none():
    candidate = _make_candidate()
    del candidate["name"]
    result = StrategyCandidateValidator().validate(_make_output_from_dict(candidate))
    assert result.strategy_spec is None


# ---------------------------------------------------------------------------
# StrategyCandidateValidator — invalid signals
# ---------------------------------------------------------------------------


def test_invalid_signal_missing_lookback_key_returns_invalid():
    candidate = _make_candidate(signals=[{"name": "sig", "description": "d"}])
    result = StrategyCandidateValidator().validate(_make_output_from_dict(candidate))
    assert result.valid is False


def test_invalid_signal_missing_lookback_error_mentions_signals():
    candidate = _make_candidate(signals=[{"name": "sig", "description": "d"}])
    result = StrategyCandidateValidator().validate(_make_output_from_dict(candidate))
    assert any("signal" in e.lower() for e in result.errors)


def test_invalid_signal_negative_lookback_returns_invalid():
    candidate = _make_candidate(
        signals=[{"name": "sig", "description": "d", "lookback": -1}]
    )
    result = StrategyCandidateValidator().validate(_make_output_from_dict(candidate))
    assert result.valid is False


def test_invalid_signal_error_mentions_index():
    candidate = _make_candidate(
        signals=[
            {"name": "good", "description": "ok", "lookback": 10},
            {"name": "bad", "description": "no lookback"},
        ]
    )
    result = StrategyCandidateValidator().validate(_make_output_from_dict(candidate))
    assert result.valid is False
    assert any("[1]" in e for e in result.errors)


# ---------------------------------------------------------------------------
# StrategyCandidateValidator — invalid position sizing
# ---------------------------------------------------------------------------


def test_invalid_position_pct_zero_returns_invalid():
    result = StrategyCandidateValidator().validate(_make_output(max_position_pct=0.0))
    assert result.valid is False


def test_invalid_position_pct_above_one_returns_invalid():
    result = StrategyCandidateValidator().validate(_make_output(max_position_pct=1.5))
    assert result.valid is False


def test_invalid_position_pct_has_strategy_spec_none():
    result = StrategyCandidateValidator().validate(_make_output(max_position_pct=0.0))
    assert result.strategy_spec is None


# ---------------------------------------------------------------------------
# StrategyCandidateValidator — invalid stop loss
# ---------------------------------------------------------------------------


def test_invalid_stop_loss_positive_returns_invalid():
    result = StrategyCandidateValidator().validate(_make_output(stop_loss_pct=0.05))
    assert result.valid is False


def test_invalid_stop_loss_zero_returns_invalid():
    result = StrategyCandidateValidator().validate(_make_output(stop_loss_pct=0.0))
    assert result.valid is False


def test_invalid_stop_loss_error_is_non_empty():
    result = StrategyCandidateValidator().validate(_make_output(stop_loss_pct=0.05))
    assert result.errors


# ---------------------------------------------------------------------------
# StrategyCandidateValidator — multiple validation errors
# ---------------------------------------------------------------------------


def test_multiple_missing_fields_all_reported():
    candidate = _make_candidate()
    del candidate["name"]
    del candidate["description"]
    del candidate["hypothesis_id"]
    result = StrategyCandidateValidator().validate(_make_output_from_dict(candidate))
    assert not result.valid
    assert len(result.errors) >= 3


def test_multiple_spec_validator_errors_all_reported():
    # entry_rules and exit_rules are both empty — StrategySpecValidator catches both
    result = StrategyCandidateValidator().validate(
        _make_output(entry_rules="", exit_rules="")
    )
    assert not result.valid
    assert len(result.errors) >= 2


# ---------------------------------------------------------------------------
# StrategyCandidateValidator — candidate is never mutated
# ---------------------------------------------------------------------------


def test_validator_never_mutates_candidate():
    output = _make_output()
    original_candidate = copy.deepcopy(output.strategy_spec_candidate)
    StrategyCandidateValidator().validate(output)
    assert output.strategy_spec_candidate == original_candidate


def test_validator_never_mutates_candidate_on_invalid_input():
    candidate = _make_candidate()
    del candidate["name"]
    output = _make_output_from_dict(candidate)
    snapshot = copy.deepcopy(output.strategy_spec_candidate)
    StrategyCandidateValidator().validate(output)
    assert output.strategy_spec_candidate == snapshot


# ---------------------------------------------------------------------------
# StrategyCandidateValidator — determinism
# ---------------------------------------------------------------------------


def test_deterministic_valid_result():
    output = _make_output()
    r1 = StrategyCandidateValidator().validate(output)
    r2 = StrategyCandidateValidator().validate(output)
    assert r1.valid == r2.valid
    assert r1.errors == r2.errors
    assert r1.warnings == r2.warnings
    assert r1.strategy_spec.name == r2.strategy_spec.name


def test_deterministic_invalid_result():
    output = _make_output_from_dict(_make_candidate(name=""))
    # name="" is caught by StrategySpec.__post_init__ (empty name)
    r1 = StrategyCandidateValidator().validate(output)
    r2 = StrategyCandidateValidator().validate(output)
    assert r1.valid == r2.valid
    assert r1.errors == r2.errors


# ---------------------------------------------------------------------------
# StrategyCandidateValidator — warnings are preserved
# ---------------------------------------------------------------------------


def test_warnings_preserved_no_signals():
    # No signals → StrategySpecValidator adds a warning, but result is still valid
    candidate = _make_candidate()
    del candidate["signals"]
    result = StrategyCandidateValidator().validate(_make_output_from_dict(candidate))
    assert result.valid is True
    assert any("signal" in w.lower() for w in result.warnings)


def test_warnings_preserved_no_stop_loss():
    # No stop_loss_pct → StrategySpecValidator adds a warning, result still valid
    candidate = _make_candidate()
    del candidate["stop_loss_pct"]
    result = StrategyCandidateValidator().validate(_make_output_from_dict(candidate))
    assert result.valid is True
    assert any("stop" in w.lower() for w in result.warnings)


def test_valid_with_warnings_is_still_valid():
    # No signals, no stop_loss → warnings, but still valid
    candidate = _make_candidate()
    del candidate["signals"]
    del candidate["stop_loss_pct"]
    result = StrategyCandidateValidator().validate(_make_output_from_dict(candidate))
    assert result.valid is True
    assert result.warnings


# ---------------------------------------------------------------------------
# StrategyCandidateValidator — reuses StrategySpecValidator (no duplication)
# ---------------------------------------------------------------------------


def test_reuse_spec_validator_empty_entry_rules_is_error():
    # entry_rules="" passes StrategySpec.__post_init__ but fails StrategySpecValidator.
    # If we were not calling StrategySpecValidator, this would slip through as valid.
    result = StrategyCandidateValidator().validate(_make_output(entry_rules=""))
    assert result.valid is False
    assert any("entry_rules" in e for e in result.errors)


def test_reuse_spec_validator_empty_description_is_error():
    result = StrategyCandidateValidator().validate(_make_output(description=""))
    assert result.valid is False
    assert any("description" in e for e in result.errors)


def test_reuse_spec_validator_empty_position_sizing_is_error():
    result = StrategyCandidateValidator().validate(_make_output(position_sizing=""))
    assert result.valid is False
    assert any("position_sizing" in e for e in result.errors)
