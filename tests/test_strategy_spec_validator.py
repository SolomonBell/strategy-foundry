"""Tests for src/strategies/spec_validator.py."""

from datetime import date

from src.core.models import SignalDefinition, StrategySpec
from src.strategies.spec_validator import StrategySpecValidator, ValidationResult


# ---------------------------------------------------------------------------
# Fixture
# ---------------------------------------------------------------------------


def _make_spec(**overrides) -> StrategySpec:
    """Build a fully valid StrategySpec, optionally overriding fields after construction."""
    spec = StrategySpec(
        hypothesis_id="hyp-abc",
        name="test-strategy-v1",
        description="A well-described test strategy.",
        universe=["SPY"],
        in_sample_start=date(2015, 1, 5),
        in_sample_end=date(2021, 12, 31),
        out_of_sample_start=date(2022, 1, 3),
        out_of_sample_end=date(2024, 12, 31),
        entry_rules="Buy when signal crosses above threshold.",
        exit_rules="Sell when signal crosses below threshold.",
        position_sizing="Equal-weight, max 5% per position.",
        max_position_pct=0.05,
        benchmark="SPY",
        stop_loss_pct=-0.08,
        signals=[
            SignalDefinition(name="sma_50", description="50-day SMA", lookback=50),
        ],
    )
    for attr, value in overrides.items():
        object.__setattr__(spec, attr, value)
    return spec


# ---------------------------------------------------------------------------
# ValidationResult
# ---------------------------------------------------------------------------


def test_result_is_valid_when_no_errors():
    result = ValidationResult(is_valid=True, errors=[], warnings=[])
    assert result.is_valid is True


def test_result_summary_valid_no_warnings():
    result = ValidationResult(is_valid=True, errors=[], warnings=[])
    assert result.summary() == "VALID"


def test_result_summary_valid_with_warnings():
    result = ValidationResult(is_valid=True, errors=[], warnings=["w1", "w2"])
    assert "VALID" in result.summary()
    assert "2 warning" in result.summary()


def test_result_summary_invalid():
    result = ValidationResult(is_valid=False, errors=["e1"], warnings=[])
    assert "INVALID" in result.summary()
    assert "1 error" in result.summary()


def test_result_summary_invalid_with_warnings():
    result = ValidationResult(is_valid=False, errors=["e1"], warnings=["w1"])
    summary = result.summary()
    assert "INVALID" in summary
    assert "1 error" in summary
    assert "1 warning" in summary


# ---------------------------------------------------------------------------
# Valid spec passes
# ---------------------------------------------------------------------------


def test_valid_spec_returns_is_valid_true():
    spec = _make_spec()
    result = StrategySpecValidator().validate(spec)
    assert result.is_valid is True


def test_valid_spec_has_no_errors():
    spec = _make_spec()
    result = StrategySpecValidator().validate(spec)
    assert result.errors == []


def test_valid_spec_may_have_warnings():
    spec = _make_spec()
    result = StrategySpecValidator().validate(spec)
    assert isinstance(result.warnings, list)


# ---------------------------------------------------------------------------
# Required text field errors
# ---------------------------------------------------------------------------


def test_empty_description_is_error():
    spec = _make_spec(description="")
    result = StrategySpecValidator().validate(spec)
    assert not result.is_valid
    assert any("description" in e for e in result.errors)


def test_whitespace_description_is_error():
    spec = _make_spec(description="   ")
    result = StrategySpecValidator().validate(spec)
    assert not result.is_valid


def test_empty_entry_rules_is_error():
    spec = _make_spec(entry_rules="")
    result = StrategySpecValidator().validate(spec)
    assert not result.is_valid
    assert any("entry_rules" in e for e in result.errors)


def test_empty_exit_rules_is_error():
    spec = _make_spec(exit_rules="")
    result = StrategySpecValidator().validate(spec)
    assert not result.is_valid
    assert any("exit_rules" in e for e in result.errors)


def test_empty_position_sizing_is_error():
    spec = _make_spec(position_sizing="")
    result = StrategySpecValidator().validate(spec)
    assert not result.is_valid
    assert any("position_sizing" in e for e in result.errors)


def test_empty_benchmark_is_error():
    spec = _make_spec(benchmark="")
    result = StrategySpecValidator().validate(spec)
    assert not result.is_valid
    assert any("benchmark" in e for e in result.errors)


def test_multiple_empty_fields_yield_multiple_errors():
    spec = _make_spec(entry_rules="", exit_rules="")
    result = StrategySpecValidator().validate(spec)
    assert len(result.errors) >= 2


# ---------------------------------------------------------------------------
# Universe
# ---------------------------------------------------------------------------


def test_empty_universe_is_error():
    spec = _make_spec(universe=[])
    result = StrategySpecValidator().validate(spec)
    assert not result.is_valid
    assert any("universe" in e for e in result.errors)


def test_multi_instrument_universe_passes():
    spec = _make_spec(universe=["SPY", "QQQ", "IWM"])
    result = StrategySpecValidator().validate(spec)
    assert result.is_valid


# ---------------------------------------------------------------------------
# Warnings
# ---------------------------------------------------------------------------


def test_no_signals_is_warning_not_error():
    spec = _make_spec(signals=[])
    result = StrategySpecValidator().validate(spec)
    assert result.is_valid  # warnings don't block validity
    assert any("signal" in w.lower() for w in result.warnings)


def test_no_stop_loss_is_warning_not_error():
    spec = _make_spec(stop_loss_pct=None)
    result = StrategySpecValidator().validate(spec)
    assert result.is_valid
    assert any("stop" in w.lower() for w in result.warnings)


def test_short_in_sample_period_is_warning():
    # 1 year IS period — below the 3-year minimum
    spec = _make_spec(
        in_sample_start=date(2020, 1, 1),
        in_sample_end=date(2020, 12, 31),
    )
    result = StrategySpecValidator().validate(spec)
    assert result.is_valid
    assert any("in-sample" in w.lower() or "in_sample" in w.lower() for w in result.warnings)


def test_short_out_of_sample_period_is_warning():
    # 6 month OOS period — below the 1-year minimum
    spec = _make_spec(
        out_of_sample_start=date(2023, 1, 1),
        out_of_sample_end=date(2023, 6, 30),
    )
    result = StrategySpecValidator().validate(spec)
    assert result.is_valid
    assert any("out-of-sample" in w.lower() or "out_of_sample" in w.lower() for w in result.warnings)


def test_adequate_periods_no_period_warnings():
    # Long periods — no period warnings expected
    spec = _make_spec()  # 2015–2021 IS, 2022–2024 OOS
    result = StrategySpecValidator().validate(spec)
    period_warnings = [
        w for w in result.warnings
        if "in-sample" in w.lower() or "out-of-sample" in w.lower()
    ]
    assert period_warnings == []


def test_stop_loss_set_no_stop_loss_warning():
    spec = _make_spec(stop_loss_pct=-0.05)
    result = StrategySpecValidator().validate(spec)
    stop_warnings = [w for w in result.warnings if "stop" in w.lower()]
    assert stop_warnings == []


def test_signals_present_no_signal_warning():
    spec = _make_spec(signals=[SignalDefinition("rsi", "RSI indicator", 14)])
    result = StrategySpecValidator().validate(spec)
    signal_warnings = [w for w in result.warnings if "signal" in w.lower()]
    assert signal_warnings == []


# ---------------------------------------------------------------------------
# Return type contract
# ---------------------------------------------------------------------------


def test_validate_always_returns_validation_result():
    spec = _make_spec()
    result = StrategySpecValidator().validate(spec)
    assert isinstance(result, ValidationResult)


def test_errors_is_list():
    spec = _make_spec(entry_rules="")
    result = StrategySpecValidator().validate(spec)
    assert isinstance(result.errors, list)


def test_warnings_is_list():
    spec = _make_spec()
    result = StrategySpecValidator().validate(spec)
    assert isinstance(result.warnings, list)


def test_is_valid_is_bool():
    spec = _make_spec()
    result = StrategySpecValidator().validate(spec)
    assert isinstance(result.is_valid, bool)
