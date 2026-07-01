"""Phase 20C — Executability validator recognises RSI, HVOL, and ATR signals.

Tests:
  A. Individual new signal types accepted as executable.
  B. Malformed / unrecognised signal names still rejected.
  C. Composite strategy with momentum + RSI + HVOL passes validation.
  D. SMA + oscillator mixing is rejected (SMA path is incompatible).
  E. No regression on existing SMA crossover, SMA regime, and momentum paths.
"""

from __future__ import annotations

from datetime import date

import pytest

from src.core.enums import DataFrequency
from src.core.models import SignalDefinition, StrategySpec
from src.strategy.executability_validator import (
    ExecutabilityValidationResult,
    StrategyExecutabilityValidator,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_spec(**overrides) -> StrategySpec:
    defaults = dict(
        hypothesis_id="hyp-20c-exec-test",
        name="exec-20c-test-v1",
        description="Phase 20C executability test spec.",
        universe=["SPY"],
        in_sample_start=date(2015, 1, 5),
        in_sample_end=date(2021, 12, 31),
        out_of_sample_start=date(2022, 1, 3),
        out_of_sample_end=date(2024, 12, 31),
        entry_rules="Enter on signal.",
        exit_rules="Exit on signal.",
        position_sizing="100% of portfolio.",
        max_position_pct=1.0,
        benchmark="SPY",
        stop_loss_pct=None,
        data_frequency=DataFrequency.DAILY,
        rebalance_frequency="event-driven",
        signals=[],
    )
    defaults.update(overrides)
    return StrategySpec(**{k: v for k, v in defaults.items()})


def _validate(spec: StrategySpec) -> ExecutabilityValidationResult:
    return StrategyExecutabilityValidator().validate(spec)


# ---------------------------------------------------------------------------
# Section A: Individual new signal types
# ---------------------------------------------------------------------------


class TestRSISignalAccepted:
    def test_rsi_14_is_executable(self):
        spec = _make_spec(signals=[
            SignalDefinition(name="rsi_14", description="14-day RSI", lookback=14),
        ])
        result = _validate(spec)
        assert result.executable, f"Expected executable, errors: {result.errors}"

    def test_rsi_14_produces_no_signal_error(self):
        spec = _make_spec(signals=[
            SignalDefinition(name="rsi_14", description="14-day RSI", lookback=14),
        ])
        result = _validate(spec)
        assert not any("rsi_14" in e for e in result.errors)

    def test_rsi_appears_in_supported_features(self):
        spec = _make_spec(signals=[
            SignalDefinition(name="rsi_14", description="14-day RSI", lookback=14),
        ])
        result = _validate(spec)
        assert any("rsi_14" in f for f in result.supported_features)

    def test_rsi_with_different_lookback(self):
        spec = _make_spec(signals=[
            SignalDefinition(name="rsi_7", description="7-day RSI", lookback=7),
        ])
        result = _validate(spec)
        assert result.executable, f"Expected executable, errors: {result.errors}"


class TestHVOLSignalAccepted:
    def test_hvol_63_is_executable(self):
        spec = _make_spec(signals=[
            SignalDefinition(name="hvol_63", description="63-day HVOL", lookback=63),
        ])
        result = _validate(spec)
        assert result.executable, f"Expected executable, errors: {result.errors}"

    def test_hvol_63_produces_no_signal_error(self):
        spec = _make_spec(signals=[
            SignalDefinition(name="hvol_63", description="63-day HVOL", lookback=63),
        ])
        result = _validate(spec)
        assert not any("hvol_63" in e for e in result.errors)

    def test_hvol_appears_in_supported_features(self):
        spec = _make_spec(signals=[
            SignalDefinition(name="hvol_63", description="63-day HVOL", lookback=63),
        ])
        result = _validate(spec)
        assert any("hvol_63" in f for f in result.supported_features)


class TestATRSignalAccepted:
    def test_atr_14_is_executable(self):
        spec = _make_spec(signals=[
            SignalDefinition(name="atr_14", description="14-day ATR", lookback=14),
        ])
        result = _validate(spec)
        assert result.executable, f"Expected executable, errors: {result.errors}"

    def test_atr_14_produces_no_signal_error(self):
        spec = _make_spec(signals=[
            SignalDefinition(name="atr_14", description="14-day ATR", lookback=14),
        ])
        result = _validate(spec)
        assert not any("atr_14" in e for e in result.errors)

    def test_atr_appears_in_supported_features(self):
        spec = _make_spec(signals=[
            SignalDefinition(name="atr_14", description="14-day ATR", lookback=14),
        ])
        result = _validate(spec)
        assert any("atr_14" in f for f in result.supported_features)


# ---------------------------------------------------------------------------
# Section B: Malformed / unrecognised signals still fail
# ---------------------------------------------------------------------------


class TestMalformedSignalsRejected:
    @pytest.mark.parametrize("bad_name", [
        "rsi_fourteen",   # non-integer suffix
        "hvol_",          # empty suffix
        "atr_xyz",        # non-integer suffix
        "rsi",            # no suffix at all
        "hvol",           # no suffix at all
        "atr",            # no suffix at all
        "xyz_14",         # completely unknown type
        "RSI_14",         # wrong case
    ])
    def test_bad_signal_name_makes_spec_not_executable(self, bad_name):
        spec = _make_spec(signals=[
            SignalDefinition(name=bad_name, description="test", lookback=14),
        ])
        result = _validate(spec)
        assert not result.executable, f"Expected not executable for '{bad_name}'"

    def test_unrecognised_signal_appears_in_unsupported(self):
        spec = _make_spec(signals=[
            SignalDefinition(name="xyz_14", description="unknown", lookback=14),
        ])
        result = _validate(spec)
        assert any("xyz_14" in u for u in result.unsupported_features)


# ---------------------------------------------------------------------------
# Section C: Composite strategy — momentum + RSI + HVOL
# ---------------------------------------------------------------------------


class TestCompositeOscillatorStrategy:
    @pytest.fixture
    def composite_spec(self):
        return _make_spec(signals=[
            SignalDefinition(name="momentum_252", description="252-day momentum", lookback=252),
            SignalDefinition(name="rsi_14", description="14-day RSI", lookback=14),
            SignalDefinition(name="hvol_63", description="63-day HVOL", lookback=63),
        ])

    def test_composite_is_executable(self, composite_spec):
        result = _validate(composite_spec)
        assert result.executable, f"Expected executable, errors: {result.errors}"

    def test_composite_has_no_errors(self, composite_spec):
        result = _validate(composite_spec)
        assert result.errors == []

    def test_composite_all_signals_in_supported(self, composite_spec):
        result = _validate(composite_spec)
        supported_text = " ".join(result.supported_features)
        assert "momentum_252" in supported_text
        assert "rsi_14" in supported_text
        assert "hvol_63" in supported_text

    def test_rsi_only_composite_is_executable(self):
        spec = _make_spec(signals=[
            SignalDefinition(name="rsi_14", description="14-day RSI", lookback=14),
            SignalDefinition(name="hvol_63", description="63-day HVOL", lookback=63),
        ])
        result = _validate(spec)
        assert result.executable, f"Expected executable, errors: {result.errors}"

    def test_all_three_new_types_together(self):
        spec = _make_spec(signals=[
            SignalDefinition(name="rsi_14", description="14-day RSI", lookback=14),
            SignalDefinition(name="hvol_63", description="63-day HVOL", lookback=63),
            SignalDefinition(name="atr_14", description="14-day ATR", lookback=14),
        ])
        result = _validate(spec)
        assert result.executable, f"Expected executable, errors: {result.errors}"


# ---------------------------------------------------------------------------
# Section D: SMA + oscillator mixing is rejected
# ---------------------------------------------------------------------------


class TestSMAOscillatorMixingRejected:
    def test_sma_plus_rsi_is_not_executable(self):
        spec = _make_spec(signals=[
            SignalDefinition(name="sma_200", description="200-day SMA", lookback=200),
            SignalDefinition(name="rsi_14", description="14-day RSI", lookback=14),
        ])
        result = _validate(spec)
        assert not result.executable

    def test_sma_plus_hvol_is_not_executable(self):
        spec = _make_spec(signals=[
            SignalDefinition(name="sma_50", description="50-day SMA", lookback=50),
            SignalDefinition(name="hvol_63", description="63-day HVOL", lookback=63),
        ])
        result = _validate(spec)
        assert not result.executable

    def test_sma_plus_atr_is_not_executable(self):
        spec = _make_spec(signals=[
            SignalDefinition(name="sma_200", description="200-day SMA", lookback=200),
            SignalDefinition(name="atr_14", description="14-day ATR", lookback=14),
        ])
        result = _validate(spec)
        assert not result.executable


# ---------------------------------------------------------------------------
# Section E: Regression — existing paths unaffected
# ---------------------------------------------------------------------------


class TestNoRegression:
    def test_sma_crossover_still_executable(self):
        spec = _make_spec(
            entry_rules="Buy when the 50-day SMA crosses above the 200-day SMA.",
            exit_rules="Sell when the 50-day SMA crosses below the 200-day SMA.",
            signals=[
                SignalDefinition(name="sma_50", description="50-day SMA", lookback=50),
                SignalDefinition(name="sma_200", description="200-day SMA", lookback=200),
            ],
        )
        result = _validate(spec)
        assert result.executable, f"Regression: SMA crossover broken. Errors: {result.errors}"

    def test_sma_regime_filter_still_executable(self):
        spec = _make_spec(
            entry_rules="Enter long when price is above the 200-day SMA.",
            exit_rules="Exit when price falls below the 200-day SMA.",
            signals=[
                SignalDefinition(name="sma_200", description="200-day SMA", lookback=200),
            ],
        )
        result = _validate(spec)
        assert result.executable, f"Regression: SMA regime filter broken. Errors: {result.errors}"

    def test_momentum_lookback_still_executable(self):
        spec = _make_spec(
            entry_rules="Enter long when the 252-day return is positive.",
            exit_rules="Exit when the 252-day return is non-positive.",
            signals=[
                SignalDefinition(name="momentum_252", description="252-day momentum", lookback=252),
            ],
        )
        result = _validate(spec)
        assert result.executable, f"Regression: momentum lookback broken. Errors: {result.errors}"

    def test_return_lookback_still_executable(self):
        spec = _make_spec(
            entry_rules="Enter when 252-bar return is positive.",
            exit_rules="Exit when 252-bar return is non-positive.",
            signals=[
                SignalDefinition(name="return_252", description="252-day return", lookback=252),
            ],
        )
        result = _validate(spec)
        assert result.executable, f"Regression: return lookback broken. Errors: {result.errors}"

    def test_sma_plus_momentum_still_rejected(self):
        """Mixing SMA + momentum remains an error (existing behaviour preserved)."""
        spec = _make_spec(
            entry_rules="Enter on composite signal.",
            exit_rules="Exit on composite signal.",
            signals=[
                SignalDefinition(name="sma_200", description="200-day SMA", lookback=200),
                SignalDefinition(name="momentum_252", description="252-day momentum", lookback=252),
            ],
        )
        result = _validate(spec)
        assert not result.executable
