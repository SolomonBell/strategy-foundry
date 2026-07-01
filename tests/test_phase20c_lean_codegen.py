"""Phase 20C — LEAN code generation for RSI, HVOL, and ATR signals.

Tests that the LEAN generator produces real indicator code (no TODO stubs) for:
  - rsi_<lookback>   : RelativeStrengthIndex, mean-reversion entry/exit
  - hvol_<lookback>  : Historical volatility via RollingWindow, log-return std
  - atr_<lookback>   : AverageTrueRange, normalised volatility filter
  - Mixed combos     : RSI + HVOL + momentum — all indicators generated, AND entry

Regression tests confirm SMA crossover and momentum lookback are unaffected.
"""

from __future__ import annotations

import ast
import re
from datetime import date, datetime, timezone

import pytest

from src.compiler.ir import RiskManagementIR, SignalIR, StrategyIR
from src.generators.lean import (
    _build_lean_code,
    _detect_atr_signals,
    _detect_hvol_signals,
    _detect_momentum_signals,
    _detect_rsi_signals,
    _detect_sma_signals,
)


# ---------------------------------------------------------------------------
# Shared IR factory
# ---------------------------------------------------------------------------


def _make_ir(**overrides) -> StrategyIR:
    defaults = dict(
        spec_id="spec-20c-test",
        spec_name="test-strategy-v1",
        spec_version=1,
        hypothesis_id="hyp-20c-test",
        compiled_at=datetime(2026, 6, 30, 12, 0, 0, tzinfo=timezone.utc),
        symbols=["SPY"],
        benchmark="SPY",
        frequency="daily",
        signals=[],
        entry_conditions=["Enter on signal."],
        exit_conditions=["Exit on signal."],
        position_sizing_type="full_position",
        position_sizing_notes="100% SPY.",
        max_position_pct=1.0,
        risk_management=RiskManagementIR(
            max_position_pct=1.0,
            stop_loss_pct=None,
            max_drawdown_cutoff=None,
        ),
        in_sample_start=date(2015, 1, 5),
        in_sample_end=date(2022, 12, 30),
        out_of_sample_start=date(2023, 1, 3),
        out_of_sample_end=date(2024, 12, 31),
        rebalance_frequency="event-driven",
    )
    defaults.update(overrides)
    return StrategyIR(**defaults)


def _code(signals: list[SignalIR], **ir_overrides) -> str:
    ir = _make_ir(signals=signals, **ir_overrides)
    return _build_lean_code(ir, "TestAlgorithm")


def _parse_safe(code: str) -> None:
    """Strip LEAN-only import and assert the rest parses as valid Python."""
    cleaned = re.sub(r"from AlgorithmImports import \*", "pass  # AlgorithmImports", code)
    ast.parse(cleaned)


# ---------------------------------------------------------------------------
# Section A: Signal detector functions
# ---------------------------------------------------------------------------


class TestSignalDetectors:
    def test_detect_rsi_matches_rsi_14(self):
        sigs = [SignalIR("rsi_14", 14, "14-day RSI")]
        assert len(_detect_rsi_signals(sigs)) == 1

    def test_detect_rsi_matches_rsi_2(self):
        sigs = [SignalIR("rsi_2", 2, "2-day RSI")]
        assert len(_detect_rsi_signals(sigs)) == 1

    def test_detect_rsi_rejects_rsi_fourteen(self):
        sigs = [SignalIR("rsi_fourteen", 14, "non-integer")]
        assert _detect_rsi_signals(sigs) == []

    def test_detect_rsi_rejects_rsi_prefix_only(self):
        sigs = [SignalIR("rsi_", 14, "empty suffix")]
        assert _detect_rsi_signals(sigs) == []

    def test_detect_hvol_matches_hvol_63(self):
        sigs = [SignalIR("hvol_63", 63, "63-day HVOL")]
        assert len(_detect_hvol_signals(sigs)) == 1

    def test_detect_hvol_rejects_hvol_foo(self):
        sigs = [SignalIR("hvol_foo", 63, "bad name")]
        assert _detect_hvol_signals(sigs) == []

    def test_detect_atr_matches_atr_14(self):
        sigs = [SignalIR("atr_14", 14, "14-day ATR")]
        assert len(_detect_atr_signals(sigs)) == 1

    def test_detect_atr_rejects_atr_bar(self):
        sigs = [SignalIR("atr_bar", 14, "bad name")]
        assert _detect_atr_signals(sigs) == []

    def test_rsi_not_in_sma_detector(self):
        sigs = [SignalIR("rsi_14", 14, "RSI")]
        assert _detect_sma_signals(sigs) == []

    def test_hvol_not_in_momentum_detector(self):
        sigs = [SignalIR("hvol_63", 63, "HVOL")]
        assert _detect_momentum_signals(sigs) == []


# ---------------------------------------------------------------------------
# Section B: RSI code generation
# ---------------------------------------------------------------------------


class TestRSICodeGeneration:
    def test_rsi_generates_rsi_indicator(self):
        code = _code([SignalIR("rsi_14", 14, "14-day RSI")])
        assert "self.RSI(" in code

    def test_rsi_indicator_uses_correct_lookback(self):
        code = _code([SignalIR("rsi_14", 14, "14-day RSI")])
        assert ", 14," in code or "(\"SPY\", 14" in code

    def test_rsi_indicator_named_correctly(self):
        code = _code([SignalIR("rsi_14", 14, "14-day RSI")])
        assert "self.rsi_14" in code

    def test_rsi_generates_readiness_check(self):
        code = _code([SignalIR("rsi_14", 14, "14-day RSI")])
        assert "rsi_14.IsReady" in code

    def test_rsi_entry_condition_oversold_threshold(self):
        code = _code([SignalIR("rsi_14", 14, "14-day RSI")])
        assert "< 30" in code

    def test_rsi_exit_condition_overbought_threshold(self):
        code = _code([SignalIR("rsi_14", 14, "14-day RSI")])
        assert "> 70" in code

    def test_rsi_reads_current_value(self):
        code = _code([SignalIR("rsi_14", 14, "14-day RSI")])
        assert "rsi_14.Current.Value" in code

    def test_rsi_calls_set_holdings(self):
        code = _code([SignalIR("rsi_14", 14, "14-day RSI")])
        assert "set_holdings" in code

    def test_rsi_calls_liquidate(self):
        code = _code([SignalIR("rsi_14", 14, "14-day RSI")])
        assert "liquidate" in code

    def test_rsi_no_todo_stub_in_indicator_section(self):
        code = _code([SignalIR("rsi_14", 14, "14-day RSI")])
        # The indicator section should not have a TODO for this signal
        assert "TODO: rsi_14" not in code

    def test_rsi_code_is_valid_python(self):
        code = _code([SignalIR("rsi_14", 14, "14-day RSI")])
        _parse_safe(code)

    def test_rsi_different_lookback(self):
        code = _code([SignalIR("rsi_7", 7, "7-day RSI")])
        assert "self.RSI(" in code
        assert "self.rsi_7" in code
        assert "< 30" in code


# ---------------------------------------------------------------------------
# Section C: Historical Volatility (HVOL) code generation
# ---------------------------------------------------------------------------


class TestHVOLCodeGeneration:
    def test_hvol_generates_rolling_window_in_initialize(self):
        code = _code([SignalIR("hvol_63", 63, "63-day HVOL")])
        # Window needs lookback+1 closes to compute lookback returns
        assert "RollingWindow[float](64)" in code

    def test_hvol_named_window_correctly(self):
        code = _code([SignalIR("hvol_63", 63, "63-day HVOL")])
        assert "_hvol_63_closes" in code

    def test_hvol_updates_window_in_on_data(self):
        code = _code([SignalIR("hvol_63", 63, "63-day HVOL")])
        assert "_hvol_63_closes.Add(" in code

    def test_hvol_checks_window_readiness(self):
        code = _code([SignalIR("hvol_63", 63, "63-day HVOL")])
        assert "_hvol_63_closes.IsReady" in code

    def test_hvol_generates_volatility_value(self):
        code = _code([SignalIR("hvol_63", 63, "63-day HVOL")])
        assert "hvol_63_val" in code

    def test_hvol_annualizes_volatility(self):
        code = _code([SignalIR("hvol_63", 63, "63-day HVOL")])
        assert "252 ** 0.5" in code or "252**0.5" in code

    def test_hvol_entry_low_vol_threshold(self):
        code = _code([SignalIR("hvol_63", 63, "63-day HVOL")])
        assert "< 0.20" in code

    def test_hvol_exit_high_vol_threshold(self):
        code = _code([SignalIR("hvol_63", 63, "63-day HVOL")])
        assert "> 0.30" in code

    def test_hvol_calls_set_holdings(self):
        code = _code([SignalIR("hvol_63", 63, "63-day HVOL")])
        assert "set_holdings" in code

    def test_hvol_calls_liquidate(self):
        code = _code([SignalIR("hvol_63", 63, "63-day HVOL")])
        assert "liquidate" in code

    def test_hvol_no_todo_stub(self):
        code = _code([SignalIR("hvol_63", 63, "63-day HVOL")])
        assert "TODO: hvol_63" not in code

    def test_hvol_code_is_valid_python(self):
        code = _code([SignalIR("hvol_63", 63, "63-day HVOL")])
        _parse_safe(code)

    def test_hvol_window_size_varies_with_lookback(self):
        code = _code([SignalIR("hvol_21", 21, "21-day HVOL")])
        assert "RollingWindow[float](22)" in code


# ---------------------------------------------------------------------------
# Section D: ATR code generation
# ---------------------------------------------------------------------------


class TestATRCodeGeneration:
    def test_atr_generates_atr_indicator(self):
        code = _code([SignalIR("atr_14", 14, "14-day ATR")])
        assert "self.ATR(" in code

    def test_atr_indicator_named_correctly(self):
        code = _code([SignalIR("atr_14", 14, "14-day ATR")])
        assert "self.atr_14" in code

    def test_atr_uses_correct_lookback(self):
        code = _code([SignalIR("atr_14", 14, "14-day ATR")])
        assert ", 14," in code or "(\"SPY\", 14" in code

    def test_atr_generates_readiness_check(self):
        code = _code([SignalIR("atr_14", 14, "14-day ATR")])
        assert "atr_14.IsReady" in code

    def test_atr_reads_current_value(self):
        code = _code([SignalIR("atr_14", 14, "14-day ATR")])
        assert "atr_14.Current.Value" in code

    def test_atr_generates_normalised_percentage(self):
        code = _code([SignalIR("atr_14", 14, "14-day ATR")])
        # ATR as % of price
        assert "atr_14_pct" in code or "/ " in code

    def test_atr_entry_low_vol_condition(self):
        code = _code([SignalIR("atr_14", 14, "14-day ATR")])
        assert "atr_14_entry" in code

    def test_atr_exit_high_vol_condition(self):
        code = _code([SignalIR("atr_14", 14, "14-day ATR")])
        assert "atr_14_exit" in code

    def test_atr_calls_set_holdings(self):
        code = _code([SignalIR("atr_14", 14, "14-day ATR")])
        assert "set_holdings" in code

    def test_atr_calls_liquidate(self):
        code = _code([SignalIR("atr_14", 14, "14-day ATR")])
        assert "liquidate" in code

    def test_atr_no_todo_stub(self):
        code = _code([SignalIR("atr_14", 14, "14-day ATR")])
        assert "TODO: atr_14" not in code

    def test_atr_code_is_valid_python(self):
        code = _code([SignalIR("atr_14", 14, "14-day ATR")])
        _parse_safe(code)


# ---------------------------------------------------------------------------
# Section E: Mixed signal (RSI + HVOL + momentum) composite strategy
# ---------------------------------------------------------------------------


class TestMixedOscillatorStrategy:
    @pytest.fixture
    def mixed_ir(self):
        return _make_ir(signals=[
            SignalIR("rsi_14", 14, "14-day RSI"),
            SignalIR("hvol_63", 63, "63-day HVOL"),
            SignalIR("momentum_252", 252, "252-day momentum"),
        ])

    def test_mixed_generates_rsi_indicator(self, mixed_ir):
        code = _build_lean_code(mixed_ir, "TestAlgorithm")
        assert "self.RSI(" in code

    def test_mixed_generates_hvol_window(self, mixed_ir):
        code = _build_lean_code(mixed_ir, "TestAlgorithm")
        assert "_hvol_63_closes" in code

    def test_mixed_generates_momentum_window(self, mixed_ir):
        code = _build_lean_code(mixed_ir, "TestAlgorithm")
        assert "momentum_252_window" in code

    def test_mixed_all_readiness_checks_present(self, mixed_ir):
        code = _build_lean_code(mixed_ir, "TestAlgorithm")
        assert "rsi_14.IsReady" in code
        assert "_hvol_63_closes.IsReady" in code
        assert "momentum_252_window.IsReady" in code

    def test_mixed_rsi_entry_condition(self, mixed_ir):
        code = _build_lean_code(mixed_ir, "TestAlgorithm")
        assert "rsi_14_entry" in code

    def test_mixed_hvol_entry_condition(self, mixed_ir):
        code = _build_lean_code(mixed_ir, "TestAlgorithm")
        assert "hvol_63_entry" in code

    def test_mixed_momentum_entry_condition(self, mixed_ir):
        code = _build_lean_code(mixed_ir, "TestAlgorithm")
        assert "momentum_252_entry" in code

    def test_mixed_and_entry_logic(self, mixed_ir):
        code = _build_lean_code(mixed_ir, "TestAlgorithm")
        # Entry must use AND logic (all signals agree)
        assert "rsi_14_entry and" in code or "and rsi_14_entry" in code

    def test_mixed_no_todo_stubs_for_known_signals(self, mixed_ir):
        code = _build_lean_code(mixed_ir, "TestAlgorithm")
        assert "TODO: rsi_14" not in code
        assert "TODO: hvol_63" not in code
        assert "TODO: momentum_252" not in code

    def test_mixed_code_is_valid_python(self, mixed_ir):
        code = _build_lean_code(mixed_ir, "TestAlgorithm")
        _parse_safe(code)

    def test_mixed_calls_set_holdings(self, mixed_ir):
        code = _build_lean_code(mixed_ir, "TestAlgorithm")
        assert "set_holdings" in code

    def test_mixed_calls_liquidate(self, mixed_ir):
        code = _build_lean_code(mixed_ir, "TestAlgorithm")
        assert "liquidate" in code


# ---------------------------------------------------------------------------
# Section F: Regression — existing SMA and momentum paths unaffected
# ---------------------------------------------------------------------------


class TestNoRegression:
    def test_sma_crossover_still_generates_sma_indicators(self):
        code = _code([
            SignalIR("sma_50", 50, "50-day SMA"),
            SignalIR("sma_200", 200, "200-day SMA"),
        ])
        assert "self.SMA(" in code
        assert "self.sma_50" in code
        assert "self.sma_200" in code

    def test_sma_crossover_still_generates_crossover_logic(self):
        code = _code([
            SignalIR("sma_50", 50, "50-day SMA"),
            SignalIR("sma_200", 200, "200-day SMA"),
        ])
        assert "fast > slow" in code
        assert "fast < slow" in code

    def test_momentum_still_generates_rolling_window(self):
        code = _code(
            [SignalIR("momentum_252", 252, "252-day momentum")],
            entry_conditions=["Enter when return is positive."],
            exit_conditions=["Exit when return is non-positive."],
        )
        assert "RollingWindow[float](253)" in code
        assert "momentum_252_window" in code

    def test_sma_code_is_still_valid_python(self):
        code = _code([
            SignalIR("sma_50", 50, "50-day SMA"),
            SignalIR("sma_200", 200, "200-day SMA"),
        ])
        _parse_safe(code)

    def test_rsi_does_not_interfere_with_sma_when_both_absent(self):
        """Pure RSI spec: no SMA indicators generated."""
        code = _code([SignalIR("rsi_14", 14, "14-day RSI")])
        # SMA-crossover helpers should not appear
        assert "fast > slow" not in code
        assert "sma_50" not in code

    def test_other_truly_unknown_signals_still_get_todo_stubs(self):
        """Signals that match no known pattern still emit TODO stubs."""
        code = _code([SignalIR("unknown_signal_99", 99, "custom signal")])
        assert "TODO" in code

    def test_generator_metadata_includes_rsi_count(self):
        from src.generators import LeanProjectGenerator
        ir = _make_ir(signals=[SignalIR("rsi_14", 14, "14-day RSI")])
        gc = LeanProjectGenerator().generate(ir)
        assert "rsi_signal_count" in gc.metadata
        assert gc.metadata["rsi_signal_count"] == 1

    def test_generator_metadata_includes_hvol_count(self):
        from src.generators import LeanProjectGenerator
        ir = _make_ir(signals=[SignalIR("hvol_63", 63, "63-day HVOL")])
        gc = LeanProjectGenerator().generate(ir)
        assert "hvol_signal_count" in gc.metadata
        assert gc.metadata["hvol_signal_count"] == 1

    def test_generator_metadata_includes_atr_count(self):
        from src.generators import LeanProjectGenerator
        ir = _make_ir(signals=[SignalIR("atr_14", 14, "14-day ATR")])
        gc = LeanProjectGenerator().generate(ir)
        assert "atr_signal_count" in gc.metadata
        assert gc.metadata["atr_signal_count"] == 1
