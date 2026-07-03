"""Phase 24E — Multi-symbol oscillator / momentum code generation (TDD).

Root cause: lean.py generator produces an empty on_data stub (pass) when a
strategy has oscillator or return/momentum signals with a multi-symbol universe.

The specific failing campaign had:
  signals   : return_126 (RETURN_LOOKBACK) + hvol_63 (HISTORICAL_VOLATILITY)
  universe  : SPY, QQQ, TLT, GLD  (4 symbols)
  result    : on_data = pass  →  zero trades executed

Tests written before fix (they must fail first, then pass after fix).

Sections:
  A. Root-cause reproduction — multi-symbol hvol + return_lookback produces stub
  B. Initialize — per-symbol windows for multi-symbol oscillator
  C. on_data — real trading logic generated (no TODO, no pass)
  D. Specific signal families — hvol, return, rsi, atr, combinations
  E. Single-symbol paths unaffected (regression)
  F. Executability validator reports correctly for multi-symbol oscillator
  G. Multi-symbol pure momentum (return/momentum without oscillator)
  H. Valid Python syntax
  I. Campaign-level regression test (exact failing spec)
"""

from __future__ import annotations

import ast
import re
from datetime import date, datetime, timezone

from src.compiler.ir import RiskManagementIR, SignalIR, StrategyIR
from src.generators.lean import _build_lean_code


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_MULTI_SYMBOLS = ["SPY", "QQQ", "TLT", "GLD"]


def _make_ir(**overrides) -> StrategyIR:
    defaults = dict(
        spec_id="spec-24e-test",
        spec_name="multi-oscillator-v1",
        spec_version=1,
        hypothesis_id="hyp-24e-test",
        compiled_at=datetime(2026, 7, 3, 12, 0, 0, tzinfo=timezone.utc),
        symbols=["SPY"],
        benchmark="SPY",
        frequency="daily",
        signals=[],
        entry_conditions=["Enter when composite score exceeds 0.15."],
        exit_conditions=["Exit when score falls below -0.05."],
        position_sizing_type="full_position",
        position_sizing_notes="Fixed fraction: 100% per position",
        max_position_pct=1.0,
        risk_management=RiskManagementIR(
            max_position_pct=1.0,
            stop_loss_pct=None,
            max_drawdown_cutoff=None,
        ),
        in_sample_start=date(2015, 1, 5),
        in_sample_end=date(2020, 12, 31),
        out_of_sample_start=date(2021, 1, 1),
        out_of_sample_end=date(2023, 12, 31),
        rebalance_frequency="daily",
    )
    defaults.update(overrides)
    return StrategyIR(**defaults)


def _code(signals: list[SignalIR], symbols: list[str] = None, **ir_kw) -> str:
    sym = symbols if symbols is not None else ["SPY"]
    ir = _make_ir(signals=signals, symbols=sym, **ir_kw)
    return _build_lean_code(ir, "MultiOscillatorAlgorithm")


def _parse_safe(code: str) -> None:
    """Assert the generated code is valid Python (strips LEAN-only import)."""
    cleaned = re.sub(r"from AlgorithmImports import \*", "pass  # AlgorithmImports", code)
    ast.parse(cleaned)


def _multi_hvol_return_signals() -> list[SignalIR]:
    return [
        SignalIR(name="return_126", lookback=126, description="6m-momentum"),
        SignalIR(name="hvol_63", lookback=63, description="3m-volatility-filter"),
    ]


# ===========================================================================
# Section A: Root-cause reproduction
# ===========================================================================


class TestRootCauseReproduction:
    """These reproduce the exact failing scenario from the campaign."""

    def test_multi_symbol_hvol_return_does_not_produce_stub(self):
        """Root-cause: multi-symbol hvol+return used to produce 'pass' stub."""
        code = _code(_multi_hvol_return_signals(), symbols=_MULTI_SYMBOLS)
        assert "TODO: Implement on_data logic" not in code

    def test_multi_symbol_hvol_return_on_data_is_not_just_pass(self):
        code = _code(_multi_hvol_return_signals(), symbols=_MULTI_SYMBOLS)
        # on_data must contain real logic, not just 'pass'
        on_data_section = code.split("def on_data")[1] if "def on_data" in code else ""
        assert "self.set_holdings" in on_data_section or "self.liquidate" in on_data_section

    def test_multi_symbol_hvol_return_sets_holdings(self):
        code = _code(_multi_hvol_return_signals(), symbols=_MULTI_SYMBOLS)
        assert "set_holdings" in code

    def test_multi_symbol_hvol_return_liquidates(self):
        code = _code(_multi_hvol_return_signals(), symbols=_MULTI_SYMBOLS)
        assert "liquidate" in code

    def test_multi_symbol_hvol_return_all_symbols_in_code(self):
        code = _code(_multi_hvol_return_signals(), symbols=_MULTI_SYMBOLS)
        for sym in _MULTI_SYMBOLS:
            assert sym in code


# ===========================================================================
# Section B: Initialize — per-symbol windows
# ===========================================================================


class TestInitializeMultiSymbol:
    def test_hvol_init_creates_per_symbol_dict(self):
        """hvol windows should be per-symbol dict, not a single RollingWindow."""
        code = _code(
            [SignalIR(name="hvol_63", lookback=63, description="vol")],
            symbols=_MULTI_SYMBOLS,
        )
        init_section = code.split("def initialize")[1].split("def on_data")[0]
        # Should reference symbol keys, not just a bare RollingWindow assignment
        # The dict form looks like: {" or key-based initialization
        assert "SPY" in init_section

    def test_return_lookback_init_creates_per_symbol_dict(self):
        code = _code(
            [SignalIR(name="return_126", lookback=126, description="momentum")],
            symbols=_MULTI_SYMBOLS,
        )
        init_section = code.split("def initialize")[1].split("def on_data")[0]
        assert "SPY" in init_section

    def test_rsi_init_creates_per_symbol_indicators(self):
        code = _code(
            [SignalIR(name="rsi_14", lookback=14, description="rsi")],
            symbols=_MULTI_SYMBOLS,
        )
        init_section = code.split("def initialize")[1].split("def on_data")[0]
        assert "SPY" in init_section

    def test_atr_init_creates_per_symbol_indicators(self):
        code = _code(
            [SignalIR(name="atr_14", lookback=14, description="atr")],
            symbols=_MULTI_SYMBOLS,
        )
        init_section = code.split("def initialize")[1].split("def on_data")[0]
        assert "SPY" in init_section

    def test_hvol_window_size_correct(self):
        """HVOL window size must be lookback+1 to hold N+1 closes."""
        code = _code(
            [SignalIR(name="hvol_63", lookback=63, description="vol")],
            symbols=_MULTI_SYMBOLS,
        )
        assert "64" in code  # lookback+1 = 63+1

    def test_return_window_size_correct(self):
        code = _code(
            [SignalIR(name="return_126", lookback=126, description="momentum")],
            symbols=_MULTI_SYMBOLS,
        )
        assert "127" in code  # lookback+1 = 126+1

    def test_all_symbols_in_hvol_dict(self):
        code = _code(
            [SignalIR(name="hvol_20", lookback=20, description="vol")],
            symbols=["SPY", "TLT"],
        )
        init_section = code.split("def initialize")[1].split("def on_data")[0]
        assert "SPY" in init_section
        assert "TLT" in init_section


# ===========================================================================
# Section C: on_data — real trading logic
# ===========================================================================


class TestOnDataMultiSymbol:
    def test_on_data_updates_windows_for_all_symbols(self):
        code = _code(_multi_hvol_return_signals(), symbols=_MULTI_SYMBOLS)
        on_data = code.split("def on_data")[1]
        # Window updates should happen inside a symbol loop
        assert ".Add(" in on_data

    def test_on_data_checks_readiness_per_symbol(self):
        code = _code(_multi_hvol_return_signals(), symbols=_MULTI_SYMBOLS)
        on_data = code.split("def on_data")[1]
        assert "IsReady" in on_data

    def test_on_data_computes_hvol_per_symbol(self):
        code = _code(
            [SignalIR(name="hvol_63", lookback=63, description="vol")],
            symbols=_MULTI_SYMBOLS,
        )
        on_data = code.split("def on_data")[1]
        # HVOL computation involves variance/std calculation
        assert "252" in on_data  # annualisation factor

    def test_on_data_computes_momentum_per_symbol(self):
        code = _code(
            [SignalIR(name="return_126", lookback=126, description="mom")],
            symbols=_MULTI_SYMBOLS,
        )
        on_data = code.split("def on_data")[1]
        # Momentum window access [0] (current) and [lookback] (past)
        assert "[0]" in on_data

    def test_on_data_selects_best_symbol(self):
        code = _code(_multi_hvol_return_signals(), symbols=_MULTI_SYMBOLS)
        on_data = code.split("def on_data")[1]
        # Must score and select a best symbol
        assert "max(" in on_data or "best" in on_data.lower()

    def test_on_data_liquidates_non_held_symbols(self):
        code = _code(_multi_hvol_return_signals(), symbols=_MULTI_SYMBOLS)
        on_data = code.split("def on_data")[1]
        assert "liquidate" in on_data

    def test_on_data_handles_no_qualifying_symbols(self):
        """When no symbols qualify, all positions should be liquidated."""
        code = _code(_multi_hvol_return_signals(), symbols=_MULTI_SYMBOLS)
        on_data = code.split("def on_data")[1]
        # Should have a fallback (else branch) that liquidates
        assert "liquidate" in on_data


# ===========================================================================
# Section D: Signal family coverage
# ===========================================================================


class TestSignalFamilyCoverage:
    def test_multi_symbol_hvol_only(self):
        code = _code(
            [SignalIR(name="hvol_20", lookback=20, description="vol")],
            symbols=_MULTI_SYMBOLS,
        )
        assert "set_holdings" in code or "liquidate" in code
        assert "TODO: Implement on_data" not in code

    def test_multi_symbol_rsi_only(self):
        code = _code(
            [SignalIR(name="rsi_14", lookback=14, description="rsi")],
            symbols=_MULTI_SYMBOLS,
        )
        assert "set_holdings" in code or "liquidate" in code
        assert "TODO: Implement on_data" not in code

    def test_multi_symbol_atr_only(self):
        code = _code(
            [SignalIR(name="atr_14", lookback=14, description="atr")],
            symbols=_MULTI_SYMBOLS,
        )
        assert "set_holdings" in code or "liquidate" in code
        assert "TODO: Implement on_data" not in code

    def test_multi_symbol_rsi_plus_hvol(self):
        code = _code(
            [
                SignalIR(name="rsi_14", lookback=14, description="rsi"),
                SignalIR(name="hvol_20", lookback=20, description="vol"),
            ],
            symbols=_MULTI_SYMBOLS,
        )
        assert "TODO: Implement on_data" not in code

    def test_multi_symbol_rsi_plus_return_lookback(self):
        code = _code(
            [
                SignalIR(name="rsi_14", lookback=14, description="rsi"),
                SignalIR(name="return_63", lookback=63, description="mom"),
            ],
            symbols=_MULTI_SYMBOLS,
        )
        assert "TODO: Implement on_data" not in code

    def test_multi_symbol_three_signals(self):
        code = _code(
            [
                SignalIR(name="hvol_20", lookback=20, description="vol"),
                SignalIR(name="rsi_14", lookback=14, description="rsi"),
                SignalIR(name="return_63", lookback=63, description="mom"),
            ],
            symbols=_MULTI_SYMBOLS,
        )
        assert "TODO: Implement on_data" not in code


# ===========================================================================
# Section E: Single-symbol paths unaffected (regression)
# ===========================================================================


class TestSingleSymbolRegression:
    def test_single_symbol_hvol_oscillator_unchanged(self):
        code = _code(
            [SignalIR(name="hvol_63", lookback=63, description="vol")],
            symbols=["SPY"],
        )
        assert "TODO: Implement on_data" not in code
        assert "set_holdings" in code or "liquidate" in code

    def test_single_symbol_rsi_unchanged(self):
        code = _code(
            [SignalIR(name="rsi_14", lookback=14, description="rsi")],
            symbols=["SPY"],
        )
        assert "TODO: Implement on_data" not in code

    def test_single_symbol_return_lookback_unchanged(self):
        code = _code(
            [SignalIR(name="return_126", lookback=126, description="mom")],
            symbols=["SPY"],
            entry_conditions=["Enter when return is positive"],
            exit_conditions=["Exit when return is negative"],
        )
        assert "TODO: Implement on_data" not in code

    def test_single_symbol_sma_crossover_unchanged(self):
        code = _code(
            [
                SignalIR(name="sma_50", lookback=50, description="fast"),
                SignalIR(name="sma_200", lookback=200, description="slow"),
            ],
            symbols=["SPY"],
        )
        assert "fast > slow" in code or "sma_50" in code

    def test_multi_symbol_sma_crossover_unchanged(self):
        code = _code(
            [
                SignalIR(name="sma_50", lookback=50, description="fast"),
                SignalIR(name="sma_200", lookback=200, description="slow"),
            ],
            symbols=_MULTI_SYMBOLS,
        )
        # Multi-SMA should still work
        assert "sma_50" in code


# ===========================================================================
# Section F: Executability validator
# ===========================================================================


class TestExecutabilityValidator:
    def _make_spec(self, signals_list: list[tuple[str, int]], universe: list[str]):
        from src.core.models import SignalDefinition, StrategySpec

        signals = [SignalDefinition(name=n, lookback=lb, description=n) for n, lb in signals_list]
        return StrategySpec(
            hypothesis_id="hyp-24e-validator-test",
            name="test-multi-oscillator",
            description="test",
            universe=universe,
            in_sample_start="2015-01-05",
            in_sample_end="2020-12-31",
            out_of_sample_start="2021-01-01",
            out_of_sample_end="2023-12-31",
            entry_rules="Enter when composite weighted score exceeds 0.15. Factors: return_126, hvol_63.",
            exit_rules="Exit when composite weighted score falls below -0.05.",
            position_sizing="Fixed fraction: 100% per position",
            max_position_pct=1.0,
            signals=signals,
            benchmark="SPY",
            data_frequency="daily",
        )

    def test_multi_symbol_oscillator_reported_as_executable(self):
        from src.strategy.executability_validator import StrategyExecutabilityValidator

        spec = self._make_spec(
            [("return_126", 126), ("hvol_63", 63)], universe=_MULTI_SYMBOLS
        )
        result = StrategyExecutabilityValidator().validate(spec)
        assert result.executable, f"Expected executable, got errors: {result.errors}"

    def test_multi_symbol_rsi_reported_as_executable(self):
        from src.strategy.executability_validator import StrategyExecutabilityValidator

        spec = self._make_spec([("rsi_14", 14)], universe=_MULTI_SYMBOLS)
        result = StrategyExecutabilityValidator().validate(spec)
        assert result.executable

    def test_multi_symbol_hvol_only_reported_as_executable(self):
        from src.strategy.executability_validator import StrategyExecutabilityValidator

        spec = self._make_spec([("hvol_20", 20)], universe=_MULTI_SYMBOLS)
        result = StrategyExecutabilityValidator().validate(spec)
        assert result.executable


# ===========================================================================
# Section G: Multi-symbol pure momentum
# ===========================================================================


class TestMultiSymbolPureMomentum:
    def test_multi_symbol_return_only_not_stub(self):
        """A strategy with only return_N signals and multi-symbol should generate code."""
        code = _code(
            [SignalIR(name="return_126", lookback=126, description="mom")],
            symbols=_MULTI_SYMBOLS,
            entry_conditions=["Enter when momentum is positive"],
            exit_conditions=["Exit when momentum is negative"],
        )
        assert "TODO: Implement on_data" not in code
        assert "set_holdings" in code or "liquidate" in code

    def test_multi_symbol_momentum_only_not_stub(self):
        code = _code(
            [SignalIR(name="momentum_252", lookback=252, description="12m-mom")],
            symbols=_MULTI_SYMBOLS,
            entry_conditions=["Enter when momentum exceeds zero"],
            exit_conditions=["Exit when momentum falls below zero"],
        )
        assert "TODO: Implement on_data" not in code


# ===========================================================================
# Section H: Valid Python syntax
# ===========================================================================


class TestValidSyntax:
    def test_multi_symbol_hvol_return_valid_python(self):
        code = _code(_multi_hvol_return_signals(), symbols=_MULTI_SYMBOLS)
        _parse_safe(code)

    def test_multi_symbol_hvol_only_valid_python(self):
        code = _code(
            [SignalIR(name="hvol_20", lookback=20, description="vol")],
            symbols=_MULTI_SYMBOLS,
        )
        _parse_safe(code)

    def test_multi_symbol_rsi_valid_python(self):
        code = _code(
            [SignalIR(name="rsi_14", lookback=14, description="rsi")],
            symbols=_MULTI_SYMBOLS,
        )
        _parse_safe(code)

    def test_multi_symbol_atr_valid_python(self):
        code = _code(
            [SignalIR(name="atr_14", lookback=14, description="atr")],
            symbols=_MULTI_SYMBOLS,
        )
        _parse_safe(code)

    def test_multi_symbol_three_signal_valid_python(self):
        code = _code(
            [
                SignalIR(name="hvol_20", lookback=20, description="vol"),
                SignalIR(name="rsi_14", lookback=14, description="rsi"),
                SignalIR(name="return_63", lookback=63, description="mom"),
            ],
            symbols=_MULTI_SYMBOLS,
        )
        _parse_safe(code)

    def test_multi_symbol_pure_momentum_valid_python(self):
        code = _code(
            [SignalIR(name="return_126", lookback=126, description="mom")],
            symbols=_MULTI_SYMBOLS,
            entry_conditions=["Enter when positive"],
            exit_conditions=["Exit when negative"],
        )
        _parse_safe(code)


# ===========================================================================
# Section I: Campaign-level regression (exact failing spec)
# ===========================================================================


class TestCampaignRegressionExact:
    """Reproduce the exact strategy spec that triggered the 'lean backtest exited with code 1'."""

    def _build_exact_ir(self) -> "StrategyIR":
        return _make_ir(
            spec_name="dual-regime-momentum-volatility-v1",
            symbols=["SPY", "QQQ", "TLT", "GLD"],
            signals=[
                SignalIR(name="return_126", lookback=126, description="6m-momentum"),
                SignalIR(name="hvol_63", lookback=63, description="3m-volatility-filter"),
            ],
            entry_conditions=[
                "Enter when composite weighted score exceeds 0.15",
                "Factors: return_126 (weight=0.6), hvol_63 (weight=0.4)",
            ],
            exit_conditions=[
                "Exit when composite weighted score falls below -0.05",
                "Factors: return_126 (weight=0.6), hvol_63 (weight=0.4)",
            ],
            benchmark="SPY",
            max_position_pct=1.0,
        )

    def test_exact_strategy_generates_on_data_with_logic(self):
        ir = self._build_exact_ir()
        code = _build_lean_code(ir, "DualRegimeMomentumVolatilityV1Algorithm")
        assert "TODO: Implement on_data logic" not in code
        on_data = code.split("def on_data")[1]
        assert "set_holdings" in on_data or "liquidate" in on_data

    def test_exact_strategy_initialize_has_per_symbol_hvol_window(self):
        ir = self._build_exact_ir()
        code = _build_lean_code(ir, "DualRegimeMomentumVolatilityV1Algorithm")
        init = code.split("def initialize")[1].split("def on_data")[0]
        # Must reference all 4 symbols in initialization
        for sym in ["SPY", "QQQ", "TLT", "GLD"]:
            assert sym in init

    def test_exact_strategy_valid_python(self):
        ir = self._build_exact_ir()
        code = _build_lean_code(ir, "DualRegimeMomentumVolatilityV1Algorithm")
        _parse_safe(code)

    def test_exact_strategy_no_stub_comment(self):
        ir = self._build_exact_ir()
        code = _build_lean_code(ir, "DualRegimeMomentumVolatilityV1Algorithm")
        assert "No SMA or return/momentum signals" not in code

    def test_exact_strategy_contains_all_four_symbols_in_on_data(self):
        ir = self._build_exact_ir()
        code = _build_lean_code(ir, "DualRegimeMomentumVolatilityV1Algorithm")
        on_data = code.split("def on_data")[1]
        # All 4 symbols should appear in on_data
        assert "SPY" in on_data or "symbols" in on_data  # either listed directly or via variable
