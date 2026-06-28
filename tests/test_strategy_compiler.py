"""Tests for src/compiler/compiler.py — StrategyCompiler."""

from datetime import date

import pytest

from src.compiler.compiler import StrategyCompiler, _classify_position_sizing, _split_conditions
from src.compiler.ir import CompilationError, StrategyIR
from src.core.enums import DataFrequency
from src.core.models import SignalDefinition, StrategySpec
from src.strategies import load_strategy_spec

EXAMPLE_SPEC_PATH = "examples/specs/spy_momentum_demo.json"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_spec(**overrides) -> StrategySpec:
    spec = StrategySpec(
        hypothesis_id="hyp-test-abc",
        name="compiler-test-v1",
        description="Compiler test strategy.",
        universe=["SPY"],
        in_sample_start=date(2015, 1, 5),
        in_sample_end=date(2021, 12, 31),
        out_of_sample_start=date(2022, 1, 3),
        out_of_sample_end=date(2024, 12, 31),
        entry_rules="Buy when signal crosses above threshold. Execute at next open.",
        exit_rules="Sell when signal crosses below threshold. Execute at next open.",
        position_sizing="100% of portfolio in SPY when in position.",
        max_position_pct=1.0,
        benchmark="SPY",
        stop_loss_pct=-0.08,
        data_frequency=DataFrequency.DAILY,
        rebalance_frequency="event-driven",
        signals=[
            SignalDefinition(name="sma_50", description="50-day SMA", lookback=50),
        ],
    )
    for attr, value in overrides.items():
        object.__setattr__(spec, attr, value)
    return spec


# ---------------------------------------------------------------------------
# _split_conditions helper
# ---------------------------------------------------------------------------


def test_split_conditions_single_sentence():
    result = _split_conditions("Buy when golden cross occurs")
    assert result == ["Buy when golden cross occurs"]


def test_split_conditions_two_sentences():
    result = _split_conditions("Buy on signal. Evaluate at close.")
    assert len(result) == 2


def test_split_conditions_strips_trailing_period():
    result = _split_conditions("Buy now.")
    assert result[0] == "Buy now"


def test_split_conditions_empty_string():
    result = _split_conditions("")
    assert result == []


def test_split_conditions_whitespace_only():
    result = _split_conditions("   ")
    assert result == []


def test_split_conditions_preserves_semicolons_within_sentence():
    result = _split_conditions("Execute at close; confirm at open.")
    # Semicolons within a sentence are not split points
    assert len(result) == 1
    assert "close" in result[0]


# ---------------------------------------------------------------------------
# _classify_position_sizing helper
# ---------------------------------------------------------------------------


def test_classify_full_position_pct_one():
    spec = _make_spec(max_position_pct=1.0, universe=["SPY"])
    assert _classify_position_sizing(spec) == "full_position"


def test_classify_equal_weight_two_assets():
    spec = _make_spec(max_position_pct=0.5, universe=["SPY", "QQQ"])
    assert _classify_position_sizing(spec) == "equal_weight"


def test_classify_equal_weight_three_assets():
    spec = _make_spec(max_position_pct=round(1 / 3, 6), universe=["SPY", "QQQ", "IWM"])
    # 1/3 ≈ 0.333333 — close enough to equal_weight
    assert _classify_position_sizing(spec) == "equal_weight"


def test_classify_fractional():
    spec = _make_spec(max_position_pct=0.25, universe=["SPY", "QQQ"])
    assert _classify_position_sizing(spec) == "fractional"


def test_classify_fractional_single_asset_below_one():
    spec = _make_spec(max_position_pct=0.5, universe=["SPY"])
    assert _classify_position_sizing(spec) == "fractional"


# ---------------------------------------------------------------------------
# StrategyCompiler.compile — happy path
# ---------------------------------------------------------------------------


def test_compile_returns_strategy_ir():
    ir = StrategyCompiler().compile(_make_spec())
    assert isinstance(ir, StrategyIR)


def test_compile_spec_id_matches():
    spec = _make_spec()
    ir = StrategyCompiler().compile(spec)
    assert ir.spec_id == spec.id


def test_compile_spec_name_matches():
    spec = _make_spec()
    ir = StrategyCompiler().compile(spec)
    assert ir.spec_name == spec.name


def test_compile_spec_version_matches():
    spec = _make_spec()
    ir = StrategyCompiler().compile(spec)
    assert ir.spec_version == spec.version


def test_compile_hypothesis_id_matches():
    spec = _make_spec()
    ir = StrategyCompiler().compile(spec)
    assert ir.hypothesis_id == spec.hypothesis_id


def test_compile_symbols_match_universe():
    spec = _make_spec(universe=["SPY", "QQQ"])
    ir = StrategyCompiler().compile(spec)
    assert ir.symbols == ["SPY", "QQQ"]


def test_compile_benchmark_matches():
    spec = _make_spec(benchmark="QQQ")
    ir = StrategyCompiler().compile(spec)
    assert ir.benchmark == "QQQ"


def test_compile_frequency_matches():
    spec = _make_spec(data_frequency=DataFrequency.WEEKLY)
    ir = StrategyCompiler().compile(spec)
    assert ir.frequency == "weekly"


def test_compile_signals_count():
    spec = _make_spec(signals=[
        SignalDefinition("sma_50", "50-day SMA", 50),
        SignalDefinition("sma_200", "200-day SMA", 200),
    ])
    ir = StrategyCompiler().compile(spec)
    assert len(ir.signals) == 2


def test_compile_signal_fields_match():
    spec = _make_spec(signals=[SignalDefinition("rsi_14", "RSI-14", 14)])
    ir = StrategyCompiler().compile(spec)
    assert ir.signals[0].name == "rsi_14"
    assert ir.signals[0].lookback == 14
    assert ir.signals[0].description == "RSI-14"


def test_compile_empty_signals():
    spec = _make_spec(signals=[])
    ir = StrategyCompiler().compile(spec)
    assert ir.signals == []


def test_compile_entry_conditions_is_list():
    ir = StrategyCompiler().compile(_make_spec())
    assert isinstance(ir.entry_conditions, list)
    assert len(ir.entry_conditions) >= 1


def test_compile_exit_conditions_is_list():
    ir = StrategyCompiler().compile(_make_spec())
    assert isinstance(ir.exit_conditions, list)
    assert len(ir.exit_conditions) >= 1


def test_compile_dates_match_spec():
    spec = _make_spec()
    ir = StrategyCompiler().compile(spec)
    assert ir.in_sample_start == spec.in_sample_start
    assert ir.in_sample_end == spec.in_sample_end
    assert ir.out_of_sample_start == spec.out_of_sample_start
    assert ir.out_of_sample_end == spec.out_of_sample_end


def test_compile_rebalance_frequency_matches():
    spec = _make_spec(rebalance_frequency="monthly")
    ir = StrategyCompiler().compile(spec)
    assert ir.rebalance_frequency == "monthly"


def test_compile_position_sizing_type_full():
    spec = _make_spec(max_position_pct=1.0, universe=["SPY"])
    ir = StrategyCompiler().compile(spec)
    assert ir.position_sizing_type == "full_position"


def test_compile_position_sizing_notes_preserved():
    spec = _make_spec(position_sizing="Equal-weight allocation.")
    ir = StrategyCompiler().compile(spec)
    assert ir.position_sizing_notes == "Equal-weight allocation."


def test_compile_max_position_pct_matches():
    spec = _make_spec(max_position_pct=0.25)
    ir = StrategyCompiler().compile(spec)
    assert ir.max_position_pct == 0.25


def test_compile_risk_stop_loss_matches():
    spec = _make_spec(stop_loss_pct=-0.10)
    ir = StrategyCompiler().compile(spec)
    assert ir.risk_management.stop_loss_pct == -0.10


def test_compile_risk_stop_loss_none():
    spec = _make_spec(stop_loss_pct=None)
    ir = StrategyCompiler().compile(spec)
    assert ir.risk_management.stop_loss_pct is None


def test_compile_compiled_at_is_set():
    ir = StrategyCompiler().compile(_make_spec())
    assert ir.compiled_at is not None


# ---------------------------------------------------------------------------
# Determinism: same spec → same IR (except compiled_at)
# ---------------------------------------------------------------------------


def test_compiler_deterministic_symbols():
    spec = _make_spec()
    ir1 = StrategyCompiler().compile(spec)
    ir2 = StrategyCompiler().compile(spec)
    assert ir1.symbols == ir2.symbols


def test_compiler_deterministic_signals():
    spec = _make_spec()
    ir1 = StrategyCompiler().compile(spec)
    ir2 = StrategyCompiler().compile(spec)
    assert [s.to_dict() for s in ir1.signals] == [s.to_dict() for s in ir2.signals]


def test_compiler_deterministic_conditions():
    spec = _make_spec()
    ir1 = StrategyCompiler().compile(spec)
    ir2 = StrategyCompiler().compile(spec)
    assert ir1.entry_conditions == ir2.entry_conditions
    assert ir1.exit_conditions == ir2.exit_conditions


def test_compiler_deterministic_all_except_compiled_at():
    spec = _make_spec()
    ir1 = StrategyCompiler().compile(spec)
    ir2 = StrategyCompiler().compile(spec)
    d1 = ir1.to_dict()
    d2 = ir2.to_dict()
    d1.pop("compiled_at")
    d2.pop("compiled_at")
    assert d1 == d2


# ---------------------------------------------------------------------------
# CompilationError on invalid specs
# ---------------------------------------------------------------------------


def test_compile_raises_on_empty_universe():
    spec = _make_spec(universe=[])
    with pytest.raises(CompilationError) as exc_info:
        StrategyCompiler().compile(spec)
    assert any("universe" in e for e in exc_info.value.errors)


def test_compile_raises_on_empty_entry_rules():
    spec = _make_spec(entry_rules="")
    with pytest.raises(CompilationError) as exc_info:
        StrategyCompiler().compile(spec)
    assert any("entry_rules" in e for e in exc_info.value.errors)


def test_compile_raises_on_empty_exit_rules():
    spec = _make_spec(exit_rules="")
    with pytest.raises(CompilationError) as exc_info:
        StrategyCompiler().compile(spec)
    assert any("exit_rules" in e for e in exc_info.value.errors)


def test_compile_raises_on_empty_benchmark():
    spec = _make_spec(benchmark="")
    with pytest.raises(CompilationError) as exc_info:
        StrategyCompiler().compile(spec)
    assert any("benchmark" in e for e in exc_info.value.errors)


def test_compile_raises_on_empty_position_sizing():
    spec = _make_spec(position_sizing="")
    with pytest.raises(CompilationError) as exc_info:
        StrategyCompiler().compile(spec)
    assert any("position_sizing" in e for e in exc_info.value.errors)


def test_compile_raises_with_multiple_errors():
    spec = _make_spec(entry_rules="", exit_rules="")
    with pytest.raises(CompilationError) as exc_info:
        StrategyCompiler().compile(spec)
    assert len(exc_info.value.errors) >= 2


def test_compilation_error_has_errors_list():
    spec = _make_spec(entry_rules="")
    with pytest.raises(CompilationError) as exc_info:
        StrategyCompiler().compile(spec)
    assert isinstance(exc_info.value.errors, list)


# ---------------------------------------------------------------------------
# Integration: compile from example file
# ---------------------------------------------------------------------------


def test_compile_example_spec():
    spec = load_strategy_spec(EXAMPLE_SPEC_PATH)
    ir = StrategyCompiler().compile(spec)
    assert ir.symbols == ["SPY"]
    assert ir.benchmark == "SPY"
    assert ir.frequency == "daily"
    assert len(ir.signals) == 2
    assert ir.position_sizing_type == "full_position"
    assert ir.risk_management.stop_loss_pct == -0.12


def test_compile_example_spec_roundtrip():
    spec = load_strategy_spec(EXAMPLE_SPEC_PATH)
    ir = StrategyCompiler().compile(spec)
    restored = StrategyIR.from_dict(ir.to_dict())
    d1 = ir.to_dict()
    d2 = restored.to_dict()
    assert d1 == d2
