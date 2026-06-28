"""Tests for src/compiler/ir.py — StrategyIR, SignalIR, RiskManagementIR."""

import json
from datetime import date, datetime, timezone

from src.compiler.ir import (
    CompilationError,
    RiskManagementIR,
    SignalIR,
    StrategyIR,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_ir(**overrides) -> StrategyIR:
    defaults = dict(
        spec_id="spec-abc-123",
        spec_name="test-ir-strategy",
        spec_version=1,
        hypothesis_id="hyp-abc-123",
        compiled_at=datetime(2026, 6, 27, 12, 0, 0, tzinfo=timezone.utc),
        symbols=["SPY", "QQQ"],
        benchmark="SPY",
        frequency="daily",
        signals=[
            SignalIR(name="sma_50", lookback=50, description="50-day SMA"),
            SignalIR(name="sma_200", lookback=200, description="200-day SMA"),
        ],
        entry_conditions=["Buy on golden cross"],
        exit_conditions=["Sell on death cross"],
        position_sizing_type="full_position",
        position_sizing_notes="100% SPY.",
        max_position_pct=1.0,
        risk_management=RiskManagementIR(
            max_position_pct=1.0,
            stop_loss_pct=-0.08,
            max_drawdown_cutoff=None,
        ),
        in_sample_start=date(2015, 1, 5),
        in_sample_end=date(2021, 12, 31),
        out_of_sample_start=date(2022, 1, 3),
        out_of_sample_end=date(2024, 12, 31),
        rebalance_frequency="event-driven",
    )
    defaults.update(overrides)
    return StrategyIR(**defaults)


# ---------------------------------------------------------------------------
# SignalIR
# ---------------------------------------------------------------------------


def test_signal_ir_to_dict_has_name():
    s = SignalIR(name="rsi_14", lookback=14, description="RSI indicator")
    assert s.to_dict()["name"] == "rsi_14"


def test_signal_ir_to_dict_has_lookback():
    s = SignalIR(name="rsi_14", lookback=14, description="RSI indicator")
    assert s.to_dict()["lookback"] == 14


def test_signal_ir_to_dict_has_description():
    s = SignalIR(name="rsi_14", lookback=14, description="RSI indicator")
    assert s.to_dict()["description"] == "RSI indicator"


def test_signal_ir_from_dict_roundtrip():
    original = SignalIR(name="sma_50", lookback=50, description="50-day SMA")
    restored = SignalIR.from_dict(original.to_dict())
    assert restored.name == original.name
    assert restored.lookback == original.lookback
    assert restored.description == original.description


# ---------------------------------------------------------------------------
# RiskManagementIR
# ---------------------------------------------------------------------------


def test_risk_ir_to_dict_has_max_position():
    r = RiskManagementIR(max_position_pct=0.5, stop_loss_pct=-0.10, max_drawdown_cutoff=None)
    assert r.to_dict()["max_position_pct"] == 0.5


def test_risk_ir_to_dict_has_stop_loss():
    r = RiskManagementIR(max_position_pct=1.0, stop_loss_pct=-0.08, max_drawdown_cutoff=None)
    assert r.to_dict()["stop_loss_pct"] == -0.08


def test_risk_ir_to_dict_stop_loss_none():
    r = RiskManagementIR(max_position_pct=1.0, stop_loss_pct=None, max_drawdown_cutoff=None)
    assert r.to_dict()["stop_loss_pct"] is None


def test_risk_ir_from_dict_roundtrip():
    original = RiskManagementIR(
        max_position_pct=0.25,
        stop_loss_pct=-0.05,
        max_drawdown_cutoff=-0.20,
    )
    restored = RiskManagementIR.from_dict(original.to_dict())
    assert restored.max_position_pct == original.max_position_pct
    assert restored.stop_loss_pct == original.stop_loss_pct
    assert restored.max_drawdown_cutoff == original.max_drawdown_cutoff


def test_risk_ir_from_dict_none_drawdown():
    r = RiskManagementIR.from_dict(
        {"max_position_pct": 1.0, "stop_loss_pct": None, "max_drawdown_cutoff": None}
    )
    assert r.max_drawdown_cutoff is None


# ---------------------------------------------------------------------------
# StrategyIR — construction
# ---------------------------------------------------------------------------


def test_ir_construction_succeeds():
    ir = _make_ir()
    assert ir.spec_name == "test-ir-strategy"


def test_ir_has_symbols():
    ir = _make_ir()
    assert ir.symbols == ["SPY", "QQQ"]


def test_ir_has_signals():
    ir = _make_ir()
    assert len(ir.signals) == 2
    assert all(isinstance(s, SignalIR) for s in ir.signals)


def test_ir_has_risk_management():
    ir = _make_ir()
    assert isinstance(ir.risk_management, RiskManagementIR)


# ---------------------------------------------------------------------------
# StrategyIR — to_dict
# ---------------------------------------------------------------------------


def test_to_dict_returns_dict():
    assert isinstance(_make_ir().to_dict(), dict)


def test_to_dict_spec_id():
    ir = _make_ir(spec_id="my-spec-id")
    assert ir.to_dict()["spec_id"] == "my-spec-id"


def test_to_dict_symbols():
    ir = _make_ir(symbols=["SPY"])
    assert ir.to_dict()["symbols"] == ["SPY"]


def test_to_dict_frequency():
    ir = _make_ir(frequency="weekly")
    assert ir.to_dict()["frequency"] == "weekly"


def test_to_dict_compiled_at_is_string():
    ir = _make_ir()
    assert isinstance(ir.to_dict()["compiled_at"], str)


def test_to_dict_compiled_at_is_iso():
    ir = _make_ir()
    # Should not raise
    datetime.fromisoformat(ir.to_dict()["compiled_at"])


def test_to_dict_in_sample_start_is_string():
    ir = _make_ir()
    assert isinstance(ir.to_dict()["in_sample_start"], str)


def test_to_dict_dates_are_iso():
    ir = _make_ir()
    d = ir.to_dict()
    for key in ("in_sample_start", "in_sample_end", "out_of_sample_start", "out_of_sample_end"):
        date.fromisoformat(d[key])  # must not raise


def test_to_dict_signals_are_list_of_dicts():
    ir = _make_ir()
    signals = ir.to_dict()["signals"]
    assert isinstance(signals, list)
    assert all(isinstance(s, dict) for s in signals)


def test_to_dict_risk_management_is_dict():
    ir = _make_ir()
    assert isinstance(ir.to_dict()["risk_management"], dict)


def test_to_dict_entry_conditions_is_list():
    ir = _make_ir()
    assert isinstance(ir.to_dict()["entry_conditions"], list)


def test_to_dict_is_json_serializable():
    ir = _make_ir()
    # Must not raise
    raw = json.dumps(ir.to_dict())
    assert isinstance(raw, str)


# ---------------------------------------------------------------------------
# StrategyIR — from_dict roundtrip
# ---------------------------------------------------------------------------


def test_from_dict_returns_strategy_ir():
    ir = _make_ir()
    restored = StrategyIR.from_dict(ir.to_dict())
    assert isinstance(restored, StrategyIR)


def test_from_dict_preserves_spec_id():
    ir = _make_ir(spec_id="test-spec-id-xyz")
    assert StrategyIR.from_dict(ir.to_dict()).spec_id == "test-spec-id-xyz"


def test_from_dict_preserves_spec_name():
    ir = _make_ir()
    assert StrategyIR.from_dict(ir.to_dict()).spec_name == ir.spec_name


def test_from_dict_preserves_symbols():
    ir = _make_ir(symbols=["AAPL", "MSFT"])
    assert StrategyIR.from_dict(ir.to_dict()).symbols == ["AAPL", "MSFT"]


def test_from_dict_preserves_compiled_at():
    ir = _make_ir()
    restored = StrategyIR.from_dict(ir.to_dict())
    assert restored.compiled_at == ir.compiled_at


def test_from_dict_preserves_dates():
    ir = _make_ir()
    restored = StrategyIR.from_dict(ir.to_dict())
    assert restored.in_sample_start == ir.in_sample_start
    assert restored.in_sample_end == ir.in_sample_end
    assert restored.out_of_sample_start == ir.out_of_sample_start
    assert restored.out_of_sample_end == ir.out_of_sample_end


def test_from_dict_preserves_signals():
    ir = _make_ir()
    restored = StrategyIR.from_dict(ir.to_dict())
    assert len(restored.signals) == len(ir.signals)
    for orig, rest in zip(ir.signals, restored.signals):
        assert rest.name == orig.name
        assert rest.lookback == orig.lookback
        assert rest.description == orig.description


def test_from_dict_preserves_risk_management():
    ir = _make_ir()
    restored = StrategyIR.from_dict(ir.to_dict())
    assert restored.risk_management.stop_loss_pct == ir.risk_management.stop_loss_pct
    assert restored.risk_management.max_position_pct == ir.risk_management.max_position_pct


def test_from_dict_preserves_entry_conditions():
    ir = _make_ir(entry_conditions=["Condition A", "Condition B"])
    restored = StrategyIR.from_dict(ir.to_dict())
    assert restored.entry_conditions == ["Condition A", "Condition B"]


def test_full_roundtrip_to_dict_equal():
    ir = _make_ir()
    restored = StrategyIR.from_dict(ir.to_dict())
    assert restored.to_dict() == ir.to_dict()


# ---------------------------------------------------------------------------
# CompilationError
# ---------------------------------------------------------------------------


def test_compilation_error_stores_errors():
    err = CompilationError(["field A is missing", "field B is empty"])
    assert len(err.errors) == 2


def test_compilation_error_is_exception():
    err = CompilationError(["problem"])
    assert isinstance(err, Exception)


def test_compilation_error_message_contains_count():
    err = CompilationError(["e1", "e2"])
    assert "2" in str(err)


def test_compilation_error_message_contains_reason():
    err = CompilationError(["entry_rules cannot be empty"])
    assert "entry_rules" in str(err)
