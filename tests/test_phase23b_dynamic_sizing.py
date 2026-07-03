"""Phase 23B — Dynamic Portfolio Sizing.

Tests:
  A. PositionSizingModel — creation, validation, serialization.
  B. StrategySpec with position_sizing_model — round-trip.
  C. ResearchCandidate adapter maps PortfolioWeightingMethod → PositionSizingModel.
  D. StrategyCompiler carries position_sizing_model → StrategyIR.
  E. LEAN generator — initialize() adds sizing window for vol-based methods.
  F. LEAN generator — _compute_position_size() method is emitted.
  G. LEAN generator — on_data uses position_size for vol-based methods.
  H. Backward compatibility — fixed_fraction / no model unchanged.
"""

from __future__ import annotations

from datetime import date, datetime, timezone

import pytest

from src.core.models import PositionSizingModel, SignalDefinition, StrategySpec
from src.compiler.ir import RiskManagementIR, SignalIR, StrategyIR


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _make_spec(*, position_sizing_model=None) -> StrategySpec:
    sig = SignalDefinition(name="rsi_14", description="RSI 14", lookback=14)
    return StrategySpec(
        hypothesis_id="hyp-1",
        name="test-spec",
        description="Test",
        universe=["SPY"],
        in_sample_start=date(2015, 1, 5),
        in_sample_end=date(2020, 12, 31),
        out_of_sample_start=date(2021, 1, 1),
        out_of_sample_end=date(2023, 12, 31),
        entry_rules="Enter when RSI oversold.",
        exit_rules="Exit when RSI overbought.",
        position_sizing="10% per position",
        max_position_pct=0.10,
        signals=[sig],
        rebalance_frequency="event-driven",
        position_sizing_model=position_sizing_model,
    )


def _make_ir(
    *,
    position_sizing_model=None,
    signals=None,
    max_position_pct=0.10,
    entry_conditions=None,
    exit_conditions=None,
) -> StrategyIR:
    if signals is None:
        signals = [SignalIR(name="rsi_14", lookback=14, description="RSI 14")]
    return StrategyIR(
        spec_id="test-id",
        spec_name="test-spec",
        spec_version=1,
        hypothesis_id="hyp-id",
        compiled_at=datetime.now(timezone.utc),
        symbols=["SPY"],
        benchmark="SPY",
        frequency="daily",
        signals=signals,
        entry_conditions=entry_conditions or ["Enter when oversold."],
        exit_conditions=exit_conditions or ["Exit when overbought."],
        position_sizing_type="fractional",
        position_sizing_notes="10% per position",
        max_position_pct=max_position_pct,
        risk_management=RiskManagementIR(
            max_position_pct=max_position_pct, stop_loss_pct=None,
            max_drawdown_cutoff=None,
        ),
        in_sample_start=date(2015, 1, 5),
        in_sample_end=date(2020, 12, 31),
        out_of_sample_start=date(2021, 1, 1),
        out_of_sample_end=date(2023, 12, 31),
        rebalance_frequency="event-driven",
        position_sizing_model=(
            position_sizing_model.to_dict()
            if position_sizing_model is not None
            else None
        ),
    )


def _lean_code(ir: StrategyIR) -> str:
    from src.generators.lean import _build_lean_code
    return _build_lean_code(ir, "TestAlgorithm")


def _make_candidate(weighting_method_value: str):
    """Build a minimal ResearchCandidate with the given weighting method."""
    import uuid
    from src.alpha.model import AlphaFactor, AlphaFactorType, AlphaModel
    from src.execution.model import ExecutionCost, ExecutionCostModel, ExecutionModel, ExecutionStyle
    from src.portfolio.model import (
        PortfolioConstraints, PortfolioModel,
        PortfolioSelectionMethod, PortfolioWeightingMethod,
    )
    from src.research_candidate.model import ResearchCandidate, ResearchHypothesis
    from src.risk.model import RiskConstraint, RiskConstraintType, RiskModel

    factor = AlphaFactor(
        name="rsi-14", factor_type=AlphaFactorType.RSI,
        lookback=14, weight=1.0, direction="positive",
    )
    alpha = AlphaModel(
        name="test-alpha", description="RSI alpha.",
        factors=[factor], score_method="weighted_sum",
        entry_threshold=0.5, exit_threshold=0.0,
    )
    constraints = PortfolioConstraints(
        max_positions=1, max_position_pct=0.15, min_position_pct=0.02,
        allow_cash=True, long_only=True,
    )
    portfolio = PortfolioModel(
        name="test-portfolio", description="Test portfolio.",
        selection_method=PortfolioSelectionMethod.TOP_N,
        selection_value=1,
        weighting_method=PortfolioWeightingMethod(weighting_method_value),
        constraints=constraints,
        rebalance_frequency="daily",
        universe=["SPY"],
    )
    risk = RiskModel(
        name="basic-risk", description="Basic risk.",
        constraints=[
            RiskConstraint(constraint_type=RiskConstraintType.MAX_DRAWDOWN,
                           value=0.20, enabled=True)
        ],
        allow_margin=False, allow_shorting=False,
    )
    execution = ExecutionModel(
        name="daily-close", description="Daily execution.",
        style=ExecutionStyle.MARKET_CLOSE, frequency="daily",
        cost=ExecutionCost(model=ExecutionCostModel.FIXED_BPS, value=5.0),
        allow_partial_fills=True, minimum_holding_days=1,
    )
    hyp = ResearchHypothesis(
        title="Test", statement="RSI predicts reversions.",
        rationale="Mean reversion", expected_edge="RSI oversold",
    )
    return ResearchCandidate(
        id=str(uuid.uuid4()),
        name="test-candidate", description="Test candidate.",
        hypothesis=hyp, alpha_model=alpha,
        portfolio_model=portfolio, risk_model=risk,
        execution_model=execution, tags=["test"], notes=["test"],
        status="draft",
    )


# ---------------------------------------------------------------------------
# Section A: PositionSizingModel
# ---------------------------------------------------------------------------


class TestPositionSizingModel:
    def test_create_fixed_fraction(self):
        m = PositionSizingModel(method="fixed_fraction", max_position_pct=0.10)
        assert m.method == "fixed_fraction"
        assert m.max_position_pct == 0.10

    def test_create_inverse_volatility(self):
        m = PositionSizingModel(method="inverse_volatility", lookback=63,
                                max_position_pct=0.20)
        assert m.method == "inverse_volatility"
        assert m.lookback == 63

    def test_create_volatility_target(self):
        m = PositionSizingModel(method="volatility_target",
                                target_volatility=0.15, lookback=63,
                                max_position_pct=0.20)
        assert m.method == "volatility_target"
        assert m.target_volatility == pytest.approx(0.15)

    def test_create_capped_position(self):
        m = PositionSizingModel(method="capped_position", max_position_pct=0.10,
                                min_position_pct=0.01)
        assert m.method == "capped_position"

    def test_invalid_method_raises(self):
        with pytest.raises(ValueError, match="method"):
            PositionSizingModel(method="magic_sizing")

    def test_to_dict_fixed_fraction(self):
        m = PositionSizingModel(method="fixed_fraction", max_position_pct=0.10)
        d = m.to_dict()
        assert d["method"] == "fixed_fraction"
        assert d["max_position_pct"] == pytest.approx(0.10)

    def test_to_dict_inverse_volatility(self):
        m = PositionSizingModel(method="inverse_volatility", lookback=63,
                                max_position_pct=0.20, min_position_pct=0.01)
        d = m.to_dict()
        assert d["method"] == "inverse_volatility"
        assert d["lookback"] == 63
        assert d["min_position_pct"] == pytest.approx(0.01)

    def test_to_dict_volatility_target(self):
        m = PositionSizingModel(method="volatility_target", target_volatility=0.15,
                                lookback=63, max_position_pct=0.20)
        d = m.to_dict()
        assert d["target_volatility"] == pytest.approx(0.15)

    def test_from_dict_fixed_fraction(self):
        m = PositionSizingModel.from_dict({"method": "fixed_fraction",
                                            "max_position_pct": 0.10})
        assert m.method == "fixed_fraction"
        assert m.max_position_pct == pytest.approx(0.10)

    def test_from_dict_inverse_volatility(self):
        m = PositionSizingModel.from_dict({"method": "inverse_volatility",
                                            "lookback": 63, "max_position_pct": 0.20})
        assert m.method == "inverse_volatility"
        assert m.lookback == 63

    def test_from_dict_volatility_target(self):
        m = PositionSizingModel.from_dict({"method": "volatility_target",
                                            "target_volatility": 0.15, "lookback": 63,
                                            "max_position_pct": 0.20})
        assert m.target_volatility == pytest.approx(0.15)

    def test_round_trip_inverse_volatility(self):
        original = PositionSizingModel(method="inverse_volatility", lookback=63,
                                       max_position_pct=0.20, min_position_pct=0.01)
        restored = PositionSizingModel.from_dict(original.to_dict())
        assert restored.method == original.method
        assert restored.lookback == original.lookback
        assert restored.max_position_pct == pytest.approx(original.max_position_pct)

    def test_round_trip_volatility_target(self):
        original = PositionSizingModel(method="volatility_target",
                                       target_volatility=0.15, lookback=63,
                                       max_position_pct=0.20, min_position_pct=0.01)
        restored = PositionSizingModel.from_dict(original.to_dict())
        assert restored.method == original.method
        assert restored.target_volatility == pytest.approx(original.target_volatility)


# ---------------------------------------------------------------------------
# Section B: StrategySpec with position_sizing_model
# ---------------------------------------------------------------------------


class TestStrategySpecPositionSizingModel:
    def test_defaults_to_none(self):
        spec = _make_spec()
        assert spec.position_sizing_model is None

    def test_accepts_model(self):
        m = PositionSizingModel(method="inverse_volatility", lookback=63,
                                max_position_pct=0.20)
        spec = _make_spec(position_sizing_model=m)
        assert spec.position_sizing_model is m

    def test_to_dict_includes_model_when_set(self):
        m = PositionSizingModel(method="inverse_volatility", lookback=63,
                                max_position_pct=0.20)
        spec = _make_spec(position_sizing_model=m)
        d = spec.to_dict()
        assert "position_sizing_model" in d
        assert d["position_sizing_model"]["method"] == "inverse_volatility"

    def test_to_dict_model_is_none_when_not_set(self):
        spec = _make_spec()
        d = spec.to_dict()
        assert d.get("position_sizing_model") is None

    def test_from_dict_restores_model(self):
        m = PositionSizingModel(method="volatility_target", target_volatility=0.15,
                                lookback=63, max_position_pct=0.20)
        spec = _make_spec(position_sizing_model=m)
        d = spec.to_dict()
        restored = StrategySpec.from_dict(d)
        assert restored.position_sizing_model is not None
        assert restored.position_sizing_model.method == "volatility_target"
        assert restored.position_sizing_model.target_volatility == pytest.approx(0.15)

    def test_from_dict_without_model_gives_none(self):
        spec = _make_spec()
        d = spec.to_dict()
        d.pop("position_sizing_model", None)
        restored = StrategySpec.from_dict(d)
        assert restored.position_sizing_model is None

    def test_existing_spec_round_trip_unchanged(self):
        spec = _make_spec()
        d = spec.to_dict()
        restored = StrategySpec.from_dict(d)
        assert restored.max_position_pct == spec.max_position_pct
        assert restored.position_sizing_model is None


# ---------------------------------------------------------------------------
# Section C: ResearchCandidate adapter maps weighting_method
# ---------------------------------------------------------------------------


class TestAdapterMapsWeightingMethod:
    def test_equal_weight_produces_fixed_fraction(self):
        from src.research_candidate.adapter import ResearchCandidateToStrategySpecAdapter
        candidate = _make_candidate("equal_weight")
        spec = ResearchCandidateToStrategySpecAdapter().to_strategy_spec(candidate)
        assert spec.position_sizing_model is not None
        assert spec.position_sizing_model.method == "fixed_fraction"

    def test_volatility_weight_produces_inverse_volatility(self):
        from src.research_candidate.adapter import ResearchCandidateToStrategySpecAdapter
        candidate = _make_candidate("volatility_weight")
        spec = ResearchCandidateToStrategySpecAdapter().to_strategy_spec(candidate)
        assert spec.position_sizing_model is not None
        assert spec.position_sizing_model.method == "inverse_volatility"

    def test_inverse_volatility_has_lookback(self):
        from src.research_candidate.adapter import ResearchCandidateToStrategySpecAdapter
        candidate = _make_candidate("volatility_weight")
        spec = ResearchCandidateToStrategySpecAdapter().to_strategy_spec(candidate)
        assert spec.position_sizing_model.lookback is not None
        assert spec.position_sizing_model.lookback > 0

    def test_fixed_fraction_carries_max_position_pct(self):
        from src.research_candidate.adapter import ResearchCandidateToStrategySpecAdapter
        candidate = _make_candidate("equal_weight")
        spec = ResearchCandidateToStrategySpecAdapter().to_strategy_spec(candidate)
        assert spec.position_sizing_model.max_position_pct == pytest.approx(0.15)

    def test_inverse_volatility_carries_max_position_pct(self):
        from src.research_candidate.adapter import ResearchCandidateToStrategySpecAdapter
        candidate = _make_candidate("volatility_weight")
        spec = ResearchCandidateToStrategySpecAdapter().to_strategy_spec(candidate)
        assert spec.position_sizing_model.max_position_pct == pytest.approx(0.15)

    def test_inverse_volatility_carries_min_position_pct(self):
        from src.research_candidate.adapter import ResearchCandidateToStrategySpecAdapter
        candidate = _make_candidate("volatility_weight")
        spec = ResearchCandidateToStrategySpecAdapter().to_strategy_spec(candidate)
        assert spec.position_sizing_model.min_position_pct == pytest.approx(0.02)

    def test_alpha_weight_falls_back_to_fixed_fraction(self):
        from src.research_candidate.adapter import ResearchCandidateToStrategySpecAdapter
        candidate = _make_candidate("alpha_weight")
        spec = ResearchCandidateToStrategySpecAdapter().to_strategy_spec(candidate)
        assert spec.position_sizing_model is not None
        assert spec.position_sizing_model.method == "fixed_fraction"


# ---------------------------------------------------------------------------
# Section D: Compiler carries position_sizing_model
# ---------------------------------------------------------------------------


class TestCompilerCarriesSizingModel:
    def test_compiler_carries_model_to_ir(self):
        from src.compiler.compiler import StrategyCompiler
        m = PositionSizingModel(method="inverse_volatility", lookback=63,
                                max_position_pct=0.20)
        spec = _make_spec(position_sizing_model=m)
        ir = StrategyCompiler().compile(spec)
        assert ir.position_sizing_model is not None
        assert ir.position_sizing_model["method"] == "inverse_volatility"
        assert ir.position_sizing_model["lookback"] == 63

    def test_compiler_no_model_gives_none(self):
        from src.compiler.compiler import StrategyCompiler
        spec = _make_spec()
        ir = StrategyCompiler().compile(spec)
        assert ir.position_sizing_model is None

    def test_ir_round_trips_model(self):
        from src.compiler.compiler import StrategyCompiler
        m = PositionSizingModel(method="volatility_target", target_volatility=0.15,
                                lookback=63, max_position_pct=0.20)
        spec = _make_spec(position_sizing_model=m)
        ir = StrategyCompiler().compile(spec)
        restored = StrategyIR.from_dict(ir.to_dict())
        assert restored.position_sizing_model is not None
        assert restored.position_sizing_model["method"] == "volatility_target"
        assert restored.position_sizing_model["target_volatility"] == pytest.approx(0.15)


# ---------------------------------------------------------------------------
# Section E: LEAN generator — initialize adds sizing window
# ---------------------------------------------------------------------------


class TestLEANInitializeSizingWindow:
    def test_inverse_vol_adds_sizing_closes_to_initialize(self):
        m = PositionSizingModel(method="inverse_volatility", lookback=63,
                                max_position_pct=0.20)
        ir = _make_ir(position_sizing_model=m)
        code = _lean_code(ir)
        assert "_sizing_closes" in code

    def test_inverse_vol_sizing_window_size_is_lookback_plus_one(self):
        m = PositionSizingModel(method="inverse_volatility", lookback=63,
                                max_position_pct=0.20)
        ir = _make_ir(position_sizing_model=m)
        code = _lean_code(ir)
        assert "RollingWindow[float](64)" in code  # 63 + 1

    def test_volatility_target_adds_sizing_closes(self):
        m = PositionSizingModel(method="volatility_target", target_volatility=0.15,
                                lookback=63, max_position_pct=0.20)
        ir = _make_ir(position_sizing_model=m)
        code = _lean_code(ir)
        assert "_sizing_closes" in code

    def test_fixed_fraction_no_sizing_closes(self):
        m = PositionSizingModel(method="fixed_fraction", max_position_pct=0.10)
        ir = _make_ir(position_sizing_model=m)
        code = _lean_code(ir)
        assert "_sizing_closes" not in code

    def test_no_model_no_sizing_closes(self):
        ir = _make_ir()
        code = _lean_code(ir)
        assert "_sizing_closes" not in code


# ---------------------------------------------------------------------------
# Section F: LEAN generator — _compute_position_size method emitted
# ---------------------------------------------------------------------------


class TestLEANComputePositionSizeMethod:
    def test_inverse_vol_emits_compute_method(self):
        m = PositionSizingModel(method="inverse_volatility", lookback=63,
                                max_position_pct=0.20)
        ir = _make_ir(position_sizing_model=m)
        code = _lean_code(ir)
        assert "_compute_position_size" in code

    def test_volatility_target_emits_compute_method(self):
        m = PositionSizingModel(method="volatility_target", target_volatility=0.15,
                                lookback=63, max_position_pct=0.20)
        ir = _make_ir(position_sizing_model=m)
        code = _lean_code(ir)
        assert "_compute_position_size" in code

    def test_inverse_vol_compute_method_includes_realized_vol(self):
        m = PositionSizingModel(method="inverse_volatility", lookback=63,
                                max_position_pct=0.20)
        ir = _make_ir(position_sizing_model=m)
        code = _lean_code(ir)
        assert "realized_vol" in code

    def test_volatility_target_method_includes_target_vol_value(self):
        m = PositionSizingModel(method="volatility_target", target_volatility=0.15,
                                lookback=63, max_position_pct=0.20)
        ir = _make_ir(position_sizing_model=m)
        code = _lean_code(ir)
        assert "0.15" in code

    def test_compute_method_caps_at_max_position_pct(self):
        m = PositionSizingModel(method="inverse_volatility", lookback=63,
                                max_position_pct=0.20, min_position_pct=0.01)
        ir = _make_ir(position_sizing_model=m, max_position_pct=0.20)
        code = _lean_code(ir)
        assert "0.2" in code  # max cap appears somewhere

    def test_compute_method_floors_at_min_position_pct(self):
        m = PositionSizingModel(method="inverse_volatility", lookback=63,
                                max_position_pct=0.20, min_position_pct=0.02)
        ir = _make_ir(position_sizing_model=m)
        code = _lean_code(ir)
        assert "0.02" in code  # min floor appears somewhere

    def test_fixed_fraction_no_compute_method(self):
        m = PositionSizingModel(method="fixed_fraction", max_position_pct=0.10)
        ir = _make_ir(position_sizing_model=m)
        code = _lean_code(ir)
        assert "_compute_position_size" not in code

    def test_no_model_no_compute_method(self):
        ir = _make_ir()
        code = _lean_code(ir)
        assert "_compute_position_size" not in code


# ---------------------------------------------------------------------------
# Section G: LEAN generator — on_data uses dynamic position_size
# ---------------------------------------------------------------------------


class TestLEANOnDataPositionSize:
    def test_inverse_vol_ondata_calls_compute_method(self):
        m = PositionSizingModel(method="inverse_volatility", lookback=63,
                                max_position_pct=0.20)
        ir = _make_ir(position_sizing_model=m)
        code = _lean_code(ir)
        assert "self._compute_position_size(symbol, data)" in code

    def test_inverse_vol_set_holdings_uses_position_size(self):
        m = PositionSizingModel(method="inverse_volatility", lookback=63,
                                max_position_pct=0.20)
        ir = _make_ir(position_sizing_model=m)
        code = _lean_code(ir)
        assert "set_holdings(symbol, position_size)" in code

    def test_volatility_target_set_holdings_uses_position_size(self):
        m = PositionSizingModel(method="volatility_target", target_volatility=0.15,
                                lookback=63, max_position_pct=0.20)
        ir = _make_ir(position_sizing_model=m)
        code = _lean_code(ir)
        assert "set_holdings(symbol, position_size)" in code

    def test_inverse_vol_with_momentum_signal(self):
        m = PositionSizingModel(method="inverse_volatility", lookback=63,
                                max_position_pct=0.20)
        signals = [SignalIR(name="momentum_60", lookback=60, description="60-bar momentum")]
        ir = _make_ir(
            position_sizing_model=m, signals=signals,
            entry_conditions=["Enter when return is positive."],
            exit_conditions=["Exit when return is negative."],
        )
        code = _lean_code(ir)
        assert "set_holdings(symbol, position_size)" in code
        assert "_compute_position_size" in code

    def test_inverse_vol_with_sma_signals(self):
        m = PositionSizingModel(method="inverse_volatility", lookback=63,
                                max_position_pct=0.20)
        signals = [
            SignalIR(name="sma_50", lookback=50, description="50-day SMA"),
            SignalIR(name="sma_200", lookback=200, description="200-day SMA"),
        ]
        ir = _make_ir(position_sizing_model=m, signals=signals)
        code = _lean_code(ir)
        assert "set_holdings(symbol, position_size)" in code


# ---------------------------------------------------------------------------
# Section H: Backward compatibility
# ---------------------------------------------------------------------------


class TestBackwardCompatibility:
    def test_no_model_set_holdings_uses_literal_max_pct(self):
        ir = _make_ir(max_position_pct=0.20)
        code = _lean_code(ir)
        assert "set_holdings(symbol, 0.2)" in code

    def test_fixed_fraction_set_holdings_uses_literal_max_pct(self):
        m = PositionSizingModel(method="fixed_fraction", max_position_pct=0.10)
        ir = _make_ir(position_sizing_model=m, max_position_pct=0.10)
        code = _lean_code(ir)
        assert "set_holdings(symbol, 0.1)" in code

    def test_no_model_no_compute_method_generated(self):
        ir = _make_ir()
        code = _lean_code(ir)
        assert "_compute_position_size" not in code

    def test_existing_spec_no_model_round_trips(self):
        spec = _make_spec()
        d = spec.to_dict()
        restored = StrategySpec.from_dict(d)
        assert restored.position_sizing_model is None
        assert restored.max_position_pct == spec.max_position_pct

    def test_ir_without_model_serializes_cleanly(self):
        ir = _make_ir()
        d = ir.to_dict()
        restored = StrategyIR.from_dict(d)
        assert restored.position_sizing_model is None

    def test_set_holdings_0_5_unchanged_without_model(self):
        """Ensure existing test_lean_generator.py patterns still hold."""
        from src.compiler.ir import SignalIR
        from src.generators.lean import _build_lean_code
        signals = [
            SignalIR(name="sma_50", lookback=50, description="50-day SMA"),
            SignalIR(name="sma_200", lookback=200, description="200-day SMA"),
        ]
        ir = _make_ir(signals=signals, max_position_pct=0.5)
        assert "self.set_holdings(symbol, 0.5)" in _build_lean_code(ir, "TestAlgorithm")
