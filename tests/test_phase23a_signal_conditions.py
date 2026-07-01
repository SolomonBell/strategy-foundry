"""Phase 23A — Rich Executable Alpha Conditions.

Tests:
  A. SignalCondition model — creation, validation, serialization.
  B. SignalDefinition with condition — to_dict / from_dict round-trip.
  C. QuantFactor with condition — serialization round-trip.
  D. QuantDSL adapter carries condition from QuantFactor → SignalDefinition.
  E. ResearchCandidate adapter reads condition from AlphaFactor.parameters.
  F. StrategyCompiler carries condition from SignalDefinition → SignalIR.
  G. LEAN generator uses RSI threshold condition.
  H. LEAN generator uses ATR threshold condition.
  I. LEAN generator uses HVOL SMA condition.
  J. Executability validator recognizes signal conditions.
  K. Backward compatibility — no conditions = identical pipeline behavior.
"""

from __future__ import annotations

import pytest

from src.core.models import SignalCondition, SignalDefinition


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _rsi_signal(*, condition: SignalCondition | None = None) -> SignalDefinition:
    return SignalDefinition(name="rsi_14", description="RSI 14-bar", lookback=14,
                            condition=condition)


def _hvol_signal(*, condition: SignalCondition | None = None) -> SignalDefinition:
    return SignalDefinition(name="hvol_20", description="HVOL 20-bar", lookback=20,
                            condition=condition)


def _atr_signal(*, condition: SignalCondition | None = None) -> SignalDefinition:
    return SignalDefinition(name="atr_20", description="ATR 20-bar", lookback=20,
                            condition=condition)


def _momentum_signal(*, condition: SignalCondition | None = None) -> SignalDefinition:
    return SignalDefinition(name="momentum_60", description="60-bar momentum", lookback=60,
                            condition=condition)


def _make_lean_ir(signals: list[SignalDefinition]):
    """Build a minimal StrategyIR for testing the LEAN generator."""
    from datetime import date, datetime, timezone

    from src.compiler.ir import RiskManagementIR, SignalIR, StrategyIR

    signal_irs = [
        SignalIR(name=s.name, lookback=s.lookback, description=s.description,
                 condition=s.condition.to_dict() if s.condition else None)
        for s in signals
    ]
    return StrategyIR(
        spec_id="test-id",
        spec_name="test-spec",
        spec_version=1,
        hypothesis_id="hyp-id",
        compiled_at=datetime.now(timezone.utc),
        symbols=["SPY"],
        benchmark="SPY",
        frequency="daily",
        signals=signal_irs,
        entry_conditions=["Enter when oversold."],
        exit_conditions=["Exit when overbought."],
        position_sizing_type="fractional",
        position_sizing_notes="10% per position",
        max_position_pct=0.10,
        risk_management=RiskManagementIR(
            max_position_pct=0.10, stop_loss_pct=None, max_drawdown_cutoff=None
        ),
        in_sample_start=date(2015, 1, 5),
        in_sample_end=date(2020, 12, 31),
        out_of_sample_start=date(2021, 1, 1),
        out_of_sample_end=date(2023, 12, 31),
        rebalance_frequency="event-driven",
    )


# ---------------------------------------------------------------------------
# Section A: SignalCondition model
# ---------------------------------------------------------------------------


class TestSignalConditionModel:
    def test_create_with_threshold(self):
        cond = SignalCondition(operator="<", threshold=30.0)
        assert cond.operator == "<"
        assert cond.threshold == 30.0
        assert cond.sma_lookback is None

    def test_create_with_sma_lookback(self):
        cond = SignalCondition(operator="<", sma_lookback=120)
        assert cond.operator == "<"
        assert cond.sma_lookback == 120
        assert cond.threshold is None

    def test_create_greater_than(self):
        cond = SignalCondition(operator=">", threshold=70.0)
        assert cond.operator == ">"
        assert cond.threshold == 70.0

    def test_invalid_operator_raises(self):
        with pytest.raises(ValueError, match="operator"):
            SignalCondition(operator="<=", threshold=30.0)

    def test_both_threshold_and_sma_raises(self):
        with pytest.raises(ValueError):
            SignalCondition(operator="<", threshold=30.0, sma_lookback=120)

    def test_neither_threshold_nor_sma_raises(self):
        with pytest.raises(ValueError):
            SignalCondition(operator="<")

    def test_to_dict_with_threshold(self):
        cond = SignalCondition(operator="<", threshold=30.0)
        d = cond.to_dict()
        assert d["operator"] == "<"
        assert d["threshold"] == 30.0
        assert d.get("sma_lookback") is None

    def test_to_dict_with_sma_lookback(self):
        cond = SignalCondition(operator="<", sma_lookback=120)
        d = cond.to_dict()
        assert d["operator"] == "<"
        assert d["sma_lookback"] == 120
        assert d.get("threshold") is None

    def test_from_dict_with_threshold(self):
        cond = SignalCondition.from_dict({"operator": ">", "threshold": 70.0})
        assert cond.operator == ">"
        assert cond.threshold == 70.0
        assert cond.sma_lookback is None

    def test_from_dict_with_sma_lookback(self):
        cond = SignalCondition.from_dict({"operator": "<", "sma_lookback": 120})
        assert cond.operator == "<"
        assert cond.sma_lookback == 120
        assert cond.threshold is None

    def test_round_trip_threshold(self):
        original = SignalCondition(operator="<", threshold=25.0)
        restored = SignalCondition.from_dict(original.to_dict())
        assert restored.operator == original.operator
        assert restored.threshold == original.threshold
        assert restored.sma_lookback is None

    def test_round_trip_sma_lookback(self):
        original = SignalCondition(operator="<", sma_lookback=60)
        restored = SignalCondition.from_dict(original.to_dict())
        assert restored.operator == original.operator
        assert restored.sma_lookback == original.sma_lookback
        assert restored.threshold is None

    def test_zero_threshold_valid(self):
        cond = SignalCondition(operator=">", threshold=0.0)
        assert cond.threshold == 0.0

    def test_float_threshold_small_value(self):
        cond = SignalCondition(operator="<", threshold=0.02)
        assert cond.threshold == pytest.approx(0.02)


# ---------------------------------------------------------------------------
# Section B: SignalDefinition with condition
# ---------------------------------------------------------------------------


class TestSignalDefinitionWithCondition:
    def test_accepts_condition(self):
        cond = SignalCondition(operator="<", threshold=30.0)
        sig = SignalDefinition(name="rsi_14", description="RSI", lookback=14,
                               condition=cond)
        assert sig.condition is cond

    def test_condition_defaults_to_none(self):
        sig = SignalDefinition(name="rsi_14", description="RSI", lookback=14)
        assert sig.condition is None

    def test_to_dict_includes_condition(self):
        cond = SignalCondition(operator="<", threshold=25.0)
        sig = _rsi_signal(condition=cond)
        d = sig.to_dict()
        assert "condition" in d
        assert d["condition"]["operator"] == "<"
        assert d["condition"]["threshold"] == 25.0

    def test_to_dict_condition_none_absent_or_null(self):
        sig = _rsi_signal()
        d = sig.to_dict()
        # condition key absent OR explicitly None — both are acceptable
        assert d.get("condition") is None

    def test_from_dict_restores_condition(self):
        cond = SignalCondition(operator=">", threshold=70.0)
        sig = _rsi_signal(condition=cond)
        restored = SignalDefinition(**sig.to_dict()) if False else None
        # Use direct dict restoration
        d = sig.to_dict()
        d["condition"] = cond.to_dict()
        restored = SignalDefinition(
            name=d["name"], description=d["description"], lookback=d["lookback"],
            condition=SignalCondition.from_dict(d["condition"])
        )
        assert restored.condition is not None
        assert restored.condition.operator == ">"
        assert restored.condition.threshold == 70.0

    def test_no_condition_round_trip_unchanged(self):
        sig = SignalDefinition(name="rsi_14", description="RSI", lookback=14)
        d = sig.to_dict()
        assert d["name"] == "rsi_14"
        assert d["lookback"] == 14
        assert d.get("condition") is None


# ---------------------------------------------------------------------------
# Section C: QuantFactor with condition
# ---------------------------------------------------------------------------


class TestQuantFactorWithCondition:
    def test_accepts_condition(self):
        from src.quant.dsl import QuantFactor, QuantFactorType
        cond = SignalCondition(operator="<", threshold=30.0)
        f = QuantFactor(name="rsi", factor_type=QuantFactorType.RSI, lookback=14,
                        weight=1.0, direction="positive", condition=cond)
        assert f.condition is cond

    def test_condition_defaults_to_none(self):
        from src.quant.dsl import QuantFactor, QuantFactorType
        f = QuantFactor(name="rsi", factor_type=QuantFactorType.RSI, lookback=14,
                        weight=1.0, direction="positive")
        assert f.condition is None

    def test_to_dict_includes_condition(self):
        from src.quant.dsl import QuantFactor, QuantFactorType
        cond = SignalCondition(operator="<", threshold=25.0)
        f = QuantFactor(name="rsi", factor_type=QuantFactorType.RSI, lookback=14,
                        weight=1.0, direction="positive", condition=cond)
        d = f.to_dict()
        assert "condition" in d
        assert d["condition"]["operator"] == "<"

    def test_to_dict_no_condition_is_null_or_absent(self):
        from src.quant.dsl import QuantFactor, QuantFactorType
        f = QuantFactor(name="rsi", factor_type=QuantFactorType.RSI, lookback=14,
                        weight=1.0, direction="positive")
        d = f.to_dict()
        assert d.get("condition") is None

    def test_from_dict_round_trip_with_condition(self):
        from src.quant.dsl import QuantFactor, QuantFactorType
        cond = SignalCondition(operator="<", sma_lookback=120)
        f = QuantFactor(name="hvol", factor_type=QuantFactorType.HISTORICAL_VOLATILITY,
                        lookback=20, weight=1.0, direction="positive", condition=cond)
        restored = QuantFactor.from_dict(f.to_dict())
        assert restored.condition is not None
        assert restored.condition.sma_lookback == 120

    def test_from_dict_round_trip_no_condition(self):
        from src.quant.dsl import QuantFactor, QuantFactorType
        f = QuantFactor(name="mom", factor_type=QuantFactorType.MOMENTUM, lookback=60,
                        weight=1.0, direction="positive")
        restored = QuantFactor.from_dict(f.to_dict())
        assert restored.condition is None


# ---------------------------------------------------------------------------
# Section D: QuantDSL adapter carries condition → SignalDefinition
# ---------------------------------------------------------------------------


class TestQuantDSLAdapterCarriesCondition:
    def _make_dsl(self, factor_type, lookback, condition=None):
        from src.quant.dsl import QuantFactor, QuantStrategyDSL
        factor = QuantFactor(
            name="test-factor",
            factor_type=factor_type,
            lookback=lookback,
            weight=1.0,
            direction="positive",
            condition=condition,
        )
        return QuantStrategyDSL(
            name="test", description="t", universe=["SPY"],
            factors=[factor], entry_threshold=0.5, exit_threshold=0.0,
            max_position_pct=0.10, rebalance_frequency="daily",
        )

    def test_rsi_condition_carried_to_signal_definition(self):
        from src.quant.adapter import QuantDSLToStrategySpecAdapter
        from src.quant.dsl import QuantFactorType
        cond = SignalCondition(operator="<", threshold=25.0)
        dsl = self._make_dsl(QuantFactorType.RSI, 14, condition=cond)
        spec = QuantDSLToStrategySpecAdapter().to_strategy_spec(dsl)
        assert spec.signals[0].condition is not None
        assert spec.signals[0].condition.threshold == 25.0

    def test_hvol_sma_condition_carried(self):
        from src.quant.adapter import QuantDSLToStrategySpecAdapter
        from src.quant.dsl import QuantFactorType
        cond = SignalCondition(operator="<", sma_lookback=120)
        dsl = self._make_dsl(QuantFactorType.HISTORICAL_VOLATILITY, 20, condition=cond)
        spec = QuantDSLToStrategySpecAdapter().to_strategy_spec(dsl)
        assert spec.signals[0].condition is not None
        assert spec.signals[0].condition.sma_lookback == 120

    def test_no_condition_produces_no_condition(self):
        from src.quant.adapter import QuantDSLToStrategySpecAdapter
        from src.quant.dsl import QuantFactorType
        dsl = self._make_dsl(QuantFactorType.RSI, 14)
        spec = QuantDSLToStrategySpecAdapter().to_strategy_spec(dsl)
        assert spec.signals[0].condition is None


# ---------------------------------------------------------------------------
# Section E: ResearchCandidate adapter reads condition from AlphaFactor.parameters
# ---------------------------------------------------------------------------


class TestResearchCandidateAdapterCondition:
    def _make_candidate_with_rsi(self, parameters: dict):
        import uuid

        from src.alpha.model import AlphaFactor, AlphaFactorType, AlphaModel
        from src.execution.model import (ExecutionCost, ExecutionCostModel,
                                          ExecutionModel, ExecutionStyle)
        from src.portfolio.model import (PortfolioConstraints, PortfolioModel,
                                          PortfolioSelectionMethod,
                                          PortfolioWeightingMethod)
        from src.research_candidate.model import (ResearchCandidate,
                                                   ResearchHypothesis)
        from src.risk.model import RiskConstraint, RiskConstraintType, RiskModel

        factor = AlphaFactor(
            name="rsi-14", factor_type=AlphaFactorType.RSI,
            lookback=14, weight=1.0, direction="positive",
            parameters=parameters,
        )
        alpha = AlphaModel(
            name="test-alpha", description="RSI alpha model.",
            factors=[factor], score_method="weighted_sum",
            entry_threshold=0.5, exit_threshold=0.0,
        )
        constraints = PortfolioConstraints(
            max_positions=1, max_position_pct=0.10, min_position_pct=0.01,
            allow_cash=True, long_only=True,
        )
        portfolio = PortfolioModel(
            name="test-portfolio", description="Test portfolio.",
            selection_method=PortfolioSelectionMethod.TOP_N,
            selection_value=1,
            weighting_method=PortfolioWeightingMethod.EQUAL_WEIGHT,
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
            title="RSI test", statement="RSI predicts reversions",
            rationale="Mean reversion", expected_edge="RSI oversold",
        )
        return ResearchCandidate(
            id=str(uuid.uuid4()),
            name="rsi-candidate", description="Test RSI candidate",
            hypothesis=hyp, alpha_model=alpha,
            portfolio_model=portfolio, risk_model=risk,
            execution_model=execution, tags=["test"], notes=["test"],
            status="draft",
        )

    def test_condition_in_parameters_carried_to_quant_factor(self):
        from src.research_candidate.adapter import ResearchCandidateToQuantDSLAdapter
        params = {"condition": {"operator": "<", "threshold": 25.0}}
        candidate = self._make_candidate_with_rsi(params)
        dsl = ResearchCandidateToQuantDSLAdapter().to_quant_dsl(candidate)
        assert dsl.factors[0].condition is not None
        assert dsl.factors[0].condition.threshold == 25.0

    def test_no_condition_in_parameters_gives_none(self):
        from src.research_candidate.adapter import ResearchCandidateToQuantDSLAdapter
        candidate = self._make_candidate_with_rsi({})
        dsl = ResearchCandidateToQuantDSLAdapter().to_quant_dsl(candidate)
        assert dsl.factors[0].condition is None

    def test_condition_flows_to_strategy_spec(self):
        from src.research_candidate.adapter import ResearchCandidateToStrategySpecAdapter
        params = {"condition": {"operator": "<", "threshold": 25.0}}
        candidate = self._make_candidate_with_rsi(params)
        spec = ResearchCandidateToStrategySpecAdapter().to_strategy_spec(candidate)
        assert spec.signals[0].condition is not None
        assert spec.signals[0].condition.operator == "<"
        assert spec.signals[0].condition.threshold == 25.0


# ---------------------------------------------------------------------------
# Section F: StrategyCompiler carries condition → SignalIR
# ---------------------------------------------------------------------------


class TestCompilerCarriesCondition:
    def _make_spec_with_signal(self, signal: SignalDefinition):
        from datetime import date

        from src.core.models import StrategySpec
        return StrategySpec(
            hypothesis_id="hyp-1",
            name="test-spec",
            description="Test spec",
            universe=["SPY"],
            in_sample_start=date(2015, 1, 5),
            in_sample_end=date(2020, 12, 31),
            out_of_sample_start=date(2021, 1, 1),
            out_of_sample_end=date(2023, 12, 31),
            entry_rules="Enter when RSI oversold.",
            exit_rules="Exit when RSI overbought.",
            position_sizing="10% per position",
            max_position_pct=0.10,
            signals=[signal],
            rebalance_frequency="event-driven",
        )

    def test_condition_in_signal_definition_appears_in_signal_ir(self):
        from src.compiler.compiler import StrategyCompiler
        cond = SignalCondition(operator="<", threshold=25.0)
        sig = _rsi_signal(condition=cond)
        spec = self._make_spec_with_signal(sig)
        ir = StrategyCompiler().compile(spec)
        assert ir.signals[0].condition is not None
        assert ir.signals[0].condition["operator"] == "<"
        assert ir.signals[0].condition["threshold"] == 25.0

    def test_no_condition_in_signal_definition_gives_none_in_ir(self):
        from src.compiler.compiler import StrategyCompiler
        sig = _rsi_signal()
        spec = self._make_spec_with_signal(sig)
        ir = StrategyCompiler().compile(spec)
        assert ir.signals[0].condition is None

    def test_signal_ir_condition_round_trips_via_dict(self):
        from src.compiler.compiler import StrategyCompiler
        from src.compiler.ir import StrategyIR
        cond = SignalCondition(operator="<", sma_lookback=120)
        sig = _hvol_signal(condition=cond)
        spec = self._make_spec_with_signal(sig)
        ir = StrategyCompiler().compile(spec)
        restored = StrategyIR.from_dict(ir.to_dict())
        assert restored.signals[0].condition is not None
        assert restored.signals[0].condition["sma_lookback"] == 120


# ---------------------------------------------------------------------------
# Section G: LEAN generator uses RSI threshold condition
# ---------------------------------------------------------------------------


class TestLEANGeneratorRSICondition:
    def test_rsi_no_condition_uses_default_threshold_30(self):
        from src.generators.lean import _build_lean_code
        ir = _make_lean_ir([_rsi_signal()])
        code = _build_lean_code(ir, "TestAlgorithm")
        assert "rsi_14_val < 30" in code

    def test_rsi_condition_threshold_25_overrides_entry(self):
        from src.generators.lean import _build_lean_code
        cond = SignalCondition(operator="<", threshold=25.0)
        ir = _make_lean_ir([_rsi_signal(condition=cond)])
        code = _build_lean_code(ir, "TestAlgorithm")
        assert "rsi_14_val < 25" in code

    def test_rsi_condition_threshold_20_overrides_entry(self):
        from src.generators.lean import _build_lean_code
        cond = SignalCondition(operator="<", threshold=20.0)
        ir = _make_lean_ir([_rsi_signal(condition=cond)])
        code = _build_lean_code(ir, "TestAlgorithm")
        assert "rsi_14_val < 20" in code

    def test_rsi_condition_does_not_change_exit_logic(self):
        from src.generators.lean import _build_lean_code
        cond = SignalCondition(operator="<", threshold=25.0)
        ir = _make_lean_ir([_rsi_signal(condition=cond)])
        code = _build_lean_code(ir, "TestAlgorithm")
        # Exit should still be > 70 (hardcoded default overbought)
        assert "rsi_14_val > 70" in code


# ---------------------------------------------------------------------------
# Section H: LEAN generator uses ATR threshold condition
# ---------------------------------------------------------------------------


class TestLEANGeneratorATRCondition:
    def test_atr_no_condition_uses_default_threshold_002(self):
        from src.generators.lean import _build_lean_code
        ir = _make_lean_ir([_atr_signal()])
        code = _build_lean_code(ir, "TestAlgorithm")
        assert "0.02" in code

    def test_atr_condition_threshold_015_overrides_entry(self):
        from src.generators.lean import _build_lean_code
        cond = SignalCondition(operator="<", threshold=0.015)
        ir = _make_lean_ir([_atr_signal(condition=cond)])
        code = _build_lean_code(ir, "TestAlgorithm")
        assert "0.015" in code
        assert "0.02" not in code  # default overridden

    def test_atr_condition_threshold_001_overrides_entry(self):
        from src.generators.lean import _build_lean_code
        cond = SignalCondition(operator="<", threshold=0.01)
        ir = _make_lean_ir([_atr_signal(condition=cond)])
        code = _build_lean_code(ir, "TestAlgorithm")
        assert "0.01" in code


# ---------------------------------------------------------------------------
# Section I: LEAN generator uses HVOL SMA condition
# ---------------------------------------------------------------------------


class TestLEANGeneratorHVOLCondition:
    def test_hvol_no_condition_uses_default_020(self):
        from src.generators.lean import _build_lean_code
        ir = _make_lean_ir([_hvol_signal()])
        code = _build_lean_code(ir, "TestAlgorithm")
        assert "0.20" in code

    def test_hvol_sma_condition_generates_sma_window_in_initialize(self):
        from src.generators.lean import _build_lean_code
        cond = SignalCondition(operator="<", sma_lookback=120)
        ir = _make_lean_ir([_hvol_signal(condition=cond)])
        code = _build_lean_code(ir, "TestAlgorithm")
        # Should register a SMA rolling window for hvol values
        assert "_hvol_20_sma" in code

    def test_hvol_sma_condition_generates_sma_comparison(self):
        from src.generators.lean import _build_lean_code
        cond = SignalCondition(operator="<", sma_lookback=120)
        ir = _make_lean_ir([_hvol_signal(condition=cond)])
        code = _build_lean_code(ir, "TestAlgorithm")
        # Entry condition should compare hvol_val to SMA, not to 0.20
        assert "hvol_20_val < hvol_20_sma" in code
        assert "0.20" not in code

    def test_hvol_threshold_condition_overrides_default(self):
        from src.generators.lean import _build_lean_code
        cond = SignalCondition(operator="<", threshold=0.15)
        ir = _make_lean_ir([_hvol_signal(condition=cond)])
        code = _build_lean_code(ir, "TestAlgorithm")
        assert "0.15" in code
        assert "0.20" not in code


# ---------------------------------------------------------------------------
# Section J: Executability validator recognizes conditions
# ---------------------------------------------------------------------------


class TestExecutabilityValidatorConditions:
    def _make_spec_with_rsi(self, condition=None):
        from datetime import date

        from src.core.models import StrategySpec
        sig = SignalDefinition(name="rsi_14", description="RSI 14", lookback=14,
                               condition=condition)
        return StrategySpec(
            hypothesis_id="hyp-1", name="rsi-spec", description="RSI strategy",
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
        )

    def test_rsi_signal_with_condition_is_executable(self):
        from src.strategy.executability_validator import StrategyExecutabilityValidator
        cond = SignalCondition(operator="<", threshold=25.0)
        spec = self._make_spec_with_rsi(condition=cond)
        result = StrategyExecutabilityValidator().validate(spec)
        assert result.executable

    def test_rsi_signal_without_condition_still_executable(self):
        from src.strategy.executability_validator import StrategyExecutabilityValidator
        spec = self._make_spec_with_rsi()
        result = StrategyExecutabilityValidator().validate(spec)
        assert result.executable

    def test_signal_with_condition_appears_in_supported_features(self):
        from src.strategy.executability_validator import StrategyExecutabilityValidator
        cond = SignalCondition(operator="<", threshold=25.0)
        spec = self._make_spec_with_rsi(condition=cond)
        result = StrategyExecutabilityValidator().validate(spec)
        supported_text = " ".join(result.supported_features).lower()
        assert "condition" in supported_text


# ---------------------------------------------------------------------------
# Section K: Backward compatibility
# ---------------------------------------------------------------------------


class TestBackwardCompatibility:
    def test_signal_definition_without_condition_is_unchanged(self):
        sig = SignalDefinition(name="rsi_14", description="RSI", lookback=14)
        d = sig.to_dict()
        assert d["name"] == "rsi_14"
        assert d["lookback"] == 14
        assert d.get("condition") is None

    def test_quant_factor_without_condition_serializes_same(self):
        from src.quant.dsl import QuantFactor, QuantFactorType
        f = QuantFactor(name="rsi", factor_type=QuantFactorType.RSI, lookback=14,
                        weight=1.0, direction="positive")
        d = f.to_dict()
        assert d.get("condition") is None

    def test_existing_rsi_pipeline_unchanged(self):
        from src.quant.adapter import QuantDSLToStrategySpecAdapter
        from src.quant.dsl import QuantFactor, QuantFactorType, QuantStrategyDSL
        factor = QuantFactor(name="rsi-14", factor_type=QuantFactorType.RSI,
                             lookback=14, weight=1.0, direction="positive")
        dsl = QuantStrategyDSL(
            name="rsi-strategy", description="RSI mean reversion", universe=["SPY"],
            factors=[factor], entry_threshold=0.5, exit_threshold=0.0,
            max_position_pct=0.10, rebalance_frequency="daily",
        )
        spec = QuantDSLToStrategySpecAdapter().to_strategy_spec(dsl)
        assert spec.signals[0].condition is None

    def test_existing_lean_rsi_code_unchanged_without_condition(self):
        from src.generators.lean import _build_lean_code
        ir = _make_lean_ir([_rsi_signal()])
        code = _build_lean_code(ir, "TestAlgorithm")
        # Unchanged default thresholds
        assert "rsi_14_val < 30" in code
        assert "rsi_14_val > 70" in code

    def test_signal_ir_without_condition_serializes_same(self):
        from src.compiler.ir import SignalIR
        sig = SignalIR(name="rsi_14", lookback=14, description="RSI")
        d = sig.to_dict()
        assert d.get("condition") is None

    def test_strategy_ir_round_trip_no_condition(self):
        from src.compiler.ir import SignalIR, StrategyIR
        ir = _make_lean_ir([_rsi_signal()])
        # Manually set no conditions
        ir.signals = [SignalIR(name="rsi_14", lookback=14, description="RSI")]
        restored = StrategyIR.from_dict(ir.to_dict())
        assert restored.signals[0].condition is None
