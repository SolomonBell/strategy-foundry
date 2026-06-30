"""Tests for Phase 13C / 18A: ResearchCandidateToStrategySpecAdapter.

Covers:
  - Valid conversions: MOMENTUM, RETURN_LOOKBACK, SMA_DISTANCE → StrategySpec
  - Multi-factor conversions: two and three supported-type factors
  - Output passes StrategySpecValidator (is_valid=True)
  - Output passes StrategyExecutabilityValidator (executable=True)
  - Error propagation: invalid candidate, unsupported factor type
  - Injected adapter dependencies are called
  - Default adapters instantiated when not injected
  - Deterministic derived-field output across multiple calls
  - Key field mapping: name, universe, benchmark
  - Package export
"""

import pytest

from src.alpha.model import AlphaFactor, AlphaFactorType, AlphaModel
from src.execution.model import (
    ExecutionCost,
    ExecutionCostModel,
    ExecutionFrequency,
    ExecutionModel,
    ExecutionStyle,
)
from src.portfolio.model import (
    PortfolioConstraints,
    PortfolioModel,
    PortfolioSelectionMethod,
    PortfolioWeightingMethod,
)
from src.quant.adapter import QuantDSLToStrategySpecAdapter
from src.quant.dsl import QuantStrategyDSL
from src.research_candidate.adapter import (
    ResearchCandidateToQuantDSLAdapter,
    ResearchCandidateToStrategySpecAdapter,
)
from src.research_candidate.model import (
    CandidateStatus,
    ResearchCandidate,
    ResearchHypothesis,
)
from src.risk.model import RiskConstraint, RiskConstraintType, RiskModel
from src.strategies.spec_validator import StrategySpecValidator
from src.strategy.executability_validator import StrategyExecutabilityValidator


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _hypothesis(**kw) -> ResearchHypothesis:
    defaults: dict = {
        "title": "Test Hypothesis",
        "statement": "A testable research claim",
        "rationale": "Literature support",
        "expected_edge": "Alpha premium",
    }
    defaults.update(kw)
    return ResearchHypothesis(**defaults)


def _alpha_factor(**kw) -> AlphaFactor:
    defaults: dict = {
        "name": "momentum-12m",
        "factor_type": AlphaFactorType.MOMENTUM,
        "lookback": 252,
        "weight": 1.0,
        "direction": "positive",
    }
    defaults.update(kw)
    return AlphaFactor(**defaults)


def _alpha_model(**kw) -> AlphaModel:
    defaults: dict = {
        "name": "momentum-alpha",
        "description": "12-month momentum",
        "factors": [_alpha_factor()],
        "score_method": "weighted_sum",
        "entry_threshold": 0.5,
        "exit_threshold": 0.0,
    }
    defaults.update(kw)
    return AlphaModel(**defaults)


def _constraints(**kw) -> PortfolioConstraints:
    defaults: dict = {
        "max_positions": 20,
        "max_position_pct": 0.10,
        "min_position_pct": 0.02,
        "allow_cash": True,
        "long_only": True,
    }
    defaults.update(kw)
    return PortfolioConstraints(**defaults)


def _portfolio_model(**kw) -> PortfolioModel:
    defaults: dict = {
        "name": "top-20-equal-weight",
        "description": "Top 20 assets",
        "selection_method": PortfolioSelectionMethod.TOP_N,
        "selection_value": 20.0,
        "weighting_method": PortfolioWeightingMethod.EQUAL_WEIGHT,
        "constraints": _constraints(),
        "rebalance_frequency": "monthly",
    }
    defaults.update(kw)
    return PortfolioModel(**defaults)


def _risk_model(**kw) -> RiskModel:
    defaults: dict = {
        "name": "conservative-risk",
        "description": "20% max drawdown",
        "constraints": [
            RiskConstraint(constraint_type=RiskConstraintType.MAX_DRAWDOWN, value=0.20)
        ],
        "allow_margin": False,
        "allow_shorting": False,
    }
    defaults.update(kw)
    return RiskModel(**defaults)


def _execution_model(**kw) -> ExecutionModel:
    defaults: dict = {
        "name": "daily-close",
        "description": "Daily market close",
        "style": ExecutionStyle.MARKET_CLOSE,
        "frequency": ExecutionFrequency.DAILY,
        "cost": ExecutionCost(model=ExecutionCostModel.FIXED_BPS, value=5.0),
        "allow_partial_fills": True,
        "minimum_holding_days": 1,
    }
    defaults.update(kw)
    return ExecutionModel(**defaults)


def _candidate(**kw) -> ResearchCandidate:
    defaults: dict = {
        "id": "rc-test-001",
        "name": "momentum-candidate",
        "description": "Price momentum candidate",
        "hypothesis": _hypothesis(),
        "alpha_model": _alpha_model(),
        "portfolio_model": _portfolio_model(),
        "risk_model": _risk_model(),
        "execution_model": _execution_model(),
        "status": CandidateStatus.DRAFT,
        "tags": ["momentum"],
        "notes": ["prototype"],
    }
    defaults.update(kw)
    return ResearchCandidate(**defaults)


_ADAPTER = ResearchCandidateToStrategySpecAdapter()
_SPEC_VALIDATOR = StrategySpecValidator()
_EXEC_VALIDATOR = StrategyExecutabilityValidator()


# ---------------------------------------------------------------------------
# Valid conversions — all three supported factor types
# ---------------------------------------------------------------------------


def test_momentum_candidate_converts_to_strategy_spec():
    spec = _ADAPTER.to_strategy_spec(_candidate())
    assert spec is not None
    assert spec.name == "momentum-candidate"


def test_return_lookback_candidate_converts_to_strategy_spec():
    c = _candidate(
        alpha_model=_alpha_model(
            factors=[_alpha_factor(factor_type=AlphaFactorType.RETURN_LOOKBACK, name="rl-12m")]
        )
    )
    spec = _ADAPTER.to_strategy_spec(c)
    assert spec is not None
    assert spec.signals[0].name.startswith("return_")


def test_sma_distance_candidate_converts_to_strategy_spec():
    c = _candidate(
        alpha_model=_alpha_model(
            factors=[_alpha_factor(factor_type=AlphaFactorType.SMA_DISTANCE, name="sma-50", lookback=50)]
        )
    )
    spec = _ADAPTER.to_strategy_spec(c)
    assert spec is not None
    assert spec.signals[0].name.startswith("sma_")


# ---------------------------------------------------------------------------
# StrategySpecValidator — all three supported types
# ---------------------------------------------------------------------------


def test_momentum_output_passes_strategy_spec_validator():
    spec = _ADAPTER.to_strategy_spec(_candidate())
    result = _SPEC_VALIDATOR.validate(spec)
    assert result.is_valid is True


def test_return_lookback_output_passes_strategy_spec_validator():
    c = _candidate(
        alpha_model=_alpha_model(
            factors=[_alpha_factor(factor_type=AlphaFactorType.RETURN_LOOKBACK, name="rl")]
        )
    )
    result = _SPEC_VALIDATOR.validate(_ADAPTER.to_strategy_spec(c))
    assert result.is_valid is True


def test_sma_distance_output_passes_strategy_spec_validator():
    c = _candidate(
        alpha_model=_alpha_model(
            factors=[_alpha_factor(factor_type=AlphaFactorType.SMA_DISTANCE, name="sma", lookback=50)]
        )
    )
    result = _SPEC_VALIDATOR.validate(_ADAPTER.to_strategy_spec(c))
    assert result.is_valid is True


# ---------------------------------------------------------------------------
# StrategyExecutabilityValidator — all three supported types
# ---------------------------------------------------------------------------


def test_momentum_output_is_executable():
    spec = _ADAPTER.to_strategy_spec(_candidate())
    result = _EXEC_VALIDATOR.validate(spec)
    assert result.executable is True


def test_return_lookback_output_is_executable():
    c = _candidate(
        alpha_model=_alpha_model(
            factors=[_alpha_factor(factor_type=AlphaFactorType.RETURN_LOOKBACK, name="rl")]
        )
    )
    result = _EXEC_VALIDATOR.validate(_ADAPTER.to_strategy_spec(c))
    assert result.executable is True


def test_sma_distance_output_is_executable():
    c = _candidate(
        alpha_model=_alpha_model(
            factors=[_alpha_factor(factor_type=AlphaFactorType.SMA_DISTANCE, name="sma", lookback=50)]
        )
    )
    result = _EXEC_VALIDATOR.validate(_ADAPTER.to_strategy_spec(c))
    assert result.executable is True


# ---------------------------------------------------------------------------
# Error propagation — invalid candidate
# ---------------------------------------------------------------------------


def test_invalid_candidate_raises_value_error():
    with pytest.raises(ValueError):
        _ADAPTER.to_strategy_spec(_candidate(name=""))


def test_invalid_candidate_error_mentions_invalid():
    with pytest.raises(ValueError, match="invalid"):
        _ADAPTER.to_strategy_spec(_candidate(name=""))


# ---------------------------------------------------------------------------
# Multi-factor conversions (Phase 18A)
# ---------------------------------------------------------------------------


def test_two_factor_candidate_converts_to_strategy_spec():
    two_factor_alpha = _alpha_model(
        factors=[
            _alpha_factor(name="f1", factor_type=AlphaFactorType.MOMENTUM, weight=0.6),
            _alpha_factor(name="f2", factor_type=AlphaFactorType.SMA_DISTANCE,
                          lookback=50, weight=0.4),
        ]
    )
    spec = _ADAPTER.to_strategy_spec(_candidate(alpha_model=two_factor_alpha))
    assert spec is not None


def test_two_factor_spec_has_two_signals():
    two_factor_alpha = _alpha_model(
        factors=[
            _alpha_factor(name="f1", factor_type=AlphaFactorType.MOMENTUM, weight=0.6),
            _alpha_factor(name="f2", factor_type=AlphaFactorType.SMA_DISTANCE,
                          lookback=50, weight=0.4),
        ]
    )
    spec = _ADAPTER.to_strategy_spec(_candidate(alpha_model=two_factor_alpha))
    assert len(spec.signals) == 2


def test_two_factor_spec_passes_spec_validator():
    two_factor_alpha = _alpha_model(
        factors=[
            _alpha_factor(name="f1", factor_type=AlphaFactorType.MOMENTUM, weight=0.6),
            _alpha_factor(name="f2", factor_type=AlphaFactorType.SMA_DISTANCE,
                          lookback=50, weight=0.4),
        ]
    )
    spec = _ADAPTER.to_strategy_spec(_candidate(alpha_model=two_factor_alpha))
    result = _SPEC_VALIDATOR.validate(spec)
    assert result.is_valid is True


def test_three_factor_spec_has_three_signals():
    three_factor_alpha = _alpha_model(
        factors=[
            _alpha_factor(name="f1", factor_type=AlphaFactorType.MOMENTUM, weight=0.5),
            _alpha_factor(name="f2", factor_type=AlphaFactorType.SMA_DISTANCE,
                          lookback=50, weight=0.3),
            _alpha_factor(name="f3", factor_type=AlphaFactorType.RETURN_LOOKBACK,
                          lookback=126, weight=0.2),
        ]
    )
    spec = _ADAPTER.to_strategy_spec(_candidate(alpha_model=three_factor_alpha))
    assert len(spec.signals) == 3


def test_multi_factor_entry_rules_mention_composite():
    two_factor_alpha = _alpha_model(
        factors=[
            _alpha_factor(name="f1", factor_type=AlphaFactorType.MOMENTUM, weight=0.6),
            _alpha_factor(name="f2", factor_type=AlphaFactorType.SMA_DISTANCE,
                          lookback=50, weight=0.4),
        ]
    )
    spec = _ADAPTER.to_strategy_spec(_candidate(alpha_model=two_factor_alpha))
    assert "composite" in spec.entry_rules.lower() or "weighted" in spec.entry_rules.lower()


def test_multi_factor_conversion_is_deterministic():
    two_factor_alpha = _alpha_model(
        factors=[
            _alpha_factor(name="f1", factor_type=AlphaFactorType.MOMENTUM, weight=0.6),
            _alpha_factor(name="f2", factor_type=AlphaFactorType.SMA_DISTANCE,
                          lookback=50, weight=0.4),
        ]
    )
    c = _candidate(alpha_model=two_factor_alpha)
    spec1 = _ADAPTER.to_strategy_spec(c)
    spec2 = _ADAPTER.to_strategy_spec(c)
    assert spec1.entry_rules == spec2.entry_rules
    assert spec1.exit_rules == spec2.exit_rules
    assert len(spec1.signals) == len(spec2.signals)


# ---------------------------------------------------------------------------
# Error propagation — unsupported factor type
# ---------------------------------------------------------------------------


def test_unsupported_factor_type_raises_value_error():
    c = _candidate(
        alpha_model=_alpha_model(
            factors=[_alpha_factor(factor_type=AlphaFactorType.VOLATILITY)]
        )
    )
    with pytest.raises(ValueError):
        _ADAPTER.to_strategy_spec(c)


def test_mean_reversion_factor_raises_value_error():
    c = _candidate(
        alpha_model=_alpha_model(
            factors=[_alpha_factor(factor_type=AlphaFactorType.MEAN_REVERSION)]
        )
    )
    with pytest.raises(ValueError):
        _ADAPTER.to_strategy_spec(c)


def test_rsi_factor_converts_to_strategy_spec():
    # RSI is now executable (Phase 18B)
    c = _candidate(
        alpha_model=_alpha_model(
            factors=[_alpha_factor(factor_type=AlphaFactorType.RSI)]
        )
    )
    spec = _ADAPTER.to_strategy_spec(c)
    assert spec is not None
    assert spec.signals[0].name.startswith("rsi_")


# ---------------------------------------------------------------------------
# Dependency injection — injected adapters are used
# ---------------------------------------------------------------------------


class _TrackingQuantAdapter(ResearchCandidateToQuantDSLAdapter):
    """Subclass that records if to_quant_dsl was called."""

    def __init__(self) -> None:
        self.call_count = 0

    def to_quant_dsl(self, candidate: ResearchCandidate) -> QuantStrategyDSL:
        self.call_count += 1
        return super().to_quant_dsl(candidate)


class _TrackingSpecAdapter(QuantDSLToStrategySpecAdapter):
    """Subclass that records if to_strategy_spec was called."""

    def __init__(self) -> None:
        self.call_count = 0

    def to_strategy_spec(self, dsl: QuantStrategyDSL):  # type: ignore[override]
        self.call_count += 1
        return super().to_strategy_spec(dsl)


def test_injected_candidate_to_quant_adapter_is_called():
    tracker = _TrackingQuantAdapter()
    adapter = ResearchCandidateToStrategySpecAdapter(candidate_to_quant_adapter=tracker)
    adapter.to_strategy_spec(_candidate())
    assert tracker.call_count == 1


def test_injected_quant_to_spec_adapter_is_called():
    tracker = _TrackingSpecAdapter()
    adapter = ResearchCandidateToStrategySpecAdapter(quant_to_spec_adapter=tracker)
    adapter.to_strategy_spec(_candidate())
    assert tracker.call_count == 1


def test_both_injected_adapters_are_called():
    q_tracker = _TrackingQuantAdapter()
    s_tracker = _TrackingSpecAdapter()
    adapter = ResearchCandidateToStrategySpecAdapter(
        candidate_to_quant_adapter=q_tracker,
        quant_to_spec_adapter=s_tracker,
    )
    adapter.to_strategy_spec(_candidate())
    assert q_tracker.call_count == 1
    assert s_tracker.call_count == 1


def test_default_adapters_created_when_not_injected():
    adapter = ResearchCandidateToStrategySpecAdapter()
    assert isinstance(adapter._candidate_to_quant, ResearchCandidateToQuantDSLAdapter)
    assert isinstance(adapter._quant_to_spec, QuantDSLToStrategySpecAdapter)


# ---------------------------------------------------------------------------
# Deterministic derived fields
# ---------------------------------------------------------------------------


def test_derived_fields_are_consistent_across_calls():
    c = _candidate()
    spec1 = _ADAPTER.to_strategy_spec(c)
    spec2 = _ADAPTER.to_strategy_spec(c)
    # Auto-generated fields (id, hypothesis_id, created_at) differ per call.
    # All fields derived from the candidate must be identical.
    assert spec1.name == spec2.name
    assert spec1.description == spec2.description
    assert spec1.universe == spec2.universe
    assert spec1.benchmark == spec2.benchmark
    assert spec1.entry_rules == spec2.entry_rules
    assert spec1.exit_rules == spec2.exit_rules
    assert spec1.max_position_pct == spec2.max_position_pct
    assert spec1.rebalance_frequency == spec2.rebalance_frequency
    assert spec1.signals[0].name == spec2.signals[0].name


# ---------------------------------------------------------------------------
# Key field mapping checks
# ---------------------------------------------------------------------------


def test_spec_name_matches_candidate_name():
    c = _candidate(name="my-research-candidate")
    spec = _ADAPTER.to_strategy_spec(c)
    assert spec.name == "my-research-candidate"


def test_spec_universe_is_spy():
    spec = _ADAPTER.to_strategy_spec(_candidate())
    assert spec.universe == ["SPY"]


def test_spec_benchmark_is_spy():
    spec = _ADAPTER.to_strategy_spec(_candidate())
    assert spec.benchmark == "SPY"


def test_spec_has_exactly_one_signal():
    spec = _ADAPTER.to_strategy_spec(_candidate())
    assert len(spec.signals) == 1


def test_spec_rebalance_frequency_is_daily():
    spec = _ADAPTER.to_strategy_spec(_candidate())
    assert spec.rebalance_frequency == "daily"


# ---------------------------------------------------------------------------
# Package export
# ---------------------------------------------------------------------------


def test_adapter_importable_from_package():
    from src.research_candidate import ResearchCandidateToStrategySpecAdapter  # noqa: F401

    assert ResearchCandidateToStrategySpecAdapter is not None
