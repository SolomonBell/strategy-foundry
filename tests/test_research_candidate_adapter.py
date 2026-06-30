"""Tests for Phase 13B / 18A: ResearchCandidateToQuantDSLAdapter.

Covers:
  - Valid conversions: MOMENTUM, RETURN_LOOKBACK, SMA_DISTANCE (single-factor)
  - Multi-factor conversions: two and three supported-type factors
  - Field mapping: name, description, factor attrs, thresholds, max_position_pct,
    rebalance_frequency, holding_period_days, benchmark, universe
  - Error cases: invalid candidate, all-unsupported factor types
    (VOLATILITY, MEAN_REVERSION, RSI, VOLUME_SURPRISE), non-daily frequency
  - Mixed factor models: unsupported types are silently skipped; supported types pass through
  - Output passes QuantStrategyDSLValidator
  - Deterministic conversion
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
from src.quant.dsl import QuantStrategyDSLValidator
from src.research_candidate.adapter import ResearchCandidateToQuantDSLAdapter
from src.research_candidate.model import (
    CandidateStatus,
    ResearchCandidate,
    ResearchHypothesis,
)
from src.risk.model import RiskConstraint, RiskConstraintType, RiskModel


# ---------------------------------------------------------------------------
# Helpers / fixtures
# ---------------------------------------------------------------------------


def _hypothesis(**kw) -> ResearchHypothesis:
    defaults: dict = {
        "title": "Test Hypothesis",
        "statement": "A testable research claim",
        "rationale": "Supported by literature",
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
        "description": "Simple 12-month momentum",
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


_ADAPTER = ResearchCandidateToQuantDSLAdapter()


# ---------------------------------------------------------------------------
# Valid conversions — supported factor types
# ---------------------------------------------------------------------------


def test_momentum_candidate_converts():
    c = _candidate(alpha_model=_alpha_model(factors=[_alpha_factor(factor_type=AlphaFactorType.MOMENTUM)]))
    dsl = _ADAPTER.to_quant_dsl(c)
    assert dsl.factors[0].factor_type.value == "momentum"


def test_return_lookback_candidate_converts():
    c = _candidate(
        alpha_model=_alpha_model(
            factors=[_alpha_factor(factor_type=AlphaFactorType.RETURN_LOOKBACK, name="rl-12m")]
        )
    )
    dsl = _ADAPTER.to_quant_dsl(c)
    assert dsl.factors[0].factor_type.value == "return_lookback"


def test_sma_distance_candidate_converts():
    c = _candidate(
        alpha_model=_alpha_model(
            factors=[_alpha_factor(factor_type=AlphaFactorType.SMA_DISTANCE, name="sma-50")]
        )
    )
    dsl = _ADAPTER.to_quant_dsl(c)
    assert dsl.factors[0].factor_type.value == "sma_distance"


# Phase 18B — new executable types
def test_rsi_candidate_converts():
    c = _candidate(alpha_model=_alpha_model(factors=[_alpha_factor(factor_type=AlphaFactorType.RSI, name="rsi-14", lookback=14)]))
    dsl = _ADAPTER.to_quant_dsl(c)
    assert dsl.factors[0].factor_type.value == "rsi"


def test_historical_volatility_candidate_converts():
    c = _candidate(alpha_model=_alpha_model(factors=[_alpha_factor(factor_type=AlphaFactorType.HISTORICAL_VOLATILITY, name="hvol-20", lookback=20)]))
    dsl = _ADAPTER.to_quant_dsl(c)
    assert dsl.factors[0].factor_type.value == "historical_volatility"


def test_atr_candidate_converts():
    c = _candidate(alpha_model=_alpha_model(factors=[_alpha_factor(factor_type=AlphaFactorType.ATR, name="atr-14", lookback=14)]))
    dsl = _ADAPTER.to_quant_dsl(c)
    assert dsl.factors[0].factor_type.value == "atr"


# ---------------------------------------------------------------------------
# Field mapping
# ---------------------------------------------------------------------------


def test_candidate_name_maps_to_dsl_name():
    c = _candidate(name="my-strategy")
    dsl = _ADAPTER.to_quant_dsl(c)
    assert dsl.name == "my-strategy"


def test_candidate_description_maps_to_dsl_description():
    c = _candidate(description="A detailed description")
    dsl = _ADAPTER.to_quant_dsl(c)
    assert dsl.description == "A detailed description"


def test_factor_name_mapped_from_alpha_factor():
    c = _candidate(alpha_model=_alpha_model(factors=[_alpha_factor(name="custom-factor")]))
    dsl = _ADAPTER.to_quant_dsl(c)
    assert dsl.factors[0].name == "custom-factor"


def test_factor_lookback_mapped_from_alpha_factor():
    c = _candidate(alpha_model=_alpha_model(factors=[_alpha_factor(lookback=63)]))
    dsl = _ADAPTER.to_quant_dsl(c)
    assert dsl.factors[0].lookback == 63


def test_factor_weight_mapped_from_alpha_factor():
    c = _candidate(alpha_model=_alpha_model(factors=[_alpha_factor(weight=0.75)]))
    dsl = _ADAPTER.to_quant_dsl(c)
    assert dsl.factors[0].weight == 0.75


def test_factor_direction_mapped_from_alpha_factor():
    c = _candidate(alpha_model=_alpha_model(factors=[_alpha_factor(direction="negative")]))
    dsl = _ADAPTER.to_quant_dsl(c)
    assert dsl.factors[0].direction == "negative"


def test_entry_threshold_mapped_from_alpha_model():
    c = _candidate(alpha_model=_alpha_model(entry_threshold=0.8, exit_threshold=0.1))
    dsl = _ADAPTER.to_quant_dsl(c)
    assert dsl.entry_threshold == 0.8


def test_exit_threshold_mapped_from_alpha_model():
    c = _candidate(alpha_model=_alpha_model(entry_threshold=0.8, exit_threshold=0.1))
    dsl = _ADAPTER.to_quant_dsl(c)
    assert dsl.exit_threshold == 0.1


def test_max_position_pct_mapped_from_portfolio_constraints():
    c = _candidate(
        portfolio_model=_portfolio_model(constraints=_constraints(max_position_pct=0.20, min_position_pct=0.05))
    )
    dsl = _ADAPTER.to_quant_dsl(c)
    assert dsl.max_position_pct == 0.20


def test_daily_frequency_maps_to_daily_rebalance():
    c = _candidate(execution_model=_execution_model(frequency=ExecutionFrequency.DAILY))
    dsl = _ADAPTER.to_quant_dsl(c)
    assert dsl.rebalance_frequency == "daily"


def test_holding_period_mapped_from_minimum_holding_days():
    c = _candidate(execution_model=_execution_model(minimum_holding_days=5))
    dsl = _ADAPTER.to_quant_dsl(c)
    assert dsl.holding_period_days == 5


def test_universe_defaults_to_spy():
    dsl = _ADAPTER.to_quant_dsl(_candidate())
    assert dsl.universe == ["SPY"]


def test_benchmark_is_spy():
    dsl = _ADAPTER.to_quant_dsl(_candidate())
    assert dsl.benchmark == "SPY"


def test_single_factor_output_has_exactly_one_factor():
    dsl = _ADAPTER.to_quant_dsl(_candidate())
    assert len(dsl.factors) == 1


# ---------------------------------------------------------------------------
# Output passes QuantStrategyDSLValidator
# ---------------------------------------------------------------------------


def test_momentum_output_passes_dsl_validator():
    dsl = _ADAPTER.to_quant_dsl(_candidate())
    result = QuantStrategyDSLValidator().validate(dsl)
    assert result.valid is True


def test_return_lookback_output_passes_dsl_validator():
    c = _candidate(
        alpha_model=_alpha_model(
            factors=[_alpha_factor(factor_type=AlphaFactorType.RETURN_LOOKBACK, name="rl")]
        )
    )
    dsl = _ADAPTER.to_quant_dsl(c)
    result = QuantStrategyDSLValidator().validate(dsl)
    assert result.valid is True


def test_sma_distance_output_passes_dsl_validator():
    c = _candidate(
        alpha_model=_alpha_model(
            factors=[_alpha_factor(factor_type=AlphaFactorType.SMA_DISTANCE, name="sma")]
        )
    )
    dsl = _ADAPTER.to_quant_dsl(c)
    result = QuantStrategyDSLValidator().validate(dsl)
    assert result.valid is True


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------


def test_conversion_is_deterministic():
    c = _candidate()
    dsl1 = _ADAPTER.to_quant_dsl(c)
    dsl2 = _ADAPTER.to_quant_dsl(c)
    assert dsl1.to_dict() == dsl2.to_dict()


# ---------------------------------------------------------------------------
# Error cases — invalid candidate
# ---------------------------------------------------------------------------


def test_invalid_candidate_raises_value_error():
    c = _candidate(name="")
    with pytest.raises(ValueError):
        _ADAPTER.to_quant_dsl(c)


def test_invalid_candidate_error_message_contains_validation_errors():
    c = _candidate(name="")
    with pytest.raises(ValueError, match="invalid"):
        _ADAPTER.to_quant_dsl(c)


# ---------------------------------------------------------------------------
# Multi-factor conversions (Phase 18A)
# ---------------------------------------------------------------------------


def test_two_factor_candidate_converts():
    two_factor_alpha = _alpha_model(
        factors=[
            _alpha_factor(name="f1", factor_type=AlphaFactorType.MOMENTUM, weight=0.6),
            _alpha_factor(name="f2", factor_type=AlphaFactorType.SMA_DISTANCE,
                          lookback=50, weight=0.4),
        ]
    )
    c = _candidate(alpha_model=two_factor_alpha)
    dsl = _ADAPTER.to_quant_dsl(c)
    assert len(dsl.factors) == 2


def test_two_factor_output_factor_count():
    two_factor_alpha = _alpha_model(
        factors=[
            _alpha_factor(name="f1", factor_type=AlphaFactorType.MOMENTUM, weight=0.6),
            _alpha_factor(name="f2", factor_type=AlphaFactorType.RETURN_LOOKBACK,
                          lookback=126, weight=0.4),
        ]
    )
    c = _candidate(alpha_model=two_factor_alpha)
    dsl = _ADAPTER.to_quant_dsl(c)
    assert len(dsl.factors) == 2


def test_two_factor_output_first_factor_type():
    two_factor_alpha = _alpha_model(
        factors=[
            _alpha_factor(name="f1", factor_type=AlphaFactorType.MOMENTUM, weight=0.6),
            _alpha_factor(name="f2", factor_type=AlphaFactorType.SMA_DISTANCE,
                          lookback=50, weight=0.4),
        ]
    )
    c = _candidate(alpha_model=two_factor_alpha)
    dsl = _ADAPTER.to_quant_dsl(c)
    assert dsl.factors[0].factor_type.value == "momentum"


def test_two_factor_output_second_factor_type():
    two_factor_alpha = _alpha_model(
        factors=[
            _alpha_factor(name="f1", factor_type=AlphaFactorType.MOMENTUM, weight=0.6),
            _alpha_factor(name="f2", factor_type=AlphaFactorType.SMA_DISTANCE,
                          lookback=50, weight=0.4),
        ]
    )
    c = _candidate(alpha_model=two_factor_alpha)
    dsl = _ADAPTER.to_quant_dsl(c)
    assert dsl.factors[1].factor_type.value == "sma_distance"


def test_two_factor_output_weights_preserved():
    two_factor_alpha = _alpha_model(
        factors=[
            _alpha_factor(name="f1", factor_type=AlphaFactorType.MOMENTUM, weight=0.6),
            _alpha_factor(name="f2", factor_type=AlphaFactorType.SMA_DISTANCE,
                          lookback=50, weight=0.4),
        ]
    )
    c = _candidate(alpha_model=two_factor_alpha)
    dsl = _ADAPTER.to_quant_dsl(c)
    assert dsl.factors[0].weight == 0.6
    assert dsl.factors[1].weight == 0.4


def test_three_factor_candidate_converts():
    three_factor_alpha = _alpha_model(
        factors=[
            _alpha_factor(name="f1", factor_type=AlphaFactorType.MOMENTUM,
                          weight=0.5),
            _alpha_factor(name="f2", factor_type=AlphaFactorType.SMA_DISTANCE,
                          lookback=50, weight=0.3),
            _alpha_factor(name="f3", factor_type=AlphaFactorType.RETURN_LOOKBACK,
                          lookback=126, weight=0.2),
        ]
    )
    c = _candidate(alpha_model=three_factor_alpha)
    dsl = _ADAPTER.to_quant_dsl(c)
    assert len(dsl.factors) == 3


def test_multi_factor_output_passes_dsl_validator():
    two_factor_alpha = _alpha_model(
        factors=[
            _alpha_factor(name="f1", factor_type=AlphaFactorType.MOMENTUM, weight=0.6),
            _alpha_factor(name="f2", factor_type=AlphaFactorType.SMA_DISTANCE,
                          lookback=50, weight=0.4),
        ]
    )
    c = _candidate(alpha_model=two_factor_alpha)
    dsl = _ADAPTER.to_quant_dsl(c)
    result = QuantStrategyDSLValidator().validate(dsl)
    assert result.valid is True


def test_mixed_supported_and_unsupported_factors_skips_unsupported():
    mixed_alpha = _alpha_model(
        factors=[
            _alpha_factor(name="f1", factor_type=AlphaFactorType.MOMENTUM, weight=0.6),
            _alpha_factor(name="f2", factor_type=AlphaFactorType.VOLATILITY, weight=0.4),
        ]
    )
    c = _candidate(alpha_model=mixed_alpha)
    dsl = _ADAPTER.to_quant_dsl(c)
    # Only the supported factor (MOMENTUM) is preserved
    assert len(dsl.factors) == 1
    assert dsl.factors[0].factor_type.value == "momentum"


def test_multi_factor_conversion_is_deterministic():
    two_factor_alpha = _alpha_model(
        factors=[
            _alpha_factor(name="f1", factor_type=AlphaFactorType.MOMENTUM, weight=0.6),
            _alpha_factor(name="f2", factor_type=AlphaFactorType.SMA_DISTANCE,
                          lookback=50, weight=0.4),
        ]
    )
    c = _candidate(alpha_model=two_factor_alpha)
    dsl1 = _ADAPTER.to_quant_dsl(c)
    dsl2 = _ADAPTER.to_quant_dsl(c)
    assert dsl1.to_dict() == dsl2.to_dict()


# ---------------------------------------------------------------------------
# Error cases — unsupported factor types
# ---------------------------------------------------------------------------


def test_volatility_factor_raises_value_error():
    c = _candidate(
        alpha_model=_alpha_model(
            factors=[_alpha_factor(factor_type=AlphaFactorType.VOLATILITY)]
        )
    )
    with pytest.raises(ValueError):
        _ADAPTER.to_quant_dsl(c)


def test_mean_reversion_factor_raises_value_error():
    c = _candidate(
        alpha_model=_alpha_model(
            factors=[_alpha_factor(factor_type=AlphaFactorType.MEAN_REVERSION)]
        )
    )
    with pytest.raises(ValueError):
        _ADAPTER.to_quant_dsl(c)


def test_rsi_factor_converts_successfully():
    # RSI is now executable (Phase 18B)
    c = _candidate(
        alpha_model=_alpha_model(
            factors=[_alpha_factor(factor_type=AlphaFactorType.RSI)]
        )
    )
    dsl = _ADAPTER.to_quant_dsl(c)
    assert dsl is not None
    assert dsl.factors[0].factor_type.value == "rsi"


def test_volume_surprise_factor_raises_value_error():
    c = _candidate(
        alpha_model=_alpha_model(
            factors=[_alpha_factor(factor_type=AlphaFactorType.VOLUME_SURPRISE)]
        )
    )
    with pytest.raises(ValueError):
        _ADAPTER.to_quant_dsl(c)


def test_unsupported_factor_error_mentions_factor_type():
    c = _candidate(
        alpha_model=_alpha_model(
            factors=[_alpha_factor(factor_type=AlphaFactorType.VOLATILITY)]
        )
    )
    with pytest.raises(ValueError, match="volatility"):
        _ADAPTER.to_quant_dsl(c)


def test_unsupported_factor_error_mentions_supported_types():
    # Use VOLUME_SURPRISE (still unsupported) to trigger error with supported-type list
    c = _candidate(
        alpha_model=_alpha_model(
            factors=[_alpha_factor(factor_type=AlphaFactorType.VOLUME_SURPRISE)]
        )
    )
    with pytest.raises(ValueError, match="momentum"):
        _ADAPTER.to_quant_dsl(c)


# ---------------------------------------------------------------------------
# Error cases — non-daily execution frequency
# ---------------------------------------------------------------------------


def test_weekly_frequency_raises_value_error():
    c = _candidate(execution_model=_execution_model(frequency=ExecutionFrequency.WEEKLY))
    with pytest.raises(ValueError):
        _ADAPTER.to_quant_dsl(c)


def test_monthly_frequency_raises_value_error():
    c = _candidate(execution_model=_execution_model(frequency=ExecutionFrequency.MONTHLY))
    with pytest.raises(ValueError):
        _ADAPTER.to_quant_dsl(c)


def test_event_driven_frequency_raises_value_error():
    c = _candidate(
        execution_model=_execution_model(frequency=ExecutionFrequency.EVENT_DRIVEN)
    )
    with pytest.raises(ValueError):
        _ADAPTER.to_quant_dsl(c)


def test_non_daily_error_mentions_frequency():
    c = _candidate(execution_model=_execution_model(frequency=ExecutionFrequency.WEEKLY))
    with pytest.raises(ValueError, match="weekly"):
        _ADAPTER.to_quant_dsl(c)


def test_non_daily_error_mentions_daily_as_required():
    c = _candidate(execution_model=_execution_model(frequency=ExecutionFrequency.MONTHLY))
    with pytest.raises(ValueError, match="daily"):
        _ADAPTER.to_quant_dsl(c)


# ---------------------------------------------------------------------------
# Package-level import
# ---------------------------------------------------------------------------


def test_adapter_importable_from_package():
    from src.research_candidate import ResearchCandidateToQuantDSLAdapter  # noqa: F401

    assert ResearchCandidateToQuantDSLAdapter is not None
