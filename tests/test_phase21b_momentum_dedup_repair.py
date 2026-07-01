"""Phase 21B — momentum-family deduplication repair in ResearchCandidateRepairService.

Tests:
  A. Single momentum-family factor — no dedup triggered.
  B. Two MOMENTUM factors — deduped to one (highest weight kept).
  C. MOMENTUM + RETURN_LOOKBACK — deduped to one.
  D. Three momentum-family factors — deduped to one.
  E. Highest-weight factor kept correctly.
  F. Non-momentum factors preserved when dedup fires.
  G. Oscillator composite candidates not deduped (already valid via oscillator path).
  H. Warning content and presence.
  I. Weight renormalization after dedup.
  J. Executability passes after repair (structural, no LLM/network calls).
"""

from __future__ import annotations

import uuid

import pytest

from src.alpha.model import AlphaFactor, AlphaFactorType, AlphaModel
from src.portfolio.model import (
    PortfolioConstraints,
    PortfolioModel,
    PortfolioSelectionMethod,
    PortfolioWeightingMethod,
)
from src.research_candidate.model import ResearchCandidate, ResearchHypothesis
from src.research_candidate.repair import ResearchCandidateRepairService


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _mf(name: str, weight: float, lookback: int = 252) -> AlphaFactor:
    return AlphaFactor(
        name=name,
        factor_type=AlphaFactorType.MOMENTUM,
        lookback=lookback,
        weight=weight,
        direction="positive",
    )


def _rl(name: str, weight: float, lookback: int = 252) -> AlphaFactor:
    return AlphaFactor(
        name=name,
        factor_type=AlphaFactorType.RETURN_LOOKBACK,
        lookback=lookback,
        weight=weight,
        direction="positive",
    )


def _rsi(name: str, weight: float) -> AlphaFactor:
    return AlphaFactor(
        name=name,
        factor_type=AlphaFactorType.RSI,
        lookback=14,
        weight=weight,
        direction="positive",
    )


def _hvol(name: str, weight: float) -> AlphaFactor:
    return AlphaFactor(
        name=name,
        factor_type=AlphaFactorType.HISTORICAL_VOLATILITY,
        lookback=21,
        weight=weight,
        direction="positive",
    )


def _atr(name: str, weight: float) -> AlphaFactor:
    return AlphaFactor(
        name=name,
        factor_type=AlphaFactorType.ATR,
        lookback=14,
        weight=weight,
        direction="positive",
    )


def _sma(name: str, weight: float, lookback: int = 50) -> AlphaFactor:
    return AlphaFactor(
        name=name,
        factor_type=AlphaFactorType.SMA_DISTANCE,
        lookback=lookback,
        weight=weight,
        direction="positive",
    )


def _make_candidate_with_factors(
    factors: list[AlphaFactor],
    min_position_pct: float = 0.02,
    max_position_pct: float = 0.10,
) -> ResearchCandidate:
    from src.execution.model import (
        ExecutionCost,
        ExecutionCostModel,
        ExecutionModel,
        ExecutionStyle,
    )
    from src.risk.model import RiskConstraint, RiskConstraintType, RiskModel

    alpha_model = AlphaModel(
        name="test-alpha",
        description="Test alpha model.",
        factors=factors,
        score_method="weighted_sum",
        entry_threshold=0.5,
        exit_threshold=0.0,
    )

    constraints = PortfolioConstraints(
        max_positions=1,
        max_position_pct=max_position_pct,
        min_position_pct=min_position_pct,
        allow_cash=True,
        long_only=True,
    )

    portfolio_model = PortfolioModel(
        name="test-portfolio",
        description="Test portfolio model.",
        selection_method=PortfolioSelectionMethod.TOP_N,
        selection_value=1,
        weighting_method=PortfolioWeightingMethod.EQUAL_WEIGHT,
        constraints=constraints,
        rebalance_frequency="monthly",
    )

    risk_model = RiskModel(
        name="basic-risk",
        description="20% max drawdown.",
        constraints=[
            RiskConstraint(
                constraint_type=RiskConstraintType.MAX_DRAWDOWN,
                value=0.20,
                enabled=True,
            )
        ],
        allow_margin=False,
        allow_shorting=False,
    )

    execution_model = ExecutionModel(
        name="daily-close",
        description="Daily market close.",
        style=ExecutionStyle.MARKET_CLOSE,
        frequency="daily",
        cost=ExecutionCost(model=ExecutionCostModel.FIXED_BPS, value=5.0),
        allow_partial_fills=True,
        minimum_holding_days=1,
    )

    return ResearchCandidate(
        id=str(uuid.uuid4()),
        name="dedup-test-v1",
        description="Momentum dedup test candidate.",
        status="draft",
        tags=[],
        notes=[],
        hypothesis=ResearchHypothesis(
            title="Momentum",
            statement="Past winners outperform.",
            rationale="Academic.",
            expected_edge="Momentum premium.",
            risks=[],
        ),
        alpha_model=alpha_model,
        portfolio_model=portfolio_model,
        risk_model=risk_model,
        execution_model=execution_model,
    )


# ---------------------------------------------------------------------------
# Section A: Single momentum-family factor — no dedup
# ---------------------------------------------------------------------------


class TestSingleMomentumFamilyFactor:
    def test_single_momentum_factor_count_unchanged(self):
        candidate = _make_candidate_with_factors([_mf("mom_252", 1.0)])
        result = ResearchCandidateRepairService().repair(candidate)
        assert len(result.candidate.alpha_model.factors) == 1

    def test_single_return_lookback_factor_count_unchanged(self):
        candidate = _make_candidate_with_factors([_rl("ret_252", 1.0)])
        result = ResearchCandidateRepairService().repair(candidate)
        assert len(result.candidate.alpha_model.factors) == 1

    def test_single_momentum_produces_no_dedup_warning(self):
        candidate = _make_candidate_with_factors([_mf("mom_252", 1.0)])
        result = ResearchCandidateRepairService().repair(candidate)
        assert not any("removed extra momentum" in w.lower() for w in result.warnings)

    def test_single_momentum_no_warnings_at_all(self):
        candidate = _make_candidate_with_factors([_mf("mom_252", 1.0)])
        result = ResearchCandidateRepairService().repair(candidate)
        assert result.warnings == []


# ---------------------------------------------------------------------------
# Section B: Two MOMENTUM factors → deduped to one
# ---------------------------------------------------------------------------


class TestTwoMomentumFactors:
    def test_two_momentum_factors_reduced_to_one(self):
        candidate = _make_candidate_with_factors([
            _mf("mom_252", 0.3),
            _mf("mom_126", 0.7, lookback=126),
        ])
        result = ResearchCandidateRepairService().repair(candidate)
        assert len(result.candidate.alpha_model.factors) == 1

    def test_dedup_warning_added_for_two_momentum(self):
        candidate = _make_candidate_with_factors([
            _mf("mom_252", 0.3),
            _mf("mom_126", 0.7, lookback=126),
        ])
        result = ResearchCandidateRepairService().repair(candidate)
        assert any("removed extra momentum" in w.lower() for w in result.warnings)

    def test_repaired_is_true_after_dedup(self):
        candidate = _make_candidate_with_factors([
            _mf("mom_252", 0.3),
            _mf("mom_126", 0.7, lookback=126),
        ])
        result = ResearchCandidateRepairService().repair(candidate)
        assert result.repaired

    def test_result_candidate_is_same_object(self):
        candidate = _make_candidate_with_factors([
            _mf("mom_252", 0.3),
            _mf("mom_126", 0.7, lookback=126),
        ])
        result = ResearchCandidateRepairService().repair(candidate)
        assert result.candidate is candidate


# ---------------------------------------------------------------------------
# Section C: MOMENTUM + RETURN_LOOKBACK → deduped to one
# ---------------------------------------------------------------------------


class TestMomentumAndReturnLookback:
    def test_momentum_and_return_lookback_reduced_to_one(self):
        candidate = _make_candidate_with_factors([
            _mf("mom", 0.4),
            _rl("ret", 0.6),
        ])
        result = ResearchCandidateRepairService().repair(candidate)
        assert len(result.candidate.alpha_model.factors) == 1

    def test_highest_weight_kept_across_family_types(self):
        mom = _mf("mom", 0.4)
        ret = _rl("ret", 0.6)
        candidate = _make_candidate_with_factors([mom, ret])
        result = ResearchCandidateRepairService().repair(candidate)
        surviving = result.candidate.alpha_model.factors[0]
        assert surviving.factor_type == AlphaFactorType.RETURN_LOOKBACK

    def test_return_lookback_name_kept_when_higher_weight(self):
        candidate = _make_candidate_with_factors([
            _mf("slow_mom", 0.3),
            _rl("fast_ret", 0.7),
        ])
        result = ResearchCandidateRepairService().repair(candidate)
        assert result.candidate.alpha_model.factors[0].name == "fast_ret"


# ---------------------------------------------------------------------------
# Section D: Three momentum-family factors → deduped to one
# ---------------------------------------------------------------------------


class TestThreeMomentumFamilyFactors:
    def test_three_factors_reduced_to_one(self):
        candidate = _make_candidate_with_factors([
            _mf("mom_252", 0.2),
            _mf("mom_126", 0.5, lookback=126),
            _rl("ret_63", 0.3, lookback=63),
        ])
        result = ResearchCandidateRepairService().repair(candidate)
        assert len(result.candidate.alpha_model.factors) == 1

    def test_three_factors_highest_weight_kept(self):
        mom_a = _mf("mom_252", 0.2)
        mom_b = _mf("mom_126", 0.5, lookback=126)
        ret = _rl("ret_63", 0.3, lookback=63)
        candidate = _make_candidate_with_factors([mom_a, mom_b, ret])
        result = ResearchCandidateRepairService().repair(candidate)
        assert result.candidate.alpha_model.factors[0].name == "mom_126"


# ---------------------------------------------------------------------------
# Section E: Highest-weight factor kept correctly
# ---------------------------------------------------------------------------


class TestHighestWeightKept:
    def test_first_factor_kept_when_highest_weight(self):
        f1 = _mf("mom_a", 0.7)
        f2 = _mf("mom_b", 0.3, lookback=126)
        candidate = _make_candidate_with_factors([f1, f2])
        result = ResearchCandidateRepairService().repair(candidate)
        assert result.candidate.alpha_model.factors[0].name == "mom_a"

    def test_second_factor_kept_when_highest_weight(self):
        f1 = _mf("mom_a", 0.3)
        f2 = _mf("mom_b", 0.7, lookback=126)
        candidate = _make_candidate_with_factors([f1, f2])
        result = ResearchCandidateRepairService().repair(candidate)
        assert result.candidate.alpha_model.factors[0].name == "mom_b"

    def test_highest_abs_weight_determines_winner(self):
        """abs() of weight is used for comparison, so the numerically larger wins."""
        f1 = _mf("big_weight", 0.8)
        f2 = _mf("small_weight", 0.2, lookback=126)
        candidate = _make_candidate_with_factors([f1, f2])
        result = ResearchCandidateRepairService().repair(candidate)
        assert result.candidate.alpha_model.factors[0].name == "big_weight"


# ---------------------------------------------------------------------------
# Section F: Non-momentum factors preserved
# ---------------------------------------------------------------------------


class TestNonMomentumFactorsPreserved:
    def test_sma_distance_preserved_when_dedup_fires(self):
        sma = _sma("sma_50", 0.3)
        mom_a = _mf("mom_252", 0.5)
        mom_b = _mf("mom_126", 0.2, lookback=126)
        candidate = _make_candidate_with_factors([sma, mom_a, mom_b])
        result = ResearchCandidateRepairService().repair(candidate)
        types = [f.factor_type for f in result.candidate.alpha_model.factors]
        assert AlphaFactorType.SMA_DISTANCE in types

    def test_only_lower_weight_momentum_removed(self):
        """SMA + high-weight MOMENTUM remain; lower-weight MOMENTUM is removed."""
        sma = _sma("sma_50", 0.3)
        mom_a = _mf("mom_252", 0.5)
        mom_b = _mf("mom_126", 0.2, lookback=126)
        candidate = _make_candidate_with_factors([sma, mom_a, mom_b])
        result = ResearchCandidateRepairService().repair(candidate)
        assert len(result.candidate.alpha_model.factors) == 2


# ---------------------------------------------------------------------------
# Section G: Oscillator composite candidates not deduped
# ---------------------------------------------------------------------------


class TestOscillatorCompositeNotDeduped:
    def test_two_momentum_with_rsi_not_deduped(self):
        """RSI = oscillator; oscillator composite path allows multiple momentum signals."""
        candidate = _make_candidate_with_factors([
            _rsi("rsi_14", 0.4),
            _mf("mom_252", 0.4),
            _mf("mom_126", 0.2, lookback=126),
        ])
        result = ResearchCandidateRepairService().repair(candidate)
        assert len(result.candidate.alpha_model.factors) == 3

    def test_two_momentum_with_hvol_not_deduped(self):
        """HISTORICAL_VOLATILITY = oscillator; no dedup needed."""
        candidate = _make_candidate_with_factors([
            _hvol("hvol_21", 0.4),
            _mf("mom_252", 0.4),
            _mf("mom_126", 0.2, lookback=126),
        ])
        result = ResearchCandidateRepairService().repair(candidate)
        assert len(result.candidate.alpha_model.factors) == 3

    def test_two_momentum_with_atr_not_deduped(self):
        """ATR = oscillator; no dedup needed."""
        candidate = _make_candidate_with_factors([
            _atr("atr_14", 0.4),
            _mf("mom_252", 0.4),
            _mf("mom_126", 0.2, lookback=126),
        ])
        result = ResearchCandidateRepairService().repair(candidate)
        assert len(result.candidate.alpha_model.factors) == 3

    def test_no_dedup_warning_when_oscillators_present(self):
        candidate = _make_candidate_with_factors([
            _rsi("rsi_14", 0.4),
            _mf("mom_252", 0.4),
            _mf("mom_126", 0.2, lookback=126),
        ])
        result = ResearchCandidateRepairService().repair(candidate)
        assert not any("removed extra momentum" in w.lower() for w in result.warnings)


# ---------------------------------------------------------------------------
# Section H: Warning content and presence
# ---------------------------------------------------------------------------


class TestDeduplicationWarnings:
    def test_warning_mentions_removed_factor_name(self):
        candidate = _make_candidate_with_factors([
            _mf("slow_momentum", 0.3),
            _mf("fast_momentum", 0.7, lookback=126),
        ])
        result = ResearchCandidateRepairService().repair(candidate)
        warning_text = " ".join(result.warnings)
        assert "slow_momentum" in warning_text

    def test_warning_mentions_kept_factor_name(self):
        candidate = _make_candidate_with_factors([
            _mf("slow_momentum", 0.3),
            _mf("fast_momentum", 0.7, lookback=126),
        ])
        result = ResearchCandidateRepairService().repair(candidate)
        warning_text = " ".join(result.warnings)
        assert "fast_momentum" in warning_text

    def test_no_dedup_warning_for_non_momentum_candidate(self):
        candidate = _make_candidate_with_factors([_hvol("hvol", 1.0)])
        result = ResearchCandidateRepairService().repair(candidate)
        assert not any("removed extra momentum" in w.lower() for w in result.warnings)

    def test_dedup_warning_combined_with_normalization_warning(self):
        """After dedup, surviving factor weight < 1.0, so normalization also fires."""
        candidate = _make_candidate_with_factors([
            _mf("mom_a", 0.4),
            _mf("mom_b", 0.5, lookback=126),
        ])
        result = ResearchCandidateRepairService().repair(candidate)
        has_dedup = any("removed extra momentum" in w.lower() for w in result.warnings)
        has_norm = any("normaliz" in w.lower() for w in result.warnings)
        assert has_dedup and has_norm


# ---------------------------------------------------------------------------
# Section I: Weight renormalization after dedup
# ---------------------------------------------------------------------------


class TestRenormalizationAfterDedup:
    def test_weight_normalized_to_one_after_dedup(self):
        candidate = _make_candidate_with_factors([
            _mf("mom_252", 0.7),
            _mf("mom_126", 0.3, lookback=126),
        ])
        result = ResearchCandidateRepairService().repair(candidate)
        total = sum(f.weight for f in result.candidate.alpha_model.factors)
        assert total == pytest.approx(1.0)

    def test_sole_remaining_factor_weight_equals_one(self):
        candidate = _make_candidate_with_factors([
            _mf("mom_252", 0.7),
            _mf("mom_126", 0.3, lookback=126),
        ])
        result = ResearchCandidateRepairService().repair(candidate)
        assert result.candidate.alpha_model.factors[0].weight == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Section J: Executability passes after repair (no LLM / network calls)
# ---------------------------------------------------------------------------


class TestExecutabilityAfterRepair:
    def test_candidate_passes_executability_after_dedup(self):
        """2-MOMENTUM → repair → StrategySpec → executability passes.

        No LLM or network calls; all computation is in-memory.
        """
        from src.research_candidate.adapter import ResearchCandidateToStrategySpecAdapter
        from src.strategy.executability_validator import StrategyExecutabilityValidator

        f1 = _mf("mom_252", 0.7)
        f2 = _mf("mom_126", 0.3, lookback=126)
        candidate = _make_candidate_with_factors([f1, f2])

        repair_result = ResearchCandidateRepairService().repair(candidate)
        repaired = repair_result.candidate

        spec = ResearchCandidateToStrategySpecAdapter().to_strategy_spec(repaired)

        ev = StrategyExecutabilityValidator().validate(spec)
        assert ev.executable, f"Expected executable after dedup; errors: {ev.errors}"
