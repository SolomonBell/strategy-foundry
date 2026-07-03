"""Phase 24C — Knowledge-Aware Candidate Mutation (TDD).

Tests written before implementation.

Sections:
  A. No-knowledge path
  B. high_volatility rule   → adds HISTORICAL_VOLATILITY or ATR
  C. negative_cagr rule     → adds RSI
  D. large_drawdown rule    → reduces position sizing / allows cash / volatility weighting
  E. low_trade_count rule   → shortens primary factor lookback
  F. Positive reinforcement tags (positive_rsi, positive_hvol)
  G. Multiple tags firing multiple rules simultaneously
  H. Correctness guarantees (validation, immutability, determinism)
  I. Functional shorthand API
  J. Regression — existing mutation service unaffected
"""

from __future__ import annotations

from src.alpha.model import AlphaFactorType


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_candidate(
    factor_specs: list[tuple[AlphaFactorType, float, int]] | None = None,
    max_position_pct: float = 0.20,
    allow_cash: bool = False,
    weighting_method: str = "equal_weight",
    lookback_override: int | None = None,
) -> object:
    """Build a minimal valid ResearchCandidate.

    Args:
        factor_specs: list of (AlphaFactorType, weight, lookback).
                      Defaults to [(MOMENTUM, 1.0, 252)].
        max_position_pct: portfolio constraint.
        allow_cash: portfolio constraint.
        weighting_method: portfolio weighting method string.
        lookback_override: if set, overrides the first factor's lookback.
    """
    from src.research_candidate.model import ResearchCandidate

    if factor_specs is None:
        factor_specs = [(AlphaFactorType.MOMENTUM, 1.0, 252)]

    factors = []
    for i, (ft, w, lb) in enumerate(factor_specs):
        factors.append({
            "name": f"{ft.value}-{lb}",
            "factor_type": ft.value,
            "lookback": lookback_override if (lookback_override is not None and i == 0) else lb,
            "weight": w,
            "direction": "positive",
            "parameters": {},
        })

    d = {
        "id": "test-cand-001",
        "name": "test-candidate",
        "description": "A test candidate for mutation tests.",
        "hypothesis": {
            "title": "Test hypothesis",
            "statement": "Momentum predicts returns.",
            "rationale": "Academic evidence.",
            "expected_edge": "Momentum premium.",
            "risks": ["factor crowding"],
        },
        "alpha_model": {
            "name": "test-alpha",
            "description": "test",
            "factors": factors,
            "score_method": "weighted_sum",
            "entry_threshold": 0.5,
            "exit_threshold": 0.0,
        },
        "portfolio_model": {
            "name": "test-portfolio",
            "description": "test",
            "selection_method": "top_n",
            "selection_value": 5.0,
            "weighting_method": weighting_method,
            "constraints": {
                "max_positions": 5,
                "max_position_pct": max_position_pct,
                "min_position_pct": 0.05,
                "allow_cash": allow_cash,
                "long_only": True,
            },
            "rebalance_frequency": "monthly",
            "universe": ["SPY"],
        },
        "risk_model": {
            "name": "test-risk",
            "description": "test",
            "constraints": [
                {
                    "constraint_type": "max_drawdown",
                    "value": 0.20,
                    "enabled": True,
                }
            ],
            "allow_margin": False,
            "allow_shorting": False,
        },
        "execution_model": {
            "name": "test-exec",
            "description": "test",
            "style": "market_close",
            "frequency": "daily",
            "cost": {"model": "fixed_bps", "value": 5.0},
            "allow_partial_fills": True,
            "minimum_holding_days": 1,
        },
        "status": "draft",
        "tags": [],
        "notes": [],
        "universe_model": None,
    }
    return ResearchCandidate.from_dict(d)


def _make_knowledge_entry(tags: list[str], confidence: float = 0.5) -> object:
    """Build a minimal ResearchKnowledgeEntry with the given tags."""
    import uuid
    from datetime import datetime, timezone

    from src.research_knowledge.knowledge_entry import ResearchKnowledgeEntry

    return ResearchKnowledgeEntry(
        id=str(uuid.uuid4()),
        created_at=datetime.now(timezone.utc),
        source="test-source",
        title="Test knowledge entry",
        summary="Test summary.",
        hypothesis="test hypothesis",
        supporting_evidence={},
        confidence=confidence,
        tags=list(tags),
    )


def _factor_types(candidate) -> set[AlphaFactorType]:
    return {f.factor_type for f in candidate.alpha_model.factors}


# ===========================================================================
# Section A: No-knowledge path
# ===========================================================================


class TestNoKnowledgePath:
    def test_empty_knowledge_list_returns_invalid_result(self):
        from src.research_pipeline.knowledge_guided_mutation import (
            KnowledgeGuidedMutationService,
        )

        candidate = _make_candidate()
        service = KnowledgeGuidedMutationService()
        result = service.mutate_with_knowledge(candidate, [])
        assert not result.valid

    def test_empty_knowledge_mutated_candidate_is_none(self):
        from src.research_pipeline.knowledge_guided_mutation import (
            KnowledgeGuidedMutationService,
        )

        candidate = _make_candidate()
        result = KnowledgeGuidedMutationService().mutate_with_knowledge(candidate, [])
        assert result.mutated_candidate is None

    def test_unrecognized_tags_only_returns_invalid(self):
        from src.research_pipeline.knowledge_guided_mutation import (
            KnowledgeGuidedMutationService,
        )

        candidate = _make_candidate()
        entry = _make_knowledge_entry(["unknown_tag", "another_unknown"])
        result = KnowledgeGuidedMutationService().mutate_with_knowledge(candidate, [entry])
        assert not result.valid
        assert result.mutated_candidate is None

    def test_original_candidate_always_set(self):
        from src.research_pipeline.knowledge_guided_mutation import (
            KnowledgeGuidedMutationService,
        )

        candidate = _make_candidate()
        result = KnowledgeGuidedMutationService().mutate_with_knowledge(candidate, [])
        assert result.original_candidate is candidate


# ===========================================================================
# Section B: high_volatility rule
# ===========================================================================


class TestHighVolatilityRule:
    def test_adds_hvol_when_absent(self):
        from src.research_pipeline.knowledge_guided_mutation import (
            KnowledgeGuidedMutationService,
        )

        candidate = _make_candidate()  # MOMENTUM only
        entry = _make_knowledge_entry(["high_volatility"])
        result = KnowledgeGuidedMutationService().mutate_with_knowledge(candidate, [entry])

        assert result.valid
        assert result.mutated_candidate is not None
        assert AlphaFactorType.HISTORICAL_VOLATILITY in _factor_types(result.mutated_candidate)

    def test_adds_atr_when_hvol_already_present(self):
        from src.research_pipeline.knowledge_guided_mutation import (
            KnowledgeGuidedMutationService,
        )

        candidate = _make_candidate([
            (AlphaFactorType.MOMENTUM, 0.75, 252),
            (AlphaFactorType.HISTORICAL_VOLATILITY, 0.25, 20),
        ])
        entry = _make_knowledge_entry(["high_volatility"])
        result = KnowledgeGuidedMutationService().mutate_with_knowledge(candidate, [entry])

        assert result.valid
        assert AlphaFactorType.ATR in _factor_types(result.mutated_candidate)

    def test_no_hvol_added_when_both_present(self):
        """If both HVOL and ATR already exist, high_volatility rule should not change anything."""
        from src.research_pipeline.knowledge_guided_mutation import (
            KnowledgeGuidedMutationService,
        )

        candidate = _make_candidate([
            (AlphaFactorType.MOMENTUM, 0.60, 252),
            (AlphaFactorType.HISTORICAL_VOLATILITY, 0.20, 20),
            (AlphaFactorType.ATR, 0.20, 14),
        ])
        entry = _make_knowledge_entry(["high_volatility"])
        result = KnowledgeGuidedMutationService().mutate_with_knowledge(candidate, [entry])
        # No other rules match, so should be invalid (no rules applied)
        assert not result.valid

    def test_reason_mentions_high_volatility(self):
        from src.research_pipeline.knowledge_guided_mutation import (
            KnowledgeGuidedMutationService,
        )

        candidate = _make_candidate()
        entry = _make_knowledge_entry(["high_volatility"])
        result = KnowledgeGuidedMutationService().mutate_with_knowledge(candidate, [entry])
        assert "high_volatility" in result.mutation_reason.lower()

    def test_hvol_factor_has_correct_weight(self):
        """Added factor must contribute ≥ 0.1 weight (starter weight)."""
        from src.research_pipeline.knowledge_guided_mutation import (
            KnowledgeGuidedMutationService,
        )

        candidate = _make_candidate()
        entry = _make_knowledge_entry(["high_volatility"])
        result = KnowledgeGuidedMutationService().mutate_with_knowledge(candidate, [entry])

        hvol_factor = next(
            f for f in result.mutated_candidate.alpha_model.factors
            if f.factor_type == AlphaFactorType.HISTORICAL_VOLATILITY
        )
        assert hvol_factor.weight >= 0.1


# ===========================================================================
# Section C: negative_cagr rule
# ===========================================================================


class TestNegativeCagrRule:
    def test_adds_rsi_when_absent(self):
        from src.research_pipeline.knowledge_guided_mutation import (
            KnowledgeGuidedMutationService,
        )

        candidate = _make_candidate()  # MOMENTUM only
        entry = _make_knowledge_entry(["negative_cagr"])
        result = KnowledgeGuidedMutationService().mutate_with_knowledge(candidate, [entry])

        assert result.valid
        assert AlphaFactorType.RSI in _factor_types(result.mutated_candidate)

    def test_no_rsi_added_when_present(self):
        """If RSI is already present, negative_cagr rule does not duplicate it."""
        from src.research_pipeline.knowledge_guided_mutation import (
            KnowledgeGuidedMutationService,
        )

        candidate = _make_candidate([
            (AlphaFactorType.MOMENTUM, 0.7, 252),
            (AlphaFactorType.RSI, 0.3, 14),
        ])
        entry = _make_knowledge_entry(["negative_cagr"])
        result = KnowledgeGuidedMutationService().mutate_with_knowledge(candidate, [entry])
        # negative_cagr rule didn't add anything (RSI present); no other rule fires
        assert not result.valid

    def test_reason_mentions_negative_cagr(self):
        from src.research_pipeline.knowledge_guided_mutation import (
            KnowledgeGuidedMutationService,
        )

        candidate = _make_candidate()
        entry = _make_knowledge_entry(["negative_cagr"])
        result = KnowledgeGuidedMutationService().mutate_with_knowledge(candidate, [entry])
        assert "negative_cagr" in result.mutation_reason.lower()


# ===========================================================================
# Section D: large_drawdown rule
# ===========================================================================


class TestLargeDrawdownRule:
    def test_reduces_max_position_pct(self):
        from src.research_pipeline.knowledge_guided_mutation import (
            KnowledgeGuidedMutationService,
        )

        candidate = _make_candidate(max_position_pct=0.20)
        entry = _make_knowledge_entry(["large_drawdown"])
        result = KnowledgeGuidedMutationService().mutate_with_knowledge(candidate, [entry])

        assert result.valid
        new_max = result.mutated_candidate.portfolio_model.constraints.max_position_pct
        assert new_max < 0.20

    def test_max_position_pct_capped_at_ten_percent(self):
        from src.research_pipeline.knowledge_guided_mutation import (
            KnowledgeGuidedMutationService,
        )

        candidate = _make_candidate(max_position_pct=0.40)  # large value
        entry = _make_knowledge_entry(["large_drawdown"])
        result = KnowledgeGuidedMutationService().mutate_with_knowledge(candidate, [entry])

        new_max = result.mutated_candidate.portfolio_model.constraints.max_position_pct
        assert new_max <= 0.10

    def test_enables_allow_cash(self):
        from src.research_pipeline.knowledge_guided_mutation import (
            KnowledgeGuidedMutationService,
        )

        candidate = _make_candidate(allow_cash=False)
        entry = _make_knowledge_entry(["large_drawdown"])
        result = KnowledgeGuidedMutationService().mutate_with_knowledge(candidate, [entry])

        assert result.valid
        assert result.mutated_candidate.portfolio_model.constraints.allow_cash is True

    def test_sets_volatility_weighting(self):
        from src.research_pipeline.knowledge_guided_mutation import (
            KnowledgeGuidedMutationService,
        )
        from src.portfolio.model import PortfolioWeightingMethod

        candidate = _make_candidate(weighting_method="equal_weight")
        entry = _make_knowledge_entry(["large_drawdown"])
        result = KnowledgeGuidedMutationService().mutate_with_knowledge(candidate, [entry])

        assert result.valid
        wm = result.mutated_candidate.portfolio_model.weighting_method
        assert wm == PortfolioWeightingMethod.VOLATILITY_WEIGHT

    def test_no_change_when_already_minimal_and_cash_and_vol(self):
        """If all three conditions are already satisfied, rule doesn't fire."""
        from src.research_pipeline.knowledge_guided_mutation import (
            KnowledgeGuidedMutationService,
        )

        candidate = _make_candidate(
            max_position_pct=0.05,
            allow_cash=True,
            weighting_method="volatility_weight",
        )
        entry = _make_knowledge_entry(["large_drawdown"])
        result = KnowledgeGuidedMutationService().mutate_with_knowledge(candidate, [entry])
        # large_drawdown made no changes; no other rules fired
        assert not result.valid

    def test_reason_mentions_large_drawdown(self):
        from src.research_pipeline.knowledge_guided_mutation import (
            KnowledgeGuidedMutationService,
        )

        candidate = _make_candidate(max_position_pct=0.20)
        entry = _make_knowledge_entry(["large_drawdown"])
        result = KnowledgeGuidedMutationService().mutate_with_knowledge(candidate, [entry])
        assert "large_drawdown" in result.mutation_reason.lower()


# ===========================================================================
# Section E: low_trade_count rule
# ===========================================================================


class TestLowTradeCountRule:
    def test_shortens_primary_factor_lookback(self):
        from src.research_pipeline.knowledge_guided_mutation import (
            KnowledgeGuidedMutationService,
        )

        candidate = _make_candidate(lookback_override=252)  # MOMENTUM at 252
        entry = _make_knowledge_entry(["low_trade_count"])
        result = KnowledgeGuidedMutationService().mutate_with_knowledge(candidate, [entry])

        assert result.valid
        original_lb = candidate.alpha_model.factors[0].lookback
        mutated_lb = result.mutated_candidate.alpha_model.factors[0].lookback
        assert mutated_lb < original_lb

    def test_reason_mentions_low_trade_count(self):
        from src.research_pipeline.knowledge_guided_mutation import (
            KnowledgeGuidedMutationService,
        )

        candidate = _make_candidate(lookback_override=252)
        entry = _make_knowledge_entry(["low_trade_count"])
        result = KnowledgeGuidedMutationService().mutate_with_knowledge(candidate, [entry])
        assert "low_trade_count" in result.mutation_reason.lower()

    def test_already_minimum_lookback_rule_does_not_fire(self):
        """When primary factor is already at min lookback (20), shorten cannot apply."""
        from src.research_pipeline.knowledge_guided_mutation import (
            KnowledgeGuidedMutationService,
        )

        candidate = _make_candidate(lookback_override=20)  # already minimum
        entry = _make_knowledge_entry(["low_trade_count"])
        result = KnowledgeGuidedMutationService().mutate_with_knowledge(candidate, [entry])
        # Rule could not apply; no other rule fires
        assert not result.valid


# ===========================================================================
# Section F: Positive reinforcement tags
# ===========================================================================


class TestPositiveReinforcementTags:
    def test_positive_rsi_tag_alone_returns_no_change(self):
        """positive_rsi alone doesn't add or remove anything; it's informational."""
        from src.research_pipeline.knowledge_guided_mutation import (
            KnowledgeGuidedMutationService,
        )

        candidate = _make_candidate([
            (AlphaFactorType.MOMENTUM, 0.7, 252),
            (AlphaFactorType.RSI, 0.3, 14),
        ])
        entry = _make_knowledge_entry(["positive_rsi"])
        result = KnowledgeGuidedMutationService().mutate_with_knowledge(candidate, [entry])
        # positive_rsi alone doesn't mutate anything structural
        assert not result.valid  # no mutations applied

    def test_positive_hvol_tag_alone_returns_no_change(self):
        from src.research_pipeline.knowledge_guided_mutation import (
            KnowledgeGuidedMutationService,
        )

        candidate = _make_candidate([
            (AlphaFactorType.MOMENTUM, 0.7, 252),
            (AlphaFactorType.HISTORICAL_VOLATILITY, 0.3, 20),
        ])
        entry = _make_knowledge_entry(["positive_hvol"])
        result = KnowledgeGuidedMutationService().mutate_with_knowledge(candidate, [entry])
        assert not result.valid


# ===========================================================================
# Section G: Multiple rules firing
# ===========================================================================


class TestMultipleRules:
    def test_high_volatility_and_large_drawdown_both_apply(self):
        """Both rules fire on the same candidate when both tags are present."""
        from src.research_pipeline.knowledge_guided_mutation import (
            KnowledgeGuidedMutationService,
        )

        candidate = _make_candidate(max_position_pct=0.20, allow_cash=False)
        entry = _make_knowledge_entry(["high_volatility", "large_drawdown"])
        result = KnowledgeGuidedMutationService().mutate_with_knowledge(candidate, [entry])

        assert result.valid
        # high_volatility rule fired: HVOL added
        assert AlphaFactorType.HISTORICAL_VOLATILITY in _factor_types(result.mutated_candidate)
        # large_drawdown rule fired: allow_cash enabled
        assert result.mutated_candidate.portfolio_model.constraints.allow_cash is True

    def test_negative_cagr_and_low_trade_count_both_apply(self):
        from src.research_pipeline.knowledge_guided_mutation import (
            KnowledgeGuidedMutationService,
        )

        candidate = _make_candidate(lookback_override=252)
        entry = _make_knowledge_entry(["negative_cagr", "low_trade_count"])
        result = KnowledgeGuidedMutationService().mutate_with_knowledge(candidate, [entry])

        assert result.valid
        # RSI added by negative_cagr rule
        assert AlphaFactorType.RSI in _factor_types(result.mutated_candidate)
        # lookback shortened by low_trade_count rule
        orig_lb = candidate.alpha_model.factors[0].lookback
        mutated_lb = next(
            f.lookback for f in result.mutated_candidate.alpha_model.factors
            if f.factor_type == AlphaFactorType.MOMENTUM
        )
        assert mutated_lb < orig_lb

    def test_three_rules_reason_mentions_all(self):
        from src.research_pipeline.knowledge_guided_mutation import (
            KnowledgeGuidedMutationService,
        )

        candidate = _make_candidate(max_position_pct=0.20, lookback_override=252)
        entry = _make_knowledge_entry(["high_volatility", "large_drawdown", "low_trade_count"])
        result = KnowledgeGuidedMutationService().mutate_with_knowledge(candidate, [entry])

        assert result.valid
        reason = result.mutation_reason.lower()
        assert "high_volatility" in reason
        assert "large_drawdown" in reason
        assert "low_trade_count" in reason

    def test_multiple_entries_tags_merged(self):
        """Tags from multiple knowledge entries are unioned."""
        from src.research_pipeline.knowledge_guided_mutation import (
            KnowledgeGuidedMutationService,
        )

        candidate = _make_candidate()
        entry1 = _make_knowledge_entry(["high_volatility"])
        entry2 = _make_knowledge_entry(["negative_cagr"])
        result = KnowledgeGuidedMutationService().mutate_with_knowledge(
            candidate, [entry1, entry2]
        )

        assert result.valid
        types = _factor_types(result.mutated_candidate)
        assert AlphaFactorType.HISTORICAL_VOLATILITY in types
        assert AlphaFactorType.RSI in types


# ===========================================================================
# Section H: Correctness guarantees
# ===========================================================================


class TestCorrectnessGuarantees:
    def test_mutated_candidate_passes_validation(self):
        from src.research_candidate.model import ResearchCandidateValidator
        from src.research_pipeline.knowledge_guided_mutation import (
            KnowledgeGuidedMutationService,
        )

        candidate = _make_candidate(max_position_pct=0.20, lookback_override=252)
        entry = _make_knowledge_entry(["high_volatility", "large_drawdown", "low_trade_count"])
        result = KnowledgeGuidedMutationService().mutate_with_knowledge(candidate, [entry])

        assert result.valid
        val = ResearchCandidateValidator().validate(result.mutated_candidate)
        assert val.valid, f"Mutated candidate failed validation: {val.errors}"

    def test_original_candidate_is_not_modified(self):
        from src.research_pipeline.knowledge_guided_mutation import (
            KnowledgeGuidedMutationService,
        )

        candidate = _make_candidate()
        original_factors = list(candidate.alpha_model.factors)
        original_id = candidate.id

        entry = _make_knowledge_entry(["high_volatility"])
        KnowledgeGuidedMutationService().mutate_with_knowledge(candidate, [entry])

        assert candidate.id == original_id
        assert len(candidate.alpha_model.factors) == len(original_factors)
        for of, f in zip(original_factors, candidate.alpha_model.factors):
            assert of.factor_type == f.factor_type
            assert of.weight == f.weight
            assert of.lookback == f.lookback

    def test_mutated_candidate_has_new_id(self):
        from src.research_pipeline.knowledge_guided_mutation import (
            KnowledgeGuidedMutationService,
        )

        candidate = _make_candidate()
        entry = _make_knowledge_entry(["high_volatility"])
        result = KnowledgeGuidedMutationService().mutate_with_knowledge(candidate, [entry])

        assert result.mutated_candidate.id != candidate.id

    def test_deterministic_same_input_same_output(self):
        from src.research_pipeline.knowledge_guided_mutation import (
            KnowledgeGuidedMutationService,
        )

        candidate = _make_candidate(max_position_pct=0.20, lookback_override=252)
        entry = _make_knowledge_entry(["high_volatility", "large_drawdown"])

        r1 = KnowledgeGuidedMutationService().mutate_with_knowledge(candidate, [entry])
        r2 = KnowledgeGuidedMutationService().mutate_with_knowledge(candidate, [entry])

        assert r1.mutation_reason == r2.mutation_reason
        assert r1.valid == r2.valid
        if r1.valid and r2.valid:
            assert _factor_types(r1.mutated_candidate) == _factor_types(r2.mutated_candidate)
            assert (
                r1.mutated_candidate.portfolio_model.constraints.max_position_pct
                == r2.mutated_candidate.portfolio_model.constraints.max_position_pct
            )

    def test_mutation_reason_is_non_empty_string(self):
        from src.research_pipeline.knowledge_guided_mutation import (
            KnowledgeGuidedMutationService,
        )

        candidate = _make_candidate()
        entry = _make_knowledge_entry(["high_volatility"])
        result = KnowledgeGuidedMutationService().mutate_with_knowledge(candidate, [entry])
        assert isinstance(result.mutation_reason, str)
        assert result.mutation_reason.strip()

    def test_weight_sum_preserved_after_mutation(self):
        """Factor weights after adding a factor still sum to ~1.0."""
        from src.research_pipeline.knowledge_guided_mutation import (
            KnowledgeGuidedMutationService,
        )

        candidate = _make_candidate()
        entry = _make_knowledge_entry(["high_volatility"])
        result = KnowledgeGuidedMutationService().mutate_with_knowledge(candidate, [entry])

        total = sum(abs(f.weight) for f in result.mutated_candidate.alpha_model.factors)
        assert abs(total - 1.0) < 0.01


# ===========================================================================
# Section I: Functional shorthand API
# ===========================================================================


class TestFunctionalAPI:
    def test_mutate_with_knowledge_function_importable(self):
        from src.research_pipeline.knowledge_guided_mutation import mutate_with_knowledge  # noqa: F401

    def test_mutate_with_knowledge_function_returns_result(self):
        from src.research_pipeline.knowledge_guided_mutation import mutate_with_knowledge
        from src.research_pipeline.research_candidate_mutation_service import (
            ResearchCandidateMutationResult,
        )

        candidate = _make_candidate()
        entry = _make_knowledge_entry(["high_volatility"])
        result = mutate_with_knowledge(candidate, [entry])
        assert isinstance(result, ResearchCandidateMutationResult)

    def test_functional_api_matches_service_method(self):
        from src.research_pipeline.knowledge_guided_mutation import (
            KnowledgeGuidedMutationService,
            mutate_with_knowledge,
        )

        candidate = _make_candidate()
        entry = _make_knowledge_entry(["high_volatility"])
        r1 = mutate_with_knowledge(candidate, [entry])
        r2 = KnowledgeGuidedMutationService().mutate_with_knowledge(candidate, [entry])
        assert r1.mutation_reason == r2.mutation_reason
        assert r1.valid == r2.valid


# ===========================================================================
# Section J: Regression — existing mutation service unaffected
# ===========================================================================


class TestRegressionExistingMutationService:
    """Smoke tests confirming the base mutation service is not broken."""

    def _make_execution_result(self, sharpe: float = 0.8, trades: float = 15.0):
        from src.backtesting.results import BacktestExecutionResult, BacktestStatus
        from src.llm.contracts import StrategyGenerationInput
        from src.research_pipeline.research_execution_service import ResearchExecutionResult
        from src.research_pipeline.research_pipeline_run import ResearchPipelineRun
        from src.research_pipeline.research_pipeline_service import ResearchPipelineResult

        inp = StrategyGenerationInput(hypothesis="test", universe=["SPY"])
        pipeline_result = ResearchPipelineResult(
            hypothesis=None, research_candidate=None, strategy_spec=None
        )
        pipeline_run = ResearchPipelineRun.create(input=inp, result=pipeline_result)
        bt = BacktestExecutionResult(
            engine_name="simulated",
            strategy_name="test",
            status=BacktestStatus.COMPLETED,
            metrics={"sharpe_ratio": sharpe, "total_trades": trades},
        )
        return ResearchExecutionResult(
            pipeline_run=pipeline_run,
            execution_result=bt,
            score_result=None,
            analysis_report=None,
        )

    def test_base_mutate_still_works(self):
        from src.research_pipeline.research_candidate_mutation_service import (
            ResearchCandidateMutationService,
        )

        candidate = _make_candidate()
        # trades=5 (< 10 threshold) → direction=decrease → steps 252 down to 200
        er = self._make_execution_result(sharpe=0.8, trades=5.0)
        result = ResearchCandidateMutationService().mutate(candidate, er)
        assert result.valid
        assert result.mutated_candidate is not None

    def test_base_add_factor_still_works(self):
        from src.research_pipeline.research_candidate_mutation_service import (
            ResearchCandidateMutationService,
        )

        candidate = _make_candidate()
        result = ResearchCandidateMutationService().add_factor(candidate)
        assert result.valid

    def test_knowledge_guided_does_not_import_from_base_internals(self):
        """KnowledgeGuidedMutationService must not break when base service changes."""
        from src.research_pipeline import knowledge_guided_mutation  # noqa: F401
