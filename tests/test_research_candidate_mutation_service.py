"""Tests for ResearchCandidateMutationService and ResearchCandidateMutationResult — Phase 14F.

TDD: these tests are written before the implementation.

Coverage:
  - ResearchCandidateMutationResult: fields, valid property, to_dict, from_dict.
  - Mutation of momentum, return_lookback, and sma_distance factors.
  - Mutation direction: decrease on too-few-trades, increase otherwise.
  - Specific lookback step-table mappings (e.g. 100→126, 252→200).
  - Original candidate is not mutated.
  - Mutated candidate differs from original and has a new id.
  - Deterministic: same inputs produce same lookback and reason.
  - Validation failure: structured errors returned, no mutated candidate.
  - Injected validator is honoured.
  - Warnings from validator propagate into result.
  - Non-mutable factor types left unchanged.
  - No network calls.
"""

from __future__ import annotations

import socket

from src.alpha.model import AlphaFactorType
from src.backtesting.results import BacktestExecutionResult, BacktestStatus
from src.llm.contracts import HypothesisPromptOutput, StrategyGenerationInput
from src.research_candidate.model import (
    ResearchCandidate,
    ResearchCandidateValidationResult,
)
from src.research_pipeline.research_execution_service import ResearchExecutionResult
from src.research_pipeline.research_pipeline_run import ResearchPipelineRun
from src.research_pipeline.research_pipeline_service import ResearchPipelineResult


# ---------------------------------------------------------------------------
# Candidate fixtures (constructed via from_dict to avoid importing sub-models)
# ---------------------------------------------------------------------------

_HYP = HypothesisPromptOutput(
    hypothesis="Momentum persists over multi-month windows.",
    rationale="Jegadeesh and Titman (1993).",
    expected_edge="Systematic momentum premium.",
    risks=["factor crowding"],
)

_INPUT = StrategyGenerationInput(
    hypothesis="Momentum persists over multi-month windows.",
    universe=["SPY"],
)


def _base_candidate_dict(*, factor_type: str = "momentum", lookback: int = 100) -> dict:
    return {
        "id": "test-mutation-cand-001",
        "name": "mutation-test-strategy",
        "description": "Candidate used in mutation service tests.",
        "status": "draft",
        "tags": [],
        "notes": [],
        "hypothesis": {
            "title": "Momentum Persistence",
            "statement": "Past winners continue to outperform over medium horizons.",
            "rationale": "Well-documented in academic literature.",
            "expected_edge": "Systematic momentum premium.",
            "risks": [],
        },
        "alpha_model": {
            "name": "single-factor-alpha",
            "description": f"Single {factor_type} factor.",
            "factors": [
                {
                    "name": f"{lookback}d-{factor_type}",
                    "factor_type": factor_type,
                    "lookback": lookback,
                    "weight": 1.0,
                    "direction": "positive",
                }
            ],
            "score_method": "weighted_sum",
            "entry_threshold": 0.5,
            "exit_threshold": 0.0,
        },
        "portfolio_model": {
            "name": "top-20-equal-weight",
            "description": "Top 20 equal weight.",
            "selection_method": "top_n",
            "selection_value": 20,
            "weighting_method": "equal_weight",
            "constraints": {
                "max_positions": 20,
                "max_position_pct": 0.10,
                "min_position_pct": 0.02,
                "allow_cash": True,
                "long_only": True,
            },
            "rebalance_frequency": "monthly",
        },
        "risk_model": {
            "name": "basic-risk",
            "description": "20% max drawdown.",
            "constraints": [
                {"constraint_type": "max_drawdown", "value": 0.20, "enabled": True}
            ],
            "allow_margin": False,
            "allow_shorting": False,
        },
        "execution_model": {
            "name": "daily-close",
            "description": "Daily market close.",
            "style": "market_close",
            "frequency": "daily",
            "cost": {"model": "fixed_bps", "value": 5.0},
            "allow_partial_fills": True,
            "minimum_holding_days": 1,
        },
    }


def _make_candidate(
    *,
    factor_type: str = "momentum",
    lookback: int = 100,
) -> ResearchCandidate:
    return ResearchCandidate.from_dict(_base_candidate_dict(factor_type=factor_type, lookback=lookback))


def _make_multi_factor_candidate(
    factors: list[dict],
) -> ResearchCandidate:
    d = _base_candidate_dict()
    d["alpha_model"]["factors"] = factors
    return ResearchCandidate.from_dict(d)


def _valid_pipeline_result() -> ResearchPipelineResult:
    return ResearchPipelineResult(
        hypothesis=_HYP,
        research_candidate=None,
        strategy_spec=None,
        errors=[],
        warnings=[],
    )


def _make_pipeline_run() -> ResearchPipelineRun:
    return ResearchPipelineRun.create(input=_INPUT, result=_valid_pipeline_result())


def _make_execution_result(
    *,
    total_trades: float = 50.0,
    sharpe: float = 0.9,
    cagr: float = 8.0,
    max_drawdown: float = 12.0,
    backtest_none: bool = False,
) -> ResearchExecutionResult:
    bt = None if backtest_none else BacktestExecutionResult(
        engine_name="mock-engine",
        strategy_name="mutation-test-strategy",
        status=BacktestStatus.COMPLETED,
        metrics={
            "total_trades": total_trades,
            "cagr_pct": cagr,
            "sharpe_ratio": sharpe,
            "max_drawdown_pct": max_drawdown,
        },
        warnings=[],
        errors=[],
    )
    return ResearchExecutionResult(
        pipeline_run=_make_pipeline_run(),
        execution_result=bt,
        score_result=None,
        analysis_report=None,
        errors=[],
        warnings=[],
    )


# ---------------------------------------------------------------------------
# Fake validator for injection tests
# ---------------------------------------------------------------------------


class _AlwaysFailValidator:
    def validate(self, candidate: ResearchCandidate) -> ResearchCandidateValidationResult:
        return ResearchCandidateValidationResult(
            valid=False,
            errors=["injected validation failure"],
            warnings=[],
        )


class _AlwaysWarnValidator:
    def validate(self, candidate: ResearchCandidate) -> ResearchCandidateValidationResult:
        return ResearchCandidateValidationResult(
            valid=True,
            errors=[],
            warnings=["injected warning from validator"],
        )


class _TrackingValidator:
    def __init__(self) -> None:
        self.call_count = 0
        self.received_candidate: ResearchCandidate | None = None

    def validate(self, candidate: ResearchCandidate) -> ResearchCandidateValidationResult:
        self.call_count += 1
        self.received_candidate = candidate
        return ResearchCandidateValidationResult(valid=True, errors=[], warnings=[])


# ---------------------------------------------------------------------------
# ResearchCandidateMutationResult — data class
# ---------------------------------------------------------------------------


def test_mutation_result_has_valid_property() -> None:
    from src.research_pipeline.research_candidate_mutation_service import (
        ResearchCandidateMutationResult,
    )

    candidate = _make_candidate()
    result = ResearchCandidateMutationResult(
        original_candidate=candidate,
        mutated_candidate=None,
        mutation_reason="test",
    )
    assert hasattr(result, "valid")


def test_mutation_result_valid_when_no_errors() -> None:
    from src.research_pipeline.research_candidate_mutation_service import (
        ResearchCandidateMutationResult,
    )

    candidate = _make_candidate()
    result = ResearchCandidateMutationResult(
        original_candidate=candidate,
        mutated_candidate=candidate,
        mutation_reason="test",
        errors=[],
    )
    assert result.valid is True


def test_mutation_result_invalid_when_errors() -> None:
    from src.research_pipeline.research_candidate_mutation_service import (
        ResearchCandidateMutationResult,
    )

    candidate = _make_candidate()
    result = ResearchCandidateMutationResult(
        original_candidate=candidate,
        mutated_candidate=None,
        mutation_reason="test",
        errors=["something failed"],
    )
    assert result.valid is False


def test_mutation_result_to_dict_has_required_keys() -> None:
    from src.research_pipeline.research_candidate_mutation_service import (
        ResearchCandidateMutationResult,
    )

    candidate = _make_candidate()
    result = ResearchCandidateMutationResult(
        original_candidate=candidate,
        mutated_candidate=candidate,
        mutation_reason="test reason",
        errors=[],
        warnings=["w1"],
    )
    d = result.to_dict()
    assert "original_candidate" in d
    assert "mutated_candidate" in d
    assert "mutation_reason" in d
    assert "warnings" in d
    assert "errors" in d


def test_mutation_result_to_dict_null_mutated_is_none() -> None:
    from src.research_pipeline.research_candidate_mutation_service import (
        ResearchCandidateMutationResult,
    )

    candidate = _make_candidate()
    result = ResearchCandidateMutationResult(
        original_candidate=candidate,
        mutated_candidate=None,
        mutation_reason="test",
        errors=["err"],
    )
    assert result.to_dict()["mutated_candidate"] is None


def test_mutation_result_from_dict_round_trip() -> None:
    from src.research_pipeline.research_candidate_mutation_service import (
        ResearchCandidateMutationResult,
    )

    candidate = _make_candidate()
    mutated = _make_candidate(lookback=126)
    result = ResearchCandidateMutationResult(
        original_candidate=candidate,
        mutated_candidate=mutated,
        mutation_reason="test round-trip",
        errors=[],
        warnings=["w1"],
    )
    restored = ResearchCandidateMutationResult.from_dict(result.to_dict())
    assert restored.mutation_reason == result.mutation_reason
    assert restored.valid is True
    assert restored.warnings == ["w1"]


def test_mutation_result_from_dict_null_mutated_stays_none() -> None:
    from src.research_pipeline.research_candidate_mutation_service import (
        ResearchCandidateMutationResult,
    )

    candidate = _make_candidate()
    result = ResearchCandidateMutationResult(
        original_candidate=candidate,
        mutated_candidate=None,
        mutation_reason="failed",
        errors=["reason"],
    )
    restored = ResearchCandidateMutationResult.from_dict(result.to_dict())
    assert restored.mutated_candidate is None


def test_mutation_result_from_dict_preserves_errors() -> None:
    from src.research_pipeline.research_candidate_mutation_service import (
        ResearchCandidateMutationResult,
    )

    candidate = _make_candidate()
    result = ResearchCandidateMutationResult(
        original_candidate=candidate,
        mutated_candidate=None,
        mutation_reason="failed",
        errors=["err1", "err2"],
    )
    restored = ResearchCandidateMutationResult.from_dict(result.to_dict())
    assert restored.errors == ["err1", "err2"]


# ---------------------------------------------------------------------------
# Mutation direction: decrease on too-few-trades
# ---------------------------------------------------------------------------


def test_few_trades_decreases_lookback() -> None:
    from src.research_pipeline.research_candidate_mutation_service import (
        ResearchCandidateMutationService,
    )

    candidate = _make_candidate(lookback=252)
    execution_result = _make_execution_result(total_trades=3.0)
    svc = ResearchCandidateMutationService()
    result = svc.mutate(candidate, execution_result)
    assert result.valid
    assert result.mutated_candidate.alpha_model.factors[0].lookback < 252


def test_few_trades_result_reason_mentions_trades() -> None:
    from src.research_pipeline.research_candidate_mutation_service import (
        ResearchCandidateMutationService,
    )

    candidate = _make_candidate(lookback=252)
    execution_result = _make_execution_result(total_trades=3.0)
    svc = ResearchCandidateMutationService()
    result = svc.mutate(candidate, execution_result)
    assert "trade" in result.mutation_reason.lower()


def test_many_trades_increases_lookback() -> None:
    from src.research_pipeline.research_candidate_mutation_service import (
        ResearchCandidateMutationService,
    )

    candidate = _make_candidate(lookback=100)
    execution_result = _make_execution_result(total_trades=50.0)
    svc = ResearchCandidateMutationService()
    result = svc.mutate(candidate, execution_result)
    assert result.valid
    assert result.mutated_candidate.alpha_model.factors[0].lookback > 100


# ---------------------------------------------------------------------------
# Specific lookback step-table mappings
# ---------------------------------------------------------------------------


def test_lookback_252_decrease_gives_200() -> None:
    from src.research_pipeline.research_candidate_mutation_service import (
        ResearchCandidateMutationService,
    )

    candidate = _make_candidate(lookback=252)
    execution_result = _make_execution_result(total_trades=3.0)  # few → decrease
    result = ResearchCandidateMutationService().mutate(candidate, execution_result)
    assert result.valid
    assert result.mutated_candidate.alpha_model.factors[0].lookback == 200


def test_lookback_200_decrease_gives_150() -> None:
    from src.research_pipeline.research_candidate_mutation_service import (
        ResearchCandidateMutationService,
    )

    candidate = _make_candidate(lookback=200)
    execution_result = _make_execution_result(total_trades=3.0)
    result = ResearchCandidateMutationService().mutate(candidate, execution_result)
    assert result.valid
    assert result.mutated_candidate.alpha_model.factors[0].lookback == 150


def test_lookback_100_increase_gives_126() -> None:
    from src.research_pipeline.research_candidate_mutation_service import (
        ResearchCandidateMutationService,
    )

    candidate = _make_candidate(lookback=100)
    execution_result = _make_execution_result(total_trades=50.0)  # many → increase
    result = ResearchCandidateMutationService().mutate(candidate, execution_result)
    assert result.valid
    assert result.mutated_candidate.alpha_model.factors[0].lookback == 126


def test_lookback_50_increase_gives_63() -> None:
    from src.research_pipeline.research_candidate_mutation_service import (
        ResearchCandidateMutationService,
    )

    candidate = _make_candidate(lookback=50)
    execution_result = _make_execution_result(total_trades=50.0)
    result = ResearchCandidateMutationService().mutate(candidate, execution_result)
    assert result.valid
    assert result.mutated_candidate.alpha_model.factors[0].lookback == 63


def test_lookback_20_increase_gives_30() -> None:
    from src.research_pipeline.research_candidate_mutation_service import (
        ResearchCandidateMutationService,
    )

    candidate = _make_candidate(lookback=20)
    execution_result = _make_execution_result(total_trades=50.0)
    result = ResearchCandidateMutationService().mutate(candidate, execution_result)
    assert result.valid
    assert result.mutated_candidate.alpha_model.factors[0].lookback == 30


# ---------------------------------------------------------------------------
# Mutation of momentum, return_lookback, and sma_distance factors
# ---------------------------------------------------------------------------


def test_momentum_factor_mutated() -> None:
    from src.research_pipeline.research_candidate_mutation_service import (
        ResearchCandidateMutationService,
    )

    candidate = _make_candidate(factor_type="momentum", lookback=100)
    execution_result = _make_execution_result(total_trades=50.0)
    result = ResearchCandidateMutationService().mutate(candidate, execution_result)
    assert result.valid
    assert result.mutated_candidate is not None


def test_return_lookback_factor_mutated() -> None:
    from src.research_pipeline.research_candidate_mutation_service import (
        ResearchCandidateMutationService,
    )

    candidate = _make_candidate(factor_type="return_lookback", lookback=100)
    execution_result = _make_execution_result(total_trades=50.0)
    result = ResearchCandidateMutationService().mutate(candidate, execution_result)
    assert result.valid
    assert result.mutated_candidate.alpha_model.factors[0].lookback == 126


def test_sma_distance_factor_mutated() -> None:
    from src.research_pipeline.research_candidate_mutation_service import (
        ResearchCandidateMutationService,
    )

    candidate = _make_candidate(factor_type="sma_distance", lookback=100)
    execution_result = _make_execution_result(total_trades=50.0)
    result = ResearchCandidateMutationService().mutate(candidate, execution_result)
    assert result.valid
    assert result.mutated_candidate.alpha_model.factors[0].lookback == 126


def test_non_mutable_factor_type_not_mutated() -> None:
    from src.research_pipeline.research_candidate_mutation_service import (
        ResearchCandidateMutationService,
    )

    # volatility is not in the mutable set
    candidate = _make_candidate(factor_type="volatility", lookback=100)
    execution_result = _make_execution_result(total_trades=50.0)
    svc = ResearchCandidateMutationService()
    result = svc.mutate(candidate, execution_result)
    # Should fail: no mutable factors
    assert not result.valid
    assert result.mutated_candidate is None


def test_multi_factor_only_mutable_types_changed() -> None:
    from src.research_pipeline.research_candidate_mutation_service import (
        ResearchCandidateMutationService,
    )

    candidate = _make_multi_factor_candidate([
        {
            "name": "momentum-100",
            "factor_type": "momentum",
            "lookback": 100,
            "weight": 0.5,
            "direction": "positive",
        },
        {
            "name": "volatility-20",
            "factor_type": "volatility",
            "lookback": 20,
            "weight": 0.5,
            "direction": "negative",
        },
    ])
    execution_result = _make_execution_result(total_trades=50.0)
    result = ResearchCandidateMutationService().mutate(candidate, execution_result)
    assert result.valid
    # Only the momentum factor should be mutated
    factors = result.mutated_candidate.alpha_model.factors
    momentum = next(f for f in factors if f.factor_type == AlphaFactorType.MOMENTUM)
    volatility = next(f for f in factors if f.factor_type == AlphaFactorType.VOLATILITY)
    assert momentum.lookback == 126  # mutated
    assert volatility.lookback == 20  # unchanged


# ---------------------------------------------------------------------------
# At-boundary behaviour
# ---------------------------------------------------------------------------


def test_lookback_at_max_increase_returns_error() -> None:
    from src.research_pipeline.research_candidate_mutation_service import (
        ResearchCandidateMutationService,
    )

    # 252 is the max in the step table
    candidate = _make_candidate(lookback=252)
    execution_result = _make_execution_result(total_trades=50.0)  # increase
    result = ResearchCandidateMutationService().mutate(candidate, execution_result)
    assert not result.valid


def test_lookback_at_max_increase_produces_warning() -> None:
    from src.research_pipeline.research_candidate_mutation_service import (
        ResearchCandidateMutationService,
    )

    candidate = _make_candidate(lookback=252)
    execution_result = _make_execution_result(total_trades=50.0)
    result = ResearchCandidateMutationService().mutate(candidate, execution_result)
    assert len(result.warnings) > 0


def test_lookback_at_min_decrease_returns_error() -> None:
    from src.research_pipeline.research_candidate_mutation_service import (
        ResearchCandidateMutationService,
    )

    candidate = _make_candidate(lookback=20)
    execution_result = _make_execution_result(total_trades=3.0)  # decrease
    result = ResearchCandidateMutationService().mutate(candidate, execution_result)
    assert not result.valid


# ---------------------------------------------------------------------------
# Correctness: original unchanged, mutated differs, new id
# ---------------------------------------------------------------------------


def test_original_candidate_unchanged() -> None:
    from src.research_pipeline.research_candidate_mutation_service import (
        ResearchCandidateMutationService,
    )

    candidate = _make_candidate(lookback=100)
    original_id = candidate.id
    original_lookback = candidate.alpha_model.factors[0].lookback

    execution_result = _make_execution_result(total_trades=50.0)
    ResearchCandidateMutationService().mutate(candidate, execution_result)

    assert candidate.id == original_id
    assert candidate.alpha_model.factors[0].lookback == original_lookback


def test_mutated_candidate_has_different_lookback() -> None:
    from src.research_pipeline.research_candidate_mutation_service import (
        ResearchCandidateMutationService,
    )

    candidate = _make_candidate(lookback=100)
    execution_result = _make_execution_result(total_trades=50.0)
    result = ResearchCandidateMutationService().mutate(candidate, execution_result)
    assert result.mutated_candidate.alpha_model.factors[0].lookback != 100


def test_mutated_candidate_has_new_id() -> None:
    from src.research_pipeline.research_candidate_mutation_service import (
        ResearchCandidateMutationService,
    )

    candidate = _make_candidate(lookback=100)
    execution_result = _make_execution_result(total_trades=50.0)
    result = ResearchCandidateMutationService().mutate(candidate, execution_result)
    assert result.mutated_candidate.id != candidate.id


def test_mutated_candidate_is_research_candidate() -> None:
    from src.research_pipeline.research_candidate_mutation_service import (
        ResearchCandidateMutationService,
    )

    candidate = _make_candidate(lookback=100)
    execution_result = _make_execution_result(total_trades=50.0)
    result = ResearchCandidateMutationService().mutate(candidate, execution_result)
    assert isinstance(result.mutated_candidate, ResearchCandidate)


# ---------------------------------------------------------------------------
# No backtest metrics available → defaults to increase
# ---------------------------------------------------------------------------


def test_no_backtest_metrics_defaults_to_increase() -> None:
    from src.research_pipeline.research_candidate_mutation_service import (
        ResearchCandidateMutationService,
    )

    candidate = _make_candidate(lookback=100)
    execution_result = _make_execution_result(backtest_none=True)
    result = ResearchCandidateMutationService().mutate(candidate, execution_result)
    assert result.valid
    # Should increase lookback by default
    assert result.mutated_candidate.alpha_model.factors[0].lookback == 126


def test_no_backtest_metrics_reason_mentions_default() -> None:
    from src.research_pipeline.research_candidate_mutation_service import (
        ResearchCandidateMutationService,
    )

    candidate = _make_candidate(lookback=100)
    execution_result = _make_execution_result(backtest_none=True)
    result = ResearchCandidateMutationService().mutate(candidate, execution_result)
    # Should mention that it's defaulting
    assert len(result.mutation_reason) > 0


# ---------------------------------------------------------------------------
# Low Sharpe: reason mentions sharpe
# ---------------------------------------------------------------------------


def test_low_sharpe_reason_mentions_sharpe() -> None:
    from src.research_pipeline.research_candidate_mutation_service import (
        ResearchCandidateMutationService,
    )

    candidate = _make_candidate(lookback=100)
    execution_result = _make_execution_result(total_trades=50.0, sharpe=0.3)
    result = ResearchCandidateMutationService().mutate(candidate, execution_result)
    assert "sharpe" in result.mutation_reason.lower()


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------


def test_deterministic_mutation_reason() -> None:
    from src.research_pipeline.research_candidate_mutation_service import (
        ResearchCandidateMutationService,
    )

    candidate = _make_candidate(lookback=100)
    execution_result = _make_execution_result(total_trades=50.0)
    svc = ResearchCandidateMutationService()
    r1 = svc.mutate(candidate, execution_result)
    r2 = svc.mutate(candidate, execution_result)
    assert r1.mutation_reason == r2.mutation_reason


def test_deterministic_lookback() -> None:
    from src.research_pipeline.research_candidate_mutation_service import (
        ResearchCandidateMutationService,
    )

    candidate = _make_candidate(lookback=100)
    execution_result = _make_execution_result(total_trades=50.0)
    svc = ResearchCandidateMutationService()
    r1 = svc.mutate(candidate, execution_result)
    r2 = svc.mutate(candidate, execution_result)
    assert (
        r1.mutated_candidate.alpha_model.factors[0].lookback
        == r2.mutated_candidate.alpha_model.factors[0].lookback
    )


# ---------------------------------------------------------------------------
# Validation: failure, injected validator, warnings
# ---------------------------------------------------------------------------


def test_validation_failure_returns_invalid_result() -> None:
    from src.research_pipeline.research_candidate_mutation_service import (
        ResearchCandidateMutationService,
    )

    candidate = _make_candidate(lookback=100)
    execution_result = _make_execution_result(total_trades=50.0)
    svc = ResearchCandidateMutationService(validator=_AlwaysFailValidator())
    result = svc.mutate(candidate, execution_result)
    assert not result.valid


def test_validation_failure_errors_propagate() -> None:
    from src.research_pipeline.research_candidate_mutation_service import (
        ResearchCandidateMutationService,
    )

    candidate = _make_candidate(lookback=100)
    execution_result = _make_execution_result(total_trades=50.0)
    svc = ResearchCandidateMutationService(validator=_AlwaysFailValidator())
    result = svc.mutate(candidate, execution_result)
    assert "injected validation failure" in result.errors


def test_validation_failure_mutated_candidate_is_none() -> None:
    from src.research_pipeline.research_candidate_mutation_service import (
        ResearchCandidateMutationService,
    )

    candidate = _make_candidate(lookback=100)
    execution_result = _make_execution_result(total_trades=50.0)
    svc = ResearchCandidateMutationService(validator=_AlwaysFailValidator())
    result = svc.mutate(candidate, execution_result)
    assert result.mutated_candidate is None


def test_injected_validator_is_called() -> None:
    from src.research_pipeline.research_candidate_mutation_service import (
        ResearchCandidateMutationService,
    )

    candidate = _make_candidate(lookback=100)
    execution_result = _make_execution_result(total_trades=50.0)
    tracker = _TrackingValidator()
    svc = ResearchCandidateMutationService(validator=tracker)
    svc.mutate(candidate, execution_result)
    assert tracker.call_count == 1


def test_injected_validator_receives_mutated_candidate() -> None:
    from src.research_pipeline.research_candidate_mutation_service import (
        ResearchCandidateMutationService,
    )

    candidate = _make_candidate(lookback=100)
    execution_result = _make_execution_result(total_trades=50.0)
    tracker = _TrackingValidator()
    svc = ResearchCandidateMutationService(validator=tracker)
    svc.mutate(candidate, execution_result)
    # Validator sees the mutated lookback, not the original
    assert tracker.received_candidate.alpha_model.factors[0].lookback == 126


def test_validator_warnings_propagate_to_result() -> None:
    from src.research_pipeline.research_candidate_mutation_service import (
        ResearchCandidateMutationService,
    )

    candidate = _make_candidate(lookback=100)
    execution_result = _make_execution_result(total_trades=50.0)
    svc = ResearchCandidateMutationService(validator=_AlwaysWarnValidator())
    result = svc.mutate(candidate, execution_result)
    assert result.valid
    assert "injected warning from validator" in result.warnings


# ---------------------------------------------------------------------------
# mutate_weights() — Phase 18A
# ---------------------------------------------------------------------------


def _make_two_factor_candidate() -> ResearchCandidate:
    return _make_multi_factor_candidate([
        {"name": "f1-momentum", "factor_type": "momentum", "lookback": 252,
         "weight": 0.7, "direction": "positive"},
        {"name": "f2-sma", "factor_type": "sma_distance", "lookback": 50,
         "weight": 0.3, "direction": "positive"},
    ])


def _make_three_factor_candidate() -> ResearchCandidate:
    return _make_multi_factor_candidate([
        {"name": "f1-momentum", "factor_type": "momentum", "lookback": 252,
         "weight": 0.6, "direction": "positive"},
        {"name": "f2-sma", "factor_type": "sma_distance", "lookback": 50,
         "weight": 0.25, "direction": "positive"},
        {"name": "f3-return", "factor_type": "return_lookback", "lookback": 126,
         "weight": 0.15, "direction": "positive"},
    ])


def test_mutate_weights_returns_valid_result() -> None:
    from src.research_pipeline.research_candidate_mutation_service import (
        ResearchCandidateMutationService,
    )
    candidate = _make_two_factor_candidate()
    er = _make_execution_result(total_trades=50.0)
    result = ResearchCandidateMutationService().mutate_weights(candidate, er)
    assert result.valid


def test_mutate_weights_produces_mutated_candidate() -> None:
    from src.research_pipeline.research_candidate_mutation_service import (
        ResearchCandidateMutationService,
    )
    candidate = _make_two_factor_candidate()
    er = _make_execution_result(total_trades=50.0)
    result = ResearchCandidateMutationService().mutate_weights(candidate, er)
    assert result.mutated_candidate is not None


def test_mutate_weights_does_not_modify_original() -> None:
    from src.research_pipeline.research_candidate_mutation_service import (
        ResearchCandidateMutationService,
    )
    candidate = _make_two_factor_candidate()
    original_weights = [f.weight for f in candidate.alpha_model.factors]
    er = _make_execution_result(total_trades=50.0)
    ResearchCandidateMutationService().mutate_weights(candidate, er)
    assert [f.weight for f in candidate.alpha_model.factors] == original_weights


def test_mutate_weights_produces_normalized_weights() -> None:
    from src.research_pipeline.research_candidate_mutation_service import (
        ResearchCandidateMutationService,
    )
    candidate = _make_two_factor_candidate()
    er = _make_execution_result(total_trades=50.0)
    result = ResearchCandidateMutationService().mutate_weights(candidate, er)
    mutated = result.mutated_candidate
    assert mutated is not None
    abs_sum = sum(abs(f.weight) for f in mutated.alpha_model.factors)
    assert abs(abs_sum - 1.0) < 1e-5


def test_mutate_weights_errors_on_single_factor() -> None:
    from src.research_pipeline.research_candidate_mutation_service import (
        ResearchCandidateMutationService,
    )
    candidate = _make_candidate(lookback=252)
    er = _make_execution_result(total_trades=50.0)
    result = ResearchCandidateMutationService().mutate_weights(candidate, er)
    assert not result.valid
    assert result.mutated_candidate is None


def test_mutate_weights_error_mentions_fewer_than_2() -> None:
    from src.research_pipeline.research_candidate_mutation_service import (
        ResearchCandidateMutationService,
    )
    candidate = _make_candidate(lookback=252)
    er = _make_execution_result(total_trades=50.0)
    result = ResearchCandidateMutationService().mutate_weights(candidate, er)
    assert any("2" in e or "fewer" in e for e in result.errors)


def test_mutate_weights_increase_direction_boosts_heaviest() -> None:
    from src.research_pipeline.research_candidate_mutation_service import (
        ResearchCandidateMutationService,
    )
    # High trades → increase direction → heaviest (f1 at 0.7) gets bigger
    candidate = _make_two_factor_candidate()
    er = _make_execution_result(total_trades=50.0, sharpe=1.0)
    result = ResearchCandidateMutationService().mutate_weights(candidate, er)
    mutated = result.mutated_candidate
    assert mutated is not None
    # f1-momentum (originally heaviest) should have higher weight than f2-sma
    f1_w = mutated.alpha_model.factors[0].weight
    f2_w = mutated.alpha_model.factors[1].weight
    assert f1_w > f2_w


def test_mutate_weights_decrease_direction_boosts_lightest() -> None:
    from src.research_pipeline.research_candidate_mutation_service import (
        ResearchCandidateMutationService,
    )
    # Too few trades → decrease direction → lightest (f2 at 0.3) gets bigger
    candidate = _make_two_factor_candidate()
    er = _make_execution_result(total_trades=5.0)  # < 10 → decrease
    result = ResearchCandidateMutationService().mutate_weights(candidate, er)
    mutated = result.mutated_candidate
    assert mutated is not None
    f1_w = mutated.alpha_model.factors[0].weight
    f2_w = mutated.alpha_model.factors[1].weight
    # After shift: f2 (lightest) gained weight, so difference should shrink
    original_diff = 0.7 - 0.3
    new_diff = abs(f1_w - f2_w)
    assert new_diff < original_diff


def test_mutate_weights_errors_when_shift_below_min() -> None:
    from src.research_pipeline.research_candidate_mutation_service import (
        ResearchCandidateMutationService,
    )
    # f2 has weight 0.1 (< 0.05 after losing 0.1) → error
    candidate = _make_multi_factor_candidate([
        {"name": "f1", "factor_type": "momentum", "lookback": 252,
         "weight": 0.9, "direction": "positive"},
        {"name": "f2", "factor_type": "sma_distance", "lookback": 50,
         "weight": 0.1, "direction": "positive"},
    ])
    er = _make_execution_result(total_trades=50.0, sharpe=1.0)  # increase → f2 loses
    result = ResearchCandidateMutationService().mutate_weights(candidate, er)
    assert not result.valid


def test_mutate_weights_is_deterministic() -> None:
    from src.research_pipeline.research_candidate_mutation_service import (
        ResearchCandidateMutationService,
    )
    candidate = _make_two_factor_candidate()
    er = _make_execution_result(total_trades=50.0)
    svc = ResearchCandidateMutationService()
    r1 = svc.mutate_weights(candidate, er)
    r2 = svc.mutate_weights(candidate, er)
    assert r1.mutated_candidate is not None
    assert r2.mutated_candidate is not None
    w1 = [f.weight for f in r1.mutated_candidate.alpha_model.factors]
    w2 = [f.weight for f in r2.mutated_candidate.alpha_model.factors]
    assert w1 == w2


# ---------------------------------------------------------------------------
# add_factor() — Phase 18A
# ---------------------------------------------------------------------------


def test_add_factor_to_single_factor_candidate_returns_valid() -> None:
    from src.research_pipeline.research_candidate_mutation_service import (
        ResearchCandidateMutationService,
    )
    candidate = _make_candidate(factor_type="sma_distance", lookback=50)
    result = ResearchCandidateMutationService().add_factor(candidate)
    assert result.valid


def test_add_factor_increases_factor_count_by_one() -> None:
    from src.research_pipeline.research_candidate_mutation_service import (
        ResearchCandidateMutationService,
    )
    candidate = _make_candidate(factor_type="sma_distance", lookback=50)
    original_count = len(candidate.alpha_model.factors)
    result = ResearchCandidateMutationService().add_factor(candidate)
    mutated = result.mutated_candidate
    assert mutated is not None
    assert len(mutated.alpha_model.factors) == original_count + 1


def test_add_factor_first_priority_is_momentum() -> None:
    from src.research_pipeline.research_candidate_mutation_service import (
        ResearchCandidateMutationService,
    )
    # Candidate has no MOMENTUM → MOMENTUM should be added first
    candidate = _make_candidate(factor_type="sma_distance", lookback=50)
    result = ResearchCandidateMutationService().add_factor(candidate)
    mutated = result.mutated_candidate
    assert mutated is not None
    added_types = {f.factor_type.value for f in mutated.alpha_model.factors}
    assert "momentum" in added_types


def test_add_factor_skips_existing_types() -> None:
    from src.research_pipeline.research_candidate_mutation_service import (
        ResearchCandidateMutationService,
    )
    # MOMENTUM already present → should add SMA_DISTANCE
    candidate = _make_candidate(factor_type="momentum", lookback=252)
    result = ResearchCandidateMutationService().add_factor(candidate)
    mutated = result.mutated_candidate
    assert mutated is not None
    added_types = {f.factor_type.value for f in mutated.alpha_model.factors}
    assert "sma_distance" in added_types


def test_add_factor_returns_normalized_weights() -> None:
    from src.research_pipeline.research_candidate_mutation_service import (
        ResearchCandidateMutationService,
    )
    candidate = _make_candidate(factor_type="sma_distance", lookback=50)
    result = ResearchCandidateMutationService().add_factor(candidate)
    mutated = result.mutated_candidate
    assert mutated is not None
    abs_sum = sum(abs(f.weight) for f in mutated.alpha_model.factors)
    assert abs(abs_sum - 1.0) < 1e-5


def test_add_factor_does_not_modify_original() -> None:
    from src.research_pipeline.research_candidate_mutation_service import (
        ResearchCandidateMutationService,
    )
    candidate = _make_candidate(factor_type="sma_distance", lookback=50)
    original_count = len(candidate.alpha_model.factors)
    ResearchCandidateMutationService().add_factor(candidate)
    assert len(candidate.alpha_model.factors) == original_count


def test_add_factor_error_when_all_priority_types_present() -> None:
    from src.research_pipeline.research_candidate_mutation_service import (
        ResearchCandidateMutationService,
    )
    # All three priority types present
    candidate = _make_three_factor_candidate()
    result = ResearchCandidateMutationService().add_factor(candidate)
    assert not result.valid
    assert result.mutated_candidate is None


def test_add_factor_error_mentions_all_present() -> None:
    from src.research_pipeline.research_candidate_mutation_service import (
        ResearchCandidateMutationService,
    )
    candidate = _make_three_factor_candidate()
    result = ResearchCandidateMutationService().add_factor(candidate)
    assert any("all" in e.lower() or "present" in e.lower() for e in result.errors)


def test_add_factor_mutation_reason_mentions_new_type() -> None:
    from src.research_pipeline.research_candidate_mutation_service import (
        ResearchCandidateMutationService,
    )
    candidate = _make_candidate(factor_type="sma_distance", lookback=50)
    result = ResearchCandidateMutationService().add_factor(candidate)
    assert "momentum" in result.mutation_reason.lower()


def test_add_factor_is_deterministic() -> None:
    from src.research_pipeline.research_candidate_mutation_service import (
        ResearchCandidateMutationService,
    )
    candidate = _make_candidate(factor_type="sma_distance", lookback=50)
    svc = ResearchCandidateMutationService()
    r1 = svc.add_factor(candidate)
    r2 = svc.add_factor(candidate)
    assert r1.mutated_candidate is not None
    assert r2.mutated_candidate is not None
    t1 = [f.factor_type.value for f in r1.mutated_candidate.alpha_model.factors]
    t2 = [f.factor_type.value for f in r2.mutated_candidate.alpha_model.factors]
    assert t1 == t2


# ---------------------------------------------------------------------------
# remove_low_weight_factor() — Phase 18A
# ---------------------------------------------------------------------------


def test_remove_low_weight_factor_returns_valid() -> None:
    from src.research_pipeline.research_candidate_mutation_service import (
        ResearchCandidateMutationService,
    )
    candidate = _make_multi_factor_candidate([
        {"name": "f1", "factor_type": "momentum", "lookback": 252,
         "weight": 0.9, "direction": "positive"},
        {"name": "f2", "factor_type": "sma_distance", "lookback": 50,
         "weight": 0.1, "direction": "positive"},
    ])
    result = ResearchCandidateMutationService().remove_low_weight_factor(candidate)
    assert result.valid


def test_remove_low_weight_factor_reduces_factor_count() -> None:
    from src.research_pipeline.research_candidate_mutation_service import (
        ResearchCandidateMutationService,
    )
    candidate = _make_multi_factor_candidate([
        {"name": "f1", "factor_type": "momentum", "lookback": 252,
         "weight": 0.9, "direction": "positive"},
        {"name": "f2", "factor_type": "sma_distance", "lookback": 50,
         "weight": 0.1, "direction": "positive"},
    ])
    result = ResearchCandidateMutationService().remove_low_weight_factor(candidate)
    mutated = result.mutated_candidate
    assert mutated is not None
    assert len(mutated.alpha_model.factors) == 1


def test_remove_low_weight_factor_removes_correct_factor() -> None:
    from src.research_pipeline.research_candidate_mutation_service import (
        ResearchCandidateMutationService,
    )
    candidate = _make_multi_factor_candidate([
        {"name": "f1", "factor_type": "momentum", "lookback": 252,
         "weight": 0.9, "direction": "positive"},
        {"name": "f2-low", "factor_type": "sma_distance", "lookback": 50,
         "weight": 0.1, "direction": "positive"},
    ])
    result = ResearchCandidateMutationService().remove_low_weight_factor(candidate)
    mutated = result.mutated_candidate
    assert mutated is not None
    remaining_names = [f.name for f in mutated.alpha_model.factors]
    assert "f1" in remaining_names
    assert "f2-low" not in remaining_names


def test_remove_low_weight_factor_normalizes_remaining() -> None:
    from src.research_pipeline.research_candidate_mutation_service import (
        ResearchCandidateMutationService,
    )
    candidate = _make_multi_factor_candidate([
        {"name": "f1", "factor_type": "momentum", "lookback": 252,
         "weight": 0.9, "direction": "positive"},
        {"name": "f2", "factor_type": "sma_distance", "lookback": 50,
         "weight": 0.1, "direction": "positive"},
    ])
    result = ResearchCandidateMutationService().remove_low_weight_factor(candidate)
    mutated = result.mutated_candidate
    assert mutated is not None
    abs_sum = sum(abs(f.weight) for f in mutated.alpha_model.factors)
    assert abs(abs_sum - 1.0) < 1e-5


def test_remove_low_weight_factor_does_not_modify_original() -> None:
    from src.research_pipeline.research_candidate_mutation_service import (
        ResearchCandidateMutationService,
    )
    candidate = _make_multi_factor_candidate([
        {"name": "f1", "factor_type": "momentum", "lookback": 252,
         "weight": 0.9, "direction": "positive"},
        {"name": "f2", "factor_type": "sma_distance", "lookback": 50,
         "weight": 0.1, "direction": "positive"},
    ])
    original_count = len(candidate.alpha_model.factors)
    ResearchCandidateMutationService().remove_low_weight_factor(candidate)
    assert len(candidate.alpha_model.factors) == original_count


def test_remove_low_weight_factor_error_when_nothing_qualifies() -> None:
    from src.research_pipeline.research_candidate_mutation_service import (
        ResearchCandidateMutationService,
    )
    candidate = _make_multi_factor_candidate([
        {"name": "f1", "factor_type": "momentum", "lookback": 252,
         "weight": 0.6, "direction": "positive"},
        {"name": "f2", "factor_type": "sma_distance", "lookback": 50,
         "weight": 0.4, "direction": "positive"},
    ])
    # Both weights > 0.15 threshold → nothing to remove
    result = ResearchCandidateMutationService().remove_low_weight_factor(candidate)
    assert not result.valid


def test_remove_low_weight_factor_error_when_all_would_be_removed() -> None:
    from src.research_pipeline.research_candidate_mutation_service import (
        ResearchCandidateMutationService,
    )
    candidate = _make_multi_factor_candidate([
        {"name": "f1", "factor_type": "momentum", "lookback": 252,
         "weight": 0.1, "direction": "positive"},
        {"name": "f2", "factor_type": "sma_distance", "lookback": 50,
         "weight": 0.05, "direction": "positive"},
    ])
    # Both below 0.15 → removing all leaves 0 factors → error
    result = ResearchCandidateMutationService().remove_low_weight_factor(candidate, threshold=0.2)
    assert not result.valid


def test_remove_low_weight_factor_custom_threshold() -> None:
    from src.research_pipeline.research_candidate_mutation_service import (
        ResearchCandidateMutationService,
    )
    candidate = _make_multi_factor_candidate([
        {"name": "f1", "factor_type": "momentum", "lookback": 252,
         "weight": 0.8, "direction": "positive"},
        {"name": "f2", "factor_type": "sma_distance", "lookback": 50,
         "weight": 0.2, "direction": "positive"},
    ])
    # At default threshold 0.15, f2 (0.2) stays. At threshold=0.25, f2 is removed.
    result = ResearchCandidateMutationService().remove_low_weight_factor(candidate, threshold=0.25)
    assert result.valid
    mutated = result.mutated_candidate
    assert mutated is not None
    assert len(mutated.alpha_model.factors) == 1


def test_remove_low_weight_factor_mutation_reason_mentions_threshold() -> None:
    from src.research_pipeline.research_candidate_mutation_service import (
        ResearchCandidateMutationService,
    )
    candidate = _make_multi_factor_candidate([
        {"name": "f1", "factor_type": "momentum", "lookback": 252,
         "weight": 0.9, "direction": "positive"},
        {"name": "f2", "factor_type": "sma_distance", "lookback": 50,
         "weight": 0.1, "direction": "positive"},
    ])
    result = ResearchCandidateMutationService().remove_low_weight_factor(candidate)
    assert "0.15" in result.mutation_reason or "threshold" in result.mutation_reason.lower()


# ---------------------------------------------------------------------------
# replace_with_family_neighbor() — Phase 18B
# ---------------------------------------------------------------------------


def test_replace_with_family_neighbor_returns_valid() -> None:
    from src.research_pipeline.research_candidate_mutation_service import (
        ResearchCandidateMutationService,
    )
    candidate = _make_candidate(factor_type="momentum", lookback=100)
    # name format: "{lookback}d-{factor_type}"
    result = ResearchCandidateMutationService().replace_with_family_neighbor(
        candidate, "100d-momentum"
    )
    assert result.valid


def test_replace_with_family_neighbor_changes_factor_type() -> None:
    from src.research_pipeline.research_candidate_mutation_service import (
        ResearchCandidateMutationService,
    )
    candidate = _make_candidate(factor_type="momentum", lookback=100)
    result = ResearchCandidateMutationService().replace_with_family_neighbor(
        candidate, "100d-momentum"
    )
    mutated = result.mutated_candidate
    assert mutated is not None
    original_type = candidate.alpha_model.factors[0].factor_type.value
    new_type = mutated.alpha_model.factors[0].factor_type.value
    assert new_type != original_type


def test_replace_momentum_moves_to_sma_distance() -> None:
    from src.research_pipeline.research_candidate_mutation_service import (
        ResearchCandidateMutationService,
    )
    # MOMENTUM is first in progression → next is SMA_DISTANCE
    candidate = _make_candidate(factor_type="momentum", lookback=100)
    result = ResearchCandidateMutationService().replace_with_family_neighbor(
        candidate, "100d-momentum"
    )
    mutated = result.mutated_candidate
    assert mutated is not None
    assert mutated.alpha_model.factors[0].factor_type.value == "sma_distance"


def test_replace_sma_distance_moves_to_return_lookback() -> None:
    from src.research_pipeline.research_candidate_mutation_service import (
        ResearchCandidateMutationService,
    )
    candidate = _make_candidate(factor_type="sma_distance", lookback=50)
    result = ResearchCandidateMutationService().replace_with_family_neighbor(
        candidate, "50d-sma_distance"
    )
    mutated = result.mutated_candidate
    assert mutated is not None
    assert mutated.alpha_model.factors[0].factor_type.value == "return_lookback"


def test_replace_return_lookback_moves_to_rsi() -> None:
    from src.research_pipeline.research_candidate_mutation_service import (
        ResearchCandidateMutationService,
    )
    candidate = _make_candidate(factor_type="return_lookback", lookback=100)
    result = ResearchCandidateMutationService().replace_with_family_neighbor(
        candidate, "100d-return_lookback"
    )
    mutated = result.mutated_candidate
    assert mutated is not None
    assert mutated.alpha_model.factors[0].factor_type.value == "rsi"


def test_replace_atr_wraps_back_to_momentum() -> None:
    from src.research_pipeline.research_candidate_mutation_service import (
        ResearchCandidateMutationService,
    )
    # ATR is last in progression → next wraps to MOMENTUM
    candidate = _make_candidate(factor_type="atr", lookback=14)
    result = ResearchCandidateMutationService().replace_with_family_neighbor(
        candidate, "14d-atr"
    )
    mutated = result.mutated_candidate
    assert mutated is not None
    assert mutated.alpha_model.factors[0].factor_type.value == "momentum"


def test_replace_with_family_neighbor_does_not_modify_original() -> None:
    from src.research_pipeline.research_candidate_mutation_service import (
        ResearchCandidateMutationService,
    )
    candidate = _make_candidate(factor_type="momentum", lookback=100)
    original_type = candidate.alpha_model.factors[0].factor_type.value
    ResearchCandidateMutationService().replace_with_family_neighbor(
        candidate, "100d-momentum"
    )
    assert candidate.alpha_model.factors[0].factor_type.value == original_type


def test_replace_with_family_neighbor_error_when_name_not_found() -> None:
    from src.research_pipeline.research_candidate_mutation_service import (
        ResearchCandidateMutationService,
    )
    candidate = _make_candidate(factor_type="momentum", lookback=100)
    result = ResearchCandidateMutationService().replace_with_family_neighbor(
        candidate, "nonexistent-factor"
    )
    assert not result.valid
    assert result.mutated_candidate is None


def test_replace_with_family_neighbor_error_mentions_factor_name() -> None:
    from src.research_pipeline.research_candidate_mutation_service import (
        ResearchCandidateMutationService,
    )
    candidate = _make_candidate(factor_type="momentum", lookback=100)
    result = ResearchCandidateMutationService().replace_with_family_neighbor(
        candidate, "bad-name"
    )
    assert any("bad-name" in e for e in result.errors)


def test_replace_with_family_neighbor_uses_default_lookback() -> None:
    from src.research_pipeline.research_candidate_mutation_service import (
        ResearchCandidateMutationService,
    )
    # MOMENTUM → SMA_DISTANCE; SMA_DISTANCE default lookback is 50
    candidate = _make_candidate(factor_type="momentum", lookback=100)
    result = ResearchCandidateMutationService().replace_with_family_neighbor(
        candidate, "100d-momentum"
    )
    mutated = result.mutated_candidate
    assert mutated is not None
    assert mutated.alpha_model.factors[0].lookback == 50


def test_replace_with_family_neighbor_is_deterministic() -> None:
    from src.research_pipeline.research_candidate_mutation_service import (
        ResearchCandidateMutationService,
    )
    candidate = _make_candidate(factor_type="momentum", lookback=100)
    svc = ResearchCandidateMutationService()
    r1 = svc.replace_with_family_neighbor(candidate, "100d-momentum")
    r2 = svc.replace_with_family_neighbor(candidate, "100d-momentum")
    assert r1.mutated_candidate is not None
    assert r2.mutated_candidate is not None
    assert r1.mutated_candidate.alpha_model.factors[0].factor_type == \
           r2.mutated_candidate.alpha_model.factors[0].factor_type


def test_replace_with_family_neighbor_mutation_reason_mentions_types() -> None:
    from src.research_pipeline.research_candidate_mutation_service import (
        ResearchCandidateMutationService,
    )
    candidate = _make_candidate(factor_type="momentum", lookback=100)
    result = ResearchCandidateMutationService().replace_with_family_neighbor(
        candidate, "100d-momentum"
    )
    assert "momentum" in result.mutation_reason.lower()
    assert "sma_distance" in result.mutation_reason.lower()


def test_replace_with_family_neighbor_cross_family_notes_families() -> None:
    from src.research_pipeline.research_candidate_mutation_service import (
        ResearchCandidateMutationService,
    )
    # RETURN_LOOKBACK (trend) → RSI (mean_reversion): crosses family boundary
    candidate = _make_candidate(factor_type="return_lookback", lookback=100)
    result = ResearchCandidateMutationService().replace_with_family_neighbor(
        candidate, "100d-return_lookback"
    )
    # The mutation reason should note the family transition
    assert "trend" in result.mutation_reason.lower() or "mean_reversion" in result.mutation_reason.lower()


# ---------------------------------------------------------------------------
# No network calls
# ---------------------------------------------------------------------------


def test_mutate_no_network_calls() -> None:
    from src.research_pipeline.research_candidate_mutation_service import (
        ResearchCandidateMutationService,
    )

    original_socket = socket.socket

    class _BlockSocket(socket.socket):
        def connect(self, *args: object, **kwargs: object) -> None:
            raise RuntimeError("Network call attempted in mutation test")

        def connect_ex(self, *args: object, **kwargs: object) -> int:
            raise RuntimeError("Network call attempted in mutation test")

    socket.socket = _BlockSocket  # type: ignore[misc]
    try:
        candidate = _make_candidate(lookback=100)
        execution_result = _make_execution_result(total_trades=50.0)
        result = ResearchCandidateMutationService().mutate(candidate, execution_result)
        assert result.valid
    finally:
        socket.socket = original_socket


# ---------------------------------------------------------------------------
# Package-level import
# ---------------------------------------------------------------------------


def test_package_exports_mutation_service() -> None:
    from src.research_pipeline import ResearchCandidateMutationService

    from src.research_pipeline.research_candidate_mutation_service import (
        ResearchCandidateMutationService as SvcClass,
    )
    assert ResearchCandidateMutationService is SvcClass


def test_package_exports_mutation_result() -> None:
    from src.research_pipeline import ResearchCandidateMutationResult

    from src.research_pipeline.research_candidate_mutation_service import (
        ResearchCandidateMutationResult as ResultClass,
    )
    assert ResearchCandidateMutationResult is ResultClass
