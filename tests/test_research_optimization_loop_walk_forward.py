"""Tests for ResearchOptimizationLoop walk-forward validation integration — Phase 18D.

TDD: these tests are written before the implementation.

Coverage:
  - ResearchOptimizationIteration.walk_forward_result: new optional field
  - ResearchOptimizationLoopResult.best_walk_forward_result: new optional field
  - Serialization backward-compatibility (old JSON without new fields still deserializes)
  - Loop without validator: existing behavior unchanged
  - Loop with validator: called per iteration, result stored, window passed through
  - Best candidate selected by walk-forward combined_score, not Sharpe
  - WF infrastructure failure stops loop; errors propagated
  - WF poor OOS score (valid) does not stop loop
  - WF warnings propagate
  - Mutation service receives execution_result (not walk-forward result)
  - validation_window constructor builds validator internally
  - No LLM calls.  No network calls.
"""

from __future__ import annotations

import socket
import uuid
from datetime import date
from typing import Any

from src.analysis.analysis_report import AnalysisReport
from src.backtesting.results import BacktestExecutionResult, BacktestStatus
from src.llm.contracts import HypothesisPromptOutput, StrategyGenerationInput
from src.research_candidate.model import ResearchCandidate
from src.research_pipeline.research_candidate_mutation_service import (
    ResearchCandidateMutationResult,
    ResearchCandidateMutationService,
)
from src.research_pipeline.research_execution_service import (
    ResearchExecutionResult,
    ResearchExecutionService,
)
from src.research_pipeline.research_optimization_loop import (
    ResearchOptimizationIteration,
    ResearchOptimizationLoop,
    ResearchOptimizationLoopResult,
)
from src.research_pipeline.research_pipeline_run import ResearchPipelineRun
from src.research_pipeline.research_pipeline_service import ResearchPipelineResult
from src.scoring.score_engine import ScoringResult
from src.validation.validation_window import ValidationWindow
from src.validation.walk_forward_validator import (
    WalkForwardValidationResult,
    WindowExecutionResult,
)


# ---------------------------------------------------------------------------
# Shared date window
# ---------------------------------------------------------------------------

_WINDOW = ValidationWindow(
    train_start=date(2015, 1, 1),
    train_end=date(2017, 12, 31),
    validation_start=date(2018, 1, 1),
    validation_end=date(2019, 12, 31),
    out_of_sample_start=date(2020, 1, 1),
    out_of_sample_end=date(2021, 12, 31),
)


# ---------------------------------------------------------------------------
# Candidate fixture
# ---------------------------------------------------------------------------


def _base_candidate_dict(*, lookback: int = 100) -> dict:
    return {
        "id": str(uuid.uuid4()),
        "name": f"wf-test-strategy-{lookback}",
        "description": "Candidate for walk-forward optimization tests.",
        "status": "draft",
        "tags": [],
        "notes": [],
        "hypothesis": {
            "title": "Momentum",
            "statement": "Past winners outperform.",
            "rationale": "Literature.",
            "expected_edge": "Momentum premium.",
            "risks": [],
        },
        "alpha_model": {
            "name": "single-factor-alpha",
            "description": "Momentum factor.",
            "factors": [
                {
                    "name": f"{lookback}d-momentum",
                    "factor_type": "momentum",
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
            "name": "top-10-equal-weight",
            "description": "Top 10 equal weight.",
            "selection_method": "top_n",
            "selection_value": 10,
            "weighting_method": "equal_weight",
            "constraints": {
                "max_positions": 10,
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


def _make_candidate(*, lookback: int = 100) -> ResearchCandidate:
    return ResearchCandidate.from_dict(_base_candidate_dict(lookback=lookback))


# ---------------------------------------------------------------------------
# Execution result fixtures
# ---------------------------------------------------------------------------

_HYP = HypothesisPromptOutput(
    hypothesis="Momentum persists.",
    rationale="Literature.",
    expected_edge="Premium.",
    risks=[],
)
_INPUT = StrategyGenerationInput(hypothesis="Momentum persists.", universe=["SPY"])


def _make_pipeline_run() -> ResearchPipelineRun:
    result = ResearchPipelineResult(hypothesis=_HYP, research_candidate=None, strategy_spec=None)
    return ResearchPipelineRun.create(input=_INPUT, result=result)


def _make_score_result(*, score: float = 70.0) -> ScoringResult:
    return ScoringResult(
        score=score,
        passed=True,
        failure_reasons=[],
        warnings=[],
        metric_scores={},
        strategy_return_pct=8.0,
        benchmark_symbol="SPY",
        benchmark_return_pct=6.0,
        excess_return_pct=2.0,
        outperformed_benchmark=True,
    )


def _make_analysis() -> AnalysisReport:
    return AnalysisReport(
        strategy_name="wf-test",
        executive_summary="OK.",
        overall_assessment="acceptable",
        strengths=[],
        weaknesses=[],
        risk_assessment="moderate",
        benchmark_assessment="neutral",
        suggested_improvements=[],
        warnings=[],
        confidence_score=0.7,
        supporting_metrics={},
    )


def _make_execution_result(*, sharpe: float = 1.0) -> ResearchExecutionResult:
    bt = BacktestExecutionResult(
        engine_name="fake",
        strategy_name="wf-test",
        status=BacktestStatus.COMPLETED,
        metrics={"sharpe_ratio": sharpe, "total_trades": 50.0},
    )
    return ResearchExecutionResult(
        pipeline_run=_make_pipeline_run(),
        execution_result=bt,
        score_result=_make_score_result(),
        analysis_report=_make_analysis(),
    )


def _make_failed_execution_result() -> ResearchExecutionResult:
    return ResearchExecutionResult(
        pipeline_run=_make_pipeline_run(),
        execution_result=None,
        score_result=None,
        analysis_report=None,
        errors=["backtest stage failed"],
    )


# ---------------------------------------------------------------------------
# WalkForwardValidationResult fixtures
# ---------------------------------------------------------------------------


def _make_window_result(
    period: str,
    *,
    score: float | None = 65.0,
    sharpe: float | None = 1.0,
    errors: list[str] | None = None,
    warnings: list[str] | None = None,
) -> WindowExecutionResult:
    period_dates = {
        "train": (_WINDOW.train_start, _WINDOW.train_end),
        "validation": (_WINDOW.validation_start, _WINDOW.validation_end),
        "out_of_sample": (_WINDOW.out_of_sample_start, _WINDOW.out_of_sample_end),
    }
    start, end = period_dates[period]
    return WindowExecutionResult(
        period=period,
        start_date=start,
        end_date=end,
        score=score,
        sharpe_ratio=sharpe,
        passed=score is not None and score >= 50.0,
        errors=errors or [],
        warnings=warnings or [],
    )


def _make_wf_result(
    *,
    combined_score: float = 60.0,
    train_errors: list[str] | None = None,
    oos_errors: list[str] | None = None,
    warnings: list[str] | None = None,
) -> WalkForwardValidationResult:
    all_errors: list[str] = list(train_errors or []) + list(oos_errors or [])
    return WalkForwardValidationResult(
        window=_WINDOW,
        train_result=_make_window_result("train", errors=train_errors),
        validation_result=_make_window_result("validation"),
        out_of_sample_result=_make_window_result("out_of_sample", errors=oos_errors),
        combined_score=combined_score,
        degradation_tv=5.0,
        degradation_vos=10.0,
        overfitting_risk="low",
        errors=all_errors,
        warnings=warnings or [],
    )


def _make_failed_wf_result(reason: str = "train period failed") -> WalkForwardValidationResult:
    return _make_wf_result(
        combined_score=0.0,
        train_errors=[reason],
    )


# ---------------------------------------------------------------------------
# Fake services
# ---------------------------------------------------------------------------


class _FakeExecutionService(ResearchExecutionService):
    def __init__(self, results: list[ResearchExecutionResult]) -> None:
        self._results = results
        self._call_count = 0
        self._received_candidates: list[ResearchCandidate] = []

    def execute_candidate(
        self,
        candidate: ResearchCandidate,
        metadata: dict[str, Any] | None = None,
        start_date: Any = None,
        end_date: Any = None,
    ) -> ResearchExecutionResult:
        self._received_candidates.append(candidate)
        result = self._results[self._call_count]
        self._call_count += 1
        return result


class _FakeMutationService(ResearchCandidateMutationService):
    def __init__(self, results: list[ResearchCandidateMutationResult]) -> None:
        self._results = results
        self._call_count = 0
        self._received_execution_results: list[ResearchExecutionResult] = []

    def mutate(
        self,
        candidate: ResearchCandidate,
        execution_result: ResearchExecutionResult,
    ) -> ResearchCandidateMutationResult:
        self._received_execution_results.append(execution_result)
        result = self._results[self._call_count]
        self._call_count += 1
        return result


class _FakeWalkForwardValidator:
    """Duck-typed fake — not a subclass; compatible because Python is duck-typed."""

    def __init__(self, results: list[WalkForwardValidationResult]) -> None:
        self._results = results
        self._call_count = 0
        self._received_candidates: list[Any] = []

    def evaluate(self, candidate: Any) -> WalkForwardValidationResult:
        self._received_candidates.append(candidate)
        result = self._results[self._call_count]
        self._call_count += 1
        return result


def _mutation_success(
    original: ResearchCandidate, mutated: ResearchCandidate
) -> ResearchCandidateMutationResult:
    return ResearchCandidateMutationResult(
        original_candidate=original,
        mutated_candidate=mutated,
        mutation_reason="test mutation",
    )


def _mutation_failure(original: ResearchCandidate) -> ResearchCandidateMutationResult:
    return ResearchCandidateMutationResult(
        original_candidate=original,
        mutated_candidate=None,
        mutation_reason="at boundary",
        errors=["already at boundary"],
    )


# ===========================================================================
# A. ResearchOptimizationIteration — walk_forward_result field
# ===========================================================================


def test_iteration_walk_forward_result_default_none() -> None:
    it = ResearchOptimizationIteration(
        iteration_number=0,
        candidate=_make_candidate(),
        execution_result=_make_execution_result(),
        mutation_result=None,
    )
    assert it.walk_forward_result is None


def test_iteration_walk_forward_result_can_be_stored() -> None:
    wfr = _make_wf_result()
    it = ResearchOptimizationIteration(
        iteration_number=0,
        candidate=_make_candidate(),
        execution_result=_make_execution_result(),
        mutation_result=None,
        walk_forward_result=wfr,
    )
    assert it.walk_forward_result is wfr


def test_iteration_to_dict_walk_forward_result_none_serializes() -> None:
    it = ResearchOptimizationIteration(
        iteration_number=0,
        candidate=_make_candidate(),
        execution_result=_make_execution_result(),
        mutation_result=None,
    )
    d = it.to_dict()
    assert "walk_forward_result" in d
    assert d["walk_forward_result"] is None


def test_iteration_to_dict_walk_forward_result_serializes() -> None:
    wfr = _make_wf_result(combined_score=72.5)
    it = ResearchOptimizationIteration(
        iteration_number=0,
        candidate=_make_candidate(),
        execution_result=_make_execution_result(),
        mutation_result=None,
        walk_forward_result=wfr,
    )
    d = it.to_dict()
    assert d["walk_forward_result"] is not None
    assert d["walk_forward_result"]["combined_score"] == 72.5


def test_iteration_from_dict_round_trip_with_walk_forward_result() -> None:
    wfr = _make_wf_result(combined_score=55.0)
    it = ResearchOptimizationIteration(
        iteration_number=1,
        candidate=_make_candidate(),
        execution_result=_make_execution_result(),
        mutation_result=None,
        walk_forward_result=wfr,
    )
    restored = ResearchOptimizationIteration.from_dict(it.to_dict())
    assert restored.walk_forward_result is not None
    assert restored.walk_forward_result.combined_score == 55.0


def test_iteration_from_dict_old_json_missing_walk_forward_result() -> None:
    """Deserialization of old JSON (no walk_forward_result key) must not raise."""
    it = ResearchOptimizationIteration(
        iteration_number=0,
        candidate=_make_candidate(),
        execution_result=_make_execution_result(),
        mutation_result=None,
    )
    old_dict = it.to_dict()
    old_dict.pop("walk_forward_result", None)
    restored = ResearchOptimizationIteration.from_dict(old_dict)
    assert restored.walk_forward_result is None


# ===========================================================================
# B. ResearchOptimizationLoopResult — best_walk_forward_result field
# ===========================================================================


def test_loop_result_best_walk_forward_result_default_none() -> None:
    result = ResearchOptimizationLoopResult(
        iterations=[],
        best_candidate=None,
        best_execution_result=None,
    )
    assert result.best_walk_forward_result is None


def test_loop_result_best_walk_forward_result_can_be_stored() -> None:
    wfr = _make_wf_result()
    result = ResearchOptimizationLoopResult(
        iterations=[],
        best_candidate=None,
        best_execution_result=None,
        best_walk_forward_result=wfr,
    )
    assert result.best_walk_forward_result is wfr


def test_loop_result_to_dict_best_walk_forward_result_none_serializes() -> None:
    result = ResearchOptimizationLoopResult(
        iterations=[],
        best_candidate=None,
        best_execution_result=None,
    )
    d = result.to_dict()
    assert "best_walk_forward_result" in d
    assert d["best_walk_forward_result"] is None


def test_loop_result_to_dict_best_walk_forward_result_serializes() -> None:
    wfr = _make_wf_result(combined_score=88.0)
    result = ResearchOptimizationLoopResult(
        iterations=[],
        best_candidate=None,
        best_execution_result=None,
        best_walk_forward_result=wfr,
    )
    d = result.to_dict()
    assert d["best_walk_forward_result"] is not None
    assert d["best_walk_forward_result"]["combined_score"] == 88.0


def test_loop_result_from_dict_round_trip_with_best_walk_forward_result() -> None:
    wfr = _make_wf_result(combined_score=77.0)
    result = ResearchOptimizationLoopResult(
        iterations=[],
        best_candidate=None,
        best_execution_result=None,
        best_walk_forward_result=wfr,
    )
    restored = ResearchOptimizationLoopResult.from_dict(result.to_dict())
    assert restored.best_walk_forward_result is not None
    assert restored.best_walk_forward_result.combined_score == 77.0


def test_loop_result_from_dict_old_json_missing_best_walk_forward_result() -> None:
    """Old JSON without best_walk_forward_result must deserialize without error."""
    result = ResearchOptimizationLoopResult(
        iterations=[],
        best_candidate=None,
        best_execution_result=None,
    )
    old_dict = result.to_dict()
    old_dict.pop("best_walk_forward_result", None)
    restored = ResearchOptimizationLoopResult.from_dict(old_dict)
    assert restored.best_walk_forward_result is None


# ===========================================================================
# C. Loop without walk-forward validator — existing behavior unchanged
# ===========================================================================


def test_loop_without_validator_same_iteration_count() -> None:
    c0 = _make_candidate(lookback=100)
    c1 = _make_candidate(lookback=126)
    exec_svc = _FakeExecutionService([_make_execution_result()] * 3)
    mut_svc = _FakeMutationService([
        _mutation_success(c0, c1),
        _mutation_success(c1, _make_candidate(lookback=150)),
    ])
    loop = ResearchOptimizationLoop(
        execution_service=exec_svc, mutation_service=mut_svc, max_iterations=3
    )
    result = loop.run(c0)
    assert len(result.iterations) == 3


def test_loop_without_validator_iterations_have_no_walk_forward_result() -> None:
    c0 = _make_candidate()
    exec_svc = _FakeExecutionService([_make_execution_result()])
    mut_svc = _FakeMutationService([])
    loop = ResearchOptimizationLoop(
        execution_service=exec_svc, mutation_service=mut_svc, max_iterations=1
    )
    result = loop.run(c0)
    assert all(it.walk_forward_result is None for it in result.iterations)


def test_loop_without_validator_best_walk_forward_result_is_none() -> None:
    c0 = _make_candidate()
    exec_svc = _FakeExecutionService([_make_execution_result()])
    mut_svc = _FakeMutationService([])
    loop = ResearchOptimizationLoop(
        execution_service=exec_svc, mutation_service=mut_svc, max_iterations=1
    )
    result = loop.run(c0)
    assert result.best_walk_forward_result is None


def test_loop_without_validator_best_selected_by_sharpe() -> None:
    c0 = _make_candidate(lookback=100)
    c1 = _make_candidate(lookback=126)
    c2 = _make_candidate(lookback=150)
    exec_svc = _FakeExecutionService([
        _make_execution_result(sharpe=0.5),
        _make_execution_result(sharpe=2.0),  # best
        _make_execution_result(sharpe=1.0),
    ])
    mut_svc = _FakeMutationService([
        _mutation_success(c0, c1),
        _mutation_success(c1, c2),
    ])
    loop = ResearchOptimizationLoop(
        execution_service=exec_svc, mutation_service=mut_svc, max_iterations=3
    )
    result = loop.run(c0)
    assert result.best_candidate is not None
    assert result.best_candidate.id == c1.id


# ===========================================================================
# D. Loop with walk-forward validator
# ===========================================================================


def test_loop_with_validator_evaluate_called_each_iteration() -> None:
    c0 = _make_candidate(lookback=100)
    c1 = _make_candidate(lookback=126)
    wf_results = [_make_wf_result(combined_score=60.0)] * 2
    fake_wf = _FakeWalkForwardValidator(wf_results)
    exec_svc = _FakeExecutionService([_make_execution_result()] * 2)
    mut_svc = _FakeMutationService([_mutation_success(c0, c1)])
    loop = ResearchOptimizationLoop(
        execution_service=exec_svc,
        mutation_service=mut_svc,
        max_iterations=2,
        walk_forward_validator=fake_wf,
    )
    loop.run(c0)
    assert fake_wf._call_count == 2


def test_loop_with_validator_result_stored_on_each_iteration() -> None:
    c0 = _make_candidate(lookback=100)
    c1 = _make_candidate(lookback=126)
    wfr0 = _make_wf_result(combined_score=50.0)
    wfr1 = _make_wf_result(combined_score=70.0)
    fake_wf = _FakeWalkForwardValidator([wfr0, wfr1])
    exec_svc = _FakeExecutionService([_make_execution_result()] * 2)
    mut_svc = _FakeMutationService([_mutation_success(c0, c1)])
    loop = ResearchOptimizationLoop(
        execution_service=exec_svc,
        mutation_service=mut_svc,
        max_iterations=2,
        walk_forward_validator=fake_wf,
    )
    result = loop.run(c0)
    assert result.iterations[0].walk_forward_result is wfr0
    assert result.iterations[1].walk_forward_result is wfr1


def test_loop_with_validator_best_walk_forward_result_stored_on_loop_result() -> None:
    c0 = _make_candidate(lookback=100)
    c1 = _make_candidate(lookback=126)
    wfr0 = _make_wf_result(combined_score=50.0)
    wfr1 = _make_wf_result(combined_score=70.0)  # best
    fake_wf = _FakeWalkForwardValidator([wfr0, wfr1])
    exec_svc = _FakeExecutionService([_make_execution_result()] * 2)
    mut_svc = _FakeMutationService([_mutation_success(c0, c1)])
    loop = ResearchOptimizationLoop(
        execution_service=exec_svc,
        mutation_service=mut_svc,
        max_iterations=2,
        walk_forward_validator=fake_wf,
    )
    result = loop.run(c0)
    assert result.best_walk_forward_result is not None
    assert result.best_walk_forward_result.combined_score == 70.0


def test_loop_with_validator_best_selected_by_combined_score_not_sharpe() -> None:
    """Iteration 0 has high Sharpe but low WF score; iteration 1 should be best."""
    c0 = _make_candidate(lookback=100)
    c1 = _make_candidate(lookback=126)
    c2 = _make_candidate(lookback=150)
    # Sharpe would select iteration 0 (Sharpe=3.0) but WF should select iteration 1
    exec_svc = _FakeExecutionService([
        _make_execution_result(sharpe=3.0),   # iter 0 — high Sharpe, low WF
        _make_execution_result(sharpe=0.5),   # iter 1 — low Sharpe, high WF (best)
        _make_execution_result(sharpe=1.0),   # iter 2
    ])
    wf_results = [
        _make_wf_result(combined_score=30.0),  # iter 0 — low WF score
        _make_wf_result(combined_score=85.0),  # iter 1 — high WF score → best
        _make_wf_result(combined_score=50.0),  # iter 2
    ]
    fake_wf = _FakeWalkForwardValidator(wf_results)
    mut_svc = _FakeMutationService([
        _mutation_success(c0, c1),
        _mutation_success(c1, c2),
    ])
    loop = ResearchOptimizationLoop(
        execution_service=exec_svc,
        mutation_service=mut_svc,
        max_iterations=3,
        walk_forward_validator=fake_wf,
    )
    result = loop.run(c0)
    assert result.best_candidate is not None
    assert result.best_candidate.id == c1.id
    assert result.best_walk_forward_result is not None
    assert result.best_walk_forward_result.combined_score == 85.0


def test_loop_with_validator_wf_warnings_propagate() -> None:
    c0 = _make_candidate()
    wfr = _make_wf_result(warnings=["high overfitting risk detected"])
    fake_wf = _FakeWalkForwardValidator([wfr])
    exec_svc = _FakeExecutionService([_make_execution_result()])
    mut_svc = _FakeMutationService([])
    loop = ResearchOptimizationLoop(
        execution_service=exec_svc,
        mutation_service=mut_svc,
        max_iterations=1,
        walk_forward_validator=fake_wf,
    )
    result = loop.run(c0)
    assert any("overfitting" in w for w in result.warnings)


def test_loop_with_validator_wf_infrastructure_failure_stops_loop() -> None:
    """WF infrastructure error (wfr.valid is False) stops the loop early."""
    c0 = _make_candidate(lookback=100)
    c1 = _make_candidate(lookback=126)
    failed_wfr = _make_failed_wf_result("backtest infrastructure error")
    fake_wf = _FakeWalkForwardValidator([
        _make_wf_result(combined_score=60.0),  # iter 0 — succeeds
        failed_wfr,                             # iter 1 — fails → stop
        _make_wf_result(combined_score=70.0),  # iter 2 — should never be reached
    ])
    exec_svc = _FakeExecutionService([_make_execution_result()] * 3)
    mut_svc = _FakeMutationService([_mutation_success(c0, c1)] * 2)
    loop = ResearchOptimizationLoop(
        execution_service=exec_svc,
        mutation_service=mut_svc,
        max_iterations=3,
        walk_forward_validator=fake_wf,
    )
    result = loop.run(c0)
    assert len(result.iterations) == 2
    assert fake_wf._call_count == 2


def test_loop_with_validator_wf_failure_errors_propagate() -> None:
    c0 = _make_candidate()
    failed_wfr = _make_failed_wf_result("infrastructure error")
    fake_wf = _FakeWalkForwardValidator([failed_wfr])
    exec_svc = _FakeExecutionService([_make_execution_result()])
    mut_svc = _FakeMutationService([])
    loop = ResearchOptimizationLoop(
        execution_service=exec_svc,
        mutation_service=mut_svc,
        max_iterations=3,
        walk_forward_validator=fake_wf,
    )
    result = loop.run(c0)
    assert len(result.errors) > 0
    assert any("infrastructure error" in e for e in result.errors)


def test_loop_with_validator_poor_oos_score_does_not_stop_loop() -> None:
    """A valid WF result with a low combined_score must not stop the loop."""
    c0 = _make_candidate(lookback=100)
    c1 = _make_candidate(lookback=126)
    c2 = _make_candidate(lookback=150)
    # All WF results have low scores but are infrastructure-valid
    fake_wf = _FakeWalkForwardValidator([
        _make_wf_result(combined_score=10.0),
        _make_wf_result(combined_score=5.0),
        _make_wf_result(combined_score=15.0),
    ])
    exec_svc = _FakeExecutionService([_make_execution_result()] * 3)
    mut_svc = _FakeMutationService([
        _mutation_success(c0, c1),
        _mutation_success(c1, c2),
    ])
    loop = ResearchOptimizationLoop(
        execution_service=exec_svc,
        mutation_service=mut_svc,
        max_iterations=3,
        walk_forward_validator=fake_wf,
    )
    result = loop.run(c0)
    # All 3 iterations should complete — poor WF score is not a stop condition
    assert len(result.iterations) == 3
    assert result.valid is True


def test_loop_with_validator_mutation_receives_execution_result() -> None:
    """Mutation service must receive the regular execution_result, not WF result."""
    c0 = _make_candidate(lookback=100)
    c1 = _make_candidate(lookback=126)
    er0 = _make_execution_result(sharpe=1.0)
    wfr = _make_wf_result()
    fake_wf = _FakeWalkForwardValidator([wfr, _make_wf_result()])
    exec_svc = _FakeExecutionService([er0, _make_execution_result()])
    mut_svc = _FakeMutationService([_mutation_success(c0, c1)])
    loop = ResearchOptimizationLoop(
        execution_service=exec_svc,
        mutation_service=mut_svc,
        max_iterations=2,
        walk_forward_validator=fake_wf,
    )
    loop.run(c0)
    # Mutation was called with er0 (the ResearchExecutionResult), not the WF result
    assert len(mut_svc._received_execution_results) == 1
    assert mut_svc._received_execution_results[0] is er0


def test_loop_with_validator_evaluate_receives_current_candidate() -> None:
    c0 = _make_candidate(lookback=100)
    c1 = _make_candidate(lookback=126)
    fake_wf = _FakeWalkForwardValidator([_make_wf_result(), _make_wf_result()])
    exec_svc = _FakeExecutionService([_make_execution_result()] * 2)
    mut_svc = _FakeMutationService([_mutation_success(c0, c1)])
    loop = ResearchOptimizationLoop(
        execution_service=exec_svc,
        mutation_service=mut_svc,
        max_iterations=2,
        walk_forward_validator=fake_wf,
    )
    loop.run(c0)
    assert fake_wf._received_candidates[0].id == c0.id
    assert fake_wf._received_candidates[1].id == c1.id


# ===========================================================================
# E. validation_window constructor — builds validator from execution_service
# ===========================================================================


def test_loop_validation_window_builds_validator_internally() -> None:
    """Passing validation_window should activate walk-forward validation."""
    c0 = _make_candidate(lookback=100)
    # With validation_window + 1 iteration:
    # - 1 main execute_candidate call
    # - 3 WF execute_candidate calls (train/val/oos via CandidateWindowExecutionService)
    # Total: 4 calls
    exec_svc = _FakeExecutionService([_make_execution_result()] * 4)
    mut_svc = _FakeMutationService([])
    loop = ResearchOptimizationLoop(
        execution_service=exec_svc,
        mutation_service=mut_svc,
        max_iterations=1,
        validation_window=_WINDOW,
    )
    result = loop.run(c0)
    assert len(result.iterations) == 1
    # Walk-forward result should be present when validation_window was provided
    assert result.iterations[0].walk_forward_result is not None


def test_loop_validation_window_ignored_if_validator_also_given() -> None:
    """Explicit walk_forward_validator takes precedence over validation_window."""
    c0 = _make_candidate()
    wfr = _make_wf_result(combined_score=99.0)
    fake_wf = _FakeWalkForwardValidator([wfr])
    exec_svc = _FakeExecutionService([_make_execution_result()])
    mut_svc = _FakeMutationService([])
    loop = ResearchOptimizationLoop(
        execution_service=exec_svc,
        mutation_service=mut_svc,
        max_iterations=1,
        walk_forward_validator=fake_wf,
        validation_window=_WINDOW,  # should be ignored since validator provided
    )
    result = loop.run(c0)
    # The fake_wf was used (score=99.0) not a freshly-built one from window
    assert result.iterations[0].walk_forward_result.combined_score == 99.0
    assert fake_wf._call_count == 1


# ===========================================================================
# F. Serialization round-trip
# ===========================================================================


def test_full_loop_result_round_trip_with_walk_forward() -> None:
    c0 = _make_candidate(lookback=100)
    c1 = _make_candidate(lookback=126)
    wfr0 = _make_wf_result(combined_score=55.0)
    wfr1 = _make_wf_result(combined_score=75.0)
    er0 = _make_execution_result(sharpe=1.0)
    er1 = _make_execution_result(sharpe=1.5)
    fake_wf = _FakeWalkForwardValidator([wfr0, wfr1])
    exec_svc = _FakeExecutionService([er0, er1])
    mut_svc = _FakeMutationService([_mutation_success(c0, c1)])
    loop = ResearchOptimizationLoop(
        execution_service=exec_svc,
        mutation_service=mut_svc,
        max_iterations=2,
        walk_forward_validator=fake_wf,
    )
    result = loop.run(c0)

    # Serialize and deserialize
    restored = ResearchOptimizationLoopResult.from_dict(result.to_dict())
    assert restored.best_walk_forward_result is not None
    assert restored.best_walk_forward_result.combined_score == 75.0
    assert len(restored.iterations) == 2
    assert restored.iterations[0].walk_forward_result is not None
    assert restored.iterations[0].walk_forward_result.combined_score == 55.0


def test_old_loop_result_json_round_trip_without_new_fields() -> None:
    """JSON saved before Phase 18D (no walk_forward_result fields) must deserialize cleanly."""
    c0 = _make_candidate()
    er = _make_execution_result()
    it = ResearchOptimizationIteration(
        iteration_number=0,
        candidate=c0,
        execution_result=er,
        mutation_result=None,
    )
    result = ResearchOptimizationLoopResult(
        iterations=[it],
        best_candidate=c0,
        best_execution_result=er,
    )
    d = result.to_dict()
    # Simulate old JSON by removing new keys
    d.pop("best_walk_forward_result", None)
    for iter_dict in d["iterations"]:
        iter_dict.pop("walk_forward_result", None)

    restored = ResearchOptimizationLoopResult.from_dict(d)
    assert restored.best_walk_forward_result is None
    assert restored.iterations[0].walk_forward_result is None


# ===========================================================================
# G. No network calls
# ===========================================================================


def test_no_network_calls_with_walk_forward_validator() -> None:
    original_getaddrinfo = socket.getaddrinfo

    def _block(*args: Any, **kwargs: Any) -> None:
        raise AssertionError(f"Network call attempted: {args}")

    socket.getaddrinfo = _block  # type: ignore[assignment]
    try:
        c0 = _make_candidate()
        wfr = _make_wf_result()
        fake_wf = _FakeWalkForwardValidator([wfr])
        exec_svc = _FakeExecutionService([_make_execution_result()])
        mut_svc = _FakeMutationService([])
        loop = ResearchOptimizationLoop(
            execution_service=exec_svc,
            mutation_service=mut_svc,
            max_iterations=1,
            walk_forward_validator=fake_wf,
        )
        loop.run(c0)
    finally:
        socket.getaddrinfo = original_getaddrinfo


# ===========================================================================
# H. Determinism
# ===========================================================================


def test_walk_forward_loop_is_deterministic() -> None:
    c0 = _make_candidate(lookback=100)
    c1 = _make_candidate(lookback=126)

    def _run_once() -> ResearchOptimizationLoopResult:
        wf_results = [_make_wf_result(combined_score=60.0), _make_wf_result(combined_score=80.0)]
        fake_wf = _FakeWalkForwardValidator(wf_results)
        exec_svc = _FakeExecutionService([_make_execution_result()] * 2)
        mut_svc = _FakeMutationService([_mutation_success(c0, c1)])
        loop = ResearchOptimizationLoop(
            execution_service=exec_svc,
            mutation_service=mut_svc,
            max_iterations=2,
            walk_forward_validator=fake_wf,
        )
        return loop.run(c0)

    r1 = _run_once()
    r2 = _run_once()
    assert r1.best_candidate is not None
    assert r2.best_candidate is not None
    assert r1.best_candidate.id == r2.best_candidate.id
    assert r1.best_walk_forward_result is not None
    assert r2.best_walk_forward_result is not None
    assert r1.best_walk_forward_result.combined_score == r2.best_walk_forward_result.combined_score
