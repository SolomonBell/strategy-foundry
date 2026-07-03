"""Tests for ResearchOptimizationLoop, ResearchOptimizationIteration,
ResearchOptimizationLoopResult, and ResearchExecutionService.execute_candidate()
— Phase 15A.

TDD: these tests are written before the implementation.

Coverage:
  - ResearchOptimizationIteration: fields, to_dict, from_dict.
  - ResearchOptimizationLoopResult: fields, valid property, to_dict, from_dict.
  - ResearchOptimizationLoop: constructor, run(), iteration sequencing, early stop.
  - ResearchExecutionService.execute_candidate(): no LLM, adapter error, stages.
  - Best candidate selection across iterations.
  - No network calls.
"""

from __future__ import annotations

import socket
import uuid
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
from src.research_pipeline.research_pipeline_run import ResearchPipelineRun
from src.research_pipeline.research_pipeline_service import ResearchPipelineResult
from src.scoring.score_engine import ScoringResult


# ---------------------------------------------------------------------------
# Candidate fixture (same dict-based approach as mutation service tests)
# ---------------------------------------------------------------------------

def _base_candidate_dict(*, lookback: int = 100) -> dict:
    return {
        "id": str(uuid.uuid4()),
        "name": "opt-loop-test-strategy",
        "description": "Candidate used in optimization loop tests.",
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
            "description": "Single momentum factor.",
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


def _make_candidate(*, lookback: int = 100) -> ResearchCandidate:
    return ResearchCandidate.from_dict(_base_candidate_dict(lookback=lookback))


# ---------------------------------------------------------------------------
# Backtest / scoring / analysis fixtures
# ---------------------------------------------------------------------------

_HYP = HypothesisPromptOutput(
    hypothesis="Momentum persists over multi-month windows.",
    rationale="Jegadeesh and Titman (1993).",
    expected_edge="Systematic momentum premium.",
    risks=["factor crowding"],
)

_INPUT = StrategyGenerationInput(hypothesis="Momentum persists over multi-month windows.", universe=["SPY"])


def _make_backtest_result(
    *,
    sharpe: float = 1.0,
    total_trades: float = 50.0,
    status: BacktestStatus = BacktestStatus.COMPLETED,
) -> BacktestExecutionResult:
    return BacktestExecutionResult(
        engine_name="fake-engine",
        strategy_name="opt-loop-test-strategy",
        status=status,
        metrics={"sharpe_ratio": sharpe, "total_trades": total_trades, "cagr_pct": 8.0},
    )


def _make_score_result() -> ScoringResult:
    return ScoringResult(
        score=70.0,
        passed=True,
        failure_reasons=[],
        warnings=[],
        metric_scores={"sharpe": 20.0},
        strategy_return_pct=8.0,
        benchmark_symbol="SPY",
        benchmark_return_pct=6.0,
        excess_return_pct=2.0,
        outperformed_benchmark=True,
    )


def _make_analysis_report() -> AnalysisReport:
    return AnalysisReport(
        strategy_name="opt-loop-test-strategy",
        executive_summary="Solid momentum strategy.",
        overall_assessment="acceptable",
        strengths=["consistent"],
        weaknesses=[],
        risk_assessment="moderate",
        benchmark_assessment="outperforms",
        suggested_improvements=[],
        warnings=[],
        confidence_score=0.8,
        supporting_metrics={"sharpe_ratio": 1.0},
    )


def _make_pipeline_run() -> ResearchPipelineRun:
    result = ResearchPipelineResult(hypothesis=_HYP, research_candidate=None, strategy_spec=None)
    return ResearchPipelineRun.create(input=_INPUT, result=result)


def _make_execution_result(*, sharpe: float = 1.0, total_trades: float = 50.0) -> ResearchExecutionResult:
    return ResearchExecutionResult(
        pipeline_run=_make_pipeline_run(),
        execution_result=_make_backtest_result(sharpe=sharpe, total_trades=total_trades),
        score_result=_make_score_result(),
        analysis_report=_make_analysis_report(),
        errors=[],
        warnings=[],
    )


def _make_failed_execution_result() -> ResearchExecutionResult:
    return ResearchExecutionResult(
        pipeline_run=_make_pipeline_run(),
        execution_result=None,
        score_result=None,
        analysis_report=None,
        errors=["backtest stage failed: engine error"],
        warnings=[],
    )


# ---------------------------------------------------------------------------
# Fake services for loop tests
# ---------------------------------------------------------------------------


class _FakeExecutionService(ResearchExecutionService):
    """Pre-configured execute_candidate() results. Does not call super().__init__."""

    def __init__(self, results: list[ResearchExecutionResult]) -> None:
        self._results = results
        self._calls: list[ResearchCandidate] = []
        self._call_count = 0

    def execute_candidate(
        self,
        candidate: ResearchCandidate,
        metadata: dict[str, Any] | None = None,
    ) -> ResearchExecutionResult:
        self._calls.append(candidate)
        result = self._results[self._call_count]
        self._call_count += 1
        return result


class _FakeMutationService(ResearchCandidateMutationService):
    """Pre-configured mutate() results. Does not call super().__init__."""

    def __init__(self, results: list[ResearchCandidateMutationResult]) -> None:
        self._results = results
        self._call_count = 0

    def mutate(
        self,
        candidate: ResearchCandidate,
        execution_result: ResearchExecutionResult,
    ) -> ResearchCandidateMutationResult:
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
        errors=["lookback already at maximum"],
    )


# ---------------------------------------------------------------------------
# Fake runners for execute_candidate() unit tests
# ---------------------------------------------------------------------------


class _RecordingPipelineRunner:
    """Records how many times run() was called; should NOT be called."""

    def __init__(self) -> None:
        self.call_count = 0

    def run(self, *args: Any, **kwargs: Any) -> ResearchPipelineRun:
        self.call_count += 1
        raise AssertionError("pipeline_runner.run() must not be called in execute_candidate()")


class _FakeBacktestRunner:
    def __init__(self, result: BacktestExecutionResult) -> None:
        self._result = result
        self.calls: list[Any] = []

    def run(self, spec: Any) -> BacktestExecutionResult:
        self.calls.append(spec)
        return self._result


class _FakeScoreProvider:
    def __init__(self, result: ScoringResult) -> None:
        self._result = result
        self.calls: list[Any] = []

    def score(self, execution_result: Any, **_kwargs: Any) -> ScoringResult:
        self.calls.append(execution_result)
        return self._result


class _FakeAnalysisProvider:
    def __init__(self, result: AnalysisReport) -> None:
        self._result = result
        self.calls: list[Any] = []

    def analyze(self, spec: Any, execution_result: Any, score_result: Any) -> AnalysisReport:
        self.calls.append((spec, execution_result, score_result))
        return self._result


def _make_exec_service(
    *,
    pipeline_runner: Any = None,
    backtest_result: BacktestExecutionResult | None = None,
    score_result: ScoringResult | None = None,
    analysis_result: AnalysisReport | None = None,
) -> tuple[ResearchExecutionService, _RecordingPipelineRunner, _FakeBacktestRunner, _FakeScoreProvider, _FakeAnalysisProvider]:
    recorder = pipeline_runner if pipeline_runner is not None else _RecordingPipelineRunner()
    bt = backtest_result or _make_backtest_result()
    sc = score_result or _make_score_result()
    an = analysis_result or _make_analysis_report()
    fake_bt = _FakeBacktestRunner(bt)
    fake_sc = _FakeScoreProvider(sc)
    fake_an = _FakeAnalysisProvider(an)
    svc = ResearchExecutionService(
        pipeline_runner=recorder,
        backtest_runner=fake_bt,
        score_provider=fake_sc,
        analysis_provider=fake_an,
    )
    return svc, recorder, fake_bt, fake_sc, fake_an


# ---------------------------------------------------------------------------
# Import the new classes (will fail until implemented)
# ---------------------------------------------------------------------------

from src.research_pipeline.research_optimization_loop import (  # noqa: E402
    ResearchOptimizationIteration,
    ResearchOptimizationLoop,
    ResearchOptimizationLoopResult,
)


# ===========================================================================
# A. ResearchOptimizationIteration
# ===========================================================================


def test_iteration_iteration_number_stored() -> None:
    candidate = _make_candidate()
    er = _make_execution_result()
    it = ResearchOptimizationIteration(
        iteration_number=2,
        candidate=candidate,
        execution_result=er,
        mutation_result=None,
    )
    assert it.iteration_number == 2


def test_iteration_candidate_stored() -> None:
    candidate = _make_candidate()
    er = _make_execution_result()
    it = ResearchOptimizationIteration(
        iteration_number=0,
        candidate=candidate,
        execution_result=er,
        mutation_result=None,
    )
    assert it.candidate is candidate


def test_iteration_execution_result_stored() -> None:
    candidate = _make_candidate()
    er = _make_execution_result()
    it = ResearchOptimizationIteration(
        iteration_number=0,
        candidate=candidate,
        execution_result=er,
        mutation_result=None,
    )
    assert it.execution_result is er


def test_iteration_mutation_result_stored() -> None:
    original = _make_candidate()
    mutated = _make_candidate(lookback=126)
    er = _make_execution_result()
    mr = _mutation_success(original, mutated)
    it = ResearchOptimizationIteration(
        iteration_number=0,
        candidate=original,
        execution_result=er,
        mutation_result=mr,
    )
    assert it.mutation_result is mr


def test_iteration_mutation_result_can_be_none() -> None:
    candidate = _make_candidate()
    er = _make_execution_result()
    it = ResearchOptimizationIteration(
        iteration_number=0,
        candidate=candidate,
        execution_result=er,
        mutation_result=None,
    )
    assert it.mutation_result is None


def test_iteration_to_dict_includes_iteration_number() -> None:
    candidate = _make_candidate()
    er = _make_execution_result()
    it = ResearchOptimizationIteration(
        iteration_number=1,
        candidate=candidate,
        execution_result=er,
        mutation_result=None,
    )
    d = it.to_dict()
    assert d["iteration_number"] == 1


def test_iteration_to_dict_includes_candidate() -> None:
    candidate = _make_candidate()
    er = _make_execution_result()
    it = ResearchOptimizationIteration(
        iteration_number=0,
        candidate=candidate,
        execution_result=er,
        mutation_result=None,
    )
    d = it.to_dict()
    assert d["candidate"] == candidate.to_dict()


def test_iteration_to_dict_mutation_result_none() -> None:
    candidate = _make_candidate()
    er = _make_execution_result()
    it = ResearchOptimizationIteration(
        iteration_number=0,
        candidate=candidate,
        execution_result=er,
        mutation_result=None,
    )
    d = it.to_dict()
    assert d["mutation_result"] is None


def test_iteration_from_dict_round_trip_with_mutation() -> None:
    original = _make_candidate()
    mutated = _make_candidate(lookback=126)
    er = _make_execution_result()
    mr = _mutation_success(original, mutated)
    it = ResearchOptimizationIteration(
        iteration_number=2,
        candidate=original,
        execution_result=er,
        mutation_result=mr,
    )
    restored = ResearchOptimizationIteration.from_dict(it.to_dict())
    assert restored.iteration_number == 2
    assert restored.candidate.name == original.name
    assert restored.mutation_result is not None
    assert restored.mutation_result.mutated_candidate is not None


def test_iteration_from_dict_round_trip_none_mutation() -> None:
    candidate = _make_candidate()
    er = _make_execution_result()
    it = ResearchOptimizationIteration(
        iteration_number=0,
        candidate=candidate,
        execution_result=er,
        mutation_result=None,
    )
    restored = ResearchOptimizationIteration.from_dict(it.to_dict())
    assert restored.iteration_number == 0
    assert restored.mutation_result is None


# ===========================================================================
# B. ResearchOptimizationLoopResult
# ===========================================================================


def test_loop_result_iterations_stored() -> None:
    candidate = _make_candidate()
    er = _make_execution_result()
    it = ResearchOptimizationIteration(
        iteration_number=0, candidate=candidate, execution_result=er, mutation_result=None
    )
    result = ResearchOptimizationLoopResult(
        iterations=[it], best_candidate=candidate, best_execution_result=er
    )
    assert result.iterations == [it]


def test_loop_result_best_candidate_stored() -> None:
    candidate = _make_candidate()
    er = _make_execution_result()
    result = ResearchOptimizationLoopResult(
        iterations=[], best_candidate=candidate, best_execution_result=er
    )
    assert result.best_candidate is candidate


def test_loop_result_best_execution_stored() -> None:
    er = _make_execution_result()
    result = ResearchOptimizationLoopResult(
        iterations=[], best_candidate=None, best_execution_result=er
    )
    assert result.best_execution_result is er


def test_loop_result_best_candidate_can_be_none() -> None:
    result = ResearchOptimizationLoopResult(
        iterations=[], best_candidate=None, best_execution_result=None
    )
    assert result.best_candidate is None


def test_loop_result_errors_field() -> None:
    result = ResearchOptimizationLoopResult(
        iterations=[], best_candidate=None, best_execution_result=None, errors=["oops"]
    )
    assert result.errors == ["oops"]


def test_loop_result_warnings_field() -> None:
    result = ResearchOptimizationLoopResult(
        iterations=[], best_candidate=None, best_execution_result=None, warnings=["note"]
    )
    assert result.warnings == ["note"]


def test_loop_result_valid_no_errors() -> None:
    result = ResearchOptimizationLoopResult(
        iterations=[], best_candidate=None, best_execution_result=None
    )
    assert result.valid is True


def test_loop_result_invalid_with_errors() -> None:
    result = ResearchOptimizationLoopResult(
        iterations=[], best_candidate=None, best_execution_result=None, errors=["stage failed"]
    )
    assert result.valid is False


def test_loop_result_round_trip() -> None:
    candidate = _make_candidate()
    er = _make_execution_result()
    it = ResearchOptimizationIteration(
        iteration_number=0, candidate=candidate, execution_result=er, mutation_result=None
    )
    result = ResearchOptimizationLoopResult(
        iterations=[it],
        best_candidate=candidate,
        best_execution_result=er,
        errors=[],
        warnings=["w1"],
    )
    restored = ResearchOptimizationLoopResult.from_dict(result.to_dict())
    assert len(restored.iterations) == 1
    assert restored.iterations[0].iteration_number == 0
    assert restored.best_candidate is not None
    assert restored.best_candidate.name == candidate.name
    assert restored.best_execution_result is not None
    assert restored.warnings == ["w1"]
    assert restored.errors == []


def test_loop_result_round_trip_none_best() -> None:
    result = ResearchOptimizationLoopResult(
        iterations=[], best_candidate=None, best_execution_result=None
    )
    restored = ResearchOptimizationLoopResult.from_dict(result.to_dict())
    assert restored.best_candidate is None
    assert restored.best_execution_result is None
    assert restored.iterations == []


# ===========================================================================
# C. ResearchOptimizationLoop.run()
# ===========================================================================


def test_loop_default_max_iterations_is_3() -> None:
    c0 = _make_candidate()
    exec_svc = _FakeExecutionService([_make_execution_result()] * 3)
    mut_svc = _FakeMutationService(
        [_mutation_success(c0, _make_candidate(lookback=126))] * 2
    )
    loop = ResearchOptimizationLoop(execution_service=exec_svc, mutation_service=mut_svc)
    result = loop.run(c0)
    assert len(result.iterations) == 3


def test_loop_custom_max_iterations() -> None:
    c0 = _make_candidate()
    exec_svc = _FakeExecutionService([_make_execution_result()] * 5)
    mut_svc = _FakeMutationService(
        [_mutation_success(c0, _make_candidate(lookback=126))] * 4
    )
    loop = ResearchOptimizationLoop(
        execution_service=exec_svc, mutation_service=mut_svc, max_iterations=5
    )
    result = loop.run(c0)
    assert len(result.iterations) == 5


def test_loop_single_iteration() -> None:
    c0 = _make_candidate()
    exec_svc = _FakeExecutionService([_make_execution_result()])
    mut_svc = _FakeMutationService([])
    loop = ResearchOptimizationLoop(
        execution_service=exec_svc, mutation_service=mut_svc, max_iterations=1
    )
    result = loop.run(c0)
    assert len(result.iterations) == 1
    assert result.iterations[0].mutation_result is None


def test_loop_iteration_numbers_sequential() -> None:
    c0 = _make_candidate()
    c1 = _make_candidate(lookback=126)
    c2 = _make_candidate(lookback=150)
    exec_svc = _FakeExecutionService([_make_execution_result()] * 3)
    mut_svc = _FakeMutationService([
        _mutation_success(c0, c1),
        _mutation_success(c1, c2),
    ])
    loop = ResearchOptimizationLoop(
        execution_service=exec_svc, mutation_service=mut_svc, max_iterations=3
    )
    result = loop.run(c0)
    assert [it.iteration_number for it in result.iterations] == [0, 1, 2]


def test_loop_last_iteration_mutation_result_is_none() -> None:
    c0 = _make_candidate()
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
    assert result.iterations[-1].mutation_result is None


def test_loop_non_last_iterations_have_mutation_result() -> None:
    c0 = _make_candidate()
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
    for it in result.iterations[:-1]:
        assert it.mutation_result is not None


def test_loop_candidate_evolves_each_iteration() -> None:
    c0 = _make_candidate(lookback=100)
    c1 = _make_candidate(lookback=126)
    c2 = _make_candidate(lookback=150)
    exec_svc = _FakeExecutionService([_make_execution_result()] * 3)
    mut_svc = _FakeMutationService([
        _mutation_success(c0, c1),
        _mutation_success(c1, c2),
    ])
    loop = ResearchOptimizationLoop(
        execution_service=exec_svc, mutation_service=mut_svc, max_iterations=3
    )
    result = loop.run(c0)
    assert result.iterations[0].candidate.id == c0.id
    assert result.iterations[1].candidate.id == c1.id
    assert result.iterations[2].candidate.id == c2.id


def test_loop_execute_candidate_called_per_iteration() -> None:
    c0 = _make_candidate()
    c1 = _make_candidate(lookback=126)
    exec_svc = _FakeExecutionService([_make_execution_result()] * 3)
    mut_svc = _FakeMutationService([
        _mutation_success(c0, c1),
        _mutation_success(c1, _make_candidate(lookback=150)),
    ])
    loop = ResearchOptimizationLoop(
        execution_service=exec_svc, mutation_service=mut_svc, max_iterations=3
    )
    loop.run(c0)
    assert exec_svc._call_count == 3


def test_loop_stops_on_failed_execution() -> None:
    c0 = _make_candidate()
    exec_svc = _FakeExecutionService([
        _make_execution_result(),
        _make_failed_execution_result(),
        _make_execution_result(),  # should never be reached
    ])
    c1 = _make_candidate(lookback=126)
    mut_svc = _FakeMutationService([_mutation_success(c0, c1)])
    loop = ResearchOptimizationLoop(
        execution_service=exec_svc, mutation_service=mut_svc, max_iterations=3
    )
    result = loop.run(c0)
    assert len(result.iterations) == 2
    assert exec_svc._call_count == 2


def test_loop_failed_execution_records_iteration() -> None:
    c0 = _make_candidate()
    exec_svc = _FakeExecutionService([_make_failed_execution_result()])
    mut_svc = _FakeMutationService([])
    loop = ResearchOptimizationLoop(
        execution_service=exec_svc, mutation_service=mut_svc, max_iterations=3
    )
    result = loop.run(c0)
    assert len(result.iterations) == 1
    assert result.iterations[0].execution_result.valid is False


def test_loop_result_invalid_on_failed_execution() -> None:
    c0 = _make_candidate()
    exec_svc = _FakeExecutionService([_make_failed_execution_result()])
    mut_svc = _FakeMutationService([])
    loop = ResearchOptimizationLoop(
        execution_service=exec_svc, mutation_service=mut_svc, max_iterations=3
    )
    result = loop.run(c0)
    assert result.valid is False
    assert len(result.errors) > 0


def test_loop_stops_on_failed_mutation() -> None:
    c0 = _make_candidate()
    exec_svc = _FakeExecutionService([_make_execution_result()] * 2)
    mut_svc = _FakeMutationService([_mutation_failure(c0)])
    loop = ResearchOptimizationLoop(
        execution_service=exec_svc, mutation_service=mut_svc, max_iterations=3
    )
    result = loop.run(c0)
    # One iteration recorded (execution succeeded, mutation failed — no next candidate)
    assert len(result.iterations) == 1
    assert exec_svc._call_count == 1


def test_loop_failed_mutation_records_iteration() -> None:
    c0 = _make_candidate()
    exec_svc = _FakeExecutionService([_make_execution_result()])
    mut_svc = _FakeMutationService([_mutation_failure(c0)])
    loop = ResearchOptimizationLoop(
        execution_service=exec_svc, mutation_service=mut_svc, max_iterations=3
    )
    result = loop.run(c0)
    assert result.iterations[0].mutation_result is not None
    assert result.iterations[0].mutation_result.valid is False


def test_loop_result_valid_on_clean_completion() -> None:
    c0 = _make_candidate()
    c1 = _make_candidate(lookback=126)
    exec_svc = _FakeExecutionService([_make_execution_result()] * 2)
    mut_svc = _FakeMutationService([_mutation_success(c0, c1)])
    loop = ResearchOptimizationLoop(
        execution_service=exec_svc, mutation_service=mut_svc, max_iterations=2
    )
    result = loop.run(c0)
    assert result.valid is True
    assert result.errors == []


def test_loop_best_candidate_highest_sharpe() -> None:
    """Iteration 1 has highest Sharpe (1.8) — it should be 'best'."""
    c0 = _make_candidate(lookback=100)
    c1 = _make_candidate(lookback=126)
    c2 = _make_candidate(lookback=150)
    exec_svc = _FakeExecutionService([
        _make_execution_result(sharpe=0.5),   # iteration 0
        _make_execution_result(sharpe=1.8),   # iteration 1 — best
        _make_execution_result(sharpe=0.9),   # iteration 2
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
    assert result.best_execution_result is not None
    bt = result.best_execution_result.execution_result
    assert bt is not None
    assert bt.metrics["sharpe_ratio"] == 1.8


def test_loop_best_candidate_last_when_no_sharpe() -> None:
    """No Sharpe metrics → best is the last successful iteration."""
    c0 = _make_candidate(lookback=100)
    c1 = _make_candidate(lookback=126)
    c2 = _make_candidate(lookback=150)

    def _no_sharpe_result() -> ResearchExecutionResult:
        return ResearchExecutionResult(
            pipeline_run=_make_pipeline_run(),
            execution_result=BacktestExecutionResult(
                engine_name="fake",
                strategy_name="test",
                status=BacktestStatus.COMPLETED,
                metrics={"total_trades": 50.0},  # no sharpe_ratio key
            ),
            score_result=_make_score_result(),
            analysis_report=_make_analysis_report(),
            errors=[],
            warnings=[],
        )

    exec_svc = _FakeExecutionService([_no_sharpe_result() for _ in range(3)])
    mut_svc = _FakeMutationService([
        _mutation_success(c0, c1),
        _mutation_success(c1, c2),
    ])
    loop = ResearchOptimizationLoop(
        execution_service=exec_svc, mutation_service=mut_svc, max_iterations=3
    )
    result = loop.run(c0)
    assert result.best_candidate is not None
    assert result.best_candidate.id == c2.id


def test_loop_best_candidate_none_when_all_failed() -> None:
    c0 = _make_candidate()
    exec_svc = _FakeExecutionService([_make_failed_execution_result()])
    mut_svc = _FakeMutationService([])
    loop = ResearchOptimizationLoop(
        execution_service=exec_svc, mutation_service=mut_svc, max_iterations=3
    )
    result = loop.run(c0)
    assert result.best_candidate is None
    assert result.best_execution_result is None


def test_loop_does_not_call_pipeline_runner() -> None:
    """ResearchOptimizationLoop must never trigger the LLM pipeline."""
    c0 = _make_candidate()
    exec_svc = _FakeExecutionService([_make_execution_result()])
    mut_svc = _FakeMutationService([])
    loop = ResearchOptimizationLoop(
        execution_service=exec_svc, mutation_service=mut_svc, max_iterations=1
    )
    loop.run(c0)
    # _FakeExecutionService.execute_candidate() never calls pipeline_runner.run()
    # This test verifies the loop uses execute_candidate, not execute.
    assert exec_svc._call_count == 1


def test_loop_initial_candidate_is_first_iteration_candidate() -> None:
    c0 = _make_candidate()
    exec_svc = _FakeExecutionService([_make_execution_result()] * 2)
    mut_svc = _FakeMutationService([_mutation_success(c0, _make_candidate(lookback=126))])
    loop = ResearchOptimizationLoop(
        execution_service=exec_svc, mutation_service=mut_svc, max_iterations=2
    )
    result = loop.run(c0)
    assert result.iterations[0].candidate.id == c0.id


# ===========================================================================
# D. ResearchExecutionService.execute_candidate()
# ===========================================================================


def test_execute_candidate_returns_execution_result() -> None:
    candidate = _make_candidate()
    svc, _, _, _, _ = _make_exec_service()
    result = svc.execute_candidate(candidate)
    assert isinstance(result, ResearchExecutionResult)


def test_execute_candidate_pipeline_runner_not_called() -> None:
    """execute_candidate() must never invoke the LLM pipeline runner."""
    candidate = _make_candidate()
    recorder = _RecordingPipelineRunner()
    svc, _, _, _, _ = _make_exec_service(pipeline_runner=recorder)
    svc.execute_candidate(candidate)
    assert recorder.call_count == 0


def test_execute_candidate_pipeline_run_has_candidate() -> None:
    candidate = _make_candidate()
    svc, _, _, _, _ = _make_exec_service()
    result = svc.execute_candidate(candidate)
    assert result.pipeline_run.result.research_candidate is not None
    assert result.pipeline_run.result.research_candidate.id == candidate.id


def test_execute_candidate_pipeline_run_has_strategy_spec() -> None:
    candidate = _make_candidate()
    svc, _, _, _, _ = _make_exec_service()
    result = svc.execute_candidate(candidate)
    assert result.pipeline_run.result.strategy_spec is not None


def test_execute_candidate_pipeline_run_no_hypothesis() -> None:
    """Synthetic pipeline run should have hypothesis=None (no LLM ran)."""
    candidate = _make_candidate()
    svc, _, _, _, _ = _make_exec_service()
    result = svc.execute_candidate(candidate)
    assert result.pipeline_run.result.hypothesis is None


def test_execute_candidate_backtest_runner_called() -> None:
    candidate = _make_candidate()
    svc, _, fake_bt, _, _ = _make_exec_service()
    svc.execute_candidate(candidate)
    assert len(fake_bt.calls) == 1


def test_execute_candidate_scoring_called() -> None:
    candidate = _make_candidate()
    svc, _, _, fake_sc, _ = _make_exec_service()
    svc.execute_candidate(candidate)
    assert len(fake_sc.calls) == 1


def test_execute_candidate_analysis_called() -> None:
    candidate = _make_candidate()
    svc, _, _, _, fake_an = _make_exec_service()
    svc.execute_candidate(candidate)
    assert len(fake_an.calls) == 1


def test_execute_candidate_result_is_valid_on_success() -> None:
    candidate = _make_candidate()
    svc, _, _, _, _ = _make_exec_service()
    result = svc.execute_candidate(candidate)
    assert result.valid is True


def test_execute_candidate_adapter_error_returns_error_result() -> None:
    """A candidate that fails adapter conversion should return an error result."""
    # All-unsupported-type candidate (VOLATILITY has no QuantDSL bridge) forces adapter error.
    bad_dict = _base_candidate_dict()
    bad_dict["alpha_model"]["factors"] = [{
        "name": "vol-factor",
        "factor_type": "volatility",
        "lookback": 20,
        "weight": 1.0,
        "direction": "positive",
    }]
    bad_candidate = ResearchCandidate.from_dict(bad_dict)
    svc, _, _, _, _ = _make_exec_service()
    result = svc.execute_candidate(bad_candidate)
    assert result.valid is False
    assert len(result.errors) > 0
    assert result.execution_result is None


def test_execute_candidate_backtest_failure_returns_partial_result() -> None:
    candidate = _make_candidate()
    failed_bt = _make_backtest_result(status=BacktestStatus.FAILED)
    svc, _, _, _, _ = _make_exec_service(backtest_result=failed_bt)
    result = svc.execute_candidate(candidate)
    assert result.valid is False
    assert result.execution_result is not None
    assert result.score_result is None


def test_execute_candidate_metadata_in_pipeline_run() -> None:
    candidate = _make_candidate()
    svc, _, _, _, _ = _make_exec_service()
    result = svc.execute_candidate(candidate, metadata={"run_tag": "opt-loop"})
    assert result.pipeline_run.metadata.get("run_tag") == "opt-loop"


# ===========================================================================
# E. Package imports
# ===========================================================================


def test_package_exports_optimization_loop() -> None:
    from src.research_pipeline import ResearchOptimizationLoop  # noqa: F401


def test_package_exports_optimization_iteration() -> None:
    from src.research_pipeline import ResearchOptimizationIteration  # noqa: F401


def test_package_exports_optimization_loop_result() -> None:
    from src.research_pipeline import ResearchOptimizationLoopResult  # noqa: F401


def test_no_network_calls() -> None:
    original_getaddrinfo = socket.getaddrinfo

    def _block(*args: Any, **kwargs: Any) -> None:
        raise AssertionError(f"Network call attempted during test: {args}")

    socket.getaddrinfo = _block  # type: ignore[assignment]
    try:
        candidate = _make_candidate()
        exec_svc = _FakeExecutionService([_make_execution_result()])
        mut_svc = _FakeMutationService([])
        loop = ResearchOptimizationLoop(
            execution_service=exec_svc, mutation_service=mut_svc, max_iterations=1
        )
        loop.run(candidate)
    finally:
        socket.getaddrinfo = original_getaddrinfo
