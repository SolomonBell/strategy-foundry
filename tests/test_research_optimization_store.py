"""Tests for ResearchOptimizationStore and ResearchOptimizationLoopResult id/created_at
— Phase 15B.

TDD: these tests are written before the implementation.

Coverage:
  - ResearchOptimizationLoopResult.id auto-generated and round-trips.
  - ResearchOptimizationLoopResult.created_at auto-generated UTC and round-trips.
  - ResearchOptimizationStore.save: returns Path, writes {result_id}.json.
  - ResearchOptimizationStore.load: restores all fields.
  - ResearchOptimizationStore.load: restores initial candidate (iterations[0].candidate).
  - ResearchOptimizationStore.load: restores best_candidate and best_execution_result.
  - ResearchOptimizationStore.load: restores nested backtest metrics in execution_result.
  - ResearchOptimizationStore.load: restores nested mutation_result with mutated_candidate.
  - ResearchOptimizationStore.list_results: ordered by created_at.
  - ResearchOptimizationStore.exists: true/false.
  - ResearchOptimizationStore.load: raises FileNotFoundError for missing id.
  - ResearchOptimizationStore.list_results: skips corrupt JSON silently.
  - No network calls during store operations.
  - Package-level export of ResearchOptimizationStore.
"""

from __future__ import annotations

import json
import socket
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.analysis.analysis_report import AnalysisReport
from src.backtesting.results import BacktestExecutionResult, BacktestStatus
from src.llm.contracts import HypothesisPromptOutput, StrategyGenerationInput
from src.research_candidate.model import ResearchCandidate
from src.research_pipeline.research_candidate_mutation_service import (
    ResearchCandidateMutationResult,
)
from src.research_pipeline.research_execution_service import ResearchExecutionResult
from src.research_pipeline.research_optimization_loop import (
    ResearchOptimizationIteration,
    ResearchOptimizationLoopResult,
)
from src.research_pipeline.research_pipeline_run import ResearchPipelineRun
from src.research_pipeline.research_pipeline_service import ResearchPipelineResult
from src.scoring.score_engine import ScoringResult


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

_HYP = HypothesisPromptOutput(
    hypothesis="Momentum persists over multi-month windows.",
    rationale="Jegadeesh and Titman (1993).",
    expected_edge="Systematic momentum premium.",
    risks=[],
)
_INPUT = StrategyGenerationInput(
    hypothesis="Momentum persists over multi-month windows.", universe=["SPY"]
)


def _base_candidate_dict(*, candidate_id: str | None = None, lookback: int = 100) -> dict:
    return {
        "id": candidate_id or str(uuid.uuid4()),
        "name": "store-test-strategy",
        "description": "Candidate for optimization store tests.",
        "status": "draft",
        "tags": [],
        "notes": [],
        "hypothesis": {
            "title": "Momentum Persistence",
            "statement": "Past winners continue to outperform.",
            "rationale": "Academic literature.",
            "expected_edge": "Momentum premium.",
            "risks": [],
        },
        "alpha_model": {
            "name": "single-factor-alpha",
            "description": f"Single momentum factor (lookback={lookback}).",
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


def _make_pipeline_run() -> ResearchPipelineRun:
    result = ResearchPipelineResult(hypothesis=_HYP, research_candidate=None, strategy_spec=None)
    return ResearchPipelineRun.create(input=_INPUT, result=result)


def _make_backtest_result(*, sharpe: float = 1.0) -> BacktestExecutionResult:
    return BacktestExecutionResult(
        engine_name="fake-engine",
        strategy_name="store-test-strategy",
        status=BacktestStatus.COMPLETED,
        metrics={"sharpe_ratio": sharpe, "total_trades": 50.0, "cagr_pct": 8.0},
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
        strategy_name="store-test-strategy",
        executive_summary="Solid strategy.",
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


def _make_execution_result(*, sharpe: float = 1.0) -> ResearchExecutionResult:
    return ResearchExecutionResult(
        pipeline_run=_make_pipeline_run(),
        execution_result=_make_backtest_result(sharpe=sharpe),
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


def _make_mutation_result(
    original: ResearchCandidate, mutated: ResearchCandidate
) -> ResearchCandidateMutationResult:
    return ResearchCandidateMutationResult(
        original_candidate=original,
        mutated_candidate=mutated,
        mutation_reason="increasing lookback for stronger signal persistence",
        warnings=[],
        errors=[],
    )


def _make_single_iteration_loop_result(
    *, errors: list[str] | None = None, warnings: list[str] | None = None
) -> ResearchOptimizationLoopResult:
    """One iteration, no mutation (last iteration)."""
    candidate = _make_candidate(lookback=100)
    er = _make_execution_result(sharpe=1.2)
    it = ResearchOptimizationIteration(
        iteration_number=0,
        candidate=candidate,
        execution_result=er,
        mutation_result=None,
    )
    return ResearchOptimizationLoopResult(
        iterations=[it],
        best_candidate=candidate,
        best_execution_result=er,
        errors=errors or [],
        warnings=warnings or [],
    )


def _make_multi_iteration_loop_result() -> ResearchOptimizationLoopResult:
    """Three iterations with mutation between them."""
    c0 = _make_candidate(lookback=100)
    c1 = _make_candidate(lookback=126)
    c2 = _make_candidate(lookback=150)

    er0 = _make_execution_result(sharpe=0.7)
    er1 = _make_execution_result(sharpe=1.5)
    er2 = _make_execution_result(sharpe=1.2)

    mr0 = _make_mutation_result(c0, c1)
    mr1 = _make_mutation_result(c1, c2)

    it0 = ResearchOptimizationIteration(
        iteration_number=0, candidate=c0, execution_result=er0, mutation_result=mr0
    )
    it1 = ResearchOptimizationIteration(
        iteration_number=1, candidate=c1, execution_result=er1, mutation_result=mr1
    )
    it2 = ResearchOptimizationIteration(
        iteration_number=2, candidate=c2, execution_result=er2, mutation_result=None
    )

    return ResearchOptimizationLoopResult(
        iterations=[it0, it1, it2],
        best_candidate=c1,
        best_execution_result=er1,
        errors=[],
        warnings=["w1"],
    )


# ---------------------------------------------------------------------------
# Import the store (will fail until implemented)
# ---------------------------------------------------------------------------

from src.research_pipeline.research_optimization_store import ResearchOptimizationStore  # noqa: E402


# ===========================================================================
# A. ResearchOptimizationLoopResult — id and created_at
# ===========================================================================


def test_loop_result_has_id_field() -> None:
    result = _make_single_iteration_loop_result()
    assert hasattr(result, "id")
    assert isinstance(result.id, str)
    assert len(result.id) > 0


def test_loop_result_id_is_uuid() -> None:
    result = _make_single_iteration_loop_result()
    # Should not raise
    uuid.UUID(result.id)


def test_loop_result_id_auto_generated_uniquely() -> None:
    r1 = _make_single_iteration_loop_result()
    r2 = _make_single_iteration_loop_result()
    assert r1.id != r2.id


def test_loop_result_has_created_at_field() -> None:
    result = _make_single_iteration_loop_result()
    assert hasattr(result, "created_at")
    assert isinstance(result.created_at, datetime)


def test_loop_result_created_at_is_utc() -> None:
    result = _make_single_iteration_loop_result()
    assert result.created_at.tzinfo is not None
    assert result.created_at.tzinfo == timezone.utc


def test_loop_result_to_dict_includes_id() -> None:
    result = _make_single_iteration_loop_result()
    d = result.to_dict()
    assert "id" in d
    assert d["id"] == result.id


def test_loop_result_to_dict_includes_created_at() -> None:
    result = _make_single_iteration_loop_result()
    d = result.to_dict()
    assert "created_at" in d
    assert d["created_at"] == result.created_at.isoformat()


def test_loop_result_from_dict_restores_id() -> None:
    result = _make_single_iteration_loop_result()
    restored = ResearchOptimizationLoopResult.from_dict(result.to_dict())
    assert restored.id == result.id


def test_loop_result_from_dict_restores_created_at() -> None:
    result = _make_single_iteration_loop_result()
    restored = ResearchOptimizationLoopResult.from_dict(result.to_dict())
    assert restored.created_at == result.created_at


# ===========================================================================
# B. ResearchOptimizationStore
# ===========================================================================


def test_store_save_returns_path(tmp_path: Path) -> None:
    store = ResearchOptimizationStore(tmp_path)
    result = _make_single_iteration_loop_result()
    path = store.save(result)
    assert isinstance(path, Path)


def test_store_save_creates_json_file(tmp_path: Path) -> None:
    store = ResearchOptimizationStore(tmp_path)
    result = _make_single_iteration_loop_result()
    store.save(result)
    expected = tmp_path / f"{result.id}.json"
    assert expected.exists()


def test_store_save_writes_valid_json(tmp_path: Path) -> None:
    store = ResearchOptimizationStore(tmp_path)
    result = _make_single_iteration_loop_result()
    path = store.save(result)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    assert data["id"] == result.id


def test_store_load_restores_id(tmp_path: Path) -> None:
    store = ResearchOptimizationStore(tmp_path)
    result = _make_single_iteration_loop_result()
    store.save(result)
    loaded = store.load(result.id)
    assert loaded.id == result.id


def test_store_load_restores_created_at(tmp_path: Path) -> None:
    store = ResearchOptimizationStore(tmp_path)
    result = _make_single_iteration_loop_result()
    store.save(result)
    loaded = store.load(result.id)
    assert loaded.created_at == result.created_at


def test_store_load_restores_valid_result(tmp_path: Path) -> None:
    store = ResearchOptimizationStore(tmp_path)
    result = _make_single_iteration_loop_result()
    store.save(result)
    loaded = store.load(result.id)
    assert loaded.valid is True
    assert loaded.errors == []


def test_store_load_restores_failed_result(tmp_path: Path) -> None:
    store = ResearchOptimizationStore(tmp_path)
    result = _make_single_iteration_loop_result(errors=["backtest stage failed"])
    store.save(result)
    loaded = store.load(result.id)
    assert loaded.valid is False
    assert "backtest stage failed" in loaded.errors


def test_store_load_restores_warnings(tmp_path: Path) -> None:
    store = ResearchOptimizationStore(tmp_path)
    result = _make_single_iteration_loop_result(warnings=["lookback at boundary"])
    store.save(result)
    loaded = store.load(result.id)
    assert loaded.warnings == ["lookback at boundary"]


def test_store_load_restores_iterations_count(tmp_path: Path) -> None:
    store = ResearchOptimizationStore(tmp_path)
    result = _make_multi_iteration_loop_result()
    store.save(result)
    loaded = store.load(result.id)
    assert len(loaded.iterations) == 3


def test_store_load_restores_initial_candidate(tmp_path: Path) -> None:
    """Initial candidate is iterations[0].candidate — must survive round-trip."""
    store = ResearchOptimizationStore(tmp_path)
    result = _make_multi_iteration_loop_result()
    original_initial_id = result.iterations[0].candidate.id
    store.save(result)
    loaded = store.load(result.id)
    assert loaded.iterations[0].candidate.id == original_initial_id


def test_store_load_restores_initial_candidate_name(tmp_path: Path) -> None:
    store = ResearchOptimizationStore(tmp_path)
    result = _make_multi_iteration_loop_result()
    original_name = result.iterations[0].candidate.name
    store.save(result)
    loaded = store.load(result.id)
    assert loaded.iterations[0].candidate.name == original_name


def test_store_load_restores_best_candidate(tmp_path: Path) -> None:
    store = ResearchOptimizationStore(tmp_path)
    result = _make_multi_iteration_loop_result()
    store.save(result)
    loaded = store.load(result.id)
    assert loaded.best_candidate is not None
    assert loaded.best_candidate.id == result.best_candidate.id  # type: ignore[union-attr]


def test_store_load_restores_best_execution_result(tmp_path: Path) -> None:
    store = ResearchOptimizationStore(tmp_path)
    result = _make_multi_iteration_loop_result()
    store.save(result)
    loaded = store.load(result.id)
    assert loaded.best_execution_result is not None
    orig_bt = result.best_execution_result.execution_result  # type: ignore[union-attr]
    loaded_bt = loaded.best_execution_result.execution_result
    assert loaded_bt is not None
    assert loaded_bt.metrics["sharpe_ratio"] == orig_bt.metrics["sharpe_ratio"]  # type: ignore[union-attr]


def test_store_load_restores_nested_execution_result(tmp_path: Path) -> None:
    """Backtest metrics inside an iteration's execution_result must survive round-trip."""
    store = ResearchOptimizationStore(tmp_path)
    result = _make_multi_iteration_loop_result()
    orig_sharpe = result.iterations[1].execution_result.execution_result.metrics["sharpe_ratio"]  # type: ignore[union-attr]
    store.save(result)
    loaded = store.load(result.id)
    loaded_sharpe = loaded.iterations[1].execution_result.execution_result.metrics["sharpe_ratio"]  # type: ignore[union-attr]
    assert loaded_sharpe == orig_sharpe


def test_store_load_restores_nested_mutation_result(tmp_path: Path) -> None:
    """mutation_result.mutated_candidate inside an iteration must survive round-trip."""
    store = ResearchOptimizationStore(tmp_path)
    result = _make_multi_iteration_loop_result()
    orig_mutated_id = result.iterations[0].mutation_result.mutated_candidate.id  # type: ignore[union-attr]
    store.save(result)
    loaded = store.load(result.id)
    loaded_mutated_id = loaded.iterations[0].mutation_result.mutated_candidate.id  # type: ignore[union-attr]
    assert loaded_mutated_id == orig_mutated_id


def test_store_load_last_iteration_no_mutation(tmp_path: Path) -> None:
    """Last iteration's mutation_result should be None after round-trip."""
    store = ResearchOptimizationStore(tmp_path)
    result = _make_multi_iteration_loop_result()
    store.save(result)
    loaded = store.load(result.id)
    assert loaded.iterations[-1].mutation_result is None


def test_store_load_best_candidate_none_when_none(tmp_path: Path) -> None:
    store = ResearchOptimizationStore(tmp_path)
    c0 = _make_candidate()
    er = _make_failed_execution_result()
    it = ResearchOptimizationIteration(
        iteration_number=0, candidate=c0, execution_result=er, mutation_result=None
    )
    result = ResearchOptimizationLoopResult(
        iterations=[it], best_candidate=None, best_execution_result=None, errors=["exec failed"]
    )
    store.save(result)
    loaded = store.load(result.id)
    assert loaded.best_candidate is None
    assert loaded.best_execution_result is None


def test_store_list_results_empty(tmp_path: Path) -> None:
    store = ResearchOptimizationStore(tmp_path)
    assert store.list_results() == []


def test_store_list_results_returns_all_saved(tmp_path: Path) -> None:
    store = ResearchOptimizationStore(tmp_path)
    r1 = _make_single_iteration_loop_result()
    r2 = _make_single_iteration_loop_result()
    store.save(r1)
    store.save(r2)
    all_results = store.list_results()
    assert len(all_results) == 2


def test_store_list_results_ordered_by_created_at(tmp_path: Path) -> None:
    """Results with earlier created_at must appear first."""
    store = ResearchOptimizationStore(tmp_path)
    early = ResearchOptimizationLoopResult(
        iterations=[],
        best_candidate=None,
        best_execution_result=None,
        created_at=datetime(2025, 1, 1, tzinfo=timezone.utc),
    )
    late = ResearchOptimizationLoopResult(
        iterations=[],
        best_candidate=None,
        best_execution_result=None,
        created_at=datetime(2025, 6, 1, tzinfo=timezone.utc),
    )
    store.save(late)
    store.save(early)
    ordered = store.list_results()
    assert ordered[0].created_at < ordered[1].created_at


def test_store_exists_true_after_save(tmp_path: Path) -> None:
    store = ResearchOptimizationStore(tmp_path)
    result = _make_single_iteration_loop_result()
    store.save(result)
    assert store.exists(result.id) is True


def test_store_exists_false_when_not_saved(tmp_path: Path) -> None:
    store = ResearchOptimizationStore(tmp_path)
    assert store.exists("nonexistent-id") is False


def test_store_load_missing_raises_file_not_found(tmp_path: Path) -> None:
    store = ResearchOptimizationStore(tmp_path)
    import pytest
    with pytest.raises(FileNotFoundError, match="nonexistent-id"):
        store.load("nonexistent-id")


def test_store_corrupt_json_skipped_in_list_results(tmp_path: Path) -> None:
    store = ResearchOptimizationStore(tmp_path)
    result = _make_single_iteration_loop_result()
    store.save(result)
    # Write a corrupt file alongside the valid one
    (tmp_path / "corrupt.json").write_text("{not valid json}", encoding="utf-8")
    results = store.list_results()
    assert len(results) == 1
    assert results[0].id == result.id


def test_store_creates_root_dir_if_absent(tmp_path: Path) -> None:
    nested = tmp_path / "deep" / "nested" / "dir"
    store = ResearchOptimizationStore(nested)
    assert nested.exists()
    result = _make_single_iteration_loop_result()
    store.save(result)
    assert store.exists(result.id)


def test_store_round_trip_single_iteration(tmp_path: Path) -> None:
    store = ResearchOptimizationStore(tmp_path)
    result = _make_single_iteration_loop_result()
    store.save(result)
    loaded = store.load(result.id)
    assert loaded.id == result.id
    assert loaded.valid == result.valid
    assert len(loaded.iterations) == len(result.iterations)


def test_store_round_trip_multi_iteration(tmp_path: Path) -> None:
    store = ResearchOptimizationStore(tmp_path)
    result = _make_multi_iteration_loop_result()
    store.save(result)
    loaded = store.load(result.id)
    assert loaded.id == result.id
    assert len(loaded.iterations) == 3
    assert loaded.best_candidate is not None
    assert loaded.warnings == result.warnings


def test_store_overwrite_saves_new_result(tmp_path: Path) -> None:
    """Saving a result with the same id twice should overwrite."""
    store = ResearchOptimizationStore(tmp_path)
    result = _make_single_iteration_loop_result()
    store.save(result)
    store.save(result)
    # Only one file per id
    files = list(tmp_path.glob("*.json"))
    assert len(files) == 1


# ===========================================================================
# C. Package export
# ===========================================================================


def test_package_exports_optimization_store() -> None:
    from src.research_pipeline import ResearchOptimizationStore  # noqa: F401


# ===========================================================================
# D. No network calls
# ===========================================================================


def test_no_network_calls_during_store_operations(tmp_path: Path) -> None:
    original_getaddrinfo = socket.getaddrinfo

    def _block(*args: Any, **kwargs: Any) -> None:
        raise AssertionError(f"Network call during store test: {args}")

    socket.getaddrinfo = _block  # type: ignore[assignment]
    try:
        store = ResearchOptimizationStore(tmp_path)
        result = _make_single_iteration_loop_result()
        store.save(result)
        loaded = store.load(result.id)
        _ = store.list_results()
        _ = store.exists(result.id)
        assert loaded.id == result.id
    finally:
        socket.getaddrinfo = original_getaddrinfo
