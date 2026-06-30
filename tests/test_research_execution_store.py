"""Tests for ResearchExecutionStore and ResearchExecutionResult id/created_at — Phase 14E.

TDD: these tests are written before the implementation.

Coverage:
  - ResearchExecutionResult: id, created_at auto-generation and round-trip.
  - ResearchExecutionResult: to_dict / from_dict with id and created_at.
  - ResearchExecutionResult: nested field restoration (pipeline_run, strategy_spec,
    execution_result, score_result, analysis_report).
  - ResearchExecutionStore: save, load, list_results, exists.
  - Store: save/load round-trip preserves all fields.
  - Store: missing result raises clear FileNotFoundError.
  - Store: list_results ordered by created_at.
  - Store: corrupt files skipped in list_results.
  - No network calls, no LLM calls, no backtest calls.
  - Package-level import of ResearchExecutionStore.
"""

from __future__ import annotations

import json
import socket
from datetime import date, datetime

import pytest

from src.analysis.analysis_report import AnalysisReport
from src.backtesting.results import BacktestExecutionResult, BacktestStatus
from src.core.models import StrategySpec
from src.llm.contracts import HypothesisPromptOutput, StrategyGenerationInput
from src.research_pipeline.research_execution_service import (
    ResearchExecutionResult,
)
from src.research_pipeline.research_pipeline_run import ResearchPipelineRun
from src.research_pipeline.research_pipeline_service import ResearchPipelineResult
from src.scoring.score_engine import ScoringResult


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

_SPEC = StrategySpec(
    hypothesis_id="store-e2e-hyp-001",
    name="store-execution-test-v1",
    description="Execution result persistence test strategy.",
    universe=["SPY"],
    in_sample_start=date(2010, 1, 1),
    in_sample_end=date(2020, 12, 31),
    out_of_sample_start=date(2021, 1, 1),
    out_of_sample_end=date(2023, 12, 31),
    entry_rules="buy when momentum_252 > 0",
    exit_rules="sell when momentum_252 < 0",
    position_sizing="equal-weight",
    max_position_pct=0.10,
    rebalance_frequency="daily",
)

_HYP = HypothesisPromptOutput(
    hypothesis="Momentum persists over 252-day windows.",
    rationale="Jegadeesh and Titman (1993).",
    expected_edge="Systematic momentum premium.",
    risks=["crowding risk"],
)

_INPUT = StrategyGenerationInput(
    hypothesis="Momentum persists over 252-day windows.",
    universe=["SPY"],
)


def _valid_pipeline_result() -> ResearchPipelineResult:
    return ResearchPipelineResult(
        hypothesis=_HYP,
        research_candidate=None,
        strategy_spec=_SPEC,
        errors=[],
        warnings=[],
    )


def _failed_pipeline_result() -> ResearchPipelineResult:
    return ResearchPipelineResult(
        hypothesis=None,
        research_candidate=None,
        strategy_spec=None,
        errors=["hypothesis stage failed"],
        warnings=[],
    )


def _make_pipeline_run(result: ResearchPipelineResult | None = None) -> ResearchPipelineRun:
    return ResearchPipelineRun.create(
        input=_INPUT,
        result=result if result is not None else _valid_pipeline_result(),
    )


def _completed_backtest() -> BacktestExecutionResult:
    return BacktestExecutionResult(
        engine_name="mock-engine",
        strategy_name="store-execution-test-v1",
        status=BacktestStatus.COMPLETED,
        metrics={
            "cagr_pct": 10.0,
            "sharpe_ratio": 1.2,
            "max_drawdown_pct": 15.0,
            "total_trades": 25,
        },
        warnings=[],
        errors=[],
    )


def _score_result() -> ScoringResult:
    return ScoringResult(
        score=65.0,
        passed=True,
        failure_reasons=[],
        warnings=[],
        metric_scores={
            "cagr": 15.0,
            "sharpe": 20.0,
            "drawdown": 14.0,
            "trade_count": 8.0,
            "benchmark_excess": 10.0,
        },
        strategy_return_pct=10.0,
        benchmark_symbol="SPY",
        benchmark_return_pct=8.0,
        excess_return_pct=2.0,
        outperformed_benchmark=True,
    )


def _analysis_report() -> AnalysisReport:
    return AnalysisReport(
        strategy_name="store-execution-test-v1",
        executive_summary="The strategy demonstrates acceptable performance.",
        overall_assessment="acceptable",
        strengths=["positive return"],
        weaknesses=["moderate drawdown"],
        risk_assessment="moderate risk",
        benchmark_assessment="outperforms SPY",
        suggested_improvements=["reduce concentration"],
        warnings=[],
        confidence_score=0.8,
        supporting_metrics={"cagr": 10.0},
    )


def _make_valid_result(
    *,
    warnings: list[str] | None = None,
    errors: list[str] | None = None,
) -> ResearchExecutionResult:
    return ResearchExecutionResult(
        pipeline_run=_make_pipeline_run(),
        execution_result=_completed_backtest(),
        score_result=_score_result(),
        analysis_report=_analysis_report(),
        errors=list(errors) if errors is not None else [],
        warnings=list(warnings) if warnings is not None else [],
    )


def _make_failed_result(errors: list[str] | None = None) -> ResearchExecutionResult:
    return ResearchExecutionResult(
        pipeline_run=_make_pipeline_run(_failed_pipeline_result()),
        execution_result=None,
        score_result=None,
        analysis_report=None,
        errors=list(errors) if errors is not None else ["pipeline stage failed"],
        warnings=[],
    )


# ---------------------------------------------------------------------------
# ResearchExecutionResult: id and created_at auto-generation
# ---------------------------------------------------------------------------


def test_result_has_id() -> None:
    result = _make_valid_result()
    assert result.id != ""


def test_result_id_is_string() -> None:
    result = _make_valid_result()
    assert isinstance(result.id, str)


def test_result_has_created_at() -> None:
    result = _make_valid_result()
    assert isinstance(result.created_at, datetime)


def test_result_created_at_is_utc() -> None:
    result = _make_valid_result()
    assert result.created_at.tzinfo is not None
    assert result.created_at.utcoffset().total_seconds() == 0


def test_two_results_have_distinct_ids() -> None:
    r1 = _make_valid_result()
    r2 = _make_valid_result()
    assert r1.id != r2.id


# ---------------------------------------------------------------------------
# ResearchExecutionResult: valid property
# ---------------------------------------------------------------------------


def test_result_valid_when_no_errors() -> None:
    result = _make_valid_result()
    assert result.valid is True


def test_result_invalid_when_errors_present() -> None:
    result = _make_failed_result(errors=["something broke"])
    assert result.valid is False


def test_valid_result_status_is_success() -> None:
    result = _make_valid_result()
    assert result.valid is True


def test_failed_result_status_is_failed() -> None:
    result = _make_failed_result()
    assert result.valid is False


# ---------------------------------------------------------------------------
# ResearchExecutionResult: to_dict includes id and created_at
# ---------------------------------------------------------------------------


def test_to_dict_has_id() -> None:
    result = _make_valid_result()
    assert "id" in result.to_dict()


def test_to_dict_has_created_at() -> None:
    result = _make_valid_result()
    assert "created_at" in result.to_dict()


def test_to_dict_id_is_string() -> None:
    result = _make_valid_result()
    assert isinstance(result.to_dict()["id"], str)


def test_to_dict_created_at_is_iso_string() -> None:
    result = _make_valid_result()
    dt_str = result.to_dict()["created_at"]
    assert isinstance(dt_str, str)
    parsed = datetime.fromisoformat(dt_str)
    assert parsed is not None


def test_to_dict_id_matches_result_id() -> None:
    result = _make_valid_result()
    assert result.to_dict()["id"] == result.id


# ---------------------------------------------------------------------------
# ResearchExecutionResult: from_dict restores id and created_at
# ---------------------------------------------------------------------------


def test_from_dict_preserves_id() -> None:
    result = _make_valid_result()
    restored = ResearchExecutionResult.from_dict(result.to_dict())
    assert restored.id == result.id


def test_from_dict_preserves_created_at() -> None:
    result = _make_valid_result()
    restored = ResearchExecutionResult.from_dict(result.to_dict())
    assert restored.created_at == result.created_at


# ---------------------------------------------------------------------------
# ResearchExecutionResult: from_dict restores nested fields
# ---------------------------------------------------------------------------


def test_from_dict_preserves_pipeline_run_id() -> None:
    result = _make_valid_result()
    restored = ResearchExecutionResult.from_dict(result.to_dict())
    assert restored.pipeline_run.id == result.pipeline_run.id


def test_from_dict_restores_strategy_spec() -> None:
    result = _make_valid_result()
    restored = ResearchExecutionResult.from_dict(result.to_dict())
    assert restored.pipeline_run.result.strategy_spec is not None


def test_from_dict_strategy_spec_id_matches() -> None:
    result = _make_valid_result()
    restored = ResearchExecutionResult.from_dict(result.to_dict())
    assert restored.pipeline_run.result.strategy_spec.id == _SPEC.id


def test_from_dict_preserves_execution_result_engine_name() -> None:
    result = _make_valid_result()
    restored = ResearchExecutionResult.from_dict(result.to_dict())
    assert restored.execution_result is not None
    assert restored.execution_result.engine_name == "mock-engine"


def test_from_dict_preserves_execution_result_status() -> None:
    result = _make_valid_result()
    restored = ResearchExecutionResult.from_dict(result.to_dict())
    assert restored.execution_result.status == BacktestStatus.COMPLETED


def test_from_dict_preserves_execution_result_metrics() -> None:
    result = _make_valid_result()
    restored = ResearchExecutionResult.from_dict(result.to_dict())
    assert restored.execution_result.metrics["cagr_pct"] == 10.0


def test_from_dict_preserves_score_result_score() -> None:
    result = _make_valid_result()
    restored = ResearchExecutionResult.from_dict(result.to_dict())
    assert restored.score_result is not None
    assert restored.score_result.score == 65.0


def test_from_dict_preserves_score_result_passed() -> None:
    result = _make_valid_result()
    restored = ResearchExecutionResult.from_dict(result.to_dict())
    assert restored.score_result.passed is True


def test_from_dict_preserves_score_result_id() -> None:
    result = _make_valid_result()
    sr = result.score_result
    restored = ResearchExecutionResult.from_dict(result.to_dict())
    assert restored.score_result.id == sr.id


def test_from_dict_preserves_analysis_report_strategy_name() -> None:
    result = _make_valid_result()
    restored = ResearchExecutionResult.from_dict(result.to_dict())
    assert restored.analysis_report is not None
    assert restored.analysis_report.strategy_name == "store-execution-test-v1"


def test_from_dict_preserves_analysis_report_id() -> None:
    result = _make_valid_result()
    ar_id = result.analysis_report.id
    restored = ResearchExecutionResult.from_dict(result.to_dict())
    assert restored.analysis_report.id == ar_id


def test_from_dict_null_execution_result_stays_none() -> None:
    result = _make_failed_result()
    restored = ResearchExecutionResult.from_dict(result.to_dict())
    assert restored.execution_result is None


def test_from_dict_null_score_result_stays_none() -> None:
    result = _make_failed_result()
    restored = ResearchExecutionResult.from_dict(result.to_dict())
    assert restored.score_result is None


def test_from_dict_null_analysis_report_stays_none() -> None:
    result = _make_failed_result()
    restored = ResearchExecutionResult.from_dict(result.to_dict())
    assert restored.analysis_report is None


def test_from_dict_preserves_errors() -> None:
    result = _make_failed_result(errors=["stage failed: reason"])
    restored = ResearchExecutionResult.from_dict(result.to_dict())
    assert restored.errors == ["stage failed: reason"]


def test_from_dict_preserves_warnings() -> None:
    result = _make_valid_result(warnings=["low trade count"])
    restored = ResearchExecutionResult.from_dict(result.to_dict())
    assert restored.warnings == ["low trade count"]


# ---------------------------------------------------------------------------
# ResearchExecutionStore: save
# ---------------------------------------------------------------------------


def test_store_save_returns_path(tmp_path) -> None:
    from src.research_pipeline.research_execution_store import ResearchExecutionStore

    store = ResearchExecutionStore(tmp_path)
    result = _make_valid_result()
    path = store.save(result)
    assert path is not None


def test_store_save_creates_file(tmp_path) -> None:
    from src.research_pipeline.research_execution_store import ResearchExecutionStore

    store = ResearchExecutionStore(tmp_path)
    result = _make_valid_result()
    path = store.save(result)
    assert path.exists()


def test_store_save_filename_is_result_id(tmp_path) -> None:
    from src.research_pipeline.research_execution_store import ResearchExecutionStore

    store = ResearchExecutionStore(tmp_path)
    result = _make_valid_result()
    path = store.save(result)
    assert path.name == f"{result.id}.json"


def test_store_save_file_is_valid_json(tmp_path) -> None:
    from src.research_pipeline.research_execution_store import ResearchExecutionStore

    store = ResearchExecutionStore(tmp_path)
    result = _make_valid_result()
    path = store.save(result)
    data = json.loads(path.read_text())
    assert isinstance(data, dict)


def test_store_save_overwrites_existing(tmp_path) -> None:
    from src.research_pipeline.research_execution_store import ResearchExecutionStore

    store = ResearchExecutionStore(tmp_path)
    result = _make_valid_result()
    store.save(result)
    store.save(result)  # should not raise
    assert store.exists(result.id)


def test_store_creates_root_dir_if_absent(tmp_path) -> None:
    from src.research_pipeline.research_execution_store import ResearchExecutionStore

    new_dir = tmp_path / "nested" / "store"
    ResearchExecutionStore(new_dir)  # should not raise
    assert new_dir.exists()


# ---------------------------------------------------------------------------
# ResearchExecutionStore: load
# ---------------------------------------------------------------------------


def test_store_load_returns_result(tmp_path) -> None:
    from src.research_pipeline.research_execution_store import ResearchExecutionStore

    store = ResearchExecutionStore(tmp_path)
    result = _make_valid_result()
    store.save(result)
    loaded = store.load(result.id)
    assert isinstance(loaded, ResearchExecutionResult)


def test_store_load_preserves_id(tmp_path) -> None:
    from src.research_pipeline.research_execution_store import ResearchExecutionStore

    store = ResearchExecutionStore(tmp_path)
    result = _make_valid_result()
    store.save(result)
    loaded = store.load(result.id)
    assert loaded.id == result.id


def test_store_load_preserves_created_at(tmp_path) -> None:
    from src.research_pipeline.research_execution_store import ResearchExecutionStore

    store = ResearchExecutionStore(tmp_path)
    result = _make_valid_result()
    store.save(result)
    loaded = store.load(result.id)
    assert loaded.created_at == result.created_at


def test_store_load_preserves_valid(tmp_path) -> None:
    from src.research_pipeline.research_execution_store import ResearchExecutionStore

    store = ResearchExecutionStore(tmp_path)
    result = _make_valid_result()
    store.save(result)
    loaded = store.load(result.id)
    assert loaded.valid is True


def test_store_load_preserves_errors(tmp_path) -> None:
    from src.research_pipeline.research_execution_store import ResearchExecutionStore

    store = ResearchExecutionStore(tmp_path)
    result = _make_failed_result(errors=["reason for failure"])
    store.save(result)
    loaded = store.load(result.id)
    assert loaded.errors == ["reason for failure"]


def test_store_load_preserves_warnings(tmp_path) -> None:
    from src.research_pipeline.research_execution_store import ResearchExecutionStore

    store = ResearchExecutionStore(tmp_path)
    result = _make_valid_result(warnings=["note from stage"])
    store.save(result)
    loaded = store.load(result.id)
    assert loaded.warnings == ["note from stage"]


def test_store_load_preserves_pipeline_run_id(tmp_path) -> None:
    from src.research_pipeline.research_execution_store import ResearchExecutionStore

    store = ResearchExecutionStore(tmp_path)
    result = _make_valid_result()
    store.save(result)
    loaded = store.load(result.id)
    assert loaded.pipeline_run.id == result.pipeline_run.id


def test_store_load_restores_strategy_spec(tmp_path) -> None:
    from src.research_pipeline.research_execution_store import ResearchExecutionStore

    store = ResearchExecutionStore(tmp_path)
    result = _make_valid_result()
    store.save(result)
    loaded = store.load(result.id)
    assert loaded.pipeline_run.result.strategy_spec is not None
    assert loaded.pipeline_run.result.strategy_spec.id == _SPEC.id


def test_store_load_restores_execution_result(tmp_path) -> None:
    from src.research_pipeline.research_execution_store import ResearchExecutionStore

    store = ResearchExecutionStore(tmp_path)
    result = _make_valid_result()
    store.save(result)
    loaded = store.load(result.id)
    assert loaded.execution_result is not None
    assert loaded.execution_result.engine_name == "mock-engine"
    assert loaded.execution_result.status == BacktestStatus.COMPLETED


def test_store_load_restores_score_result(tmp_path) -> None:
    from src.research_pipeline.research_execution_store import ResearchExecutionStore

    store = ResearchExecutionStore(tmp_path)
    result = _make_valid_result()
    store.save(result)
    loaded = store.load(result.id)
    assert loaded.score_result is not None
    assert loaded.score_result.score == 65.0
    assert loaded.score_result.passed is True


def test_store_load_restores_analysis_report(tmp_path) -> None:
    from src.research_pipeline.research_execution_store import ResearchExecutionStore

    store = ResearchExecutionStore(tmp_path)
    result = _make_valid_result()
    store.save(result)
    loaded = store.load(result.id)
    assert loaded.analysis_report is not None
    assert loaded.analysis_report.strategy_name == "store-execution-test-v1"


def test_store_load_null_execution_result_stays_none(tmp_path) -> None:
    from src.research_pipeline.research_execution_store import ResearchExecutionStore

    store = ResearchExecutionStore(tmp_path)
    result = _make_failed_result()
    store.save(result)
    loaded = store.load(result.id)
    assert loaded.execution_result is None
    assert loaded.score_result is None
    assert loaded.analysis_report is None


def test_store_load_missing_raises_file_not_found(tmp_path) -> None:
    from src.research_pipeline.research_execution_store import ResearchExecutionStore

    store = ResearchExecutionStore(tmp_path)
    with pytest.raises(FileNotFoundError):
        store.load("nonexistent-result-id")


def test_store_load_error_message_contains_id(tmp_path) -> None:
    from src.research_pipeline.research_execution_store import ResearchExecutionStore

    store = ResearchExecutionStore(tmp_path)
    missing_id = "missing-result-abc-123"
    try:
        store.load(missing_id)
    except FileNotFoundError as exc:
        assert missing_id in str(exc)
    else:
        pytest.fail("Expected FileNotFoundError")


# ---------------------------------------------------------------------------
# ResearchExecutionStore: exists
# ---------------------------------------------------------------------------


def test_store_exists_false_when_empty(tmp_path) -> None:
    from src.research_pipeline.research_execution_store import ResearchExecutionStore

    store = ResearchExecutionStore(tmp_path)
    assert store.exists("no-such-id") is False


def test_store_exists_true_after_save(tmp_path) -> None:
    from src.research_pipeline.research_execution_store import ResearchExecutionStore

    store = ResearchExecutionStore(tmp_path)
    result = _make_valid_result()
    store.save(result)
    assert store.exists(result.id) is True


def test_store_exists_false_for_unknown_id(tmp_path) -> None:
    from src.research_pipeline.research_execution_store import ResearchExecutionStore

    store = ResearchExecutionStore(tmp_path)
    result = _make_valid_result()
    store.save(result)
    assert store.exists("different-id") is False


# ---------------------------------------------------------------------------
# ResearchExecutionStore: list_results
# ---------------------------------------------------------------------------


def test_store_list_results_empty_initially(tmp_path) -> None:
    from src.research_pipeline.research_execution_store import ResearchExecutionStore

    store = ResearchExecutionStore(tmp_path)
    assert store.list_results() == []


def test_store_list_results_returns_one_result(tmp_path) -> None:
    from src.research_pipeline.research_execution_store import ResearchExecutionStore

    store = ResearchExecutionStore(tmp_path)
    result = _make_valid_result()
    store.save(result)
    listed = store.list_results()
    assert len(listed) == 1


def test_store_list_results_returns_saved_id(tmp_path) -> None:
    from src.research_pipeline.research_execution_store import ResearchExecutionStore

    store = ResearchExecutionStore(tmp_path)
    result = _make_valid_result()
    store.save(result)
    listed = store.list_results()
    assert listed[0].id == result.id


def test_store_list_results_returns_all_results(tmp_path) -> None:
    from src.research_pipeline.research_execution_store import ResearchExecutionStore

    store = ResearchExecutionStore(tmp_path)
    r1 = _make_valid_result()
    r2 = _make_failed_result()
    r3 = _make_valid_result()
    store.save(r1)
    store.save(r2)
    store.save(r3)
    listed = store.list_results()
    assert len(listed) == 3


def test_store_list_results_ordered_by_created_at(tmp_path) -> None:
    from src.research_pipeline.research_execution_store import ResearchExecutionStore

    store = ResearchExecutionStore(tmp_path)
    r1 = _make_valid_result()
    r2 = _make_valid_result()
    r3 = _make_valid_result()
    # Save in arbitrary order
    store.save(r3)
    store.save(r1)
    store.save(r2)
    listed = store.list_results()
    created_ats = [r.created_at for r in listed]
    assert created_ats == sorted(created_ats)


def test_store_list_results_skips_corrupt_json(tmp_path) -> None:
    from src.research_pipeline.research_execution_store import ResearchExecutionStore

    store = ResearchExecutionStore(tmp_path)
    result = _make_valid_result()
    store.save(result)
    # Write a corrupt file alongside the valid one
    (tmp_path / "corrupt.json").write_text("{not valid json")
    listed = store.list_results()
    assert len(listed) == 1
    assert listed[0].id == result.id


def test_store_list_results_skips_unrelated_json(tmp_path) -> None:
    from src.research_pipeline.research_execution_store import ResearchExecutionStore

    store = ResearchExecutionStore(tmp_path)
    result = _make_valid_result()
    store.save(result)
    # Write an unrelated JSON file
    (tmp_path / "unrelated.json").write_text('{"foo": "bar"}')
    listed = store.list_results()
    assert len(listed) == 1


# ---------------------------------------------------------------------------
# No network / no LLM / no backtest during store operations
# ---------------------------------------------------------------------------


def test_store_save_load_no_network_calls(tmp_path) -> None:
    from src.research_pipeline.research_execution_store import ResearchExecutionStore

    original_socket = socket.socket

    class _BlockSocket(socket.socket):
        def connect(self, *args: object, **kwargs: object) -> None:
            raise RuntimeError("Network call attempted in store test")

        def connect_ex(self, *args: object, **kwargs: object) -> int:
            raise RuntimeError("Network call attempted in store test")

    socket.socket = _BlockSocket  # type: ignore[misc]
    try:
        store = ResearchExecutionStore(tmp_path)
        result = _make_valid_result()
        store.save(result)
        loaded = store.load(result.id)
        assert loaded.id == result.id
    finally:
        socket.socket = original_socket


# ---------------------------------------------------------------------------
# Package-level import
# ---------------------------------------------------------------------------


def test_package_exports_store() -> None:
    from src.research_pipeline import ResearchExecutionStore

    from src.research_pipeline.research_execution_store import (
        ResearchExecutionStore as StoreClass,
    )
    assert ResearchExecutionStore is StoreClass
