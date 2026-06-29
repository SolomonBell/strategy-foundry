"""Tests for ResearchExecutionService and ResearchExecutionResult — Phase 14A.

All tests use duck-typed fake services.  No network calls, no file I/O,
no real LLM providers, no LEAN calls.

Coverage:
  - ResearchExecutionResult: instantiation, valid property, to_dict, from_dict.
  - Successful full pipeline: all stages called, all fields populated.
  - Pipeline failure: downstream stages not called, errors propagated.
  - No StrategySpec from pipeline: downstream stages not called.
  - Backtest exception failure: score/analysis not called.
  - Backtest FAILED status: score/analysis not called, execution_result preserved.
  - Scoring exception failure: analysis not called, execution_result preserved.
  - Analysis exception failure: result invalid, score_result preserved.
  - Warnings propagate from every stage.
  - Errors propagate from every stage.
  - Injected services are honoured (call count).
  - Each downstream service called exactly once on success.
  - Metadata forwarded to pipeline runner.
  - Deterministic: two runs with same fakes produce structurally identical results.
  - Package-level imports from src.research_pipeline.
"""

from __future__ import annotations

import socket
from datetime import date

import pytest

from src.analysis.analysis_report import AnalysisReport
from src.backtesting.results import BacktestExecutionResult, BacktestStatus
from src.core.models import StrategySpec
from src.llm.contracts import HypothesisPromptOutput, StrategyGenerationInput
from src.research_pipeline.research_execution_service import (
    ResearchExecutionResult,
    ResearchExecutionService,
)
from src.research_pipeline.research_pipeline_run import ResearchPipelineRun
from src.research_pipeline.research_pipeline_service import ResearchPipelineResult
from src.scoring.score_engine import ScoringResult


# ---------------------------------------------------------------------------
# Shared test data
# ---------------------------------------------------------------------------

_SPEC = StrategySpec(
    hypothesis_id="test-hyp-001",
    name="test-momentum-v1",
    description="Mock momentum strategy for Phase 14A tests.",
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


def _valid_pipeline_result(warnings: list[str] | None = None) -> ResearchPipelineResult:
    return ResearchPipelineResult(
        hypothesis=_HYP,
        research_candidate=None,
        strategy_spec=_SPEC,
        errors=[],
        warnings=list(warnings) if warnings is not None else [],
    )


def _failed_pipeline_result(
    errors: list[str] | None = None,
    warnings: list[str] | None = None,
) -> ResearchPipelineResult:
    return ResearchPipelineResult(
        hypothesis=None,
        research_candidate=None,
        strategy_spec=None,
        errors=list(errors) if errors is not None else ["hypothesis stage failed"],
        warnings=list(warnings) if warnings is not None else [],
    )


def _no_spec_pipeline_result() -> ResearchPipelineResult:
    """Valid pipeline result but with strategy_spec=None (edge case)."""
    return ResearchPipelineResult(
        hypothesis=_HYP,
        research_candidate=None,
        strategy_spec=None,
        errors=[],
        warnings=[],
    )


def _make_pipeline_run(
    result: ResearchPipelineResult | None = None,
    metadata: dict | None = None,
) -> ResearchPipelineRun:
    return ResearchPipelineRun.create(
        input=_INPUT,
        result=result if result is not None else _valid_pipeline_result(),
        metadata=metadata,
    )


def _completed_backtest(warnings: list[str] | None = None) -> BacktestExecutionResult:
    return BacktestExecutionResult(
        engine_name="mock-engine",
        strategy_name="test-momentum-v1",
        status=BacktestStatus.COMPLETED,
        metrics={"cagr_pct": 10.0, "sharpe_ratio": 1.2, "max_drawdown_pct": 15.0, "total_trades": 25},
        warnings=list(warnings) if warnings is not None else [],
        errors=[],
    )


def _failed_backtest(errors: list[str] | None = None) -> BacktestExecutionResult:
    return BacktestExecutionResult(
        engine_name="mock-engine",
        strategy_name="test-momentum-v1",
        status=BacktestStatus.FAILED,
        errors=list(errors) if errors is not None else ["compilation failed"],
        warnings=[],
    )


def _score_result(warnings: list[str] | None = None) -> ScoringResult:
    return ScoringResult(
        score=65.0,
        passed=True,
        failure_reasons=[],
        warnings=list(warnings) if warnings is not None else [],
        metric_scores={"cagr": 15.0, "sharpe": 20.0, "drawdown": 14.0, "trade_count": 8.0},
        strategy_return_pct=10.0,
        benchmark_symbol="SPY",
        benchmark_return_pct=8.0,
        excess_return_pct=2.0,
        outperformed_benchmark=True,
    )


def _analysis_report(warnings: list[str] | None = None) -> AnalysisReport:
    return AnalysisReport(
        strategy_name="test-momentum-v1",
        executive_summary="The strategy demonstrates acceptable performance.",
        overall_assessment="acceptable",
        strengths=["positive return"],
        weaknesses=["moderate drawdown"],
        risk_assessment="moderate risk profile",
        benchmark_assessment="outperforms SPY by 2%",
        suggested_improvements=["reduce position concentration"],
        warnings=list(warnings) if warnings is not None else [],
        confidence_score=0.8,
        supporting_metrics={"cagr": 10.0},
    )


# ---------------------------------------------------------------------------
# Duck-typed fake services
# ---------------------------------------------------------------------------


class _FixedPipelineRunner:
    def __init__(
        self,
        run: ResearchPipelineRun | None = None,
        raises: bool = False,
    ) -> None:
        self._run = run if run is not None else _make_pipeline_run()
        self._raises = raises
        self.call_count = 0
        self.received_input: StrategyGenerationInput | None = None
        self.received_metadata: dict | None = None

    def run(
        self,
        input: StrategyGenerationInput,
        metadata: dict | None = None,
    ) -> ResearchPipelineRun:
        self.call_count += 1
        self.received_input = input
        self.received_metadata = metadata
        if self._raises:
            raise OSError("store write failed")
        return self._run


class _FixedBacktestRunner:
    def __init__(
        self,
        result: BacktestExecutionResult | None = None,
        raises: bool = False,
    ) -> None:
        self._result = result if result is not None else _completed_backtest()
        self._raises = raises
        self.call_count = 0
        self.received_spec: StrategySpec | None = None

    def run(self, spec: StrategySpec) -> BacktestExecutionResult:
        self.call_count += 1
        self.received_spec = spec
        if self._raises:
            raise RuntimeError("LEAN subprocess error")
        return self._result


class _FixedScoreProvider:
    def __init__(
        self,
        result: ScoringResult | None = None,
        raises: bool = False,
    ) -> None:
        self._result = result if result is not None else _score_result()
        self._raises = raises
        self.call_count = 0

    def score(self, backtest_result: BacktestExecutionResult, **_: object) -> ScoringResult:
        self.call_count += 1
        if self._raises:
            raise RuntimeError("scoring error")
        return self._result


class _FixedAnalysisProvider:
    def __init__(
        self,
        result: AnalysisReport | None = None,
        raises: bool = False,
    ) -> None:
        self._result = result if result is not None else _analysis_report()
        self._raises = raises
        self.call_count = 0

    def analyze(
        self,
        strategy_spec: object,
        backtest_result: BacktestExecutionResult,
        scoring_result: ScoringResult,
    ) -> AnalysisReport:
        self.call_count += 1
        if self._raises:
            raise RuntimeError("analysis error")
        return self._result


def _make_service(
    pipeline_runner: _FixedPipelineRunner | None = None,
    backtest_runner: _FixedBacktestRunner | None = None,
    score_provider: _FixedScoreProvider | None = None,
    analysis_provider: _FixedAnalysisProvider | None = None,
) -> ResearchExecutionService:
    return ResearchExecutionService(
        pipeline_runner=pipeline_runner or _FixedPipelineRunner(),
        backtest_runner=backtest_runner or _FixedBacktestRunner(),
        score_provider=score_provider or _FixedScoreProvider(),
        analysis_provider=analysis_provider or _FixedAnalysisProvider(),
    )


# ---------------------------------------------------------------------------
# ResearchExecutionResult — data class
# ---------------------------------------------------------------------------


def test_result_instantiates() -> None:
    run = _make_pipeline_run()
    result = ResearchExecutionResult(
        pipeline_run=run,
        execution_result=None,
        score_result=None,
        analysis_report=None,
    )
    assert result is not None


def test_result_valid_when_no_errors() -> None:
    run = _make_pipeline_run()
    result = ResearchExecutionResult(
        pipeline_run=run,
        execution_result=None,
        score_result=None,
        analysis_report=None,
        errors=[],
    )
    assert result.valid is True


def test_result_invalid_when_errors_present() -> None:
    run = _make_pipeline_run()
    result = ResearchExecutionResult(
        pipeline_run=run,
        execution_result=None,
        score_result=None,
        analysis_report=None,
        errors=["something broke"],
    )
    assert result.valid is False


def test_result_to_dict_contains_required_keys() -> None:
    run = _make_pipeline_run()
    result = ResearchExecutionResult(
        pipeline_run=run,
        execution_result=_completed_backtest(),
        score_result=_score_result(),
        analysis_report=_analysis_report(),
    )
    d = result.to_dict()
    assert "pipeline_run" in d
    assert "execution_result" in d
    assert "score_result" in d
    assert "analysis_report" in d
    assert "errors" in d
    assert "warnings" in d


def test_result_to_dict_none_fields_are_null() -> None:
    run = _make_pipeline_run()
    result = ResearchExecutionResult(
        pipeline_run=run,
        execution_result=None,
        score_result=None,
        analysis_report=None,
    )
    d = result.to_dict()
    assert d["execution_result"] is None
    assert d["score_result"] is None
    assert d["analysis_report"] is None


def test_result_from_dict_round_trips_errors_and_warnings() -> None:
    run = _make_pipeline_run(_failed_pipeline_result(errors=["err1"], warnings=["w1"]))
    original = ResearchExecutionResult(
        pipeline_run=run,
        execution_result=None,
        score_result=None,
        analysis_report=None,
        errors=["err1"],
        warnings=["w1"],
    )
    restored = ResearchExecutionResult.from_dict(original.to_dict())
    assert restored.errors == ["err1"]
    assert restored.warnings == ["w1"]


def test_result_from_dict_with_all_fields() -> None:
    run = _make_pipeline_run()
    original = ResearchExecutionResult(
        pipeline_run=run,
        execution_result=_completed_backtest(),
        score_result=_score_result(),
        analysis_report=_analysis_report(),
    )
    restored = ResearchExecutionResult.from_dict(original.to_dict())
    assert restored.execution_result is not None
    assert restored.score_result is not None
    assert restored.analysis_report is not None
    assert restored.valid is True


def test_result_from_dict_none_fields_remain_none() -> None:
    run = _make_pipeline_run()
    original = ResearchExecutionResult(
        pipeline_run=run,
        execution_result=None,
        score_result=None,
        analysis_report=None,
        errors=["stage failed"],
    )
    restored = ResearchExecutionResult.from_dict(original.to_dict())
    assert restored.execution_result is None
    assert restored.score_result is None
    assert restored.analysis_report is None


# ---------------------------------------------------------------------------
# Successful full pipeline
# ---------------------------------------------------------------------------


def test_execute_returns_result() -> None:
    svc = _make_service()
    result = svc.execute(_INPUT)
    assert isinstance(result, ResearchExecutionResult)


def test_execute_full_pipeline_is_valid() -> None:
    svc = _make_service()
    result = svc.execute(_INPUT)
    assert result.valid is True


def test_execute_full_pipeline_no_errors() -> None:
    svc = _make_service()
    result = svc.execute(_INPUT)
    assert result.errors == []


def test_execute_pipeline_run_is_set() -> None:
    svc = _make_service()
    result = svc.execute(_INPUT)
    assert isinstance(result.pipeline_run, ResearchPipelineRun)


def test_execute_execution_result_is_set() -> None:
    svc = _make_service()
    result = svc.execute(_INPUT)
    assert result.execution_result is not None


def test_execute_score_result_is_set() -> None:
    svc = _make_service()
    result = svc.execute(_INPUT)
    assert result.score_result is not None


def test_execute_analysis_report_is_set() -> None:
    svc = _make_service()
    result = svc.execute(_INPUT)
    assert result.analysis_report is not None


def test_execute_all_services_called_once() -> None:
    pl = _FixedPipelineRunner()
    bt = _FixedBacktestRunner()
    sc = _FixedScoreProvider()
    an = _FixedAnalysisProvider()
    svc = _make_service(pl, bt, sc, an)
    svc.execute(_INPUT)
    assert pl.call_count == 1
    assert bt.call_count == 1
    assert sc.call_count == 1
    assert an.call_count == 1


def test_execute_backtest_receives_strategy_spec() -> None:
    bt = _FixedBacktestRunner()
    svc = _make_service(backtest_runner=bt)
    svc.execute(_INPUT)
    assert bt.received_spec is _SPEC


# ---------------------------------------------------------------------------
# Pipeline failure halts execution
# ---------------------------------------------------------------------------


def test_pipeline_failure_returns_invalid_result() -> None:
    pl = _FixedPipelineRunner(run=_make_pipeline_run(_failed_pipeline_result()))
    svc = _make_service(pipeline_runner=pl)
    result = svc.execute(_INPUT)
    assert result.valid is False


def test_pipeline_failure_preserves_pipeline_run() -> None:
    failed_run = _make_pipeline_run(_failed_pipeline_result())
    pl = _FixedPipelineRunner(run=failed_run)
    svc = _make_service(pipeline_runner=pl)
    result = svc.execute(_INPUT)
    assert result.pipeline_run is failed_run


def test_pipeline_failure_halts_backtest() -> None:
    pl = _FixedPipelineRunner(run=_make_pipeline_run(_failed_pipeline_result()))
    bt = _FixedBacktestRunner()
    svc = _make_service(pipeline_runner=pl, backtest_runner=bt)
    svc.execute(_INPUT)
    assert bt.call_count == 0


def test_pipeline_failure_halts_scoring() -> None:
    pl = _FixedPipelineRunner(run=_make_pipeline_run(_failed_pipeline_result()))
    sc = _FixedScoreProvider()
    svc = _make_service(pipeline_runner=pl, score_provider=sc)
    svc.execute(_INPUT)
    assert sc.call_count == 0


def test_pipeline_failure_halts_analysis() -> None:
    pl = _FixedPipelineRunner(run=_make_pipeline_run(_failed_pipeline_result()))
    an = _FixedAnalysisProvider()
    svc = _make_service(pipeline_runner=pl, analysis_provider=an)
    svc.execute(_INPUT)
    assert an.call_count == 0


def test_pipeline_failure_execution_result_is_none() -> None:
    pl = _FixedPipelineRunner(run=_make_pipeline_run(_failed_pipeline_result()))
    svc = _make_service(pipeline_runner=pl)
    result = svc.execute(_INPUT)
    assert result.execution_result is None


def test_pipeline_failure_errors_propagated() -> None:
    pl = _FixedPipelineRunner(
        run=_make_pipeline_run(_failed_pipeline_result(errors=["hyp stage failed"]))
    )
    svc = _make_service(pipeline_runner=pl)
    result = svc.execute(_INPUT)
    assert "hyp stage failed" in result.errors


# ---------------------------------------------------------------------------
# No StrategySpec from pipeline
# ---------------------------------------------------------------------------


def test_no_strategy_spec_returns_invalid() -> None:
    pl = _FixedPipelineRunner(run=_make_pipeline_run(_no_spec_pipeline_result()))
    svc = _make_service(pipeline_runner=pl)
    result = svc.execute(_INPUT)
    assert result.valid is False


def test_no_strategy_spec_error_message() -> None:
    pl = _FixedPipelineRunner(run=_make_pipeline_run(_no_spec_pipeline_result()))
    svc = _make_service(pipeline_runner=pl)
    result = svc.execute(_INPUT)
    assert any("StrategySpec" in e for e in result.errors)


def test_no_strategy_spec_halts_backtest() -> None:
    pl = _FixedPipelineRunner(run=_make_pipeline_run(_no_spec_pipeline_result()))
    bt = _FixedBacktestRunner()
    svc = _make_service(pipeline_runner=pl, backtest_runner=bt)
    svc.execute(_INPUT)
    assert bt.call_count == 0


# ---------------------------------------------------------------------------
# Backtest failure — exception path
# ---------------------------------------------------------------------------


def test_backtest_exception_returns_invalid() -> None:
    bt = _FixedBacktestRunner(raises=True)
    svc = _make_service(backtest_runner=bt)
    result = svc.execute(_INPUT)
    assert result.valid is False


def test_backtest_exception_halts_scoring() -> None:
    bt = _FixedBacktestRunner(raises=True)
    sc = _FixedScoreProvider()
    svc = _make_service(backtest_runner=bt, score_provider=sc)
    svc.execute(_INPUT)
    assert sc.call_count == 0


def test_backtest_exception_halts_analysis() -> None:
    bt = _FixedBacktestRunner(raises=True)
    an = _FixedAnalysisProvider()
    svc = _make_service(backtest_runner=bt, analysis_provider=an)
    svc.execute(_INPUT)
    assert an.call_count == 0


def test_backtest_exception_error_contains_stage_label() -> None:
    bt = _FixedBacktestRunner(raises=True)
    svc = _make_service(backtest_runner=bt)
    result = svc.execute(_INPUT)
    assert any("backtest" in e for e in result.errors)


def test_backtest_exception_execution_result_is_none() -> None:
    bt = _FixedBacktestRunner(raises=True)
    svc = _make_service(backtest_runner=bt)
    result = svc.execute(_INPUT)
    assert result.execution_result is None


# ---------------------------------------------------------------------------
# Backtest failure — FAILED status path
# ---------------------------------------------------------------------------


def test_backtest_failed_status_returns_invalid() -> None:
    bt = _FixedBacktestRunner(result=_failed_backtest())
    svc = _make_service(backtest_runner=bt)
    result = svc.execute(_INPUT)
    assert result.valid is False


def test_backtest_failed_status_preserves_execution_result() -> None:
    failed = _failed_backtest(errors=["compilation error"])
    bt = _FixedBacktestRunner(result=failed)
    svc = _make_service(backtest_runner=bt)
    result = svc.execute(_INPUT)
    assert result.execution_result is failed


def test_backtest_failed_status_halts_scoring() -> None:
    bt = _FixedBacktestRunner(result=_failed_backtest())
    sc = _FixedScoreProvider()
    svc = _make_service(backtest_runner=bt, score_provider=sc)
    svc.execute(_INPUT)
    assert sc.call_count == 0


def test_backtest_failed_status_halts_analysis() -> None:
    bt = _FixedBacktestRunner(result=_failed_backtest())
    an = _FixedAnalysisProvider()
    svc = _make_service(backtest_runner=bt, analysis_provider=an)
    svc.execute(_INPUT)
    assert an.call_count == 0


def test_backtest_failed_status_errors_from_result() -> None:
    bt = _FixedBacktestRunner(result=_failed_backtest(errors=["compilation error"]))
    svc = _make_service(backtest_runner=bt)
    result = svc.execute(_INPUT)
    assert "compilation error" in result.errors


def test_backtest_failed_status_score_is_none() -> None:
    bt = _FixedBacktestRunner(result=_failed_backtest())
    svc = _make_service(backtest_runner=bt)
    result = svc.execute(_INPUT)
    assert result.score_result is None


# ---------------------------------------------------------------------------
# Scoring failure
# ---------------------------------------------------------------------------


def test_scoring_failure_returns_invalid() -> None:
    sc = _FixedScoreProvider(raises=True)
    svc = _make_service(score_provider=sc)
    result = svc.execute(_INPUT)
    assert result.valid is False


def test_scoring_failure_halts_analysis() -> None:
    sc = _FixedScoreProvider(raises=True)
    an = _FixedAnalysisProvider()
    svc = _make_service(score_provider=sc, analysis_provider=an)
    svc.execute(_INPUT)
    assert an.call_count == 0


def test_scoring_failure_error_contains_stage_label() -> None:
    sc = _FixedScoreProvider(raises=True)
    svc = _make_service(score_provider=sc)
    result = svc.execute(_INPUT)
    assert any("scoring" in e for e in result.errors)


def test_scoring_failure_execution_result_preserved() -> None:
    completed = _completed_backtest()
    bt = _FixedBacktestRunner(result=completed)
    sc = _FixedScoreProvider(raises=True)
    svc = _make_service(backtest_runner=bt, score_provider=sc)
    result = svc.execute(_INPUT)
    assert result.execution_result is completed


def test_scoring_failure_score_result_is_none() -> None:
    sc = _FixedScoreProvider(raises=True)
    svc = _make_service(score_provider=sc)
    result = svc.execute(_INPUT)
    assert result.score_result is None


def test_scoring_failure_analysis_report_is_none() -> None:
    sc = _FixedScoreProvider(raises=True)
    svc = _make_service(score_provider=sc)
    result = svc.execute(_INPUT)
    assert result.analysis_report is None


# ---------------------------------------------------------------------------
# Analysis failure
# ---------------------------------------------------------------------------


def test_analysis_failure_returns_invalid() -> None:
    an = _FixedAnalysisProvider(raises=True)
    svc = _make_service(analysis_provider=an)
    result = svc.execute(_INPUT)
    assert result.valid is False


def test_analysis_failure_error_contains_stage_label() -> None:
    an = _FixedAnalysisProvider(raises=True)
    svc = _make_service(analysis_provider=an)
    result = svc.execute(_INPUT)
    assert any("analysis" in e for e in result.errors)


def test_analysis_failure_execution_result_preserved() -> None:
    completed = _completed_backtest()
    bt = _FixedBacktestRunner(result=completed)
    an = _FixedAnalysisProvider(raises=True)
    svc = _make_service(backtest_runner=bt, analysis_provider=an)
    result = svc.execute(_INPUT)
    assert result.execution_result is completed


def test_analysis_failure_score_result_preserved() -> None:
    score = _score_result()
    sc = _FixedScoreProvider(result=score)
    an = _FixedAnalysisProvider(raises=True)
    svc = _make_service(score_provider=sc, analysis_provider=an)
    result = svc.execute(_INPUT)
    assert result.score_result is score


def test_analysis_failure_report_is_none() -> None:
    an = _FixedAnalysisProvider(raises=True)
    svc = _make_service(analysis_provider=an)
    result = svc.execute(_INPUT)
    assert result.analysis_report is None


# ---------------------------------------------------------------------------
# Warnings propagate from every stage
# ---------------------------------------------------------------------------


def test_pipeline_warnings_propagate() -> None:
    run = _make_pipeline_run(_valid_pipeline_result(warnings=["corpus small"]))
    pl = _FixedPipelineRunner(run=run)
    svc = _make_service(pipeline_runner=pl)
    result = svc.execute(_INPUT)
    assert "corpus small" in result.warnings


def test_backtest_warnings_propagate() -> None:
    bt = _FixedBacktestRunner(result=_completed_backtest(warnings=["low trade count"]))
    svc = _make_service(backtest_runner=bt)
    result = svc.execute(_INPUT)
    assert "low trade count" in result.warnings


def test_score_warnings_propagate() -> None:
    sc = _FixedScoreProvider(result=_score_result(warnings=["low sharpe"]))
    svc = _make_service(score_provider=sc)
    result = svc.execute(_INPUT)
    assert "low sharpe" in result.warnings


def test_analysis_warnings_propagate() -> None:
    an = _FixedAnalysisProvider(result=_analysis_report(warnings=["low confidence"]))
    svc = _make_service(analysis_provider=an)
    result = svc.execute(_INPUT)
    assert "low confidence" in result.warnings


def test_warnings_from_all_stages_accumulated() -> None:
    run = _make_pipeline_run(_valid_pipeline_result(warnings=["w-pipeline"]))
    pl = _FixedPipelineRunner(run=run)
    bt = _FixedBacktestRunner(result=_completed_backtest(warnings=["w-backtest"]))
    sc = _FixedScoreProvider(result=_score_result(warnings=["w-score"]))
    an = _FixedAnalysisProvider(result=_analysis_report(warnings=["w-analysis"]))
    svc = _make_service(pl, bt, sc, an)
    result = svc.execute(_INPUT)
    assert "w-pipeline" in result.warnings
    assert "w-backtest" in result.warnings
    assert "w-score" in result.warnings
    assert "w-analysis" in result.warnings


def test_pipeline_failure_warnings_still_propagate() -> None:
    run = _make_pipeline_run(_failed_pipeline_result(warnings=["w-before-fail"]))
    pl = _FixedPipelineRunner(run=run)
    svc = _make_service(pipeline_runner=pl)
    result = svc.execute(_INPUT)
    assert "w-before-fail" in result.warnings


# ---------------------------------------------------------------------------
# Metadata forwarding
# ---------------------------------------------------------------------------


def test_metadata_forwarded_to_pipeline_runner() -> None:
    pl = _FixedPipelineRunner()
    svc = _make_service(pipeline_runner=pl)
    svc.execute(_INPUT, metadata={"env": "test", "v": "2"})
    assert pl.received_metadata == {"env": "test", "v": "2"}


def test_none_metadata_forwarded_as_none() -> None:
    pl = _FixedPipelineRunner()
    svc = _make_service(pipeline_runner=pl)
    svc.execute(_INPUT, metadata=None)
    assert pl.received_metadata is None


def test_input_forwarded_to_pipeline_runner() -> None:
    pl = _FixedPipelineRunner()
    svc = _make_service(pipeline_runner=pl)
    custom_input = StrategyGenerationInput(hypothesis="custom hypothesis", universe=["QQQ"])
    svc.execute(custom_input)
    assert pl.received_input is custom_input


# ---------------------------------------------------------------------------
# Pipeline runner exception propagates
# ---------------------------------------------------------------------------


def test_pipeline_runner_exception_propagates() -> None:
    pl = _FixedPipelineRunner(raises=True)
    svc = _make_service(pipeline_runner=pl)
    with pytest.raises(OSError):
        svc.execute(_INPUT)


# ---------------------------------------------------------------------------
# Injected services are honoured
# ---------------------------------------------------------------------------


def test_injected_pipeline_runner_used() -> None:
    pl = _FixedPipelineRunner()
    svc = _make_service(pipeline_runner=pl)
    svc.execute(_INPUT)
    assert pl.call_count == 1


def test_injected_backtest_runner_used() -> None:
    bt = _FixedBacktestRunner()
    svc = _make_service(backtest_runner=bt)
    svc.execute(_INPUT)
    assert bt.call_count == 1


def test_injected_score_provider_used() -> None:
    sc = _FixedScoreProvider()
    svc = _make_service(score_provider=sc)
    svc.execute(_INPUT)
    assert sc.call_count == 1


def test_injected_analysis_provider_used() -> None:
    an = _FixedAnalysisProvider()
    svc = _make_service(analysis_provider=an)
    svc.execute(_INPUT)
    assert an.call_count == 1


# ---------------------------------------------------------------------------
# Deterministic behavior
# ---------------------------------------------------------------------------


def test_two_executions_both_valid() -> None:
    svc = _make_service()
    r1 = svc.execute(_INPUT)
    r2 = svc.execute(_INPUT)
    assert r1.valid is True
    assert r2.valid is True


def test_two_executions_both_call_pipeline_runner() -> None:
    pl = _FixedPipelineRunner()
    svc = _make_service(pipeline_runner=pl)
    svc.execute(_INPUT)
    svc.execute(_INPUT)
    assert pl.call_count == 2


# ---------------------------------------------------------------------------
# No network calls
# ---------------------------------------------------------------------------


def test_no_network_calls() -> None:
    original = socket.socket

    class _BlockSocket(socket.socket):
        def connect(self, *args: object, **kwargs: object) -> None:
            raise RuntimeError("Network call attempted in test")

        def connect_ex(self, *args: object, **kwargs: object) -> int:
            raise RuntimeError("Network call attempted in test")

    socket.socket = _BlockSocket  # type: ignore[misc]
    try:
        svc = _make_service()
        result = svc.execute(_INPUT)
        assert result.valid is True
    finally:
        socket.socket = original


# ---------------------------------------------------------------------------
# Package-level imports
# ---------------------------------------------------------------------------


def test_package_exports_result() -> None:
    from src.research_pipeline import ResearchExecutionResult as R

    assert R is ResearchExecutionResult


def test_package_exports_service() -> None:
    from src.research_pipeline import ResearchExecutionService as S

    assert S is ResearchExecutionService
