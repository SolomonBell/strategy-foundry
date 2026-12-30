"""Phase 25D — strategy quality improvements.

Three areas:
  A. Strategy-family diversification: get_diverse_angle() avoids failed families;
     new angles (rsi-mean-reversion, cross-asset-confirmation, regime-switching-drawdown)
     cover distinct strategy families; campaign tracks and avoids failed angles.
  B. Benchmark comparison: ResearchExecutionService auto-computes SPY benchmark
     return from the parquet cache and passes it to the score provider.
  C. Walk-forward / out-of-sample reporting: AnalysisAgent embeds OOS date fields
     in supporting_metrics and mentions the OOS period in the executive summary.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any



# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _make_scoring_result(
    score: float = 60.0,
    passed: bool = True,
    sharpe: float = 0.8,
    cagr_pct: float = 5.0,
    benchmark_return_pct: float | None = None,
) -> Any:
    from src.scoring.score_engine import ScoringResult
    net_profit = cagr_pct * 3  # rough stand-in
    excess = (net_profit - benchmark_return_pct) if benchmark_return_pct is not None else None
    return ScoringResult(
        score=score,
        passed=passed,
        failure_reasons=[],
        warnings=[],
        metric_scores={"cagr": 15.0, "sharpe": 15.0, "drawdown": 15.0,
                       "trade_count": 8.0, "benchmark_excess": 10.0},
        strategy_return_pct=net_profit,
        benchmark_symbol="SPY",
        benchmark_return_pct=benchmark_return_pct,
        excess_return_pct=excess,
        outperformed_benchmark=(excess > 0) if excess is not None else None,
    )


def _make_backtest_result(
    sharpe: float = 0.8,
    cagr_pct: float = 5.0,
    drawdown: float = 10.0,
    trades: int = 20,
) -> Any:
    from src.backtesting.results import BacktestExecutionResult, BacktestStatus
    return BacktestExecutionResult(
        engine_name="lean",
        strategy_name="test-strategy",
        status=BacktestStatus.COMPLETED,
        metrics={
            "sharpe_ratio": sharpe,
            "cagr_pct": cagr_pct,
            "max_drawdown_pct": drawdown,
            "total_trades": trades,
            "net_profit_pct": cagr_pct * 3,
        },
    )


def _make_strategy_spec(
    in_sample_start: date = date(2018, 1, 1),
    in_sample_end: date = date(2022, 12, 31),
    out_of_sample_start: date = date(2023, 1, 2),
    out_of_sample_end: date = date(2024, 12, 31),
    benchmark: str = "SPY",
) -> Any:
    from src.core.models import StrategySpec
    return StrategySpec(
        hypothesis_id="test-hyp",
        name="test-strategy",
        description="A test strategy.",
        universe=["SPY", "QQQ", "TLT", "GLD"],
        in_sample_start=in_sample_start,
        in_sample_end=in_sample_end,
        out_of_sample_start=out_of_sample_start,
        out_of_sample_end=out_of_sample_end,
        entry_rules="enter on signal",
        exit_rules="exit on signal",
        position_sizing="equal weight",
        max_position_pct=0.25,
        benchmark=benchmark,
    )


# ---------------------------------------------------------------------------
# Section A: Strategy-family diversification
# ---------------------------------------------------------------------------

class TestAngleDiversification:
    from src.research_pipeline.campaign_prompt_angles import (
        RESEARCH_ANGLES,
        get_angle,
        get_diverse_angle,
        IterationLesson,
    )

    def test_new_rsi_mean_reversion_angle_present(self):
        from src.research_pipeline.campaign_prompt_angles import RESEARCH_ANGLES
        names = {a.name for a in RESEARCH_ANGLES}
        assert "rsi-mean-reversion" in names

    def test_new_cross_asset_confirmation_angle_present(self):
        from src.research_pipeline.campaign_prompt_angles import RESEARCH_ANGLES
        names = {a.name for a in RESEARCH_ANGLES}
        assert "cross-asset-confirmation" in names

    def test_new_regime_switching_angle_present(self):
        from src.research_pipeline.campaign_prompt_angles import RESEARCH_ANGLES
        names = {a.name for a in RESEARCH_ANGLES}
        assert "regime-switching-drawdown" in names

    def test_rsi_angle_description_forbids_momentum_factor(self):
        from src.research_pipeline.campaign_prompt_angles import RESEARCH_ANGLES
        rsi = next(a for a in RESEARCH_ANGLES if a.name == "rsi-mean-reversion")
        # RSI mean reversion should explicitly distinguish from momentum
        assert "momentum" in rsi.description.lower() or "return_lookback" in rsi.description.lower()

    def test_total_angles_at_least_13(self):
        from src.research_pipeline.campaign_prompt_angles import RESEARCH_ANGLES
        assert len(RESEARCH_ANGLES) >= 13

    def test_get_diverse_angle_skips_failed_angle(self):
        from src.research_pipeline.campaign_prompt_angles import (
            RESEARCH_ANGLES, get_diverse_angle,
        )
        # Mark the first N-1 angles as failed; the last one should be selected.
        all_but_last = [a.name for a in RESEARCH_ANGLES[:-1]]
        selected = get_diverse_angle(0, all_but_last)
        assert selected.name not in all_but_last
        assert selected is RESEARCH_ANGLES[-1]

    def test_get_diverse_angle_skips_first_angle_when_failed(self):
        from src.research_pipeline.campaign_prompt_angles import (
            RESEARCH_ANGLES, get_diverse_angle,
        )
        first_name = RESEARCH_ANGLES[0].name
        selected = get_diverse_angle(0, [first_name])
        assert selected.name != first_name

    def test_get_diverse_angle_falls_back_when_all_failed(self):
        from src.research_pipeline.campaign_prompt_angles import (
            RESEARCH_ANGLES, get_angle, get_diverse_angle,
        )
        all_names = [a.name for a in RESEARCH_ANGLES]
        # All angles failed → fallback to normal cyclic
        for i in range(5):
            selected = get_diverse_angle(i, all_names)
            assert selected is get_angle(i)

    def test_get_diverse_angle_no_failed_behaves_like_get_angle(self):
        from src.research_pipeline.campaign_prompt_angles import get_angle, get_diverse_angle
        for i in range(20):
            assert get_diverse_angle(i, []) is get_angle(i)

    def test_iteration_lesson_has_research_angle_field(self):
        from src.research_pipeline.campaign_prompt_angles import IterationLesson
        lesson = IterationLesson(
            iteration=1,
            strategy_name="test",
            overall_assessment="weak",
            sharpe=0.3,
            cagr_pct=1.0,
            trade_count=5,
            max_drawdown_pct=20.0,
            research_angle="high-sharpe-trend",
        )
        assert lesson.research_angle == "high-sharpe-trend"

    def test_iteration_lesson_research_angle_defaults_empty(self):
        from src.research_pipeline.campaign_prompt_angles import IterationLesson
        lesson = IterationLesson(
            iteration=1,
            strategy_name="test",
            overall_assessment="weak",
            sharpe=None,
            cagr_pct=None,
            trade_count=None,
            max_drawdown_pct=None,
        )
        assert lesson.research_angle == ""

    def test_extract_iteration_lesson_stores_angle_name(self):
        from src.research_pipeline.campaign_prompt_angles import extract_iteration_lesson
        from src.research_pipeline.research_execution_service import ResearchExecutionResult
        from src.research_pipeline.research_pipeline_run import ResearchPipelineRun
        from src.research_pipeline.research_pipeline_service import ResearchPipelineResult
        from src.llm.contracts import StrategyGenerationInput

        inp = StrategyGenerationInput(hypothesis="test", universe=["SPY"])
        pipeline_result = ResearchPipelineResult(
            hypothesis=None,
            research_candidate=None,
            strategy_spec=None,
            errors=["pipeline failed"],
        )
        pipeline_run = ResearchPipelineRun.create(input=inp, result=pipeline_result)
        result = ResearchExecutionResult(
            pipeline_run=pipeline_run,
            execution_result=None,
            score_result=None,
            analysis_report=None,
            errors=["pipeline failed"],
        )
        lesson = extract_iteration_lesson(result, 0, angle_name="rsi-mean-reversion")
        assert lesson is not None
        assert lesson.research_angle == "rsi-mean-reversion"

    def test_campaign_runner_uses_diverse_angle_when_failures_occur(self):
        """Campaign runner avoids failed angle names in subsequent iterations."""
        from src.research_pipeline.research_campaign_runner import ResearchCampaignRunner

        # Build a fake demo runner that records called prompts.
        call_records: list[dict] = []

        class _TrackingDemoRunner:
            def run(self, hypothesis, universe, metadata=None):
                call_records.append({
                    "hypothesis": hypothesis,
                    "metadata": metadata or {},
                })
                # Return a failing result (pipeline error) for the first iteration.
                from src.research_pipeline.research_execution_service import ResearchExecutionResult
                from src.research_pipeline.research_pipeline_run import ResearchPipelineRun
                from src.research_pipeline.research_pipeline_service import ResearchPipelineResult
                from src.llm.contracts import StrategyGenerationInput
                inp = StrategyGenerationInput(hypothesis=hypothesis, universe=universe)
                pr = ResearchPipelineResult(
                    hypothesis=None, research_candidate=None,
                    strategy_spec=None, errors=["fail"],
                )
                run = ResearchPipelineRun.create(input=inp, result=pr)
                return ResearchExecutionResult(
                    pipeline_run=run,
                    execution_result=None, score_result=None, analysis_report=None,
                    errors=["fail"],
                )

        runner = ResearchCampaignRunner(demo_runner=_TrackingDemoRunner(), universe=["SPY"])
        runner.run_campaign("test", iterations=3)

        # All 3 iterations should have different angle names.
        angle_names = [r["metadata"].get("research_angle") for r in call_records]
        assert len(angle_names) == 3
        # The angle for iteration 1 should differ from iteration 0 (since iter 0 failed).
        assert angle_names[0] != angle_names[1], (
            f"Expected iter 1 to avoid iter 0's angle {angle_names[0]!r}, "
            f"but got {angle_names[1]!r}"
        )

    def test_campaign_runner_metadata_has_research_angle(self):
        """research_angle key appears in iteration metadata."""
        from src.research_pipeline.research_campaign_runner import ResearchCampaignRunner

        metadata_records: list[dict] = []

        class _FakeDemoRunner:
            def run(self, hypothesis, universe, metadata=None):
                metadata_records.append(metadata or {})
                from src.research_pipeline.research_execution_service import ResearchExecutionResult
                from src.research_pipeline.research_pipeline_run import ResearchPipelineRun
                from src.research_pipeline.research_pipeline_service import ResearchPipelineResult
                from src.llm.contracts import StrategyGenerationInput
                inp = StrategyGenerationInput(hypothesis=hypothesis, universe=universe)
                pr = ResearchPipelineResult(
                    hypothesis=None, research_candidate=None, strategy_spec=None, errors=[]
                )
                run = ResearchPipelineRun.create(input=inp, result=pr)
                return ResearchExecutionResult(
                    pipeline_run=run, execution_result=None, score_result=None,
                    analysis_report=None, errors=["no spec"],
                )

        runner = ResearchCampaignRunner(demo_runner=_FakeDemoRunner(), universe=["SPY"])
        runner.run_campaign("test", iterations=2)
        for meta in metadata_records:
            assert "research_angle" in meta


# ---------------------------------------------------------------------------
# Section B: Benchmark comparison via cache
# ---------------------------------------------------------------------------

class TestBenchmarkFromCache:
    def _make_spy_cache(self, tmp_path: Path, start: date, end: date) -> Path:
        """Create a minimal SPY daily parquet cache file."""
        import pandas as pd

        cache_dir = tmp_path / "cache" / "daily"
        cache_dir.mkdir(parents=True)
        spy_path = cache_dir / "SPY.parquet"

        dates = pd.date_range(start=start, end=end, freq="B")
        prices = [100.0 + i * 0.5 for i in range(len(dates))]  # steadily rising
        df = pd.DataFrame({"close": prices, "adj_close": prices}, index=dates)
        df.to_parquet(spy_path)
        return tmp_path / "cache"

    def test_compute_benchmark_return_from_cache(self, tmp_path):
        from src.scoring.score_engine import compute_benchmark_return
        start, end = date(2020, 1, 2), date(2020, 12, 31)
        cache_dir = self._make_spy_cache(tmp_path, start, end)
        ret = compute_benchmark_return("SPY", cache_dir, start, end)
        assert ret is not None
        assert ret > 0  # price was rising

    def test_compute_benchmark_return_missing_cache_returns_none(self, tmp_path):
        from src.scoring.score_engine import compute_benchmark_return
        start, end = date(2020, 1, 2), date(2020, 12, 31)
        cache_dir = tmp_path / "empty_cache"
        cache_dir.mkdir(parents=True)
        ret = compute_benchmark_return("SPY", cache_dir, start, end)
        assert ret is None

    def test_execution_service_passes_benchmark_to_score_provider(self, tmp_path):
        """ResearchExecutionService computes and forwards benchmark_return_pct."""
        from src.scoring.score_engine import ScoringResult
        from src.research_pipeline.research_execution_service import ResearchExecutionService

        # Build a tiny SPY cache.
        start, end = date(2020, 1, 2), date(2021, 12, 31)
        cache_dir = self._make_spy_cache(tmp_path, start, end)

        received_kwargs: list[dict] = []

        class _RecordingScoreProvider:
            def score(self, backtest_result, *, benchmark_symbol=None, benchmark_return_pct=None, **kw):
                received_kwargs.append({
                    "benchmark_symbol": benchmark_symbol,
                    "benchmark_return_pct": benchmark_return_pct,
                })
                return ScoringResult(
                    score=60.0, passed=True, failure_reasons=[], warnings=[],
                    metric_scores={}, strategy_return_pct=5.0,
                    benchmark_symbol=benchmark_symbol,
                    benchmark_return_pct=benchmark_return_pct,
                    excess_return_pct=None, outperformed_benchmark=None,
                )

        class _StubPipelineRunner:
            def run(self, input, metadata=None):
                from src.research_pipeline.research_pipeline_run import ResearchPipelineRun
                from src.research_pipeline.research_pipeline_service import ResearchPipelineResult
                spec = _make_strategy_spec(
                    in_sample_start=start,
                    in_sample_end=date(2021, 12, 31),
                    out_of_sample_start=date(2022, 1, 2),
                    out_of_sample_end=date(2023, 12, 31),
                )
                pr = ResearchPipelineResult(
                    hypothesis=None, research_candidate=None,
                    strategy_spec=spec, errors=[],
                )
                return ResearchPipelineRun.create(input=input, result=pr)

        class _StubBacktestRunner:
            def run(self, strategy_spec):
                return _make_backtest_result()

        class _StubAnalysisProvider:
            def analyze(self, strategy_spec, backtest_result, scoring_result, experiment_id=None):
                from src.analysis.analysis_report import AnalysisReport
                return AnalysisReport(
                    strategy_name="test",
                    executive_summary="ok",
                    overall_assessment="acceptable",
                    strengths=[],
                    weaknesses=[],
                    risk_assessment="low",
                    benchmark_assessment="ok",
                    suggested_improvements=[],
                    warnings=[],
                    confidence_score=0.8,
                    supporting_metrics={},
                )

        svc = ResearchExecutionService(
            pipeline_runner=_StubPipelineRunner(),
            backtest_runner=_StubBacktestRunner(),
            score_provider=_RecordingScoreProvider(),
            analysis_provider=_StubAnalysisProvider(),
            cache_dir=str(cache_dir),
            benchmark_symbol="SPY",
        )
        from src.llm.contracts import StrategyGenerationInput
        svc.execute(StrategyGenerationInput(hypothesis="test", universe=["SPY"]))

        assert len(received_kwargs) == 1
        assert received_kwargs[0]["benchmark_symbol"] == "SPY"
        assert received_kwargs[0]["benchmark_return_pct"] is not None
        assert isinstance(received_kwargs[0]["benchmark_return_pct"], float)

    def test_execution_service_no_cache_passes_none_benchmark(self, tmp_path):
        """When cache is empty (no SPY file), benchmark_return_pct is None."""
        from src.research_pipeline.research_execution_service import ResearchExecutionService

        empty_cache = tmp_path / "empty"
        empty_cache.mkdir()

        received_kwargs: list[dict] = []

        class _RecordingScoreProvider:
            def score(self, backtest_result, *, benchmark_symbol=None, benchmark_return_pct=None, **kw):
                received_kwargs.append({"benchmark_return_pct": benchmark_return_pct})
                from src.scoring.score_engine import ScoringResult
                return ScoringResult(
                    score=60.0, passed=True, failure_reasons=[], warnings=[],
                    metric_scores={}, strategy_return_pct=5.0,
                    benchmark_symbol=benchmark_symbol,
                    benchmark_return_pct=benchmark_return_pct,
                    excess_return_pct=None, outperformed_benchmark=None,
                )

        class _StubPipelineRunner:
            def run(self, input, metadata=None):
                from src.research_pipeline.research_pipeline_run import ResearchPipelineRun
                from src.research_pipeline.research_pipeline_service import ResearchPipelineResult
                spec = _make_strategy_spec()
                pr = ResearchPipelineResult(
                    hypothesis=None, research_candidate=None, strategy_spec=spec, errors=[]
                )
                return ResearchPipelineRun.create(input=input, result=pr)

        class _StubBacktestRunner:
            def run(self, strategy_spec):
                return _make_backtest_result()

        class _StubAnalysisProvider:
            def analyze(self, *args, **kwargs):
                from src.analysis.analysis_report import AnalysisReport
                return AnalysisReport(
                    strategy_name="test", executive_summary="ok",
                    overall_assessment="acceptable", strengths=[], weaknesses=[],
                    risk_assessment="low", benchmark_assessment="ok",
                    suggested_improvements=[], warnings=[], confidence_score=0.8,
                    supporting_metrics={},
                )

        svc = ResearchExecutionService(
            pipeline_runner=_StubPipelineRunner(),
            backtest_runner=_StubBacktestRunner(),
            score_provider=_RecordingScoreProvider(),
            analysis_provider=_StubAnalysisProvider(),
            cache_dir=str(empty_cache),
            benchmark_symbol="SPY",
        )
        from src.llm.contracts import StrategyGenerationInput
        svc.execute(StrategyGenerationInput(hypothesis="test", universe=["SPY"]))

        assert received_kwargs[0]["benchmark_return_pct"] is None

    def test_score_result_has_benchmark_return_pct_when_cache_available(self, tmp_path):
        """End-to-end: ScoringEngine produces benchmark_return_pct from cache."""
        from src.scoring.score_engine import ScoringEngine, compute_benchmark_return

        start, end = date(2020, 1, 2), date(2021, 12, 31)
        cache_dir = self._make_spy_cache(tmp_path, start, end)
        benchmark_return = compute_benchmark_return("SPY", cache_dir, start, end)
        assert benchmark_return is not None

        bt = _make_backtest_result()
        sr = ScoringEngine().score(bt, benchmark_symbol="SPY", benchmark_return_pct=benchmark_return)
        assert sr.benchmark_return_pct is not None
        assert sr.benchmark_symbol == "SPY"
        assert sr.excess_return_pct is not None
        assert sr.outperformed_benchmark is not None


# ---------------------------------------------------------------------------
# Section C: Walk-forward / OOS reporting in AnalysisReport
# ---------------------------------------------------------------------------

class TestOOSMetricsInAnalysisReport:
    def test_supporting_metrics_has_oos_date_fields_when_spec_provided(self):
        from src.analysis.analysis_agent import AnalysisAgent
        spec = _make_strategy_spec()
        bt = _make_backtest_result()
        sr = _make_scoring_result()
        report = AnalysisAgent().analyze(spec, bt, sr)
        m = report.supporting_metrics
        assert "in_sample_start" in m
        assert "in_sample_end" in m
        assert "out_of_sample_start" in m
        assert "out_of_sample_end" in m

    def test_oos_dates_are_iso_strings_when_spec_provided(self):
        from src.analysis.analysis_agent import AnalysisAgent
        spec = _make_strategy_spec(
            in_sample_start=date(2018, 1, 1),
            in_sample_end=date(2022, 12, 31),
            out_of_sample_start=date(2023, 1, 2),
            out_of_sample_end=date(2024, 12, 31),
        )
        bt = _make_backtest_result()
        sr = _make_scoring_result()
        report = AnalysisAgent().analyze(spec, bt, sr)
        m = report.supporting_metrics
        assert m["in_sample_start"] == "2018-01-01"
        assert m["in_sample_end"] == "2022-12-31"
        assert m["out_of_sample_start"] == "2023-01-02"
        assert m["out_of_sample_end"] == "2024-12-31"

    def test_oos_dates_are_none_when_no_spec_provided(self):
        from src.analysis.analysis_agent import AnalysisAgent
        bt = _make_backtest_result()
        sr = _make_scoring_result()
        report = AnalysisAgent().analyze(None, bt, sr)
        m = report.supporting_metrics
        assert m["in_sample_start"] is None
        assert m["in_sample_end"] is None
        assert m["out_of_sample_start"] is None
        assert m["out_of_sample_end"] is None

    def test_oos_reserved_fields_present_in_supporting_metrics(self):
        """oos_sharpe and oos_score keys are always present (None = not yet run)."""
        from src.analysis.analysis_agent import AnalysisAgent
        bt = _make_backtest_result()
        sr = _make_scoring_result()
        report = AnalysisAgent().analyze(None, bt, sr)
        assert "oos_sharpe" in report.supporting_metrics
        assert "oos_score" in report.supporting_metrics
        assert report.supporting_metrics["oos_sharpe"] is None
        assert report.supporting_metrics["oos_score"] is None

    def test_executive_summary_mentions_oos_period_when_spec_provided(self):
        from src.analysis.analysis_agent import AnalysisAgent
        spec = _make_strategy_spec(
            out_of_sample_start=date(2023, 1, 2),
            out_of_sample_end=date(2024, 12, 31),
        )
        bt = _make_backtest_result()
        sr = _make_scoring_result()
        report = AnalysisAgent().analyze(spec, bt, sr)
        summary = report.executive_summary
        assert "out-of-sample" in summary.lower() or "pending" in summary.lower()
        assert "2023" in summary  # OOS start year

    def test_executive_summary_does_not_mention_oos_when_no_spec(self):
        from src.analysis.analysis_agent import AnalysisAgent
        bt = _make_backtest_result()
        sr = _make_scoring_result()
        report = AnalysisAgent().analyze(None, bt, sr)
        summary = report.executive_summary
        assert "pending validation" not in summary

    def test_in_sample_end_in_executive_summary(self):
        from src.analysis.analysis_agent import AnalysisAgent
        spec = _make_strategy_spec(in_sample_end=date(2022, 12, 31))
        bt = _make_backtest_result()
        sr = _make_scoring_result()
        report = AnalysisAgent().analyze(spec, bt, sr)
        assert "2022" in report.executive_summary

    def test_oos_fields_survive_round_trip_serialisation(self):
        from src.analysis.analysis_agent import AnalysisAgent
        from src.analysis.analysis_report import AnalysisReport
        spec = _make_strategy_spec()
        bt = _make_backtest_result()
        sr = _make_scoring_result()
        report = AnalysisAgent().analyze(spec, bt, sr)
        d = report.to_dict()
        restored = AnalysisReport.from_dict(d)
        assert restored.supporting_metrics["in_sample_start"] == "2018-01-01"
        assert restored.supporting_metrics["out_of_sample_start"] == "2023-01-02"
        assert restored.supporting_metrics["oos_sharpe"] is None

    def test_existing_score_fields_still_present_in_supporting_metrics(self):
        """Phase 25D must not remove existing supporting_metrics fields."""
        from src.analysis.analysis_agent import AnalysisAgent
        spec = _make_strategy_spec()
        bt = _make_backtest_result()
        sr = _make_scoring_result(benchmark_return_pct=40.0)
        report = AnalysisAgent().analyze(spec, bt, sr)
        m = report.supporting_metrics
        assert "score" in m
        assert "sharpe_ratio" in m
        assert "cagr_pct" in m
        assert "benchmark_return_pct" in m
        assert "metric_scores" in m
