"""Tests for src/analysis/analysis_agent.py — AnalysisAgent."""

from __future__ import annotations

from datetime import date

from src.analysis import AnalysisAgent, AnalysisReport
from src.analysis.analysis_report import VERSION, GENERATOR
from src.backtesting.results import BacktestExecutionResult, BacktestStatus
from src.core.models import StrategySpec
from src.scoring.score_engine import ScoringResult


# ---------------------------------------------------------------------------
# Factories
# ---------------------------------------------------------------------------


def _make_exec_result(
    *,
    total_trades: float = 30.0,
    net_profit_pct: float = 46.0,
    cagr_pct: float = 8.0,
    sharpe_ratio: float = 1.2,
    max_drawdown_pct: float = 15.0,
    strategy_name: str = "TestStrategy",
    extra: dict | None = None,
) -> BacktestExecutionResult:
    metrics: dict[str, float] = {
        "total_trades": total_trades,
        "net_profit_pct": net_profit_pct,
        "cagr_pct": cagr_pct,
        "sharpe_ratio": sharpe_ratio,
        "max_drawdown_pct": max_drawdown_pct,
    }
    if extra:
        metrics.update(extra)
    return BacktestExecutionResult(
        engine_name="lean",
        strategy_name=strategy_name,
        status=BacktestStatus.COMPLETED,
        metrics=metrics,
    )


def _make_scoring_result(
    *,
    score: float = 72.0,
    passed: bool = True,
    failure_reasons: list[str] | None = None,
    warnings: list[str] | None = None,
    metric_scores: dict | None = None,
    strategy_return_pct: float | None = 46.0,
    benchmark_return_pct: float | None = 30.0,
    excess_return_pct: float | None = 16.0,
    outperformed_benchmark: bool | None = True,
    benchmark_symbol: str | None = "SPY",
) -> ScoringResult:
    return ScoringResult(
        score=score,
        passed=passed,
        failure_reasons=failure_reasons or [],
        warnings=warnings or [],
        metric_scores=metric_scores or {
            "cagr": 18.0, "sharpe": 14.0, "drawdown": 15.0,
            "trade_count": 10.0, "benchmark_excess": 15.0,
        },
        strategy_return_pct=strategy_return_pct,
        benchmark_return_pct=benchmark_return_pct,
        excess_return_pct=excess_return_pct,
        outperformed_benchmark=outperformed_benchmark,
        benchmark_symbol=benchmark_symbol,
    )


def _make_spec(name: str = "test-strategy", benchmark: str = "SPY") -> StrategySpec:
    return StrategySpec(
        hypothesis_id="hyp-001",
        name=name,
        description="Test strategy for unit tests.",
        universe=["SPY"],
        in_sample_start=date(2015, 1, 1),
        in_sample_end=date(2018, 12, 31),
        out_of_sample_start=date(2019, 1, 1),
        out_of_sample_end=date(2022, 12, 31),
        entry_rules="Buy when signal fires.",
        exit_rules="Sell when signal reverses.",
        position_sizing="100% when in position.",
        max_position_pct=1.0,
        benchmark=benchmark,
    )


def _analyze(
    exec_result=None,
    scoring_result=None,
    spec=None,
    experiment_id=None,
) -> AnalysisReport:
    if exec_result is None:
        exec_result = _make_exec_result()
    if scoring_result is None:
        scoring_result = _make_scoring_result()
    return AnalysisAgent().analyze(spec, exec_result, scoring_result, experiment_id)


# ---------------------------------------------------------------------------
# Return type and basic structure
# ---------------------------------------------------------------------------


def test_analyze_returns_analysis_report():
    assert isinstance(_analyze(), AnalysisReport)


def test_analyze_report_has_strategy_name():
    r = _analyze(exec_result=_make_exec_result(strategy_name="MySMA"))
    assert r.strategy_name == "MySMA"


def test_analyze_uses_spec_name_when_provided():
    spec = _make_spec(name="spec-name")
    r = _analyze(exec_result=_make_exec_result(strategy_name="exec-name"), spec=spec)
    assert r.strategy_name == "spec-name"


def test_analyze_falls_back_to_exec_name_when_no_spec():
    r = _analyze(exec_result=_make_exec_result(strategy_name="exec-name"), spec=None)
    assert r.strategy_name == "exec-name"


def test_analyze_report_version():
    assert _analyze().version == VERSION


def test_analyze_report_generator():
    assert _analyze().generator == GENERATOR


def test_analyze_experiment_id_default_none():
    assert _analyze().experiment_id is None


def test_analyze_experiment_id_passed_through():
    r = _analyze(experiment_id="exp-abc")
    assert r.experiment_id == "exp-abc"


def test_analyze_executive_summary_nonempty():
    r = _analyze()
    assert isinstance(r.executive_summary, str) and len(r.executive_summary) > 10


def test_analyze_strengths_is_list():
    assert isinstance(_analyze().strengths, list)


def test_analyze_weaknesses_is_list():
    assert isinstance(_analyze().weaknesses, list)


def test_analyze_suggested_improvements_is_list():
    assert isinstance(_analyze().suggested_improvements, list)


def test_analyze_warnings_is_list():
    assert isinstance(_analyze().warnings, list)


def test_analyze_supporting_metrics_has_core_keys():
    sm = _analyze().supporting_metrics
    for key in ("score", "passed", "total_trades", "cagr_pct", "sharpe_ratio",
                "max_drawdown_pct", "net_profit_pct", "excess_return_pct",
                "outperformed_benchmark", "metric_scores"):
        assert key in sm, f"Missing key: {key}"


def test_analyze_confidence_score_in_range():
    r = _analyze()
    assert 0.0 <= r.confidence_score <= 1.0


# ---------------------------------------------------------------------------
# Overall assessment
# ---------------------------------------------------------------------------


def test_analyze_strong_when_score_ge_70_and_passed():
    r = _analyze(scoring_result=_make_scoring_result(score=75.0, passed=True))
    assert r.overall_assessment == "strong"


def test_analyze_acceptable_when_score_60_to_69():
    r = _analyze(scoring_result=_make_scoring_result(score=65.0, passed=True))
    assert r.overall_assessment == "acceptable"


def test_analyze_marginal_when_score_50_to_59():
    r = _analyze(scoring_result=_make_scoring_result(score=55.0, passed=True))
    assert r.overall_assessment == "marginal"


def test_analyze_weak_when_not_passed():
    r = _analyze(
        scoring_result=_make_scoring_result(score=48.0, passed=False),
        exec_result=_make_exec_result(sharpe_ratio=0.4),
    )
    assert r.overall_assessment == "weak"


def test_analyze_weak_when_score_below_50():
    r = _analyze(
        scoring_result=_make_scoring_result(score=40.0, passed=False),
        exec_result=_make_exec_result(sharpe_ratio=0.4),
    )
    assert r.overall_assessment == "weak"


def test_analyze_boundary_score_70_is_strong():
    r = _analyze(scoring_result=_make_scoring_result(score=70.0, passed=True))
    assert r.overall_assessment == "strong"


def test_analyze_boundary_score_60_is_acceptable():
    r = _analyze(scoring_result=_make_scoring_result(score=60.0, passed=True))
    assert r.overall_assessment == "acceptable"


def test_analyze_boundary_score_50_is_marginal():
    r = _analyze(scoring_result=_make_scoring_result(score=50.0, passed=True))
    assert r.overall_assessment == "marginal"


# ---------------------------------------------------------------------------
# Strengths
# ---------------------------------------------------------------------------


def test_strong_score_in_strengths():
    r = _analyze(scoring_result=_make_scoring_result(score=75.0))
    assert any("score" in s.lower() for s in r.strengths)


def test_high_sharpe_in_strengths():
    r = _analyze(exec_result=_make_exec_result(sharpe_ratio=1.8))
    assert any("sharpe" in s.lower() or "risk-adjusted" in s.lower() for s in r.strengths)


def test_high_cagr_in_strengths():
    r = _analyze(exec_result=_make_exec_result(cagr_pct=12.0))
    assert any("12.0" in s or "annual return" in s.lower() for s in r.strengths)


def test_low_drawdown_in_strengths():
    r = _analyze(exec_result=_make_exec_result(max_drawdown_pct=5.0))
    assert any("drawdown" in s.lower() for s in r.strengths)


def test_outperformed_in_strengths():
    r = _analyze(
        exec_result=_make_exec_result(net_profit_pct=50.0),
        scoring_result=_make_scoring_result(
            excess_return_pct=20.0, outperformed_benchmark=True
        ),
    )
    assert any("outperformed" in s.lower() or "SPY" in s for s in r.strengths)


def test_sufficient_trades_in_strengths():
    r = _analyze(exec_result=_make_exec_result(total_trades=25.0))
    assert any("trade" in s.lower() for s in r.strengths)


# ---------------------------------------------------------------------------
# Weaknesses
# ---------------------------------------------------------------------------


def test_weak_strategy_has_failure_weakness():
    r = _analyze(
        exec_result=_make_exec_result(sharpe_ratio=0.3, total_trades=5.0),
        scoring_result=_make_scoring_result(score=30.0, passed=False),
    )
    assert any("passing criteria" in w.lower() or "did not meet" in w.lower() for w in r.weaknesses)


def test_zero_trades_weakness():
    r = _analyze(
        exec_result=_make_exec_result(total_trades=0.0, sharpe_ratio=0.8),
        scoring_result=_make_scoring_result(passed=False),
    )
    assert any("no trades" in w.lower() or "zero" in w.lower() for w in r.weaknesses)


def test_low_trade_count_weakness():
    r = _analyze(
        exec_result=_make_exec_result(total_trades=5.0, sharpe_ratio=0.8),
        scoring_result=_make_scoring_result(passed=True, score=55.0),
    )
    assert any("insufficient trade" in w.lower() or "trade count" in w.lower() for w in r.weaknesses)


def test_high_drawdown_weakness():
    r = _analyze(
        exec_result=_make_exec_result(max_drawdown_pct=35.0, sharpe_ratio=0.8),
        scoring_result=_make_scoring_result(passed=False),
    )
    assert any("drawdown" in w.lower() for w in r.weaknesses)


def test_low_sharpe_weakness():
    r = _analyze(
        exec_result=_make_exec_result(sharpe_ratio=0.3),
        scoring_result=_make_scoring_result(passed=False),
    )
    assert any("sharpe" in w.lower() or "risk-adjusted" in w.lower() for w in r.weaknesses)


def test_negative_cagr_weakness():
    r = _analyze(
        exec_result=_make_exec_result(cagr_pct=-2.0, sharpe_ratio=0.8),
        scoring_result=_make_scoring_result(passed=True, score=55.0),
    )
    assert any("negative cagr" in w.lower() or "cagr" in w.lower() for w in r.weaknesses)


def test_low_cagr_weakness():
    r = _analyze(
        exec_result=_make_exec_result(cagr_pct=1.5, sharpe_ratio=0.8),
        scoring_result=_make_scoring_result(passed=True, score=55.0),
    )
    assert any("cagr" in w.lower() for w in r.weaknesses)


def test_underperformed_benchmark_weakness():
    r = _analyze(
        exec_result=_make_exec_result(net_profit_pct=20.0),
        scoring_result=_make_scoring_result(
            excess_return_pct=-10.0,
            outperformed_benchmark=False,
            strategy_return_pct=20.0,
        ),
    )
    assert any("underperformed" in w.lower() for w in r.weaknesses)


def test_profitable_but_underperformed_benchmark():
    r = _analyze(
        exec_result=_make_exec_result(net_profit_pct=20.0),
        scoring_result=_make_scoring_result(
            excess_return_pct=-10.0,
            outperformed_benchmark=False,
            strategy_return_pct=20.0,
        ),
    )
    text = " ".join(r.weaknesses).lower()
    assert "profitable" in text or "underperformed" in text


def test_good_strategy_has_no_sharpe_weakness():
    r = _analyze(exec_result=_make_exec_result(sharpe_ratio=1.5))
    assert not any("sharpe" in w.lower() or "risk-adjusted" in w.lower() for w in r.weaknesses)


def test_good_strategy_has_no_drawdown_weakness():
    r = _analyze(exec_result=_make_exec_result(max_drawdown_pct=8.0))
    assert not any("drawdown" in w.lower() for w in r.weaknesses)


# ---------------------------------------------------------------------------
# Risk assessment
# ---------------------------------------------------------------------------


def test_high_drawdown_risk_level_high():
    r = _analyze(exec_result=_make_exec_result(max_drawdown_pct=35.0, sharpe_ratio=0.8))
    assert "HIGH" in r.risk_assessment


def test_low_sharpe_risk_level_high():
    r = _analyze(exec_result=_make_exec_result(sharpe_ratio=0.3, max_drawdown_pct=10.0))
    assert "HIGH" in r.risk_assessment


def test_moderate_drawdown_risk_level_elevated():
    r = _analyze(
        exec_result=_make_exec_result(max_drawdown_pct=25.0, sharpe_ratio=1.0)
    )
    assert "ELEVATED" in r.risk_assessment


def test_low_risk_level_for_good_metrics():
    r = _analyze(exec_result=_make_exec_result(max_drawdown_pct=5.0, sharpe_ratio=1.5))
    assert "LOW" in r.risk_assessment


def test_risk_assessment_mentions_drawdown():
    r = _analyze()
    assert "drawdown" in r.risk_assessment.lower()


def test_risk_assessment_mentions_sharpe():
    r = _analyze()
    assert "sharpe" in r.risk_assessment.lower()


# ---------------------------------------------------------------------------
# Benchmark assessment
# ---------------------------------------------------------------------------


def test_benchmark_assessment_mentions_outperformance():
    r = _analyze(
        scoring_result=_make_scoring_result(
            excess_return_pct=16.0, outperformed_benchmark=True
        )
    )
    assert "outperformed" in r.benchmark_assessment.lower() or "exceeded" in r.benchmark_assessment.lower()


def test_benchmark_assessment_mentions_underperformance():
    r = _analyze(
        scoring_result=_make_scoring_result(
            excess_return_pct=-10.0, outperformed_benchmark=False
        )
    )
    assert "underperformed" in r.benchmark_assessment.lower()


def test_benchmark_assessment_no_data():
    r = _analyze(
        scoring_result=_make_scoring_result(
            excess_return_pct=None,
            outperformed_benchmark=None,
            benchmark_return_pct=None,
        )
    )
    assert "no benchmark" in r.benchmark_assessment.lower() or "not available" in r.benchmark_assessment.lower()


def test_benchmark_assessment_strong_outperformance():
    r = _analyze(
        scoring_result=_make_scoring_result(
            excess_return_pct=15.0, outperformed_benchmark=True
        )
    )
    assert "strong" in r.benchmark_assessment.lower() or "meaningful" in r.benchmark_assessment.lower()


def test_benchmark_assessment_marginal_underperformance():
    r = _analyze(
        scoring_result=_make_scoring_result(
            excess_return_pct=-3.0, outperformed_benchmark=False
        )
    )
    assert "marginally" in r.benchmark_assessment.lower() or "marginal" in r.benchmark_assessment.lower()


# ---------------------------------------------------------------------------
# Suggested improvements
# ---------------------------------------------------------------------------


def test_high_drawdown_suggests_stop_loss():
    r = _analyze(
        exec_result=_make_exec_result(max_drawdown_pct=35.0, sharpe_ratio=0.8),
        scoring_result=_make_scoring_result(passed=False),
    )
    improvements = " ".join(r.suggested_improvements).lower()
    assert "stop-loss" in improvements or "stop loss" in improvements or "drawdown" in improvements


def test_low_sharpe_suggests_redesign():
    r = _analyze(
        exec_result=_make_exec_result(sharpe_ratio=0.3),
        scoring_result=_make_scoring_result(passed=False),
    )
    improvements = " ".join(r.suggested_improvements).lower()
    assert "entry" in improvements or "exit" in improvements or "sharpe" in improvements or "risk-adjusted" in improvements


def test_low_trade_count_suggests_longer_period():
    r = _analyze(
        exec_result=_make_exec_result(total_trades=5.0, sharpe_ratio=0.8),
        scoring_result=_make_scoring_result(passed=True, score=55.0),
    )
    improvements = " ".join(r.suggested_improvements).lower()
    assert "longer" in improvements or "period" in improvements or "trade" in improvements


def test_underperformed_suggests_reassessment():
    r = _analyze(
        scoring_result=_make_scoring_result(
            excess_return_pct=-15.0, outperformed_benchmark=False
        )
    )
    improvements = " ".join(r.suggested_improvements).lower()
    assert "reassess" in improvements or "edge" in improvements or "buy-and-hold" in improvements


def test_no_trades_suggests_verify_logic():
    r = _analyze(
        exec_result=_make_exec_result(total_trades=0.0, sharpe_ratio=0.8),
        scoring_result=_make_scoring_result(passed=False),
    )
    improvements = " ".join(r.suggested_improvements).lower()
    assert "verify" in improvements or "logic" in improvements or "no trade" in improvements


def test_good_strategy_has_no_stop_loss_suggestion():
    r = _analyze(
        exec_result=_make_exec_result(max_drawdown_pct=8.0, sharpe_ratio=1.5),
    )
    improvements = " ".join(r.suggested_improvements).lower()
    assert "stop-loss" not in improvements and "trailing stop" not in improvements


# ---------------------------------------------------------------------------
# Confidence score
# ---------------------------------------------------------------------------


def test_confidence_zero_trades_returns_zero():
    r = _analyze(
        exec_result=_make_exec_result(total_trades=0.0, sharpe_ratio=0.8),
        scoring_result=_make_scoring_result(passed=False),
    )
    assert r.confidence_score == 0.0


def test_confidence_lt_5_trades():
    r = _analyze(exec_result=_make_exec_result(total_trades=3.0))
    assert r.confidence_score == 0.2


def test_confidence_5_to_9_trades():
    r = _analyze(exec_result=_make_exec_result(total_trades=7.0))
    assert r.confidence_score == 0.4


def test_confidence_10_to_19_trades():
    r = _analyze(exec_result=_make_exec_result(total_trades=15.0))
    assert r.confidence_score == 0.6


def test_confidence_20_to_29_trades():
    r = _analyze(exec_result=_make_exec_result(total_trades=25.0))
    assert r.confidence_score == 0.75


def test_confidence_ge_30_trades():
    r = _analyze(exec_result=_make_exec_result(total_trades=30.0))
    assert r.confidence_score == 0.9


def test_confidence_missing_metrics_is_low():
    result = BacktestExecutionResult(
        engine_name="lean",
        strategy_name="TestStrategy",
        status=BacktestStatus.COMPLETED,
        metrics={"total_trades": 30.0},  # missing cagr_pct etc.
    )
    sr = _make_scoring_result(passed=False)
    report = AnalysisAgent().analyze(None, result, sr)
    assert report.confidence_score == 0.1


# ---------------------------------------------------------------------------
# Warnings
# ---------------------------------------------------------------------------


def test_low_trade_count_adds_warning():
    r = _analyze(exec_result=_make_exec_result(total_trades=5.0))
    assert any("trade count" in w.lower() or "low trade" in w.lower() for w in r.warnings)


def test_zero_trades_adds_warning():
    r = _analyze(
        exec_result=_make_exec_result(total_trades=0.0, sharpe_ratio=0.8),
        scoring_result=_make_scoring_result(passed=False),
    )
    assert any("no trade" in w.lower() or "zero" in w.lower() or "executed" in w.lower() for w in r.warnings)


def test_scoring_warnings_propagated_to_report():
    sr = _make_scoring_result(warnings=["Sharpe ratio marginal (0.50–0.70): 0.600"])
    r = _analyze(scoring_result=sr)
    assert any("marginal" in w.lower() or "sharpe" in w.lower() for w in r.warnings)


def test_missing_metrics_adds_warning():
    result = BacktestExecutionResult(
        engine_name="lean",
        strategy_name="TestStrategy",
        status=BacktestStatus.COMPLETED,
        metrics={"total_trades": 30.0},
    )
    sr = _make_scoring_result(passed=False)
    report = AnalysisAgent().analyze(None, result, sr)
    assert any("missing" in w.lower() for w in report.warnings)


def test_sufficient_trades_no_low_count_warning():
    r = _analyze(exec_result=_make_exec_result(total_trades=25.0))
    assert not any("low trade count" in w.lower() for w in r.warnings)


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------


def test_analyze_is_deterministic():
    exec_result = _make_exec_result()
    scoring_result = _make_scoring_result()
    agent = AnalysisAgent()

    r1 = agent.analyze(None, exec_result, scoring_result)
    r2 = agent.analyze(None, exec_result, scoring_result)

    assert r1.executive_summary == r2.executive_summary
    assert r1.overall_assessment == r2.overall_assessment
    assert r1.strengths == r2.strengths
    assert r1.weaknesses == r2.weaknesses
    assert r1.risk_assessment == r2.risk_assessment
    assert r1.benchmark_assessment == r2.benchmark_assessment
    assert r1.suggested_improvements == r2.suggested_improvements
    assert r1.confidence_score == r2.confidence_score
    assert r1.warnings == r2.warnings


def test_analyze_id_differs_across_calls():
    exec_result = _make_exec_result()
    scoring_result = _make_scoring_result()
    agent = AnalysisAgent()
    r1 = agent.analyze(None, exec_result, scoring_result)
    r2 = agent.analyze(None, exec_result, scoring_result)
    assert r1.id != r2.id


# ---------------------------------------------------------------------------
# Serialisation round-trip
# ---------------------------------------------------------------------------


def test_report_to_dict_from_dict_round_trip():
    r = _analyze()
    restored = AnalysisReport.from_dict(r.to_dict())
    assert restored.strategy_name == r.strategy_name
    assert restored.overall_assessment == r.overall_assessment
    assert restored.confidence_score == r.confidence_score
    assert restored.strengths == r.strengths
    assert restored.suggested_improvements == r.suggested_improvements
