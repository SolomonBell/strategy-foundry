"""Tests for src/improvement/improvement_planner.py — ImprovementPlanner."""

from __future__ import annotations

import copy
from datetime import date

import pytest

from src.analysis.analysis_report import AnalysisReport
from src.backtesting.results import BacktestExecutionResult, BacktestStatus
from src.core.models import SignalDefinition, StrategySpec
from src.improvement.improvement_plan import ImprovementPlan
from src.improvement.improvement_planner import ImprovementPlanner
from src.scoring.score_engine import ScoringResult


# ---------------------------------------------------------------------------
# Factory helpers
# ---------------------------------------------------------------------------


def _make_metrics(**overrides) -> dict:
    defaults = {
        "total_trades": 20.0,
        "cagr_pct": 8.0,
        "sharpe_ratio": 1.2,
        "max_drawdown_pct": 15.0,
        "net_profit_pct": 46.0,
    }
    defaults.update(overrides)
    return defaults


def _make_backtest(strategy_name: str = "TestStrategy", **metric_overrides) -> BacktestExecutionResult:
    return BacktestExecutionResult(
        engine_name="lean",
        strategy_name=strategy_name,
        status=BacktestStatus.COMPLETED,
        metrics=_make_metrics(**metric_overrides),
    )


def _make_scoring(
    score: float = 72.0,
    passed: bool = True,
    excess_return_pct: float | None = 8.0,
    benchmark_symbol: str | None = "SPY",
    benchmark_return_pct: float | None = 38.0,
    **overrides,
) -> ScoringResult:
    return ScoringResult(
        score=score,
        passed=passed,
        failure_reasons=[],
        warnings=[],
        metric_scores={"cagr": 16.0, "sharpe": 16.0, "drawdown": 12.0,
                       "benchmark_excess": 18.0, "trade_count": 10.0},
        strategy_return_pct=46.0,
        benchmark_symbol=benchmark_symbol,
        benchmark_return_pct=benchmark_return_pct,
        excess_return_pct=excess_return_pct,
        outperformed_benchmark=True if (excess_return_pct or 0) > 0 else False,
        **overrides,
    )


def _make_analysis(
    overall_assessment: str = "strong",
    confidence_score: float = 0.75,
    **overrides,
) -> AnalysisReport:
    return AnalysisReport(
        strategy_name="TestStrategy",
        executive_summary="Test summary.",
        overall_assessment=overall_assessment,
        strengths=[],
        weaknesses=[],
        risk_assessment="Risk: LOW.",
        benchmark_assessment="Outperformed.",
        suggested_improvements=[],
        warnings=[],
        confidence_score=confidence_score,
        supporting_metrics={},
        **overrides,
    )


def _make_spec(
    name: str = "TestStrategy",
    stop_loss_pct: float | None = -0.12,
    signals: list | None = None,
    universe: list | None = None,
) -> StrategySpec:
    return StrategySpec(
        hypothesis_id="hyp-001",
        name=name,
        description="A test strategy.",
        universe=universe or ["SPY"],
        in_sample_start=date(2015, 1, 5),
        in_sample_end=date(2022, 12, 30),
        out_of_sample_start=date(2023, 1, 3),
        out_of_sample_end=date(2024, 12, 31),
        entry_rules="Go long when SMA50 crosses above SMA200.",
        exit_rules="Exit when SMA50 crosses below SMA200.",
        position_sizing="100% allocation.",
        max_position_pct=1.0,
        stop_loss_pct=stop_loss_pct,
        signals=signals if signals is not None else [
            SignalDefinition(name="sma_50", description="50-day SMA", lookback=50),
            SignalDefinition(name="sma_200", description="200-day SMA", lookback=200),
        ],
    )


# ---------------------------------------------------------------------------
# Basic planner output
# ---------------------------------------------------------------------------


def test_plan_returns_improvement_plan_type():
    planner = ImprovementPlanner()
    result = planner.plan(_make_spec(), _make_backtest(), _make_scoring(), _make_analysis())
    assert isinstance(result, ImprovementPlan)


def test_changes_is_list():
    planner = ImprovementPlanner()
    result = planner.plan(_make_spec(), _make_backtest(), _make_scoring(), _make_analysis())
    assert isinstance(result.changes, list)


def test_warnings_is_list():
    planner = ImprovementPlanner()
    result = planner.plan(_make_spec(), _make_backtest(), _make_scoring(), _make_analysis())
    assert isinstance(result.warnings, list)


def test_source_strategy_name_from_spec():
    spec = _make_spec(name="MySMAStrategy")
    result = ImprovementPlanner().plan(
        spec, _make_backtest(), _make_scoring(), _make_analysis()
    )
    assert result.source_strategy_name == "MySMAStrategy"


def test_source_strategy_id_from_spec():
    spec = _make_spec()
    result = ImprovementPlanner().plan(
        spec, _make_backtest(), _make_scoring(), _make_analysis()
    )
    assert result.source_strategy_id == spec.id


def test_source_strategy_id_none_when_no_spec():
    result = ImprovementPlanner().plan(
        None, _make_backtest("NamelessStrat"), _make_scoring(), _make_analysis()
    )
    assert result.source_strategy_id is None


def test_spec_none_uses_backtest_strategy_name():
    result = ImprovementPlanner().plan(
        None,
        _make_backtest("BacktestName"),
        _make_scoring(),
        _make_analysis(),
    )
    assert result.source_strategy_name == "BacktestName"


def test_source_score_reflects_scoring_result():
    sr = _make_scoring(score=45.0)
    result = ImprovementPlanner().plan(_make_spec(), _make_backtest(), sr, _make_analysis())
    assert result.source_score == 45.0


def test_source_passed_reflects_scoring_result():
    sr = _make_scoring(passed=False)
    result = ImprovementPlanner().plan(_make_spec(), _make_backtest(), sr, _make_analysis())
    assert result.source_passed is False


# ---------------------------------------------------------------------------
# Rule 1: Low trade count → lookback reduction
# ---------------------------------------------------------------------------


def test_low_trade_count_creates_lookback_changes_for_sma_signals():
    bt = _make_backtest(total_trades=4.0)
    result = ImprovementPlanner().plan(_make_spec(), bt, _make_scoring(), _make_analysis())
    lookback_changes = [c for c in result.changes if "lookback" in c.field_path]
    assert len(lookback_changes) >= 1


def test_lookback_change_targets_sma_50():
    bt = _make_backtest(total_trades=4.0)
    result = ImprovementPlanner().plan(_make_spec(), bt, _make_scoring(), _make_analysis())
    paths = [c.field_path for c in result.changes]
    assert "signals[0].lookback" in paths


def test_lookback_change_targets_sma_200():
    bt = _make_backtest(total_trades=4.0)
    result = ImprovementPlanner().plan(_make_spec(), bt, _make_scoring(), _make_analysis())
    paths = [c.field_path for c in result.changes]
    assert "signals[1].lookback" in paths


def test_lookback_reduction_is_approximately_70_percent():
    bt = _make_backtest(total_trades=4.0)
    result = ImprovementPlanner().plan(_make_spec(), bt, _make_scoring(), _make_analysis())
    sma50_change = next(c for c in result.changes if c.field_path == "signals[0].lookback")
    assert sma50_change.old_value == 50
    assert sma50_change.proposed_value == 35  # round(50 * 0.7) = 35


def test_lookback_reduction_sma200():
    bt = _make_backtest(total_trades=4.0)
    result = ImprovementPlanner().plan(_make_spec(), bt, _make_scoring(), _make_analysis())
    sma200_change = next(c for c in result.changes if c.field_path == "signals[1].lookback")
    assert sma200_change.old_value == 200
    assert sma200_change.proposed_value == 140  # round(200 * 0.7) = 140


def test_lookback_not_reduced_below_5():
    spec = _make_spec(signals=[
        SignalDefinition(name="sma_5", description="5-day SMA", lookback=5),
        SignalDefinition(name="sma_7", description="7-day SMA", lookback=7),
    ])
    bt = _make_backtest(total_trades=3.0)
    result = ImprovementPlanner().plan(spec, bt, _make_scoring(), _make_analysis())
    for change in result.changes:
        if "lookback" in change.field_path:
            assert change.proposed_value >= 5


def test_lookback_not_reduced_when_already_at_min():
    spec = _make_spec(signals=[
        SignalDefinition(name="sma_5", description="5-day SMA", lookback=5),
    ])
    bt = _make_backtest(total_trades=3.0)
    result = ImprovementPlanner().plan(spec, bt, _make_scoring(), _make_analysis())
    # lookback 5 → round(5*0.7)=3 → clamped to 5 → no change (same value, skip)
    lookback_changes = [c for c in result.changes if "lookback" in c.field_path]
    assert len(lookback_changes) == 0


def test_no_lookback_changes_when_trade_count_sufficient():
    bt = _make_backtest(total_trades=10.0)
    result = ImprovementPlanner().plan(_make_spec(), bt, _make_scoring(), _make_analysis())
    lookback_changes = [c for c in result.changes if "lookback" in c.field_path]
    assert len(lookback_changes) == 0


def test_no_lookback_changes_when_no_signals():
    spec = _make_spec(signals=[])
    bt = _make_backtest(total_trades=4.0)
    result = ImprovementPlanner().plan(spec, bt, _make_scoring(), _make_analysis())
    lookback_changes = [c for c in result.changes if "lookback" in c.field_path]
    assert len(lookback_changes) == 0


def test_no_lookback_changes_when_spec_is_none():
    bt = _make_backtest(total_trades=4.0)
    result = ImprovementPlanner().plan(None, bt, _make_scoring(), _make_analysis())
    lookback_changes = [c for c in result.changes if "lookback" in c.field_path]
    assert len(lookback_changes) == 0


def test_lookback_only_for_sma_style_signals():
    spec = _make_spec(signals=[
        SignalDefinition(name="rsi_14", description="14-period RSI oscillator", lookback=14),
        SignalDefinition(name="sma_50", description="50-day SMA", lookback=50),
    ])
    bt = _make_backtest(total_trades=4.0)
    result = ImprovementPlanner().plan(spec, bt, _make_scoring(), _make_analysis())
    lookback_changes = [c for c in result.changes if "lookback" in c.field_path]
    # Only sma_50 should trigger (rsi_14 has no SMA keywords)
    assert len(lookback_changes) == 1
    assert "signals[1].lookback" in [c.field_path for c in lookback_changes]


# ---------------------------------------------------------------------------
# Rule 2: High drawdown → stop-loss change
# ---------------------------------------------------------------------------


def test_high_drawdown_creates_stop_loss_change():
    bt = _make_backtest(max_drawdown_pct=35.0)
    result = ImprovementPlanner().plan(_make_spec(), bt, _make_scoring(), _make_analysis())
    stop_changes = [c for c in result.changes if c.field_path == "stop_loss_pct"]
    assert len(stop_changes) == 1


def test_high_drawdown_proposed_value_is_minus_0_08():
    bt = _make_backtest(max_drawdown_pct=35.0)
    result = ImprovementPlanner().plan(_make_spec(), bt, _make_scoring(), _make_analysis())
    stop_change = next(c for c in result.changes if c.field_path == "stop_loss_pct")
    assert stop_change.proposed_value == -0.08


def test_high_drawdown_old_value_is_existing_stop_loss():
    spec = _make_spec(stop_loss_pct=-0.12)
    bt = _make_backtest(max_drawdown_pct=35.0)
    result = ImprovementPlanner().plan(spec, bt, _make_scoring(), _make_analysis())
    stop_change = next(c for c in result.changes if c.field_path == "stop_loss_pct")
    assert stop_change.old_value == -0.12


def test_high_drawdown_without_existing_stop_loss():
    spec = _make_spec(stop_loss_pct=None)
    bt = _make_backtest(max_drawdown_pct=35.0)
    result = ImprovementPlanner().plan(spec, bt, _make_scoring(), _make_analysis())
    stop_change = next(c for c in result.changes if c.field_path == "stop_loss_pct")
    assert stop_change.old_value is None
    assert stop_change.proposed_value == -0.08


def test_high_drawdown_no_change_when_already_tight():
    # stop_loss_pct = -0.08 → already at proposed value → skip
    spec = _make_spec(stop_loss_pct=-0.08)
    bt = _make_backtest(max_drawdown_pct=35.0)
    result = ImprovementPlanner().plan(spec, bt, _make_scoring(), _make_analysis())
    stop_changes = [c for c in result.changes if c.field_path == "stop_loss_pct"]
    assert len(stop_changes) == 0


def test_high_drawdown_no_change_when_tighter_than_proposed():
    # stop_loss_pct = -0.05 → tighter than -0.08 → skip
    spec = _make_spec(stop_loss_pct=-0.05)
    bt = _make_backtest(max_drawdown_pct=35.0)
    result = ImprovementPlanner().plan(spec, bt, _make_scoring(), _make_analysis())
    stop_changes = [c for c in result.changes if c.field_path == "stop_loss_pct"]
    assert len(stop_changes) == 0


def test_no_stop_loss_change_when_drawdown_acceptable():
    bt = _make_backtest(max_drawdown_pct=25.0)
    result = ImprovementPlanner().plan(_make_spec(), bt, _make_scoring(), _make_analysis())
    stop_changes = [c for c in result.changes if c.field_path == "stop_loss_pct"]
    assert len(stop_changes) == 0


def test_high_drawdown_confidence_is_0_7():
    bt = _make_backtest(max_drawdown_pct=35.0)
    result = ImprovementPlanner().plan(_make_spec(), bt, _make_scoring(), _make_analysis())
    stop_change = next(c for c in result.changes if c.field_path == "stop_loss_pct")
    assert stop_change.confidence == pytest.approx(0.7)


# ---------------------------------------------------------------------------
# Rule 3: Low Sharpe → entry filter recommendation
# ---------------------------------------------------------------------------


def test_low_sharpe_creates_entry_filter_recommendation():
    bt = _make_backtest(sharpe_ratio=0.3)
    result = ImprovementPlanner().plan(_make_spec(), bt, _make_scoring(), _make_analysis())
    entry_changes = [c for c in result.changes if c.field_path == "entry_rules"]
    assert len(entry_changes) >= 1


def test_low_sharpe_proposed_value_mentions_filter():
    bt = _make_backtest(sharpe_ratio=0.3)
    result = ImprovementPlanner().plan(_make_spec(), bt, _make_scoring(), _make_analysis())
    sharpe_change = next(c for c in result.changes if c.field_path == "entry_rules"
                         and "trend" in c.proposed_value.lower())
    assert sharpe_change is not None


def test_low_sharpe_reason_references_sharpe_value():
    bt = _make_backtest(sharpe_ratio=0.3)
    result = ImprovementPlanner().plan(_make_spec(), bt, _make_scoring(), _make_analysis())
    entry_changes = [c for c in result.changes if c.field_path == "entry_rules"
                     and "0.30" in c.reason]
    assert len(entry_changes) >= 1


def test_low_sharpe_old_value_is_current_entry_rules():
    spec = _make_spec()
    bt = _make_backtest(sharpe_ratio=0.3)
    result = ImprovementPlanner().plan(spec, bt, _make_scoring(), _make_analysis())
    sharpe_change = next(
        c for c in result.changes
        if c.field_path == "entry_rules" and "trend" in c.proposed_value.lower()
    )
    assert sharpe_change.old_value == spec.entry_rules


def test_no_sharpe_filter_when_sharpe_acceptable():
    bt = _make_backtest(sharpe_ratio=0.6)
    sr = _make_scoring()
    result = ImprovementPlanner().plan(_make_spec(), bt, sr, _make_analysis())
    # Check no sharpe-related entry_rules change (filter won't fire at 0.6)
    sharpe_entry_changes = [
        c for c in result.changes
        if c.field_path == "entry_rules" and "trend" in c.proposed_value.lower()
    ]
    assert len(sharpe_entry_changes) == 0


# ---------------------------------------------------------------------------
# Rule 4: Benchmark underperformance → regime filter
# ---------------------------------------------------------------------------


def test_benchmark_underperformance_creates_regime_filter():
    sr = _make_scoring(excess_return_pct=-15.0, passed=False)
    result = ImprovementPlanner().plan(_make_spec(), _make_backtest(), sr, _make_analysis())
    regime_changes = [c for c in result.changes if "regime" in c.proposed_value.lower()]
    assert len(regime_changes) >= 1


def test_regime_filter_field_path_is_entry_rules():
    sr = _make_scoring(excess_return_pct=-15.0, passed=False)
    result = ImprovementPlanner().plan(_make_spec(), _make_backtest(), sr, _make_analysis())
    regime_change = next(c for c in result.changes if "regime" in c.proposed_value.lower())
    assert regime_change.field_path == "entry_rules"


def test_regime_filter_mentions_benchmark_symbol():
    sr = _make_scoring(excess_return_pct=-15.0, benchmark_symbol="QQQ", passed=False)
    result = ImprovementPlanner().plan(_make_spec(), _make_backtest(), sr, _make_analysis())
    regime_change = next(c for c in result.changes if "regime" in c.proposed_value.lower())
    assert "QQQ" in regime_change.proposed_value


def test_regime_filter_reason_references_underperformance():
    sr = _make_scoring(excess_return_pct=-20.0, passed=False)
    result = ImprovementPlanner().plan(_make_spec(), _make_backtest(), sr, _make_analysis())
    regime_change = next(c for c in result.changes if "regime" in c.proposed_value.lower())
    assert "20.0" in regime_change.reason


def test_no_regime_filter_when_outperforming():
    sr = _make_scoring(excess_return_pct=10.0)
    result = ImprovementPlanner().plan(_make_spec(), _make_backtest(), sr, _make_analysis())
    regime_changes = [c for c in result.changes if "regime" in c.proposed_value.lower()]
    assert len(regime_changes) == 0


def test_no_regime_filter_when_no_benchmark():
    sr = _make_scoring(excess_return_pct=None, benchmark_return_pct=None)
    result = ImprovementPlanner().plan(_make_spec(), _make_backtest(), sr, _make_analysis())
    regime_changes = [c for c in result.changes if "regime" in c.proposed_value.lower()]
    assert len(regime_changes) == 0


# ---------------------------------------------------------------------------
# Rule 5: Low CAGR → universe recommendation
# ---------------------------------------------------------------------------


def test_low_cagr_creates_universe_recommendation():
    bt = _make_backtest(cagr_pct=1.5)
    result = ImprovementPlanner().plan(_make_spec(), bt, _make_scoring(), _make_analysis())
    universe_changes = [c for c in result.changes if c.field_path == "universe"]
    assert len(universe_changes) >= 1


def test_low_cagr_proposed_value_mentions_universe():
    bt = _make_backtest(cagr_pct=1.5)
    result = ImprovementPlanner().plan(_make_spec(), bt, _make_scoring(), _make_analysis())
    universe_change = next(c for c in result.changes if c.field_path == "universe")
    assert "universe" in universe_change.proposed_value.lower()


def test_low_cagr_old_value_is_current_universe():
    spec = _make_spec(universe=["SPY", "QQQ"])
    bt = _make_backtest(cagr_pct=1.5)
    result = ImprovementPlanner().plan(spec, bt, _make_scoring(), _make_analysis())
    universe_change = next(c for c in result.changes if c.field_path == "universe")
    assert universe_change.old_value == ["SPY", "QQQ"]


def test_low_cagr_reason_references_cagr_value():
    bt = _make_backtest(cagr_pct=1.5)
    result = ImprovementPlanner().plan(_make_spec(), bt, _make_scoring(), _make_analysis())
    universe_change = next(c for c in result.changes if c.field_path == "universe")
    assert "1.5" in universe_change.reason


def test_no_cagr_recommendation_when_cagr_sufficient():
    bt = _make_backtest(cagr_pct=5.0)
    result = ImprovementPlanner().plan(_make_spec(), bt, _make_scoring(), _make_analysis())
    universe_changes = [c for c in result.changes if c.field_path == "universe"]
    assert len(universe_changes) == 0


def test_cagr_rule_confidence_is_0_4():
    bt = _make_backtest(cagr_pct=1.5)
    result = ImprovementPlanner().plan(_make_spec(), bt, _make_scoring(), _make_analysis())
    universe_change = next(c for c in result.changes if c.field_path == "universe")
    assert universe_change.confidence == pytest.approx(0.4)


# ---------------------------------------------------------------------------
# No major issues → minimal plan
# ---------------------------------------------------------------------------


def test_no_major_issues_creates_no_changes():
    bt = _make_backtest(
        total_trades=20.0,
        cagr_pct=8.0,
        sharpe_ratio=1.2,
        max_drawdown_pct=15.0,
    )
    sr = _make_scoring(score=72.0, passed=True, excess_return_pct=8.0)
    result = ImprovementPlanner().plan(_make_spec(), bt, sr, _make_analysis())
    assert result.changes == []


def test_no_major_issues_expected_impact_is_low():
    bt = _make_backtest(
        total_trades=20.0, cagr_pct=8.0,
        sharpe_ratio=1.2, max_drawdown_pct=15.0,
    )
    sr = _make_scoring(score=72.0, passed=True, excess_return_pct=8.0)
    result = ImprovementPlanner().plan(_make_spec(), bt, sr, _make_analysis())
    assert result.expected_overall_impact == "low"


def test_no_major_issues_warns_about_no_changes():
    bt = _make_backtest(
        total_trades=20.0, cagr_pct=8.0,
        sharpe_ratio=1.2, max_drawdown_pct=15.0,
    )
    sr = _make_scoring(score=72.0, passed=True, excess_return_pct=8.0)
    result = ImprovementPlanner().plan(_make_spec(), bt, sr, _make_analysis())
    assert any("no specific" in w.lower() for w in result.warnings)


# ---------------------------------------------------------------------------
# Expected overall impact
# ---------------------------------------------------------------------------


def test_expected_overall_impact_high_for_drawdown_fix():
    bt = _make_backtest(max_drawdown_pct=35.0)
    result = ImprovementPlanner().plan(_make_spec(), bt, _make_scoring(), _make_analysis())
    assert result.expected_overall_impact == "high"


def test_expected_overall_impact_medium_for_advisory_changes():
    bt = _make_backtest(cagr_pct=1.5, max_drawdown_pct=15.0)
    result = ImprovementPlanner().plan(_make_spec(), bt, _make_scoring(), _make_analysis())
    assert result.expected_overall_impact == "medium"


def test_expected_overall_impact_valid_values():
    for scenario in [
        _make_backtest(max_drawdown_pct=35.0),
        _make_backtest(cagr_pct=1.5),
        _make_backtest(total_trades=20.0, cagr_pct=8.0, sharpe_ratio=1.2, max_drawdown_pct=15.0),
    ]:
        sr = _make_scoring()
        result = ImprovementPlanner().plan(_make_spec(), scenario, sr, _make_analysis())
        assert result.expected_overall_impact in ("high", "medium", "low")


# ---------------------------------------------------------------------------
# Confidence score
# ---------------------------------------------------------------------------


def test_confidence_score_in_range():
    for confidence in [0.0, 0.4, 0.75, 0.9, 1.0]:
        ar = _make_analysis(confidence_score=confidence)
        result = ImprovementPlanner().plan(_make_spec(), _make_backtest(), _make_scoring(), ar)
        assert 0.0 <= result.confidence_score <= 1.0


def test_confidence_score_inherits_from_analysis_report():
    ar = _make_analysis(confidence_score=0.4)
    result = ImprovementPlanner().plan(_make_spec(), _make_backtest(), _make_scoring(), ar)
    assert result.confidence_score == pytest.approx(0.4)


def test_confidence_score_inherits_high_from_analysis():
    ar = _make_analysis(confidence_score=0.9)
    result = ImprovementPlanner().plan(_make_spec(), _make_backtest(), _make_scoring(), ar)
    assert result.confidence_score == pytest.approx(0.9)


# ---------------------------------------------------------------------------
# Warnings
# ---------------------------------------------------------------------------


def test_no_trades_adds_warning():
    bt = _make_backtest(total_trades=0.0)
    result = ImprovementPlanner().plan(_make_spec(), bt, _make_scoring(), _make_analysis())
    assert any("no trades" in w.lower() for w in result.warnings)


def test_very_low_trades_adds_warning():
    bt = _make_backtest(total_trades=2.0)
    result = ImprovementPlanner().plan(_make_spec(), bt, _make_scoring(), _make_analysis())
    assert any("very low trade count" in w.lower() for w in result.warnings)


def test_sufficient_trades_no_trade_warning():
    bt = _make_backtest(total_trades=10.0)
    result = ImprovementPlanner().plan(_make_spec(), bt, _make_scoring(), _make_analysis())
    assert not any("trade count" in w.lower() for w in result.warnings)


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------


def test_deterministic_output_same_inputs_same_changes():
    spec = _make_spec()
    bt = _make_backtest(total_trades=4.0, max_drawdown_pct=35.0)
    sr = _make_scoring(excess_return_pct=-15.0, passed=False)
    ar = _make_analysis(confidence_score=0.4)

    result1 = ImprovementPlanner().plan(spec, bt, sr, ar)
    result2 = ImprovementPlanner().plan(spec, bt, sr, ar)

    paths1 = [c.field_path for c in result1.changes]
    paths2 = [c.field_path for c in result2.changes]
    assert paths1 == paths2

    assert result1.rationale == result2.rationale
    assert result1.expected_overall_impact == result2.expected_overall_impact
    assert result1.confidence_score == result2.confidence_score


def test_deterministic_ids_differ_between_calls():
    result1 = ImprovementPlanner().plan(_make_spec(), _make_backtest(), _make_scoring(), _make_analysis())
    result2 = ImprovementPlanner().plan(_make_spec(), _make_backtest(), _make_scoring(), _make_analysis())
    assert result1.id != result2.id


# ---------------------------------------------------------------------------
# No mutation of original StrategySpec
# ---------------------------------------------------------------------------


def test_no_mutation_of_original_spec():
    spec = _make_spec(stop_loss_pct=-0.12)
    original_stop = spec.stop_loss_pct
    original_signals = copy.deepcopy([(s.name, s.lookback) for s in spec.signals])

    bt = _make_backtest(total_trades=4.0, max_drawdown_pct=35.0)
    ImprovementPlanner().plan(spec, bt, _make_scoring(), _make_analysis())

    assert spec.stop_loss_pct == original_stop
    for (orig_name, orig_lb), sig in zip(original_signals, spec.signals):
        assert sig.name == orig_name
        assert sig.lookback == orig_lb


# ---------------------------------------------------------------------------
# Multiple rules firing simultaneously
# ---------------------------------------------------------------------------


def test_multiple_rules_fire_for_badly_performing_strategy():
    bt = _make_backtest(
        total_trades=4.0,
        cagr_pct=1.5,
        sharpe_ratio=0.3,
        max_drawdown_pct=35.0,
    )
    sr = _make_scoring(excess_return_pct=-20.0, passed=False)
    result = ImprovementPlanner().plan(_make_spec(), bt, sr, _make_analysis(confidence_score=0.2))

    field_paths = [c.field_path for c in result.changes]
    assert "stop_loss_pct" in field_paths
    assert any("lookback" in p for p in field_paths)
    assert "entry_rules" in field_paths
    assert "universe" in field_paths


# ---------------------------------------------------------------------------
# Version / generator metadata
# ---------------------------------------------------------------------------


def test_planner_version_is_1():
    assert ImprovementPlanner.VERSION == 1


def test_planner_generator_is_rule_based_v1():
    assert ImprovementPlanner.GENERATOR == "rule_based_v1"
