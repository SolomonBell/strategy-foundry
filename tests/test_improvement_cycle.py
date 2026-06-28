"""Tests for src/orchestration/improvement_cycle.py."""

from __future__ import annotations

from datetime import date

import pytest

from src.analysis.analysis_report import AnalysisReport
from src.backtesting.results import BacktestExecutionResult, BacktestStatus
from src.core.models import SignalDefinition, StrategySpec
from src.improvement.improvement_plan import ImprovementPlan
from src.improvement.strategy_mutator import MutationResult
from src.orchestration.improvement_cycle import (
    ImprovementCycleOrchestrator,
    ImprovementCycleResult,
)
from src.scoring.score_engine import ScoringResult


# ---------------------------------------------------------------------------
# Factories
# ---------------------------------------------------------------------------


def _make_spec(
    name: str = "test-strategy-v1",
    stop_loss_pct: float | None = -0.12,
    version: int = 1,
) -> StrategySpec:
    return StrategySpec(
        hypothesis_id="hyp-001",
        name=name,
        description="Test strategy.",
        universe=["SPY"],
        in_sample_start=date(2015, 1, 5),
        in_sample_end=date(2022, 12, 30),
        out_of_sample_start=date(2023, 1, 3),
        out_of_sample_end=date(2024, 12, 31),
        entry_rules="Go long when SMA50 > SMA200.",
        exit_rules="Exit when SMA50 < SMA200.",
        position_sizing="100% allocation.",
        max_position_pct=1.0,
        stop_loss_pct=stop_loss_pct,
        signals=[
            SignalDefinition(name="sma_50", description="50-day SMA", lookback=50),
            SignalDefinition(name="sma_200", description="200-day SMA", lookback=200),
        ],
        version=version,
    )


def _make_backtest(
    strategy_name: str = "test-strategy-v1",
    total_trades: float = 4.0,
    cagr_pct: float = 4.9,
    sharpe: float = 0.26,
    drawdown: float = 34.0,
    net_profit: float = 3.0,
) -> BacktestExecutionResult:
    return BacktestExecutionResult(
        engine_name="lean",
        strategy_name=strategy_name,
        status=BacktestStatus.COMPLETED,
        metrics={
            "total_trades": total_trades,
            "cagr_pct": cagr_pct,
            "sharpe_ratio": sharpe,
            "max_drawdown_pct": drawdown,
            "net_profit_pct": net_profit,
        },
    )


def _make_passing_backtest() -> BacktestExecutionResult:
    return BacktestExecutionResult(
        engine_name="lean",
        strategy_name="test-strategy-v1",
        status=BacktestStatus.COMPLETED,
        metrics={
            "total_trades": 25.0,
            "cagr_pct": 9.0,
            "sharpe_ratio": 1.3,
            "max_drawdown_pct": 12.0,
            "net_profit_pct": 55.0,
        },
    )


# ---------------------------------------------------------------------------
# Return type and structure
# ---------------------------------------------------------------------------


def test_run_cycle_returns_improvement_cycle_result():
    result = ImprovementCycleOrchestrator().run_cycle(
        _make_spec(), _make_backtest()
    )
    assert isinstance(result, ImprovementCycleResult)


def test_result_original_spec_is_present():
    spec = _make_spec()
    result = ImprovementCycleOrchestrator().run_cycle(spec, _make_backtest())
    assert isinstance(result.original_spec, StrategySpec)


def test_result_backtest_result_is_present():
    bt = _make_backtest()
    result = ImprovementCycleOrchestrator().run_cycle(_make_spec(), bt)
    assert isinstance(result.backtest_result, BacktestExecutionResult)


def test_result_scoring_result_is_present():
    result = ImprovementCycleOrchestrator().run_cycle(
        _make_spec(), _make_backtest()
    )
    assert isinstance(result.scoring_result, ScoringResult)


def test_result_analysis_report_is_present():
    result = ImprovementCycleOrchestrator().run_cycle(
        _make_spec(), _make_backtest()
    )
    assert isinstance(result.analysis_report, AnalysisReport)


def test_result_improvement_plan_is_present():
    result = ImprovementCycleOrchestrator().run_cycle(
        _make_spec(), _make_backtest()
    )
    assert isinstance(result.improvement_plan, ImprovementPlan)


def test_result_mutation_result_is_present():
    result = ImprovementCycleOrchestrator().run_cycle(
        _make_spec(), _make_backtest()
    )
    assert isinstance(result.mutation_result, MutationResult)


def test_result_mutated_spec_is_strategy_spec():
    result = ImprovementCycleOrchestrator().run_cycle(
        _make_spec(), _make_backtest()
    )
    assert isinstance(result.mutated_spec, StrategySpec)


def test_result_warnings_is_list():
    result = ImprovementCycleOrchestrator().run_cycle(
        _make_spec(), _make_backtest()
    )
    assert isinstance(result.warnings, list)


# ---------------------------------------------------------------------------
# Pipeline correctness — failing strategy
# ---------------------------------------------------------------------------


def test_failing_strategy_score_not_passed():
    result = ImprovementCycleOrchestrator().run_cycle(
        _make_spec(), _make_backtest(sharpe=0.26, drawdown=34.0)
    )
    assert result.scoring_result.passed is False


def test_failing_strategy_analysis_assessment_weak():
    result = ImprovementCycleOrchestrator().run_cycle(
        _make_spec(), _make_backtest(sharpe=0.26, drawdown=34.0)
    )
    assert result.analysis_report.overall_assessment == "weak"


def test_failing_strategy_plan_has_changes():
    result = ImprovementCycleOrchestrator().run_cycle(
        _make_spec(), _make_backtest(total_trades=4.0, drawdown=34.0, sharpe=0.26)
    )
    assert len(result.improvement_plan.changes) > 0


def test_failing_strategy_stop_loss_tightened():
    result = ImprovementCycleOrchestrator().run_cycle(
        _make_spec(stop_loss_pct=-0.12),
        _make_backtest(drawdown=34.0, sharpe=0.26),
    )
    assert result.mutated_spec.stop_loss_pct == pytest.approx(-0.08)


def test_failing_strategy_lookbacks_reduced():
    result = ImprovementCycleOrchestrator().run_cycle(
        _make_spec(), _make_backtest(total_trades=4.0, drawdown=34.0)
    )
    assert result.mutated_spec.signals[0].lookback < 50
    assert result.mutated_spec.signals[1].lookback < 200


# ---------------------------------------------------------------------------
# Pipeline correctness — passing strategy
# ---------------------------------------------------------------------------


def test_passing_strategy_score_passed():
    result = ImprovementCycleOrchestrator().run_cycle(
        _make_spec(), _make_passing_backtest(),
        benchmark_return_pct=40.0,
    )
    assert result.scoring_result.passed is True


def test_passing_strategy_mutated_spec_still_produced():
    result = ImprovementCycleOrchestrator().run_cycle(
        _make_spec(), _make_passing_backtest(),
        benchmark_return_pct=40.0,
    )
    assert isinstance(result.mutated_spec, StrategySpec)


def test_passing_strategy_fewer_or_no_hard_fail_changes():
    result = ImprovementCycleOrchestrator().run_cycle(
        _make_spec(stop_loss_pct=-0.05), _make_passing_backtest(),
        benchmark_return_pct=40.0,
    )
    # No stop-loss change because drawdown is acceptable and stop already tight
    stop_changes = [
        c for c in result.improvement_plan.changes if c.field_path == "stop_loss_pct"
    ]
    assert len(stop_changes) == 0


# ---------------------------------------------------------------------------
# Original spec is never mutated
# ---------------------------------------------------------------------------


def test_original_spec_not_mutated_stop_loss():
    spec = _make_spec(stop_loss_pct=-0.12)
    ImprovementCycleOrchestrator().run_cycle(
        spec, _make_backtest(drawdown=34.0)
    )
    assert spec.stop_loss_pct == -0.12


def test_original_spec_not_mutated_lookbacks():
    spec = _make_spec()
    ImprovementCycleOrchestrator().run_cycle(
        spec, _make_backtest(total_trades=4.0)
    )
    assert spec.signals[0].lookback == 50
    assert spec.signals[1].lookback == 200


def test_original_spec_id_unchanged():
    spec = _make_spec()
    original_id = spec.id
    ImprovementCycleOrchestrator().run_cycle(spec, _make_backtest())
    assert spec.id == original_id


def test_original_spec_version_unchanged():
    spec = _make_spec(version=1)
    ImprovementCycleOrchestrator().run_cycle(spec, _make_backtest())
    assert spec.version == 1


def test_mutated_spec_has_different_id_from_original():
    spec = _make_spec()
    result = ImprovementCycleOrchestrator().run_cycle(spec, _make_backtest())
    assert result.mutated_spec.id != spec.id


def test_mutated_spec_has_incremented_version():
    spec = _make_spec(version=1)
    result = ImprovementCycleOrchestrator().run_cycle(spec, _make_backtest())
    assert result.mutated_spec.version == 2


# ---------------------------------------------------------------------------
# Benchmark support
# ---------------------------------------------------------------------------


def test_benchmark_return_included_in_scoring():
    result = ImprovementCycleOrchestrator().run_cycle(
        _make_spec(), _make_backtest(net_profit=5.0),
        benchmark_symbol="SPY",
        benchmark_return_pct=46.0,
    )
    assert result.scoring_result.benchmark_return_pct == pytest.approx(46.0)


def test_benchmark_symbol_passed_through():
    result = ImprovementCycleOrchestrator().run_cycle(
        _make_spec(), _make_backtest(),
        benchmark_symbol="QQQ",
        benchmark_return_pct=50.0,
    )
    assert result.scoring_result.benchmark_symbol == "QQQ"


def test_no_benchmark_still_runs():
    result = ImprovementCycleOrchestrator().run_cycle(
        _make_spec(), _make_backtest(),
        benchmark_symbol=None,
        benchmark_return_pct=None,
    )
    assert isinstance(result, ImprovementCycleResult)
    assert result.scoring_result.excess_return_pct is None


# ---------------------------------------------------------------------------
# Warning propagation
# ---------------------------------------------------------------------------


def test_warnings_collected_from_scoring():
    # A passing backtest with low trade count will trigger a scoring warning
    result = ImprovementCycleOrchestrator().run_cycle(
        _make_spec(),
        _make_backtest(total_trades=4.0, cagr_pct=9.0, sharpe=1.3, drawdown=12.0),
    )
    # Low trade count warning bubbles through
    assert any("trade" in w.lower() for w in result.warnings)


def test_warnings_are_deduplicated():
    result = ImprovementCycleOrchestrator().run_cycle(
        _make_spec(), _make_backtest(total_trades=4.0)
    )
    assert len(result.warnings) == len(set(result.warnings))


# ---------------------------------------------------------------------------
# Mutation result wired correctly
# ---------------------------------------------------------------------------


def test_mutated_spec_same_as_mutation_result_spec():
    result = ImprovementCycleOrchestrator().run_cycle(
        _make_spec(), _make_backtest()
    )
    assert result.mutated_spec is result.mutation_result.mutated_spec


def test_mutation_result_original_id_matches_spec():
    spec = _make_spec()
    result = ImprovementCycleOrchestrator().run_cycle(spec, _make_backtest())
    assert result.mutation_result.original_strategy_id == spec.id


def test_skipped_changes_recorded_in_mutation_result():
    result = ImprovementCycleOrchestrator().run_cycle(
        _make_spec(), _make_backtest(cagr_pct=1.5)
    )
    # universe change from low-CAGR rule is skipped by mutator
    skipped_paths = [c.field_path for c in result.mutation_result.skipped_changes]
    assert "universe" in skipped_paths


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------


def test_deterministic_same_inputs_same_score():
    spec = _make_spec()
    bt = _make_backtest()
    r1 = ImprovementCycleOrchestrator().run_cycle(spec, bt)
    r2 = ImprovementCycleOrchestrator().run_cycle(spec, bt)
    assert r1.scoring_result.score == r2.scoring_result.score
    assert r1.scoring_result.passed == r2.scoring_result.passed


def test_deterministic_same_plan_changes():
    spec = _make_spec()
    bt = _make_backtest()
    r1 = ImprovementCycleOrchestrator().run_cycle(spec, bt)
    r2 = ImprovementCycleOrchestrator().run_cycle(spec, bt)
    paths1 = [c.field_path for c in r1.improvement_plan.changes]
    paths2 = [c.field_path for c in r2.improvement_plan.changes]
    assert paths1 == paths2


def test_deterministic_same_mutations():
    spec = _make_spec()
    bt = _make_backtest()
    r1 = ImprovementCycleOrchestrator().run_cycle(spec, bt)
    r2 = ImprovementCycleOrchestrator().run_cycle(spec, bt)
    assert r1.mutated_spec.stop_loss_pct == r2.mutated_spec.stop_loss_pct
    assert r1.mutated_spec.signals[0].lookback == r2.mutated_spec.signals[0].lookback


def test_deterministic_mutated_ids_differ():
    spec = _make_spec()
    bt = _make_backtest()
    r1 = ImprovementCycleOrchestrator().run_cycle(spec, bt)
    r2 = ImprovementCycleOrchestrator().run_cycle(spec, bt)
    assert r1.mutated_spec.id != r2.mutated_spec.id


# ---------------------------------------------------------------------------
# Component ordering via call tracing
# ---------------------------------------------------------------------------


def test_pipeline_calls_scoring_before_analysis():
    """Verify scoring happens before analysis by checking score is populated
    in the analysis report's supporting_metrics."""
    result = ImprovementCycleOrchestrator().run_cycle(
        _make_spec(), _make_backtest()
    )
    # analysis_report.supporting_metrics includes score from scoring_result
    assert result.analysis_report.supporting_metrics["score"] == result.scoring_result.score


def test_pipeline_analysis_uses_scoring_result():
    result = ImprovementCycleOrchestrator().run_cycle(
        _make_spec(), _make_backtest()
    )
    assert result.analysis_report.supporting_metrics["passed"] == result.scoring_result.passed


def test_pipeline_plan_references_source_spec():
    spec = _make_spec(name="my-strategy-v1")
    result = ImprovementCycleOrchestrator().run_cycle(spec, _make_backtest())
    assert result.improvement_plan.source_strategy_name == "my-strategy-v1"


def test_pipeline_plan_reflects_scoring_score():
    result = ImprovementCycleOrchestrator().run_cycle(
        _make_spec(), _make_backtest()
    )
    assert result.improvement_plan.source_score == result.scoring_result.score


# ---------------------------------------------------------------------------
# ImprovementCycleResult serialization
# ---------------------------------------------------------------------------


def test_to_dict_has_all_keys():
    result = ImprovementCycleOrchestrator().run_cycle(
        _make_spec(), _make_backtest()
    )
    d = result.to_dict()
    expected = {
        "original_spec", "backtest_result", "scoring_result", "analysis_report",
        "improvement_plan", "mutation_result", "mutated_spec", "warnings",
    }
    assert set(d.keys()) == expected


def test_to_dict_warnings_is_list():
    result = ImprovementCycleOrchestrator().run_cycle(
        _make_spec(), _make_backtest()
    )
    assert isinstance(result.to_dict()["warnings"], list)


def test_to_dict_original_spec_is_dict():
    result = ImprovementCycleOrchestrator().run_cycle(
        _make_spec(), _make_backtest()
    )
    assert isinstance(result.to_dict()["original_spec"], dict)


def test_to_dict_mutated_spec_is_dict():
    result = ImprovementCycleOrchestrator().run_cycle(
        _make_spec(), _make_backtest()
    )
    assert isinstance(result.to_dict()["mutated_spec"], dict)


def test_from_dict_round_trip_original_spec_name():
    spec = _make_spec(name="rt-strategy-v1")
    result = ImprovementCycleOrchestrator().run_cycle(spec, _make_backtest())
    restored = ImprovementCycleResult.from_dict(result.to_dict())
    assert restored.original_spec.name == "rt-strategy-v1"


def test_from_dict_round_trip_mutated_spec_version():
    spec = _make_spec(version=1)
    result = ImprovementCycleOrchestrator().run_cycle(spec, _make_backtest())
    restored = ImprovementCycleResult.from_dict(result.to_dict())
    assert restored.mutated_spec.version == 2


def test_from_dict_round_trip_scoring_score():
    result = ImprovementCycleOrchestrator().run_cycle(
        _make_spec(), _make_backtest()
    )
    restored = ImprovementCycleResult.from_dict(result.to_dict())
    assert restored.scoring_result.score == pytest.approx(result.scoring_result.score)


def test_from_dict_round_trip_plan_changes_count():
    result = ImprovementCycleOrchestrator().run_cycle(
        _make_spec(), _make_backtest()
    )
    restored = ImprovementCycleResult.from_dict(result.to_dict())
    assert len(restored.improvement_plan.changes) == len(result.improvement_plan.changes)


def test_from_dict_round_trip_warnings():
    result = ImprovementCycleOrchestrator().run_cycle(
        _make_spec(), _make_backtest()
    )
    restored = ImprovementCycleResult.from_dict(result.to_dict())
    assert restored.warnings == result.warnings


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


def test_missing_metrics_cycle_still_completes():
    bt = BacktestExecutionResult(
        engine_name="lean",
        strategy_name="test-strategy-v1",
        status=BacktestStatus.COMPLETED,
        metrics={},  # no metrics at all
    )
    result = ImprovementCycleOrchestrator().run_cycle(_make_spec(), bt)
    assert isinstance(result, ImprovementCycleResult)
    assert result.scoring_result.passed is False


def test_zero_trades_cycle_still_completes():
    bt = _make_backtest(total_trades=0.0)
    result = ImprovementCycleOrchestrator().run_cycle(_make_spec(), bt)
    assert isinstance(result, ImprovementCycleResult)
    assert result.scoring_result.passed is False


def test_no_signals_in_spec_still_completes():
    spec = StrategySpec(
        hypothesis_id="h1", name="no-signal-v1", description="Test.",
        universe=["SPY"],
        in_sample_start=date(2015, 1, 5), in_sample_end=date(2022, 12, 30),
        out_of_sample_start=date(2023, 1, 3), out_of_sample_end=date(2024, 12, 31),
        entry_rules="Rule.", exit_rules="Rule.", position_sizing="100%.",
        max_position_pct=1.0, signals=[],
    )
    result = ImprovementCycleOrchestrator().run_cycle(spec, _make_backtest())
    assert isinstance(result, ImprovementCycleResult)
