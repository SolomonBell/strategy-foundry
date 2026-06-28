"""Tests for src/improvement/strategy_mutator.py — StrategyMutator."""

from __future__ import annotations

from datetime import date

import pytest

from src.core.models import SignalDefinition, StrategySpec
from src.improvement.improvement_plan import ImprovementChange, ImprovementPlan
from src.improvement.strategy_mutator import MutationResult, StrategyMutator


# ---------------------------------------------------------------------------
# Factories
# ---------------------------------------------------------------------------


def _make_spec(
    name: str = "test-strategy-v1",
    stop_loss_pct: float | None = -0.12,
    signals: list | None = None,
    entry_rules: str = "Go long when SMA50 crosses above SMA200.",
    exit_rules: str = "Exit when SMA50 crosses below SMA200.",
    position_sizing: str = "100% allocation.",
    max_position_pct: float = 1.0,
    version: int = 1,
) -> StrategySpec:
    spec = StrategySpec(
        hypothesis_id="hyp-001",
        name=name,
        description="A test strategy.",
        universe=["SPY"],
        in_sample_start=date(2015, 1, 5),
        in_sample_end=date(2022, 12, 30),
        out_of_sample_start=date(2023, 1, 3),
        out_of_sample_end=date(2024, 12, 31),
        entry_rules=entry_rules,
        exit_rules=exit_rules,
        position_sizing=position_sizing,
        max_position_pct=max_position_pct,
        stop_loss_pct=stop_loss_pct,
        signals=signals if signals is not None else [
            SignalDefinition(name="sma_50", description="50-day SMA", lookback=50),
            SignalDefinition(name="sma_200", description="200-day SMA", lookback=200),
        ],
    )
    spec.version = version
    return spec


def _make_change(
    field_path: str = "stop_loss_pct",
    old_value=None,
    proposed_value=-0.08,
    reason: str = "Test reason.",
    expected_impact: str = "Test impact.",
    confidence: float = 0.7,
) -> ImprovementChange:
    return ImprovementChange(
        field_path=field_path,
        old_value=old_value,
        proposed_value=proposed_value,
        reason=reason,
        expected_impact=expected_impact,
        confidence=confidence,
    )


def _make_plan(
    changes: list[ImprovementChange] | None = None,
    source_score: float = 27.0,
    source_passed: bool = False,
) -> ImprovementPlan:
    return ImprovementPlan(
        source_strategy_name="test-strategy-v1",
        source_score=source_score,
        source_passed=source_passed,
        changes=changes or [],
        rationale="Test rationale.",
        expected_overall_impact="high",
        confidence_score=0.4,
        warnings=[],
    )


# ---------------------------------------------------------------------------
# Basic output
# ---------------------------------------------------------------------------


def test_returns_mutation_result_type():
    result = StrategyMutator().mutate(_make_spec(), _make_plan())
    assert isinstance(result, MutationResult)


def test_mutated_spec_is_a_strategy_spec():
    result = StrategyMutator().mutate(_make_spec(), _make_plan())
    assert isinstance(result.mutated_spec, StrategySpec)


def test_mutated_spec_is_not_original_object():
    spec = _make_spec()
    result = StrategyMutator().mutate(spec, _make_plan())
    assert result.mutated_spec is not spec


def test_mutated_spec_has_new_id():
    spec = _make_spec()
    result = StrategyMutator().mutate(spec, _make_plan())
    assert result.mutated_spec.id != spec.id


def test_mutated_spec_has_incremented_version():
    spec = _make_spec(version=1)
    result = StrategyMutator().mutate(spec, _make_plan())
    assert result.mutated_spec.version == 2


def test_mutated_spec_version_increments_from_any_base():
    spec = _make_spec(version=3)
    result = StrategyMutator().mutate(spec, _make_plan())
    assert result.mutated_spec.version == 4


def test_original_strategy_id_in_result_matches_original():
    spec = _make_spec()
    result = StrategyMutator().mutate(spec, _make_plan())
    assert result.original_strategy_id == spec.id


def test_applied_changes_is_list():
    result = StrategyMutator().mutate(_make_spec(), _make_plan())
    assert isinstance(result.applied_changes, list)


def test_skipped_changes_is_list():
    result = StrategyMutator().mutate(_make_spec(), _make_plan())
    assert isinstance(result.skipped_changes, list)


def test_warnings_is_list():
    result = StrategyMutator().mutate(_make_spec(), _make_plan())
    assert isinstance(result.warnings, list)


# ---------------------------------------------------------------------------
# Deep copy — original spec must never change
# ---------------------------------------------------------------------------


def test_original_stop_loss_not_mutated():
    spec = _make_spec(stop_loss_pct=-0.12)
    plan = _make_plan([_make_change("stop_loss_pct", -0.12, -0.08)])
    StrategyMutator().mutate(spec, plan)
    assert spec.stop_loss_pct == -0.12


def test_original_lookback_not_mutated():
    spec = _make_spec()
    original_lb = spec.signals[0].lookback
    plan = _make_plan([_make_change("signals[0].lookback", 50, 35)])
    StrategyMutator().mutate(spec, plan)
    assert spec.signals[0].lookback == original_lb


def test_original_entry_rules_not_mutated():
    spec = _make_spec(entry_rules="Original rules.")
    plan = _make_plan([_make_change("entry_rules", "Original rules.", "New rules.")])
    StrategyMutator().mutate(spec, plan)
    assert spec.entry_rules == "Original rules."


def test_original_signals_list_not_mutated():
    spec = _make_spec()
    original_signals = [(s.name, s.lookback) for s in spec.signals]
    plan = _make_plan([
        _make_change("signals[0].lookback", 50, 35),
        _make_change("signals[1].lookback", 200, 140),
    ])
    StrategyMutator().mutate(spec, plan)
    assert [(s.name, s.lookback) for s in spec.signals] == original_signals


# ---------------------------------------------------------------------------
# signals[N].lookback mutations
# ---------------------------------------------------------------------------


def test_applies_lookback_change_signals_0():
    plan = _make_plan([_make_change("signals[0].lookback", 50, 35)])
    result = StrategyMutator().mutate(_make_spec(), plan)
    assert result.mutated_spec.signals[0].lookback == 35


def test_applies_lookback_change_signals_1():
    plan = _make_plan([_make_change("signals[1].lookback", 200, 140)])
    result = StrategyMutator().mutate(_make_spec(), plan)
    assert result.mutated_spec.signals[1].lookback == 140


def test_lookback_change_recorded_as_applied():
    plan = _make_plan([_make_change("signals[0].lookback", 50, 35)])
    result = StrategyMutator().mutate(_make_spec(), plan)
    assert len(result.applied_changes) == 1
    assert result.applied_changes[0].field_path == "signals[0].lookback"


def test_lookback_change_proposed_value_as_float_also_works():
    plan = _make_plan([_make_change("signals[0].lookback", 50, 35.0)])
    result = StrategyMutator().mutate(_make_spec(), plan)
    assert result.mutated_spec.signals[0].lookback == 35


def test_lookback_out_of_range_is_skipped():
    plan = _make_plan([_make_change("signals[5].lookback", 50, 35)])
    result = StrategyMutator().mutate(_make_spec(), plan)
    assert len(result.skipped_changes) == 1
    assert len(result.warnings) >= 1


def test_lookback_zero_is_skipped():
    plan = _make_plan([_make_change("signals[0].lookback", 50, 0)])
    result = StrategyMutator().mutate(_make_spec(), plan)
    assert len(result.skipped_changes) == 1
    assert result.mutated_spec.signals[0].lookback == 50  # unchanged


def test_lookback_negative_is_skipped():
    plan = _make_plan([_make_change("signals[0].lookback", 5, -3)])
    result = StrategyMutator().mutate(_make_spec(), plan)
    assert len(result.skipped_changes) == 1


def test_lookback_non_numeric_proposed_is_skipped():
    plan = _make_plan([_make_change("signals[0].lookback", 50, "bad")])
    result = StrategyMutator().mutate(_make_spec(), plan)
    assert len(result.skipped_changes) == 1


# ---------------------------------------------------------------------------
# stop_loss_pct mutations
# ---------------------------------------------------------------------------


def test_applies_stop_loss_pct_change():
    plan = _make_plan([_make_change("stop_loss_pct", -0.12, -0.08)])
    result = StrategyMutator().mutate(_make_spec(stop_loss_pct=-0.12), plan)
    assert result.mutated_spec.stop_loss_pct == pytest.approx(-0.08)


def test_stop_loss_pct_recorded_as_applied():
    plan = _make_plan([_make_change("stop_loss_pct", -0.12, -0.08)])
    result = StrategyMutator().mutate(_make_spec(), plan)
    assert any(c.field_path == "stop_loss_pct" for c in result.applied_changes)


def test_stop_loss_pct_set_to_none():
    plan = _make_plan([_make_change("stop_loss_pct", -0.12, None)])
    result = StrategyMutator().mutate(_make_spec(stop_loss_pct=-0.12), plan)
    assert result.mutated_spec.stop_loss_pct is None


def test_stop_loss_pct_positive_is_skipped():
    plan = _make_plan([_make_change("stop_loss_pct", -0.12, 0.05)])
    result = StrategyMutator().mutate(_make_spec(), plan)
    assert len(result.skipped_changes) == 1
    assert result.mutated_spec.stop_loss_pct == -0.12  # unchanged


def test_stop_loss_pct_zero_is_skipped():
    plan = _make_plan([_make_change("stop_loss_pct", -0.12, 0.0)])
    result = StrategyMutator().mutate(_make_spec(), plan)
    assert len(result.skipped_changes) == 1


def test_stop_loss_pct_non_numeric_is_skipped():
    plan = _make_plan([_make_change("stop_loss_pct", -0.12, "bad")])
    result = StrategyMutator().mutate(_make_spec(), plan)
    assert len(result.skipped_changes) == 1


# ---------------------------------------------------------------------------
# entry_rules and exit_rules mutations
# ---------------------------------------------------------------------------


def test_applies_entry_rules_change():
    new_rules = "Append volatility filter to existing entry rules."
    plan = _make_plan([_make_change("entry_rules", "old", new_rules)])
    result = StrategyMutator().mutate(_make_spec(), plan)
    assert result.mutated_spec.entry_rules == new_rules


def test_entry_rules_recorded_as_applied():
    plan = _make_plan([_make_change("entry_rules", "old", "new")])
    result = StrategyMutator().mutate(_make_spec(), plan)
    assert any(c.field_path == "entry_rules" for c in result.applied_changes)


def test_applies_exit_rules_change():
    new_rules = "Exit when RSI drops below 30."
    plan = _make_plan([_make_change("exit_rules", "old", new_rules)])
    result = StrategyMutator().mutate(_make_spec(), plan)
    assert result.mutated_spec.exit_rules == new_rules


def test_exit_rules_recorded_as_applied():
    plan = _make_plan([_make_change("exit_rules", "old", "new")])
    result = StrategyMutator().mutate(_make_spec(), plan)
    assert any(c.field_path == "exit_rules" for c in result.applied_changes)


def test_two_entry_rules_changes_second_wins():
    plan = _make_plan([
        _make_change("entry_rules", "original", "first update"),
        _make_change("entry_rules", "original", "second update"),
    ])
    result = StrategyMutator().mutate(_make_spec(), plan)
    assert result.mutated_spec.entry_rules == "second update"
    assert len(result.applied_changes) == 2


# ---------------------------------------------------------------------------
# position_size_pct / max_position_pct / position_sizing mutations
# ---------------------------------------------------------------------------


def test_applies_position_size_pct_via_alias():
    plan = _make_plan([_make_change("position_size_pct", 1.0, 0.5)])
    result = StrategyMutator().mutate(_make_spec(max_position_pct=1.0), plan)
    assert result.mutated_spec.max_position_pct == pytest.approx(0.5)


def test_applies_max_position_pct_directly():
    plan = _make_plan([_make_change("max_position_pct", 1.0, 0.75)])
    result = StrategyMutator().mutate(_make_spec(max_position_pct=1.0), plan)
    assert result.mutated_spec.max_position_pct == pytest.approx(0.75)


def test_max_position_pct_zero_is_skipped():
    plan = _make_plan([_make_change("max_position_pct", 1.0, 0.0)])
    result = StrategyMutator().mutate(_make_spec(), plan)
    assert len(result.skipped_changes) == 1


def test_max_position_pct_above_1_is_skipped():
    plan = _make_plan([_make_change("max_position_pct", 1.0, 1.5)])
    result = StrategyMutator().mutate(_make_spec(), plan)
    assert len(result.skipped_changes) == 1


def test_applies_position_sizing_string():
    new_sizing = "50% allocation per position."
    plan = _make_plan([_make_change("position_sizing", "old", new_sizing)])
    result = StrategyMutator().mutate(_make_spec(), plan)
    assert result.mutated_spec.position_sizing == new_sizing


# ---------------------------------------------------------------------------
# Unsupported paths
# ---------------------------------------------------------------------------


def test_skips_unsupported_path():
    plan = _make_plan([_make_change("universe", ["SPY"], "expand universe")])
    result = StrategyMutator().mutate(_make_spec(), plan)
    assert len(result.skipped_changes) == 1


def test_unsupported_path_recorded_in_warnings():
    plan = _make_plan([_make_change("universe", ["SPY"], "expand universe")])
    result = StrategyMutator().mutate(_make_spec(), plan)
    assert len(result.warnings) >= 1
    assert any("universe" in w or "Unsupported" in w for w in result.warnings)


def test_unsupported_path_not_in_applied():
    plan = _make_plan([_make_change("universe", ["SPY"], "expand")])
    result = StrategyMutator().mutate(_make_spec(), plan)
    assert len(result.applied_changes) == 0


def test_unknown_path_is_skipped():
    plan = _make_plan([_make_change("some.unknown.path", None, "value")])
    result = StrategyMutator().mutate(_make_spec(), plan)
    assert len(result.skipped_changes) == 1


# ---------------------------------------------------------------------------
# Mixed applied + skipped
# ---------------------------------------------------------------------------


def test_mixed_applied_and_skipped():
    plan = _make_plan([
        _make_change("stop_loss_pct", -0.12, -0.08),     # supported
        _make_change("universe", ["SPY"], "expand"),      # unsupported
        _make_change("signals[0].lookback", 50, 35),      # supported
    ])
    result = StrategyMutator().mutate(_make_spec(), plan)
    assert len(result.applied_changes) == 2
    assert len(result.skipped_changes) == 1


def test_applied_paths_correct_in_mixed():
    plan = _make_plan([
        _make_change("stop_loss_pct", -0.12, -0.08),
        _make_change("universe", ["SPY"], "expand"),
        _make_change("signals[0].lookback", 50, 35),
    ])
    result = StrategyMutator().mutate(_make_spec(), plan)
    applied_paths = [c.field_path for c in result.applied_changes]
    assert "stop_loss_pct" in applied_paths
    assert "signals[0].lookback" in applied_paths


# ---------------------------------------------------------------------------
# Stable order
# ---------------------------------------------------------------------------


def test_changes_applied_in_stable_order():
    plan = _make_plan([
        _make_change("signals[0].lookback", 50, 35),
        _make_change("signals[1].lookback", 200, 140),
        _make_change("stop_loss_pct", -0.12, -0.08),
    ])
    result = StrategyMutator().mutate(_make_spec(), plan)
    paths = [c.field_path for c in result.applied_changes]
    assert paths == ["signals[0].lookback", "signals[1].lookback", "stop_loss_pct"]


def test_applied_and_skipped_preserve_input_order():
    plan = _make_plan([
        _make_change("universe", ["SPY"], "expand"),       # skipped first
        _make_change("stop_loss_pct", -0.12, -0.08),      # applied
        _make_change("some.bad.path", None, "x"),          # skipped second
    ])
    result = StrategyMutator().mutate(_make_spec(), plan)
    assert result.applied_changes[0].field_path == "stop_loss_pct"
    assert result.skipped_changes[0].field_path == "universe"
    assert result.skipped_changes[1].field_path == "some.bad.path"


# ---------------------------------------------------------------------------
# Empty plan
# ---------------------------------------------------------------------------


def test_empty_plan_returns_empty_applied():
    result = StrategyMutator().mutate(_make_spec(), _make_plan(changes=[]))
    assert result.applied_changes == []


def test_empty_plan_returns_empty_skipped():
    result = StrategyMutator().mutate(_make_spec(), _make_plan(changes=[]))
    assert result.skipped_changes == []


def test_empty_plan_mutated_spec_preserves_fields():
    spec = _make_spec(stop_loss_pct=-0.15, entry_rules="Original rules.")
    result = StrategyMutator().mutate(spec, _make_plan(changes=[]))
    assert result.mutated_spec.stop_loss_pct == -0.15
    assert result.mutated_spec.entry_rules == "Original rules."


def test_empty_plan_mutated_spec_still_gets_new_id():
    spec = _make_spec()
    result = StrategyMutator().mutate(spec, _make_plan(changes=[]))
    assert result.mutated_spec.id != spec.id


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------


def test_deterministic_same_inputs_same_mutations():
    spec = _make_spec()
    plan = _make_plan([
        _make_change("signals[0].lookback", 50, 35),
        _make_change("stop_loss_pct", -0.12, -0.08),
    ])
    r1 = StrategyMutator().mutate(spec, plan)
    r2 = StrategyMutator().mutate(spec, plan)

    assert r1.mutated_spec.signals[0].lookback == r2.mutated_spec.signals[0].lookback
    assert r1.mutated_spec.stop_loss_pct == r2.mutated_spec.stop_loss_pct
    assert len(r1.applied_changes) == len(r2.applied_changes)
    assert len(r1.skipped_changes) == len(r2.skipped_changes)


def test_deterministic_ids_differ_between_calls():
    spec = _make_spec()
    plan = _make_plan()
    r1 = StrategyMutator().mutate(spec, plan)
    r2 = StrategyMutator().mutate(spec, plan)
    assert r1.mutated_spec.id != r2.mutated_spec.id


# ---------------------------------------------------------------------------
# Full pipeline from planner output
# ---------------------------------------------------------------------------


def test_full_pipeline_from_planner_changes():
    from src.improvement.improvement_planner import ImprovementPlanner

    spec = _make_spec()

    from src.analysis.analysis_report import AnalysisReport
    from src.backtesting.results import BacktestExecutionResult, BacktestStatus
    from src.scoring.score_engine import ScoringResult

    bt = BacktestExecutionResult(
        engine_name="lean",
        strategy_name="test-strategy-v1",
        status=BacktestStatus.COMPLETED,
        metrics={
            "total_trades": 4.0, "cagr_pct": 1.5,
            "sharpe_ratio": 0.3, "max_drawdown_pct": 35.0,
            "net_profit_pct": 3.0,
        },
    )
    sr = ScoringResult(
        score=15.0, passed=False,
        failure_reasons=["Sharpe below 0.50", "Drawdown above 30%"],
        warnings=[],
        metric_scores={},
        strategy_return_pct=3.0,
        benchmark_symbol="SPY",
        benchmark_return_pct=46.0,
        excess_return_pct=-43.0,
        outperformed_benchmark=False,
    )
    ar = AnalysisReport(
        strategy_name="test-strategy-v1",
        executive_summary="Weak strategy.",
        overall_assessment="weak",
        strengths=[],
        weaknesses=["High drawdown."],
        risk_assessment="Risk: HIGH.",
        benchmark_assessment="Underperformed.",
        suggested_improvements=[],
        warnings=[],
        confidence_score=0.2,
        supporting_metrics={},
    )
    plan = ImprovementPlanner().plan(spec, bt, sr, ar)
    result = StrategyMutator().mutate(spec, plan)

    # stop_loss tightened
    assert result.mutated_spec.stop_loss_pct == pytest.approx(-0.08)
    # lookbacks reduced
    assert result.mutated_spec.signals[0].lookback < spec.signals[0].lookback
    assert result.mutated_spec.signals[1].lookback < spec.signals[1].lookback
    # original unchanged
    assert spec.stop_loss_pct == -0.12
    assert spec.signals[0].lookback == 50


# ---------------------------------------------------------------------------
# MutationResult serialization
# ---------------------------------------------------------------------------


def test_mutation_result_to_dict_has_all_keys():
    result = StrategyMutator().mutate(_make_spec(), _make_plan())
    d = result.to_dict()
    expected = {
        "original_strategy_id", "mutated_spec",
        "applied_changes", "skipped_changes", "warnings",
    }
    assert set(d.keys()) == expected


def test_mutation_result_to_dict_original_id():
    spec = _make_spec()
    result = StrategyMutator().mutate(spec, _make_plan())
    assert result.to_dict()["original_strategy_id"] == spec.id


def test_mutation_result_to_dict_applied_changes_count():
    plan = _make_plan([_make_change("stop_loss_pct", -0.12, -0.08)])
    result = StrategyMutator().mutate(_make_spec(), plan)
    d = result.to_dict()
    assert len(d["applied_changes"]) == 1


def test_mutation_result_to_dict_mutated_spec_is_dict():
    result = StrategyMutator().mutate(_make_spec(), _make_plan())
    assert isinstance(result.to_dict()["mutated_spec"], dict)


def test_mutation_result_to_dict_warnings_is_list():
    result = StrategyMutator().mutate(_make_spec(), _make_plan())
    assert isinstance(result.to_dict()["warnings"], list)


def test_mutation_result_from_dict_round_trip_original_id():
    spec = _make_spec()
    result = StrategyMutator().mutate(spec, _make_plan())
    restored = MutationResult.from_dict(result.to_dict())
    assert restored.original_strategy_id == spec.id


def test_mutation_result_from_dict_round_trip_mutated_spec_name():
    spec = _make_spec(name="my-strategy-v1")
    result = StrategyMutator().mutate(spec, _make_plan())
    restored = MutationResult.from_dict(result.to_dict())
    assert restored.mutated_spec.name == "my-strategy-v1"


def test_mutation_result_from_dict_round_trip_applied_count():
    plan = _make_plan([
        _make_change("stop_loss_pct", -0.12, -0.08),
        _make_change("signals[0].lookback", 50, 35),
    ])
    result = StrategyMutator().mutate(_make_spec(), plan)
    restored = MutationResult.from_dict(result.to_dict())
    assert len(restored.applied_changes) == 2


def test_mutation_result_from_dict_round_trip_skipped_count():
    plan = _make_plan([
        _make_change("stop_loss_pct", -0.12, -0.08),
        _make_change("universe", ["SPY"], "expand"),
    ])
    result = StrategyMutator().mutate(_make_spec(), plan)
    restored = MutationResult.from_dict(result.to_dict())
    assert len(restored.skipped_changes) == 1


def test_mutation_result_from_dict_round_trip_mutated_spec_lookback():
    plan = _make_plan([_make_change("signals[0].lookback", 50, 35)])
    result = StrategyMutator().mutate(_make_spec(), plan)
    restored = MutationResult.from_dict(result.to_dict())
    assert restored.mutated_spec.signals[0].lookback == 35


def test_mutation_result_from_dict_round_trip_stop_loss():
    plan = _make_plan([_make_change("stop_loss_pct", -0.12, -0.08)])
    result = StrategyMutator().mutate(_make_spec(), plan)
    restored = MutationResult.from_dict(result.to_dict())
    assert restored.mutated_spec.stop_loss_pct == pytest.approx(-0.08)


def test_mutation_result_from_dict_round_trip_warnings():
    plan = _make_plan([_make_change("universe", ["SPY"], "expand")])
    result = StrategyMutator().mutate(_make_spec(), plan)
    restored = MutationResult.from_dict(result.to_dict())
    assert len(restored.warnings) == len(result.warnings)
