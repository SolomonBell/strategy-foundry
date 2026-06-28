"""Tests for src/experiments/experiment_history.py."""

from __future__ import annotations

from datetime import date

import pytest

from src.backtesting.results import BacktestExecutionResult, BacktestStatus
from src.core.models import SignalDefinition, StrategySpec
from src.experiments.experiment_history import (
    ExperimentEdge,
    ExperimentHistory,
    ExperimentNode,
)
from src.experiments.experiment_runner import ExperimentRunResult, ExperimentRunner
from src.pipeline.interfaces import BacktestRunner


# ---------------------------------------------------------------------------
# Spec / backtest factories
# ---------------------------------------------------------------------------


def _make_spec(
    name: str = "strat-v1",
    stop_loss_pct: float | None = -0.12,
    version: int = 1,
) -> StrategySpec:
    return StrategySpec(
        hypothesis_id="hyp-001",
        name=name,
        description="Test.",
        universe=["SPY"],
        in_sample_start=date(2015, 1, 5),
        in_sample_end=date(2022, 12, 30),
        out_of_sample_start=date(2023, 1, 3),
        out_of_sample_end=date(2024, 12, 31),
        entry_rules="Go long when SMA50 > SMA200.",
        exit_rules="Exit when SMA50 < SMA200.",
        position_sizing="100%.",
        max_position_pct=1.0,
        stop_loss_pct=stop_loss_pct,
        signals=[
            SignalDefinition(name="sma_50", description="50-day SMA", lookback=50),
            SignalDefinition(name="sma_200", description="200-day SMA", lookback=200),
        ],
        version=version,
    )


def _make_backtest(
    total_trades: float = 4.0,
    sharpe: float = 0.26,
    drawdown: float = 34.0,
    cagr_pct: float = 4.9,
    net_profit: float = 3.0,
    warnings: list[str] | None = None,
) -> BacktestExecutionResult:
    return BacktestExecutionResult(
        engine_name="fake",
        strategy_name="strat-v1",
        status=BacktestStatus.COMPLETED,
        metrics={
            "total_trades": total_trades,
            "cagr_pct": cagr_pct,
            "sharpe_ratio": sharpe,
            "max_drawdown_pct": drawdown,
            "net_profit_pct": net_profit,
        },
        warnings=warnings or [],
    )


class _FixedRunner(BacktestRunner):
    def __init__(self, result: BacktestExecutionResult) -> None:
        self._result = result

    def run(self, spec: StrategySpec) -> BacktestExecutionResult:
        return self._result


def _run_experiment(
    spec: StrategySpec,
    bt: BacktestExecutionResult | None = None,
) -> ExperimentRunResult:
    if bt is None:
        bt = _make_backtest()
    return ExperimentRunner(backtest_runner=_FixedRunner(bt)).run(spec)


# ---------------------------------------------------------------------------
# ExperimentNode construction
# ---------------------------------------------------------------------------


def test_node_fields_populated():
    spec = _make_spec()
    node = ExperimentNode(
        strategy_id=spec.id,
        strategy_version=spec.version,
        strategy_name=spec.name,
        score=55.0,
        passed=True,
        applied_changes_count=2,
        skipped_changes_count=1,
        warnings=["w1"],
    )
    assert node.strategy_id == spec.id
    assert node.strategy_version == 1
    assert node.strategy_name == "strat-v1"
    assert node.score == pytest.approx(55.0)
    assert node.passed is True
    assert node.applied_changes_count == 2
    assert node.skipped_changes_count == 1
    assert node.warnings == ["w1"]


def test_node_has_auto_experiment_id():
    node = ExperimentNode(
        strategy_id="x", strategy_version=1, strategy_name="s",
        score=None, passed=False,
        applied_changes_count=0, skipped_changes_count=0, warnings=[],
    )
    assert len(node.experiment_id) == 36  # UUID4 format


def test_node_has_created_at():
    node = ExperimentNode(
        strategy_id="x", strategy_version=1, strategy_name="s",
        score=None, passed=False,
        applied_changes_count=0, skipped_changes_count=0, warnings=[],
    )
    assert node.created_at is not None


def test_node_to_dict_keys():
    node = ExperimentNode(
        strategy_id="abc", strategy_version=2, strategy_name="s",
        score=42.0, passed=False,
        applied_changes_count=1, skipped_changes_count=0, warnings=["w"],
    )
    d = node.to_dict()
    assert set(d.keys()) == {
        "experiment_id", "strategy_id", "strategy_version", "strategy_name",
        "score", "passed", "applied_changes_count", "skipped_changes_count",
        "warnings", "created_at",
    }


def test_node_to_dict_from_dict_round_trip():
    node = ExperimentNode(
        strategy_id="abc", strategy_version=2, strategy_name="s",
        score=42.0, passed=False,
        applied_changes_count=1, skipped_changes_count=0, warnings=["w"],
    )
    restored = ExperimentNode.from_dict(node.to_dict())
    assert restored.strategy_id == node.strategy_id
    assert restored.strategy_version == node.strategy_version
    assert restored.score == pytest.approx(node.score)
    assert restored.passed == node.passed
    assert restored.warnings == node.warnings
    assert restored.experiment_id == node.experiment_id


def test_node_none_score_round_trips():
    node = ExperimentNode(
        strategy_id="x", strategy_version=1, strategy_name="s",
        score=None, passed=False,
        applied_changes_count=0, skipped_changes_count=0, warnings=[],
    )
    restored = ExperimentNode.from_dict(node.to_dict())
    assert restored.score is None


# ---------------------------------------------------------------------------
# ExperimentEdge construction
# ---------------------------------------------------------------------------


def test_edge_fields_populated():
    edge = ExperimentEdge(
        parent_strategy_id="p", child_strategy_id="c", experiment_id="e"
    )
    assert edge.parent_strategy_id == "p"
    assert edge.child_strategy_id == "c"
    assert edge.experiment_id == "e"
    assert len(edge.edge_id) == 36


def test_edge_to_dict_keys():
    edge = ExperimentEdge(
        parent_strategy_id="p", child_strategy_id="c", experiment_id="e"
    )
    assert set(edge.to_dict().keys()) == {
        "edge_id", "parent_strategy_id", "child_strategy_id",
        "experiment_id", "created_at",
    }


def test_edge_round_trip():
    edge = ExperimentEdge(
        parent_strategy_id="parent-id", child_strategy_id="child-id",
        experiment_id="exp-id",
    )
    restored = ExperimentEdge.from_dict(edge.to_dict())
    assert restored.parent_strategy_id == edge.parent_strategy_id
    assert restored.child_strategy_id == edge.child_strategy_id
    assert restored.experiment_id == edge.experiment_id
    assert restored.edge_id == edge.edge_id


# ---------------------------------------------------------------------------
# ExperimentHistory — add_root
# ---------------------------------------------------------------------------


def test_add_root_registers_node():
    history = ExperimentHistory()
    spec = _make_spec()
    history.add_root(spec)
    assert len(history.nodes()) == 1


def test_add_root_node_has_correct_strategy_id():
    history = ExperimentHistory()
    spec = _make_spec()
    node = history.add_root(spec)
    assert node.strategy_id == spec.id


def test_add_root_node_has_no_score():
    history = ExperimentHistory()
    spec = _make_spec()
    node = history.add_root(spec)
    assert node.score is None


def test_add_root_marks_as_root():
    history = ExperimentHistory()
    spec = _make_spec()
    history.add_root(spec)
    assert history.is_root(spec.id)


def test_add_root_duplicate_raises():
    history = ExperimentHistory()
    spec = _make_spec()
    history.add_root(spec)
    with pytest.raises(ValueError, match="already registered"):
        history.add_root(spec)


def test_add_root_no_edges_created():
    history = ExperimentHistory()
    history.add_root(_make_spec())
    assert len(history.edges()) == 0


# ---------------------------------------------------------------------------
# ExperimentHistory — add_experiment_result
# ---------------------------------------------------------------------------


def test_add_experiment_result_creates_node_and_edge():
    history = ExperimentHistory()
    spec = _make_spec()
    history.add_root(spec)
    result = _run_experiment(spec)
    node, edge = history.add_experiment_result(result)
    assert isinstance(node, ExperimentNode)
    assert isinstance(edge, ExperimentEdge)


def test_add_experiment_result_node_strategy_id_is_child():
    history = ExperimentHistory()
    spec = _make_spec()
    history.add_root(spec)
    result = _run_experiment(spec)
    node, _ = history.add_experiment_result(result)
    assert node.strategy_id == result.mutated_spec.id


def test_add_experiment_result_edge_links_parent_to_child():
    history = ExperimentHistory()
    spec = _make_spec()
    history.add_root(spec)
    result = _run_experiment(spec)
    node, edge = history.add_experiment_result(result)
    assert edge.parent_strategy_id == spec.id
    assert edge.child_strategy_id == result.mutated_spec.id


def test_add_experiment_result_node_has_score():
    history = ExperimentHistory()
    spec = _make_spec()
    history.add_root(spec)
    result = _run_experiment(spec)
    node, _ = history.add_experiment_result(result)
    assert node.score is not None
    assert 0.0 <= node.score <= 100.0


def test_add_experiment_result_node_applied_changes_count():
    history = ExperimentHistory()
    spec = _make_spec()
    history.add_root(spec)
    result = _run_experiment(spec)
    node, _ = history.add_experiment_result(result)
    expected = len(result.improvement_cycle_result.mutation_result.applied_changes)
    assert node.applied_changes_count == expected


def test_add_experiment_result_node_skipped_changes_count():
    history = ExperimentHistory()
    spec = _make_spec()
    history.add_root(spec)
    result = _run_experiment(spec)
    node, _ = history.add_experiment_result(result)
    expected = len(result.improvement_cycle_result.mutation_result.skipped_changes)
    assert node.skipped_changes_count == expected


def test_add_experiment_result_warnings_from_run():
    history = ExperimentHistory()
    spec = _make_spec()
    history.add_root(spec)
    bt = _make_backtest(warnings=["data gap"])
    result = _run_experiment(spec, bt)
    node, _ = history.add_experiment_result(result)
    assert "data gap" in node.warnings


def test_add_experiment_result_without_root_raises():
    history = ExperimentHistory()
    spec = _make_spec()
    result = _run_experiment(spec)
    with pytest.raises(ValueError, match="not registered"):
        history.add_experiment_result(result)


def test_add_experiment_result_duplicate_child_raises():
    history = ExperimentHistory()
    spec = _make_spec()
    history.add_root(spec)
    result = _run_experiment(spec)
    history.add_experiment_result(result)
    with pytest.raises(ValueError, match="already registered"):
        history.add_experiment_result(result)


def test_add_experiment_result_total_node_count():
    history = ExperimentHistory()
    spec = _make_spec()
    history.add_root(spec)
    result = _run_experiment(spec)
    history.add_experiment_result(result)
    assert len(history.nodes()) == 2


def test_add_experiment_result_total_edge_count():
    history = ExperimentHistory()
    spec = _make_spec()
    history.add_root(spec)
    result = _run_experiment(spec)
    history.add_experiment_result(result)
    assert len(history.edges()) == 1


# ---------------------------------------------------------------------------
# Multi-generation lineage chain
# ---------------------------------------------------------------------------


def test_two_generation_lineage_chain():
    """root → gen1 → gen2 produces a 3-node lineage for gen2."""
    history = ExperimentHistory()
    root_spec = _make_spec()
    history.add_root(root_spec)

    result1 = _run_experiment(root_spec)
    history.add_experiment_result(result1)
    gen1_spec = result1.mutated_spec

    result2 = _run_experiment(gen1_spec)
    history.add_experiment_result(result2)
    gen2_id = result2.mutated_spec.id

    chain = history.lineage(gen2_id)
    assert len(chain) == 3
    assert chain[0].strategy_id == root_spec.id
    assert chain[1].strategy_id == gen1_spec.id
    assert chain[2].strategy_id == gen2_id


def test_lineage_for_root_has_length_one():
    history = ExperimentHistory()
    spec = _make_spec()
    history.add_root(spec)
    chain = history.lineage(spec.id)
    assert len(chain) == 1
    assert chain[0].strategy_id == spec.id


def test_lineage_for_gen1_has_length_two():
    history = ExperimentHistory()
    spec = _make_spec()
    history.add_root(spec)
    result = _run_experiment(spec)
    history.add_experiment_result(result)
    chain = history.lineage(result.mutated_spec.id)
    assert len(chain) == 2


def test_lineage_unknown_strategy_raises():
    history = ExperimentHistory()
    with pytest.raises(KeyError, match="not registered"):
        history.lineage("nonexistent-id")


def test_lineage_first_node_is_root():
    history = ExperimentHistory()
    spec = _make_spec()
    history.add_root(spec)
    result = _run_experiment(spec)
    history.add_experiment_result(result)
    chain = history.lineage(result.mutated_spec.id)
    assert history.is_root(chain[0].strategy_id)


# ---------------------------------------------------------------------------
# latest_strategy
# ---------------------------------------------------------------------------


def test_latest_strategy_none_when_empty():
    history = ExperimentHistory()
    assert history.latest_strategy() is None


def test_latest_strategy_is_root_when_no_runs():
    history = ExperimentHistory()
    spec = _make_spec()
    history.add_root(spec)
    latest = history.latest_strategy()
    assert latest is not None
    assert latest.strategy_id == spec.id


def test_latest_strategy_is_child_after_run():
    history = ExperimentHistory()
    spec = _make_spec()
    history.add_root(spec)
    result = _run_experiment(spec)
    history.add_experiment_result(result)
    latest = history.latest_strategy()
    assert latest.strategy_id == result.mutated_spec.id


def test_latest_strategy_tracks_most_recent():
    history = ExperimentHistory()
    spec = _make_spec()
    history.add_root(spec)

    result1 = _run_experiment(spec)
    history.add_experiment_result(result1)
    result2 = _run_experiment(result1.mutated_spec)
    history.add_experiment_result(result2)

    assert history.latest_strategy().strategy_id == result2.mutated_spec.id


# ---------------------------------------------------------------------------
# node_for / children_of
# ---------------------------------------------------------------------------


def test_node_for_returns_correct_node():
    history = ExperimentHistory()
    spec = _make_spec()
    history.add_root(spec)
    node = history.node_for(spec.id)
    assert node.strategy_id == spec.id


def test_node_for_unknown_raises():
    history = ExperimentHistory()
    with pytest.raises(KeyError, match="not registered"):
        history.node_for("bad-id")


def test_children_of_empty_for_leaf():
    history = ExperimentHistory()
    spec = _make_spec()
    history.add_root(spec)
    result = _run_experiment(spec)
    history.add_experiment_result(result)
    children = history.children_of(result.mutated_spec.id)
    assert children == []


def test_children_of_root_has_one_child():
    history = ExperimentHistory()
    spec = _make_spec()
    history.add_root(spec)
    result = _run_experiment(spec)
    history.add_experiment_result(result)
    children = history.children_of(spec.id)
    assert len(children) == 1
    assert children[0].strategy_id == result.mutated_spec.id


def test_children_of_unknown_raises():
    history = ExperimentHistory()
    with pytest.raises(KeyError, match="not registered"):
        history.children_of("bad-id")


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------


def test_node_insertion_order_preserved():
    history = ExperimentHistory()
    spec = _make_spec()
    history.add_root(spec)
    result = _run_experiment(spec)
    history.add_experiment_result(result)
    nodes = history.nodes()
    assert nodes[0].strategy_id == spec.id
    assert nodes[1].strategy_id == result.mutated_spec.id


def test_edge_insertion_order_preserved():
    history = ExperimentHistory()
    spec = _make_spec()
    history.add_root(spec)
    result1 = _run_experiment(spec)
    history.add_experiment_result(result1)
    result2 = _run_experiment(result1.mutated_spec)
    history.add_experiment_result(result2)
    edges = history.edges()
    assert edges[0].parent_strategy_id == spec.id
    assert edges[1].parent_strategy_id == result1.mutated_spec.id


def test_nodes_returns_copy():
    history = ExperimentHistory()
    history.add_root(_make_spec())
    nodes = history.nodes()
    nodes.clear()
    assert len(history.nodes()) == 1


def test_edges_returns_copy():
    history = ExperimentHistory()
    spec = _make_spec()
    history.add_root(spec)
    result = _run_experiment(spec)
    history.add_experiment_result(result)
    edges = history.edges()
    edges.clear()
    assert len(history.edges()) == 1


# ---------------------------------------------------------------------------
# Serialization round-trips
# ---------------------------------------------------------------------------


def test_to_dict_keys():
    history = ExperimentHistory()
    d = history.to_dict()
    assert set(d.keys()) == {"nodes", "edges", "root_strategy_ids"}


def test_from_dict_empty():
    history = ExperimentHistory.from_dict({"nodes": [], "edges": [], "root_strategy_ids": []})
    assert history.nodes() == []
    assert history.edges() == []
    assert history.latest_strategy() is None


def test_round_trip_after_root_only():
    history = ExperimentHistory()
    spec = _make_spec()
    history.add_root(spec)
    restored = ExperimentHistory.from_dict(history.to_dict())
    assert len(restored.nodes()) == 1
    assert restored.nodes()[0].strategy_id == spec.id
    assert restored.is_root(spec.id)


def test_round_trip_after_one_run():
    history = ExperimentHistory()
    spec = _make_spec()
    history.add_root(spec)
    result = _run_experiment(spec)
    history.add_experiment_result(result)

    restored = ExperimentHistory.from_dict(history.to_dict())

    assert len(restored.nodes()) == 2
    assert len(restored.edges()) == 1
    assert restored.is_root(spec.id)
    assert restored.latest_strategy().strategy_id == result.mutated_spec.id


def test_round_trip_lineage_preserved():
    history = ExperimentHistory()
    spec = _make_spec()
    history.add_root(spec)
    result1 = _run_experiment(spec)
    history.add_experiment_result(result1)
    result2 = _run_experiment(result1.mutated_spec)
    history.add_experiment_result(result2)

    restored = ExperimentHistory.from_dict(history.to_dict())
    chain = restored.lineage(result2.mutated_spec.id)
    assert len(chain) == 3
    assert chain[0].strategy_id == spec.id


def test_round_trip_scores_preserved():
    history = ExperimentHistory()
    spec = _make_spec()
    history.add_root(spec)
    result = _run_experiment(spec)
    node, _ = history.add_experiment_result(result)

    restored = ExperimentHistory.from_dict(history.to_dict())
    r_node = restored.node_for(result.mutated_spec.id)
    assert r_node.score == pytest.approx(node.score)


def test_round_trip_warnings_preserved():
    history = ExperimentHistory()
    spec = _make_spec()
    history.add_root(spec)
    bt = _make_backtest(warnings=["data gap"])
    result = _run_experiment(spec, bt)
    history.add_experiment_result(result)

    restored = ExperimentHistory.from_dict(history.to_dict())
    r_node = restored.node_for(result.mutated_spec.id)
    assert "data gap" in r_node.warnings


def test_round_trip_edge_ids_preserved():
    history = ExperimentHistory()
    spec = _make_spec()
    history.add_root(spec)
    result = _run_experiment(spec)
    _, edge = history.add_experiment_result(result)

    restored = ExperimentHistory.from_dict(history.to_dict())
    r_edge = restored.edges()[0]
    assert r_edge.edge_id == edge.edge_id


# ---------------------------------------------------------------------------
# Multiple independent roots (branching)
# ---------------------------------------------------------------------------


def test_two_independent_roots():
    history = ExperimentHistory()
    spec_a = _make_spec(name="a-v1")
    spec_b = _make_spec(name="b-v1")
    history.add_root(spec_a)
    history.add_root(spec_b)
    assert len(history.nodes()) == 2
    assert history.is_root(spec_a.id)
    assert history.is_root(spec_b.id)


def test_lineage_independent_roots_do_not_cross():
    history = ExperimentHistory()
    spec_a = _make_spec(name="a-v1")
    spec_b = _make_spec(name="b-v1")
    history.add_root(spec_a)
    history.add_root(spec_b)
    result_a = _run_experiment(spec_a)
    history.add_experiment_result(result_a)

    chain_a = history.lineage(result_a.mutated_spec.id)
    assert all(n.strategy_id != spec_b.id for n in chain_a)
