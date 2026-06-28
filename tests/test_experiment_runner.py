"""Tests for src/experiments/experiment_runner.py."""

from __future__ import annotations

from datetime import date

import pytest

from src.backtesting.results import BacktestExecutionResult, BacktestStatus
from src.core.models import SignalDefinition, StrategySpec
from src.experiments.experiment_runner import ExperimentRunResult, ExperimentRunner
from src.orchestration.improvement_cycle import (
    ImprovementCycleOrchestrator,
    ImprovementCycleResult,
)
from src.pipeline.interfaces import BacktestRunner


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


def _make_backtest_result(
    total_trades: float = 4.0,
    cagr_pct: float = 4.9,
    sharpe: float = 0.26,
    drawdown: float = 34.0,
    net_profit: float = 3.0,
    warnings: list[str] | None = None,
) -> BacktestExecutionResult:
    return BacktestExecutionResult(
        engine_name="fake",
        strategy_name="test-strategy-v1",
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


def _make_passing_backtest_result() -> BacktestExecutionResult:
    return BacktestExecutionResult(
        engine_name="fake",
        strategy_name="test-strategy-v1",
        status=BacktestStatus.COMPLETED,
        metrics={
            "total_trades": 30.0,
            "cagr_pct": 10.0,
            "sharpe_ratio": 1.4,
            "max_drawdown_pct": 11.0,
            "net_profit_pct": 60.0,
        },
    )


# ---------------------------------------------------------------------------
# Fake BacktestRunner implementations
# ---------------------------------------------------------------------------


class _FixedBacktestRunner(BacktestRunner):
    """Always returns the same BacktestExecutionResult."""

    def __init__(self, result: BacktestExecutionResult) -> None:
        self._result = result
        self.call_count = 0
        self.last_spec: StrategySpec | None = None

    def run(self, spec: StrategySpec) -> BacktestExecutionResult:
        self.call_count += 1
        self.last_spec = spec
        return self._result


class _FailingBacktestRunner(BacktestRunner):
    """Always returns a FAILED result with no metrics."""

    def run(self, spec: StrategySpec) -> BacktestExecutionResult:
        return BacktestExecutionResult(
            engine_name="fake",
            strategy_name=spec.name,
            status=BacktestStatus.FAILED,
            errors=["engine error"],
        )


class _WarningBacktestRunner(BacktestRunner):
    """Returns a result that carries backtest-level warnings."""

    def run(self, spec: StrategySpec) -> BacktestExecutionResult:
        return BacktestExecutionResult(
            engine_name="fake",
            strategy_name=spec.name,
            status=BacktestStatus.COMPLETED,
            metrics={
                "total_trades": 4.0,
                "cagr_pct": 4.9,
                "sharpe_ratio": 0.26,
                "max_drawdown_pct": 34.0,
                "net_profit_pct": 3.0,
            },
            warnings=["low data quality", "gap in price history"],
        )


# ---------------------------------------------------------------------------
# Return type and field presence
# ---------------------------------------------------------------------------


def test_run_returns_experiment_run_result():
    runner = ExperimentRunner(backtest_runner=_FixedBacktestRunner(_make_backtest_result()))
    result = runner.run(_make_spec())
    assert isinstance(result, ExperimentRunResult)


def test_result_spec_present():
    spec = _make_spec()
    runner = ExperimentRunner(backtest_runner=_FixedBacktestRunner(_make_backtest_result()))
    result = runner.run(spec)
    assert isinstance(result.spec, StrategySpec)


def test_result_backtest_result_present():
    runner = ExperimentRunner(backtest_runner=_FixedBacktestRunner(_make_backtest_result()))
    result = runner.run(_make_spec())
    assert isinstance(result.backtest_result, BacktestExecutionResult)


def test_result_improvement_cycle_result_present():
    runner = ExperimentRunner(backtest_runner=_FixedBacktestRunner(_make_backtest_result()))
    result = runner.run(_make_spec())
    assert isinstance(result.improvement_cycle_result, ImprovementCycleResult)


def test_result_mutated_spec_present():
    runner = ExperimentRunner(backtest_runner=_FixedBacktestRunner(_make_backtest_result()))
    result = runner.run(_make_spec())
    assert isinstance(result.mutated_spec, StrategySpec)


def test_result_warnings_is_list():
    runner = ExperimentRunner(backtest_runner=_FixedBacktestRunner(_make_backtest_result()))
    result = runner.run(_make_spec())
    assert isinstance(result.warnings, list)


# ---------------------------------------------------------------------------
# BacktestRunner is called correctly
# ---------------------------------------------------------------------------


def test_backtest_runner_called_once():
    bt = _make_backtest_result()
    fake_runner = _FixedBacktestRunner(bt)
    runner = ExperimentRunner(backtest_runner=fake_runner)
    runner.run(_make_spec())
    assert fake_runner.call_count == 1


def test_backtest_runner_receives_spec():
    spec = _make_spec(name="my-spec-v1")
    fake_runner = _FixedBacktestRunner(_make_backtest_result())
    runner = ExperimentRunner(backtest_runner=fake_runner)
    runner.run(spec)
    assert fake_runner.last_spec is spec


def test_backtest_result_in_run_result_is_runner_output():
    bt = _make_backtest_result()
    fake_runner = _FixedBacktestRunner(bt)
    runner = ExperimentRunner(backtest_runner=fake_runner)
    result = runner.run(_make_spec())
    assert result.backtest_result is bt


# ---------------------------------------------------------------------------
# Backtest runs before improvement cycle
# ---------------------------------------------------------------------------


def test_cycle_result_backtest_result_matches_runner_output():
    bt = _make_backtest_result()
    runner = ExperimentRunner(backtest_runner=_FixedBacktestRunner(bt))
    result = runner.run(_make_spec())
    assert result.improvement_cycle_result.backtest_result is bt


def test_cycle_result_original_spec_is_run_spec():
    spec = _make_spec()
    runner = ExperimentRunner(backtest_runner=_FixedBacktestRunner(_make_backtest_result()))
    result = runner.run(spec)
    assert result.improvement_cycle_result.original_spec is spec


# ---------------------------------------------------------------------------
# mutated_spec is a convenience alias for cycle mutated_spec
# ---------------------------------------------------------------------------


def test_mutated_spec_same_object_as_cycle_mutated_spec():
    runner = ExperimentRunner(backtest_runner=_FixedBacktestRunner(_make_backtest_result()))
    result = runner.run(_make_spec())
    assert result.mutated_spec is result.improvement_cycle_result.mutated_spec


def test_mutated_spec_different_id_from_original():
    spec = _make_spec()
    runner = ExperimentRunner(backtest_runner=_FixedBacktestRunner(_make_backtest_result()))
    result = runner.run(spec)
    assert result.mutated_spec.id != spec.id


def test_mutated_spec_incremented_version():
    spec = _make_spec(version=1)
    runner = ExperimentRunner(backtest_runner=_FixedBacktestRunner(_make_backtest_result()))
    result = runner.run(spec)
    assert result.mutated_spec.version == 2


# ---------------------------------------------------------------------------
# Original spec is never mutated
# ---------------------------------------------------------------------------


def test_original_spec_not_mutated_id():
    spec = _make_spec()
    original_id = spec.id
    runner = ExperimentRunner(backtest_runner=_FixedBacktestRunner(_make_backtest_result()))
    runner.run(spec)
    assert spec.id == original_id


def test_original_spec_not_mutated_stop_loss():
    spec = _make_spec(stop_loss_pct=-0.12)
    runner = ExperimentRunner(backtest_runner=_FixedBacktestRunner(_make_backtest_result()))
    runner.run(spec)
    assert spec.stop_loss_pct == -0.12


def test_original_spec_not_mutated_version():
    spec = _make_spec(version=1)
    runner = ExperimentRunner(backtest_runner=_FixedBacktestRunner(_make_backtest_result()))
    runner.run(spec)
    assert spec.version == 1


def test_run_result_spec_is_original():
    spec = _make_spec()
    runner = ExperimentRunner(backtest_runner=_FixedBacktestRunner(_make_backtest_result()))
    result = runner.run(spec)
    assert result.spec is spec


# ---------------------------------------------------------------------------
# Warning propagation
# ---------------------------------------------------------------------------


def test_backtest_warnings_propagated():
    runner = ExperimentRunner(backtest_runner=_WarningBacktestRunner())
    result = runner.run(_make_spec())
    assert "low data quality" in result.warnings
    assert "gap in price history" in result.warnings


def test_cycle_warnings_included():
    bt = _make_backtest_result(total_trades=4.0)
    runner = ExperimentRunner(backtest_runner=_FixedBacktestRunner(bt))
    result = runner.run(_make_spec())
    # Cycle should emit at least one warning for low trade count
    assert any("trade" in w.lower() for w in result.warnings)


def test_warnings_deduplicated():
    runner = ExperimentRunner(backtest_runner=_WarningBacktestRunner())
    result = runner.run(_make_spec())
    assert len(result.warnings) == len(set(result.warnings))


def test_warnings_preserve_order():
    runner = ExperimentRunner(backtest_runner=_WarningBacktestRunner())
    result = runner.run(_make_spec())
    seen: list[str] = []
    for w in result.warnings:
        if w not in seen:
            seen.append(w)
    assert result.warnings == seen


# ---------------------------------------------------------------------------
# Benchmark passthrough
# ---------------------------------------------------------------------------


def test_benchmark_symbol_forwarded_to_cycle():
    bt = _make_passing_backtest_result()
    runner = ExperimentRunner(backtest_runner=_FixedBacktestRunner(bt))
    result = runner.run(_make_spec(), benchmark_symbol="QQQ", benchmark_return=50.0)
    assert result.improvement_cycle_result.scoring_result.benchmark_symbol == "QQQ"


def test_benchmark_return_forwarded_to_cycle():
    bt = _make_passing_backtest_result()
    runner = ExperimentRunner(backtest_runner=_FixedBacktestRunner(bt))
    result = runner.run(_make_spec(), benchmark_symbol="SPY", benchmark_return=46.0)
    assert result.improvement_cycle_result.scoring_result.benchmark_return_pct == pytest.approx(46.0)


def test_no_benchmark_still_runs():
    runner = ExperimentRunner(backtest_runner=_FixedBacktestRunner(_make_backtest_result()))
    result = runner.run(_make_spec())
    assert isinstance(result, ExperimentRunResult)
    assert result.improvement_cycle_result.scoring_result.benchmark_return_pct is None


# ---------------------------------------------------------------------------
# Failing backtest
# ---------------------------------------------------------------------------


def test_failed_backtest_cycle_still_runs():
    runner = ExperimentRunner(backtest_runner=_FailingBacktestRunner())
    result = runner.run(_make_spec())
    assert isinstance(result, ExperimentRunResult)


def test_failed_backtest_score_not_passed():
    runner = ExperimentRunner(backtest_runner=_FailingBacktestRunner())
    result = runner.run(_make_spec())
    assert result.improvement_cycle_result.scoring_result.passed is False


def test_failed_backtest_result_status():
    runner = ExperimentRunner(backtest_runner=_FailingBacktestRunner())
    result = runner.run(_make_spec())
    assert result.backtest_result.status == BacktestStatus.FAILED


# ---------------------------------------------------------------------------
# Passing backtest
# ---------------------------------------------------------------------------


def test_passing_backtest_score_passed():
    runner = ExperimentRunner(backtest_runner=_FixedBacktestRunner(_make_passing_backtest_result()))
    result = runner.run(_make_spec(), benchmark_return=40.0)
    assert result.improvement_cycle_result.scoring_result.passed is True


def test_passing_backtest_mutated_spec_produced():
    runner = ExperimentRunner(backtest_runner=_FixedBacktestRunner(_make_passing_backtest_result()))
    result = runner.run(_make_spec(), benchmark_return=40.0)
    assert isinstance(result.mutated_spec, StrategySpec)


# ---------------------------------------------------------------------------
# Injected orchestrator
# ---------------------------------------------------------------------------


def test_injected_orchestrator_is_used():
    """Verify that a custom orchestrator can be injected and is invoked."""
    bt = _make_backtest_result()
    fake_runner = _FixedBacktestRunner(bt)

    call_log: list[str] = []

    class _TrackingOrchestrator(ImprovementCycleOrchestrator):
        def run_cycle(self, spec, backtest_result, **kwargs):
            call_log.append("run_cycle")
            return super().run_cycle(spec, backtest_result, **kwargs)

    runner = ExperimentRunner(
        backtest_runner=fake_runner,
        improvement_cycle_orchestrator=_TrackingOrchestrator(),
    )
    runner.run(_make_spec())
    assert call_log == ["run_cycle"]


def test_default_orchestrator_used_when_none():
    runner = ExperimentRunner(backtest_runner=_FixedBacktestRunner(_make_backtest_result()))
    # Accessing the private attribute to confirm it was set to an orchestrator instance
    assert isinstance(runner._orchestrator, ImprovementCycleOrchestrator)


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------


def test_deterministic_same_score():
    spec = _make_spec()
    bt = _make_backtest_result()
    r1 = ExperimentRunner(backtest_runner=_FixedBacktestRunner(bt)).run(spec)
    r2 = ExperimentRunner(backtest_runner=_FixedBacktestRunner(bt)).run(spec)
    assert r1.improvement_cycle_result.scoring_result.score == r2.improvement_cycle_result.scoring_result.score


def test_deterministic_same_plan_changes():
    spec = _make_spec()
    bt = _make_backtest_result()
    r1 = ExperimentRunner(backtest_runner=_FixedBacktestRunner(bt)).run(spec)
    r2 = ExperimentRunner(backtest_runner=_FixedBacktestRunner(bt)).run(spec)
    paths1 = [c.field_path for c in r1.improvement_cycle_result.improvement_plan.changes]
    paths2 = [c.field_path for c in r2.improvement_cycle_result.improvement_plan.changes]
    assert paths1 == paths2


def test_deterministic_same_mutation():
    spec = _make_spec()
    bt = _make_backtest_result()
    r1 = ExperimentRunner(backtest_runner=_FixedBacktestRunner(bt)).run(spec)
    r2 = ExperimentRunner(backtest_runner=_FixedBacktestRunner(bt)).run(spec)
    assert r1.mutated_spec.stop_loss_pct == r2.mutated_spec.stop_loss_pct


def test_deterministic_mutated_ids_differ():
    spec = _make_spec()
    bt = _make_backtest_result()
    r1 = ExperimentRunner(backtest_runner=_FixedBacktestRunner(bt)).run(spec)
    r2 = ExperimentRunner(backtest_runner=_FixedBacktestRunner(bt)).run(spec)
    assert r1.mutated_spec.id != r2.mutated_spec.id


# ---------------------------------------------------------------------------
# Serialization round-trip
# ---------------------------------------------------------------------------


def test_to_dict_has_all_keys():
    runner = ExperimentRunner(backtest_runner=_FixedBacktestRunner(_make_backtest_result()))
    result = runner.run(_make_spec())
    d = result.to_dict()
    assert set(d.keys()) == {
        "spec", "backtest_result", "improvement_cycle_result", "mutated_spec", "warnings"
    }


def test_to_dict_spec_is_dict():
    runner = ExperimentRunner(backtest_runner=_FixedBacktestRunner(_make_backtest_result()))
    result = runner.run(_make_spec())
    assert isinstance(result.to_dict()["spec"], dict)


def test_to_dict_mutated_spec_is_dict():
    runner = ExperimentRunner(backtest_runner=_FixedBacktestRunner(_make_backtest_result()))
    result = runner.run(_make_spec())
    assert isinstance(result.to_dict()["mutated_spec"], dict)


def test_to_dict_warnings_is_list():
    runner = ExperimentRunner(backtest_runner=_FixedBacktestRunner(_make_backtest_result()))
    result = runner.run(_make_spec())
    assert isinstance(result.to_dict()["warnings"], list)


def test_from_dict_round_trip_spec_name():
    spec = _make_spec(name="rt-strategy-v1")
    runner = ExperimentRunner(backtest_runner=_FixedBacktestRunner(_make_backtest_result()))
    result = runner.run(spec)
    restored = ExperimentRunResult.from_dict(result.to_dict())
    assert restored.spec.name == "rt-strategy-v1"


def test_from_dict_round_trip_mutated_version():
    spec = _make_spec(version=1)
    runner = ExperimentRunner(backtest_runner=_FixedBacktestRunner(_make_backtest_result()))
    result = runner.run(spec)
    restored = ExperimentRunResult.from_dict(result.to_dict())
    assert restored.mutated_spec.version == 2


def test_from_dict_round_trip_score():
    runner = ExperimentRunner(backtest_runner=_FixedBacktestRunner(_make_backtest_result()))
    result = runner.run(_make_spec())
    restored = ExperimentRunResult.from_dict(result.to_dict())
    assert restored.improvement_cycle_result.scoring_result.score == pytest.approx(
        result.improvement_cycle_result.scoring_result.score
    )


def test_from_dict_round_trip_warnings():
    runner = ExperimentRunner(backtest_runner=_WarningBacktestRunner())
    result = runner.run(_make_spec())
    restored = ExperimentRunResult.from_dict(result.to_dict())
    assert restored.warnings == result.warnings


# ---------------------------------------------------------------------------
# No duplicated logic
# ---------------------------------------------------------------------------


def test_runner_does_not_score_directly():
    """ExperimentRunner should not contain scoring logic; it delegates."""
    import inspect
    import src.experiments.experiment_runner as mod

    src_text = inspect.getsource(mod)
    assert "ScoringEngine" not in src_text
    assert "piecewise" not in src_text


def test_runner_does_not_plan_directly():
    """ExperimentRunner should not contain planning logic; it delegates."""
    import inspect
    import src.experiments.experiment_runner as mod

    src_text = inspect.getsource(mod)
    assert "ImprovementPlanner" not in src_text
    assert "_rule_" not in src_text


# ---------------------------------------------------------------------------
# Phase 6E — history store integration
# ---------------------------------------------------------------------------


from src.experiments.experiment_history import ExperimentHistory  # noqa: E402
from src.experiments.experiment_history_store import ExperimentHistoryStore  # noqa: E402


def test_no_history_store_behavior_unchanged():
    """Omitting history_store keeps all existing behavior identical."""
    runner = ExperimentRunner(backtest_runner=_FixedBacktestRunner(_make_backtest_result()))
    result = runner.run(_make_spec())
    assert isinstance(result, ExperimentRunResult)
    assert result.mutated_spec.version == 2


def test_history_store_attribute_none_by_default():
    runner = ExperimentRunner(backtest_runner=_FixedBacktestRunner(_make_backtest_result()))
    assert runner._history_store is None


def test_history_store_stored_on_runner(tmp_path):
    store = ExperimentHistoryStore(tmp_path / "h.json")
    runner = ExperimentRunner(
        backtest_runner=_FixedBacktestRunner(_make_backtest_result()),
        history_store=store,
    )
    assert runner._history_store is store


def test_with_history_store_returns_run_result(tmp_path):
    store = ExperimentHistoryStore(tmp_path / "h.json")
    runner = ExperimentRunner(
        backtest_runner=_FixedBacktestRunner(_make_backtest_result()),
        history_store=store,
    )
    result = runner.run(_make_spec())
    assert isinstance(result, ExperimentRunResult)


def test_with_history_store_creates_history_file(tmp_path):
    store = ExperimentHistoryStore(tmp_path / "h.json")
    runner = ExperimentRunner(
        backtest_runner=_FixedBacktestRunner(_make_backtest_result()),
        history_store=store,
    )
    runner.run(_make_spec())
    assert store.exists()


def test_with_history_store_adds_root_if_missing(tmp_path):
    store = ExperimentHistoryStore(tmp_path / "h.json")
    runner = ExperimentRunner(
        backtest_runner=_FixedBacktestRunner(_make_backtest_result()),
        history_store=store,
    )
    spec = _make_spec()
    runner.run(spec)

    history = store.load()
    assert history.is_registered(spec.id)
    assert history.is_root(spec.id)


def test_with_history_store_does_not_add_root_twice(tmp_path):
    """If the spec is already registered (as root), add_root is not called again."""
    store = ExperimentHistoryStore(tmp_path / "h.json")
    # Pre-populate with the spec already as root
    spec = _make_spec()
    history = ExperimentHistory()
    history.add_root(spec)
    store.save(history)

    runner = ExperimentRunner(
        backtest_runner=_FixedBacktestRunner(_make_backtest_result()),
        history_store=store,
    )
    # Should not raise ValueError("already registered")
    runner.run(spec)

    restored = store.load()
    root_nodes = [n for n in restored.nodes() if n.strategy_id == spec.id]
    assert len(root_nodes) == 1  # only one node for the original spec


def test_with_history_store_records_child_node(tmp_path):
    store = ExperimentHistoryStore(tmp_path / "h.json")
    spec = _make_spec()
    runner = ExperimentRunner(
        backtest_runner=_FixedBacktestRunner(_make_backtest_result()),
        history_store=store,
    )
    result = runner.run(spec)

    history = store.load()
    assert history.is_registered(result.mutated_spec.id)


def test_with_history_store_links_parent_to_child(tmp_path):
    store = ExperimentHistoryStore(tmp_path / "h.json")
    spec = _make_spec()
    runner = ExperimentRunner(
        backtest_runner=_FixedBacktestRunner(_make_backtest_result()),
        history_store=store,
    )
    result = runner.run(spec)

    history = store.load()
    assert len(history.edges()) == 1
    edge = history.edges()[0]
    assert edge.parent_strategy_id == spec.id
    assert edge.child_strategy_id == result.mutated_spec.id


def test_with_history_store_two_node_count(tmp_path):
    store = ExperimentHistoryStore(tmp_path / "h.json")
    runner = ExperimentRunner(
        backtest_runner=_FixedBacktestRunner(_make_backtest_result()),
        history_store=store,
    )
    runner.run(_make_spec())

    history = store.load()
    assert len(history.nodes()) == 2  # root + child


def test_with_history_store_loads_existing_history(tmp_path):
    """A second run starts from the previously saved history."""
    store = ExperimentHistoryStore(tmp_path / "h.json")
    spec = _make_spec()

    # First run
    runner = ExperimentRunner(
        backtest_runner=_FixedBacktestRunner(_make_backtest_result()),
        history_store=store,
    )
    result1 = runner.run(spec)

    # Second run from mutated child
    runner2 = ExperimentRunner(
        backtest_runner=_FixedBacktestRunner(_make_backtest_result()),
        history_store=store,
    )
    result2 = runner2.run(result1.mutated_spec)

    history = store.load()
    assert len(history.nodes()) == 3  # root + gen1 + gen2
    assert len(history.edges()) == 2

    chain = history.lineage(result2.mutated_spec.id)
    assert len(chain) == 3
    assert chain[0].strategy_id == spec.id


def test_with_history_store_preserves_existing_lineage(tmp_path):
    """Existing nodes and edges from prior saves are not discarded."""
    store = ExperimentHistoryStore(tmp_path / "h.json")
    spec = _make_spec()

    # First run
    runner = ExperimentRunner(
        backtest_runner=_FixedBacktestRunner(_make_backtest_result()),
        history_store=store,
    )
    result1 = runner.run(spec)
    child_id = result1.mutated_spec.id

    # Second run from a different root (separate lineage)
    spec2 = _make_spec(name="other-v1")
    runner2 = ExperimentRunner(
        backtest_runner=_FixedBacktestRunner(_make_backtest_result()),
        history_store=store,
    )
    runner2.run(spec2)

    history = store.load()
    # First lineage is still intact
    assert history.is_registered(child_id)
    chain = history.lineage(child_id)
    assert len(chain) == 2


def test_no_save_if_backtest_runner_raises(tmp_path):
    """If BacktestRunner.run() raises, history file is not created/modified."""
    store = ExperimentHistoryStore(tmp_path / "h.json")

    class _RaisingRunner(BacktestRunner):
        def run(self, spec):
            raise RuntimeError("engine crashed")

    runner = ExperimentRunner(
        backtest_runner=_RaisingRunner(),
        history_store=store,
    )
    with pytest.raises(RuntimeError, match="engine crashed"):
        runner.run(_make_spec())

    assert not store.exists()


def test_no_save_if_backtest_runner_raises_preserves_prior_history(tmp_path):
    """If BacktestRunner raises on a second run, prior history is unchanged."""
    store = ExperimentHistoryStore(tmp_path / "h.json")
    spec = _make_spec()

    # Successful first run
    ExperimentRunner(
        backtest_runner=_FixedBacktestRunner(_make_backtest_result()),
        history_store=store,
    ).run(spec)
    good_bytes = (tmp_path / "h.json").read_bytes()

    # Failing second run
    class _RaisingRunner(BacktestRunner):
        def run(self, s):
            raise RuntimeError("crashed")

    with pytest.raises(RuntimeError):
        ExperimentRunner(
            backtest_runner=_RaisingRunner(),
            history_store=store,
        ).run(spec)

    # File unchanged (atomic write + exception before save)
    assert (tmp_path / "h.json").read_bytes() == good_bytes


def test_history_not_corrupted_if_save_fails(tmp_path):
    """If save() raises after a successful run, the existing file is intact."""
    import src.experiments.experiment_history_store as store_mod

    store = ExperimentHistoryStore(tmp_path / "h.json")
    spec = _make_spec()

    # Successful first run
    ExperimentRunner(
        backtest_runner=_FixedBacktestRunner(_make_backtest_result()),
        history_store=store,
    ).run(spec)
    good_bytes = (tmp_path / "h.json").read_bytes()

    # Second run where save explodes
    original_dumps = store_mod.json.dumps

    def _broken(*a, **kw):
        raise OSError("disk full")

    store_mod.json.dumps = _broken
    try:
        with pytest.raises(OSError, match="disk full"):
            ExperimentRunner(
                backtest_runner=_FixedBacktestRunner(_make_backtest_result()),
                history_store=store,
            ).run(spec)
    finally:
        store_mod.json.dumps = original_dumps

    assert (tmp_path / "h.json").read_bytes() == good_bytes


def test_warnings_propagated_with_history_store(tmp_path):
    store = ExperimentHistoryStore(tmp_path / "h.json")
    runner = ExperimentRunner(
        backtest_runner=_WarningBacktestRunner(),
        history_store=store,
    )
    result = runner.run(_make_spec())
    assert "low data quality" in result.warnings
    assert "gap in price history" in result.warnings


def test_deterministic_output_with_history_store(tmp_path):
    spec = _make_spec()
    bt = _make_backtest_result()

    store1 = ExperimentHistoryStore(tmp_path / "h1.json")
    r1 = ExperimentRunner(
        backtest_runner=_FixedBacktestRunner(bt), history_store=store1
    ).run(spec)

    spec2 = _make_spec()  # fresh spec with new id
    store2 = ExperimentHistoryStore(tmp_path / "h2.json")
    r2 = ExperimentRunner(
        backtest_runner=_FixedBacktestRunner(bt), history_store=store2
    ).run(spec2)

    assert (
        r1.improvement_cycle_result.scoring_result.score
        == r2.improvement_cycle_result.scoring_result.score
    )


def test_is_registered_on_history(tmp_path):
    """Verify the new is_registered() helper used internally by the runner."""
    history = ExperimentHistory()
    spec = _make_spec()
    assert not history.is_registered(spec.id)
    history.add_root(spec)
    assert history.is_registered(spec.id)
