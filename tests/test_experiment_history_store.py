"""Tests for src/experiments/experiment_history_store.py."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pytest

from src.backtesting.results import BacktestExecutionResult, BacktestStatus
from src.core.models import SignalDefinition, StrategySpec
from src.experiments.experiment_history import ExperimentHistory
from src.experiments.experiment_history_store import ExperimentHistoryStore
from src.experiments.experiment_runner import ExperimentRunner
from src.pipeline.interfaces import BacktestRunner


# ---------------------------------------------------------------------------
# Factories
# ---------------------------------------------------------------------------


def _make_spec(name: str = "strat-v1", stop_loss_pct: float | None = -0.12) -> StrategySpec:
    return StrategySpec(
        hypothesis_id="hyp-001",
        name=name,
        description="Test.",
        universe=["SPY"],
        in_sample_start=date(2015, 1, 5),
        in_sample_end=date(2022, 12, 30),
        out_of_sample_start=date(2023, 1, 3),
        out_of_sample_end=date(2024, 12, 31),
        entry_rules="Long when SMA50 > SMA200.",
        exit_rules="Exit when SMA50 < SMA200.",
        position_sizing="100%.",
        max_position_pct=1.0,
        stop_loss_pct=stop_loss_pct,
        signals=[
            SignalDefinition(name="sma_50", description="50-day SMA", lookback=50),
            SignalDefinition(name="sma_200", description="200-day SMA", lookback=200),
        ],
    )


def _make_backtest(warnings: list[str] | None = None) -> BacktestExecutionResult:
    return BacktestExecutionResult(
        engine_name="fake",
        strategy_name="strat-v1",
        status=BacktestStatus.COMPLETED,
        metrics={
            "total_trades": 4.0,
            "cagr_pct": 4.9,
            "sharpe_ratio": 0.26,
            "max_drawdown_pct": 34.0,
            "net_profit_pct": 3.0,
        },
        warnings=warnings or [],
    )


class _FixedRunner(BacktestRunner):
    def __init__(self, result: BacktestExecutionResult) -> None:
        self._result = result

    def run(self, spec: StrategySpec) -> BacktestExecutionResult:
        return self._result


def _run(spec: StrategySpec, bt: BacktestExecutionResult | None = None):
    return ExperimentRunner(backtest_runner=_FixedRunner(bt or _make_backtest())).run(spec)


def _populated_history() -> ExperimentHistory:
    history = ExperimentHistory()
    spec = _make_spec()
    history.add_root(spec)
    result = _run(spec)
    history.add_experiment_result(result)
    return history


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------


def test_store_path_stored(tmp_path):
    store = ExperimentHistoryStore(tmp_path / "h.json")
    assert store.path == tmp_path / "h.json"


def test_store_accepts_str_path(tmp_path):
    p = str(tmp_path / "h.json")
    store = ExperimentHistoryStore(p)
    assert store.path == Path(p)


# ---------------------------------------------------------------------------
# exists()
# ---------------------------------------------------------------------------


def test_exists_false_before_save(tmp_path):
    store = ExperimentHistoryStore(tmp_path / "h.json")
    assert store.exists() is False


def test_exists_true_after_save(tmp_path):
    store = ExperimentHistoryStore(tmp_path / "h.json")
    store.save(ExperimentHistory())
    assert store.exists() is True


# ---------------------------------------------------------------------------
# load() — missing file
# ---------------------------------------------------------------------------


def test_load_missing_file_returns_empty_history(tmp_path):
    store = ExperimentHistoryStore(tmp_path / "nonexistent.json")
    history = store.load()
    assert isinstance(history, ExperimentHistory)
    assert history.nodes() == []
    assert history.edges() == []


def test_load_missing_file_no_exception(tmp_path):
    store = ExperimentHistoryStore(tmp_path / "sub" / "also" / "missing.json")
    history = store.load()  # should not raise
    assert history.latest_strategy() is None


# ---------------------------------------------------------------------------
# save() / load() round-trip
# ---------------------------------------------------------------------------


def test_round_trip_empty_history(tmp_path):
    store = ExperimentHistoryStore(tmp_path / "h.json")
    store.save(ExperimentHistory())
    restored = store.load()
    assert restored.nodes() == []
    assert restored.edges() == []


def test_round_trip_root_only(tmp_path):
    history = ExperimentHistory()
    spec = _make_spec()
    history.add_root(spec)

    store = ExperimentHistoryStore(tmp_path / "h.json")
    store.save(history)
    restored = store.load()

    assert len(restored.nodes()) == 1
    assert restored.nodes()[0].strategy_id == spec.id
    assert restored.is_root(spec.id)


def test_round_trip_after_run(tmp_path):
    history = _populated_history()
    store = ExperimentHistoryStore(tmp_path / "h.json")
    store.save(history)
    restored = store.load()

    assert len(restored.nodes()) == 2
    assert len(restored.edges()) == 1


def test_round_trip_score_preserved(tmp_path):
    history = _populated_history()
    original_score = history.latest_strategy().score

    store = ExperimentHistoryStore(tmp_path / "h.json")
    store.save(history)
    restored = store.load()

    assert restored.latest_strategy().score == pytest.approx(original_score)


def test_round_trip_lineage_intact(tmp_path):
    history = ExperimentHistory()
    spec = _make_spec()
    history.add_root(spec)
    result = _run(spec)
    history.add_experiment_result(result)
    child_id = result.mutated_spec.id

    store = ExperimentHistoryStore(tmp_path / "h.json")
    store.save(history)
    restored = store.load()

    chain = restored.lineage(child_id)
    assert len(chain) == 2
    assert chain[0].strategy_id == spec.id
    assert chain[1].strategy_id == child_id


def test_round_trip_warnings_preserved(tmp_path):
    history = ExperimentHistory()
    spec = _make_spec()
    history.add_root(spec)
    result = _run(spec, _make_backtest(warnings=["cache miss"]))
    history.add_experiment_result(result)

    store = ExperimentHistoryStore(tmp_path / "h.json")
    store.save(history)
    restored = store.load()

    node = restored.node_for(result.mutated_spec.id)
    assert "cache miss" in node.warnings


def test_round_trip_two_generations(tmp_path):
    history = ExperimentHistory()
    spec = _make_spec()
    history.add_root(spec)
    r1 = _run(spec)
    history.add_experiment_result(r1)
    r2 = _run(r1.mutated_spec)
    history.add_experiment_result(r2)

    store = ExperimentHistoryStore(tmp_path / "h.json")
    store.save(history)
    restored = store.load()

    chain = restored.lineage(r2.mutated_spec.id)
    assert len(chain) == 3


# ---------------------------------------------------------------------------
# Parent directories created automatically
# ---------------------------------------------------------------------------


def test_save_creates_parent_directories(tmp_path):
    deep = tmp_path / "a" / "b" / "c" / "history.json"
    store = ExperimentHistoryStore(deep)
    store.save(ExperimentHistory())
    assert deep.exists()


def test_load_deep_path_missing_returns_empty(tmp_path):
    deep = tmp_path / "x" / "y" / "z.json"
    store = ExperimentHistoryStore(deep)
    history = store.load()
    assert history.nodes() == []


# ---------------------------------------------------------------------------
# Deterministic JSON output
# ---------------------------------------------------------------------------


def test_save_produces_valid_json(tmp_path):
    store = ExperimentHistoryStore(tmp_path / "h.json")
    store.save(_populated_history())
    raw = (tmp_path / "h.json").read_text(encoding="utf-8")
    parsed = json.loads(raw)
    assert isinstance(parsed, dict)


def test_save_uses_indent(tmp_path):
    store = ExperimentHistoryStore(tmp_path / "h.json")
    store.save(_populated_history())
    raw = (tmp_path / "h.json").read_text(encoding="utf-8")
    # Indented JSON always has newlines
    assert "\n" in raw


def test_save_sorts_keys(tmp_path):
    store = ExperimentHistoryStore(tmp_path / "h.json")
    store.save(_populated_history())
    raw = (tmp_path / "h.json").read_text(encoding="utf-8")
    # Keys at the top level should be alphabetically ordered
    parsed = json.loads(raw)
    keys = list(parsed.keys())
    assert keys == sorted(keys)


def test_identical_structure_produces_identical_bytes(tmp_path):
    """Same history dict → same JSON bytes (deterministic serialisation)."""
    history = ExperimentHistory()
    spec = _make_spec()
    history.add_root(spec)

    p1 = tmp_path / "h1.json"
    p2 = tmp_path / "h2.json"
    ExperimentHistoryStore(p1).save(history)
    ExperimentHistoryStore(p2).save(history)

    assert p1.read_bytes() == p2.read_bytes()


# ---------------------------------------------------------------------------
# Atomic write behavior
# ---------------------------------------------------------------------------


def test_no_temp_files_left_after_save(tmp_path):
    store = ExperimentHistoryStore(tmp_path / "h.json")
    store.save(_populated_history())
    leftovers = [f for f in tmp_path.iterdir() if f.suffix == ".tmp"]
    assert leftovers == []


def test_save_overwrites_existing_file(tmp_path):
    p = tmp_path / "h.json"
    store = ExperimentHistoryStore(p)

    h1 = ExperimentHistory()
    spec = _make_spec()
    h1.add_root(spec)
    store.save(h1)
    first_content = p.read_text(encoding="utf-8")

    h2 = ExperimentHistory()
    spec2 = _make_spec(name="different-v1")
    h2.add_root(spec2)
    store.save(h2)
    second_content = p.read_text(encoding="utf-8")

    assert first_content != second_content
    restored = store.load()
    assert restored.nodes()[0].strategy_name == "different-v1"


def test_original_file_intact_if_load_fails(tmp_path):
    """A bad save attempt should not corrupt a valid prior history."""
    p = tmp_path / "h.json"
    store = ExperimentHistoryStore(p)

    good_history = _populated_history()
    store.save(good_history)
    good_bytes = p.read_bytes()

    # Simulate a serialisation failure by monkeypatching json.dumps
    import src.experiments.experiment_history_store as mod
    original_dumps = mod.json.dumps

    def _broken_dumps(*args, **kwargs):
        raise RuntimeError("disk full simulation")

    mod.json.dumps = _broken_dumps
    try:
        with pytest.raises(RuntimeError, match="disk full"):
            store.save(ExperimentHistory())
    finally:
        mod.json.dumps = original_dumps

    # File must be unchanged
    assert p.read_bytes() == good_bytes


# ---------------------------------------------------------------------------
# Error handling — corrupted / invalid files
# ---------------------------------------------------------------------------


def test_load_invalid_json_raises_value_error(tmp_path):
    p = tmp_path / "h.json"
    p.write_text("{ not valid json !!", encoding="utf-8")
    store = ExperimentHistoryStore(p)
    with pytest.raises(ValueError, match="invalid JSON"):
        store.load()


def test_load_json_array_raises_value_error(tmp_path):
    p = tmp_path / "h.json"
    p.write_text("[]", encoding="utf-8")
    store = ExperimentHistoryStore(p)
    with pytest.raises(ValueError, match="JSON object"):
        store.load()


def test_load_missing_nodes_key_raises_value_error(tmp_path):
    p = tmp_path / "h.json"
    # A dict but missing the expected keys — from_dict will raise
    p.write_text(json.dumps({"nodes": "not-a-list", "edges": [], "root_strategy_ids": []}),
                 encoding="utf-8")
    store = ExperimentHistoryStore(p)
    with pytest.raises(ValueError):
        store.load()


def test_load_node_missing_required_field_raises_value_error(tmp_path):
    p = tmp_path / "h.json"
    bad = {
        "nodes": [{"strategy_id": "x"}],  # missing all other required fields
        "edges": [],
        "root_strategy_ids": [],
    }
    p.write_text(json.dumps(bad), encoding="utf-8")
    store = ExperimentHistoryStore(p)
    with pytest.raises(ValueError):
        store.load()


# ---------------------------------------------------------------------------
# Does not mutate history
# ---------------------------------------------------------------------------


def test_save_does_not_mutate_node_count(tmp_path):
    history = _populated_history()
    before = len(history.nodes())
    ExperimentHistoryStore(tmp_path / "h.json").save(history)
    assert len(history.nodes()) == before


def test_save_does_not_mutate_edge_count(tmp_path):
    history = _populated_history()
    before = len(history.edges())
    ExperimentHistoryStore(tmp_path / "h.json").save(history)
    assert len(history.edges()) == before


def test_load_returns_independent_history(tmp_path):
    """Mutating the loaded history must not affect a subsequent load."""
    store = ExperimentHistoryStore(tmp_path / "h.json")
    store.save(_populated_history())

    h1 = store.load()
    spec_extra = _make_spec(name="extra-v1")
    h1.add_root(spec_extra)  # mutate loaded copy

    h2 = store.load()
    assert len(h2.nodes()) == 2  # unchanged from saved state
