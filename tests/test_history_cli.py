"""Tests for the history-summary and history-lineage CLI commands."""

from __future__ import annotations

import subprocess
import sys
from datetime import date
from pathlib import Path

from src.backtesting.results import BacktestExecutionResult, BacktestStatus
from src.core.models import SignalDefinition, StrategySpec
from src.experiments import ExperimentHistory, ExperimentHistoryStore
from src.experiments.experiment_runner import ExperimentRunner
from src.pipeline.interfaces import BacktestRunner

PROJECT_ROOT = Path(__file__).parent.parent
PYTHON = sys.executable


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def cli(*args):
    cmd = [PYTHON, "-m", "src.cli"] + [str(a) for a in args]
    return subprocess.run(cmd, capture_output=True, text=True, cwd=PROJECT_ROOT)


def _make_spec(name: str = "strat-v1") -> StrategySpec:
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
        stop_loss_pct=-0.12,
        signals=[
            SignalDefinition(name="sma_50", description="50-day SMA", lookback=50),
            SignalDefinition(name="sma_200", description="200-day SMA", lookback=200),
        ],
    )


def _make_backtest() -> BacktestExecutionResult:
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
        warnings=[],
    )


class _FixedRunner(BacktestRunner):
    def run(self, spec: StrategySpec) -> BacktestExecutionResult:
        return _make_backtest()


def _populated_history_file(path: Path) -> tuple[ExperimentHistory, str]:
    """Save a two-node history to *path*. Returns (history, child_strategy_id)."""
    history = ExperimentHistory()
    spec = _make_spec()
    history.add_root(spec)
    result = ExperimentRunner(backtest_runner=_FixedRunner()).run(spec)
    history.add_experiment_result(result)
    ExperimentHistoryStore(path).save(history)
    return history, result.mutated_spec.id


# ---------------------------------------------------------------------------
# history-summary — missing file
# ---------------------------------------------------------------------------


def test_summary_missing_file_exits_zero(tmp_path):
    p = tmp_path / "no_history.json"
    result = cli("history-summary", "--history-path", p)
    assert result.returncode == 0


def test_summary_missing_file_prints_header(tmp_path):
    p = tmp_path / "no_history.json"
    result = cli("history-summary", "--history-path", p)
    assert "History Summary" in result.stdout


def test_summary_missing_file_prints_no_strategies(tmp_path):
    p = tmp_path / "no_history.json"
    result = cli("history-summary", "--history-path", p)
    assert "No strategies recorded" in result.stdout


# ---------------------------------------------------------------------------
# history-summary — empty history file
# ---------------------------------------------------------------------------


def test_summary_empty_history_exits_zero(tmp_path):
    p = tmp_path / "h.json"
    ExperimentHistoryStore(p).save(ExperimentHistory())
    result = cli("history-summary", "--history-path", p)
    assert result.returncode == 0


def test_summary_empty_history_prints_no_strategies(tmp_path):
    p = tmp_path / "h.json"
    ExperimentHistoryStore(p).save(ExperimentHistory())
    result = cli("history-summary", "--history-path", p)
    assert "No strategies recorded" in result.stdout


# ---------------------------------------------------------------------------
# history-summary — populated history
# ---------------------------------------------------------------------------


def test_summary_populated_exits_zero(tmp_path):
    p = tmp_path / "h.json"
    _populated_history_file(p)
    result = cli("history-summary", "--history-path", p)
    assert result.returncode == 0


def test_summary_shows_total_strategies(tmp_path):
    p = tmp_path / "h.json"
    _populated_history_file(p)
    result = cli("history-summary", "--history-path", p)
    assert "Total strategies:  2" in result.stdout


def test_summary_shows_total_edges(tmp_path):
    p = tmp_path / "h.json"
    _populated_history_file(p)
    result = cli("history-summary", "--history-path", p)
    assert "Total edges:       1" in result.stdout


def test_summary_shows_root_count(tmp_path):
    p = tmp_path / "h.json"
    _populated_history_file(p)
    result = cli("history-summary", "--history-path", p)
    assert "Root strategies:   1" in result.stdout


def test_summary_shows_latest_strategy_label(tmp_path):
    p = tmp_path / "h.json"
    _populated_history_file(p)
    result = cli("history-summary", "--history-path", p)
    assert "Latest strategy:" in result.stdout


def test_summary_shows_latest_score_label(tmp_path):
    p = tmp_path / "h.json"
    _populated_history_file(p)
    result = cli("history-summary", "--history-path", p)
    assert "Latest score:" in result.stdout


def test_summary_shows_best_score_label(tmp_path):
    p = tmp_path / "h.json"
    _populated_history_file(p)
    result = cli("history-summary", "--history-path", p)
    assert "Best score:" in result.stdout


# ---------------------------------------------------------------------------
# history-summary — corrupted file
# ---------------------------------------------------------------------------


def test_summary_corrupted_file_exits_one(tmp_path):
    p = tmp_path / "h.json"
    p.write_text("{ not valid json !!", encoding="utf-8")
    result = cli("history-summary", "--history-path", p)
    assert result.returncode == 1


def test_summary_corrupted_file_prints_error_to_stderr(tmp_path):
    p = tmp_path / "h.json"
    p.write_text("{ not valid json !!", encoding="utf-8")
    result = cli("history-summary", "--history-path", p)
    assert "Error" in result.stderr


# ---------------------------------------------------------------------------
# history-lineage — valid strategy
# ---------------------------------------------------------------------------


def test_lineage_valid_exits_zero(tmp_path):
    p = tmp_path / "h.json"
    _, child_id = _populated_history_file(p)
    result = cli("history-lineage", child_id, "--history-path", p)
    assert result.returncode == 0


def test_lineage_valid_prints_lineage_header(tmp_path):
    p = tmp_path / "h.json"
    _, child_id = _populated_history_file(p)
    result = cli("history-lineage", child_id, "--history-path", p)
    assert "Lineage" in result.stdout


def test_lineage_shows_two_node_lines(tmp_path):
    p = tmp_path / "h.json"
    _, child_id = _populated_history_file(p)
    result = cli("history-lineage", child_id, "--history-path", p)
    node_lines = [ln for ln in result.stdout.splitlines() if "[root]" in ln or "→" in ln]
    assert len(node_lines) == 2


def test_lineage_shows_root_label(tmp_path):
    p = tmp_path / "h.json"
    _, child_id = _populated_history_file(p)
    result = cli("history-lineage", child_id, "--history-path", p)
    assert "[root]" in result.stdout


def test_lineage_shows_pass_or_fail(tmp_path):
    p = tmp_path / "h.json"
    _, child_id = _populated_history_file(p)
    result = cli("history-lineage", child_id, "--history-path", p)
    assert "PASS" in result.stdout or "FAIL" in result.stdout


def test_lineage_shows_applied_keyword(tmp_path):
    p = tmp_path / "h.json"
    _, child_id = _populated_history_file(p)
    result = cli("history-lineage", child_id, "--history-path", p)
    assert "applied" in result.stdout


def test_lineage_shows_skipped_keyword(tmp_path):
    p = tmp_path / "h.json"
    _, child_id = _populated_history_file(p)
    result = cli("history-lineage", child_id, "--history-path", p)
    assert "skipped" in result.stdout


def test_lineage_root_strategy_exits_zero(tmp_path):
    p = tmp_path / "h.json"
    history = ExperimentHistory()
    spec = _make_spec()
    history.add_root(spec)
    ExperimentHistoryStore(p).save(history)
    result = cli("history-lineage", spec.id, "--history-path", p)
    assert result.returncode == 0


def test_lineage_root_only_has_one_node_line(tmp_path):
    p = tmp_path / "h.json"
    history = ExperimentHistory()
    spec = _make_spec()
    history.add_root(spec)
    ExperimentHistoryStore(p).save(history)
    result = cli("history-lineage", spec.id, "--history-path", p)
    node_lines = [ln for ln in result.stdout.splitlines() if "[root]" in ln or "→" in ln]
    assert len(node_lines) == 1


# ---------------------------------------------------------------------------
# history-lineage — missing / unknown strategy
# ---------------------------------------------------------------------------


def test_lineage_unknown_strategy_exits_one(tmp_path):
    p = tmp_path / "h.json"
    _populated_history_file(p)
    result = cli(
        "history-lineage", "00000000-0000-0000-0000-000000000000", "--history-path", p
    )
    assert result.returncode == 1


def test_lineage_unknown_strategy_prints_error_to_stderr(tmp_path):
    p = tmp_path / "h.json"
    _populated_history_file(p)
    result = cli(
        "history-lineage", "00000000-0000-0000-0000-000000000000", "--history-path", p
    )
    assert "Error" in result.stderr


def test_lineage_missing_file_unknown_id_exits_one(tmp_path):
    p = tmp_path / "no_history.json"
    result = cli(
        "history-lineage", "00000000-0000-0000-0000-000000000000", "--history-path", p
    )
    assert result.returncode == 1


def test_lineage_missing_file_unknown_id_prints_error_to_stderr(tmp_path):
    p = tmp_path / "no_history.json"
    result = cli(
        "history-lineage", "00000000-0000-0000-0000-000000000000", "--history-path", p
    )
    assert "Error" in result.stderr


# ---------------------------------------------------------------------------
# history-lineage — corrupted file
# ---------------------------------------------------------------------------


def test_lineage_corrupted_file_exits_one(tmp_path):
    p = tmp_path / "h.json"
    p.write_text("{ not valid json !!", encoding="utf-8")
    result = cli("history-lineage", "any-id", "--history-path", p)
    assert result.returncode == 1


def test_lineage_corrupted_file_prints_error_to_stderr(tmp_path):
    p = tmp_path / "h.json"
    p.write_text("{ not valid json !!", encoding="utf-8")
    result = cli("history-lineage", "any-id", "--history-path", p)
    assert "Error" in result.stderr
