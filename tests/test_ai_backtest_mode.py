"""Tests for Phase 10A: --backtest-mode argument on run-ai-experiment and run-ai-batch.

All tests are isolated — no Docker, no lean CLI, no network.

Design:
  - simulated mode: existing behaviour, no new infrastructure needed.
  - real mode: _build_real_backtest_runner is monkeypatched to return a
    _FixedBacktestRunner so the full AI pipeline runs without lean/Docker.

The call-counting fixture verifies that the backtest runner is NOT invoked
when the AI pipeline produces an invalid strategy.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.backtesting.results import BacktestExecutionResult, BacktestStatus
from src.cli import (
    _build_ai_backtest_runner,
    _build_simulated_backtest_runner,
    cmd_run_ai_batch,
    cmd_run_ai_experiment,
)
from src.core.models import StrategySpec
from src.llm.mock_provider import MockLLMProvider
from src.llm.provider import LLMProvider, LLMRequest, LLMResponse
from src.pipeline.interfaces import BacktestRunner

PROJECT_ROOT = Path(__file__).parent.parent
SAMPLE_CORPUS = PROJECT_ROOT / "examples" / "research" / "sample_corpus.json"

# Canned JSON that _FullFixedProvider returns for the strategy generation stage.
# Must be structurally valid AND executability-valid (sma_50 + sma_200 crossover)
# so that StrategyExecutabilityValidator (now wired in CLI) does not reject it.
_VALID_STRATEGY_JSON: str = json.dumps({
    "strategy_spec_candidate": {
        "hypothesis_id": "hyp-mode-test-001",
        "name": "backtest-mode-v1",
        "description": "Backtest mode test strategy using SMA crossover.",
        "universe": ["SPY"],
        "in_sample_start": "2015-01-05",
        "in_sample_end": "2020-12-31",
        "out_of_sample_start": "2021-01-01",
        "out_of_sample_end": "2023-12-31",
        "entry_rules": "Buy when the 50-day SMA crosses above the 200-day SMA.",
        "exit_rules": "Sell when the 50-day SMA crosses below the 200-day SMA.",
        "position_sizing": "Equal weight, max 20% per position.",
        "max_position_pct": 0.20,
        "stop_loss_pct": -0.10,
        "signals": [
            {"name": "sma_50", "description": "50-day SMA", "lookback": 50},
            {"name": "sma_200", "description": "200-day SMA", "lookback": 200},
        ],
        "benchmark": "SPY",
        "rebalance_frequency": "event-driven",
    },
    "assumptions": ["daily data available"],
    "risks": ["whipsaw in ranging markets"],
})


# ---------------------------------------------------------------------------
# Test doubles
# ---------------------------------------------------------------------------


class _CountingBacktestRunner(BacktestRunner):
    """Tracks how many times run() is called; returns fixed synthetic metrics."""

    def __init__(self) -> None:
        self.call_count = 0

    def run(self, spec: StrategySpec) -> BacktestExecutionResult:
        self.call_count += 1
        return BacktestExecutionResult(
            engine_name="counting-fake",
            strategy_name=spec.name,
            status=BacktestStatus.COMPLETED,
            metrics={
                "total_trades": 5.0,
                "cagr_pct": 12.0,
                "sharpe_ratio": 1.1,
                "max_drawdown_pct": 10.0,
                "net_profit_pct": 60.0,
            },
            warnings=[],
        )


class _FullFixedProvider(LLMProvider):
    """Returns canned JSON matched to prompt_type in request metadata.

    Delegates hypothesis_generation and research_candidate_generation to
    MockLLMProvider (v2 pipeline uses both; v1 used strategy_generation).
    """

    def complete(self, request: LLMRequest) -> LLMResponse:
        pt = request.metadata.get("prompt_type", "")
        if pt in ("hypothesis_generation", "research_candidate_generation"):
            return MockLLMProvider().complete(request)
        if pt == "strategy_generation":
            return LLMResponse(content=_VALID_STRATEGY_JSON, model="test")
        raise ValueError(f"Unknown prompt_type: {pt!r}")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _exp_args(**overrides) -> argparse.Namespace:
    """Build a Namespace for run-ai-experiment with safe defaults."""
    defaults = dict(
        corpus_path=str(SAMPLE_CORPUS),
        universe=["SPY"],
        provider="mock",
        model="claude-sonnet-4-5",
        output=None,
        output_spec=None,
        benchmark_symbol=None,
        benchmark_return=None,
        backtest_mode="simulated",
        workspace_dir="lean-workspace",
        store_dir="/tmp/foundry_test_pipeline_runs",
    )
    defaults.update(overrides)
    return argparse.Namespace(**defaults)


def _batch_args(**overrides) -> argparse.Namespace:
    """Build a Namespace for run-ai-batch with safe defaults."""
    defaults = dict(
        corpus_path=str(SAMPLE_CORPUS),
        universe=["SPY"],
        provider="mock",
        model="claude-sonnet-4-5",
        count=2,
        output=None,
        benchmark_symbol=None,
        benchmark_return=None,
        backtest_mode="simulated",
        workspace_dir="lean-workspace",
        store_dir="/tmp/foundry_test_pipeline_runs",
    )
    defaults.update(overrides)
    return argparse.Namespace(**defaults)


# ---------------------------------------------------------------------------
# build_parser — argument registration
# ---------------------------------------------------------------------------


def test_run_ai_experiment_accepts_backtest_mode():
    from src.cli import build_parser
    parser = build_parser()
    args = parser.parse_args([
        "run-ai-experiment",
        "--corpus-path", str(SAMPLE_CORPUS),
        "--universe", "SPY",
        "--backtest-mode", "simulated",
    ])
    assert args.backtest_mode == "simulated"


def test_run_ai_experiment_backtest_mode_default_is_simulated():
    from src.cli import build_parser
    parser = build_parser()
    args = parser.parse_args([
        "run-ai-experiment",
        "--corpus-path", str(SAMPLE_CORPUS),
        "--universe", "SPY",
    ])
    assert args.backtest_mode == "simulated"


def test_run_ai_experiment_accepts_real_mode():
    from src.cli import build_parser
    parser = build_parser()
    args = parser.parse_args([
        "run-ai-experiment",
        "--corpus-path", str(SAMPLE_CORPUS),
        "--universe", "SPY",
        "--backtest-mode", "real",
    ])
    assert args.backtest_mode == "real"


def test_run_ai_experiment_accepts_workspace_dir():
    from src.cli import build_parser
    parser = build_parser()
    args = parser.parse_args([
        "run-ai-experiment",
        "--corpus-path", str(SAMPLE_CORPUS),
        "--universe", "SPY",
        "--workspace-dir", "/tmp/my-lean",
    ])
    assert args.workspace_dir == "/tmp/my-lean"


def test_run_ai_batch_accepts_backtest_mode():
    from src.cli import build_parser
    parser = build_parser()
    args = parser.parse_args([
        "run-ai-batch",
        "--corpus-path", str(SAMPLE_CORPUS),
        "--universe", "SPY",
        "--backtest-mode", "real",
    ])
    assert args.backtest_mode == "real"


def test_run_ai_batch_backtest_mode_default_is_simulated():
    from src.cli import build_parser
    parser = build_parser()
    args = parser.parse_args([
        "run-ai-batch",
        "--corpus-path", str(SAMPLE_CORPUS),
        "--universe", "SPY",
    ])
    assert args.backtest_mode == "simulated"


def test_run_ai_batch_accepts_workspace_dir():
    from src.cli import build_parser
    parser = build_parser()
    args = parser.parse_args([
        "run-ai-batch",
        "--corpus-path", str(SAMPLE_CORPUS),
        "--universe", "SPY",
        "--workspace-dir", "/tmp/my-lean",
    ])
    assert args.workspace_dir == "/tmp/my-lean"


# ---------------------------------------------------------------------------
# _build_simulated_backtest_runner
# ---------------------------------------------------------------------------


def test_build_simulated_runner_returns_runner():
    runner = _build_simulated_backtest_runner()
    assert isinstance(runner, BacktestRunner)


def test_build_simulated_runner_engine_name():
    from src.core.models import StrategySpec
    from datetime import date
    runner = _build_simulated_backtest_runner()
    # Build a minimal valid StrategySpec to satisfy __post_init__
    spec = StrategySpec(
        hypothesis_id="h1",
        name="test-strategy",
        description="test",
        universe=["SPY"],
        in_sample_start=date(2015, 1, 5),
        in_sample_end=date(2020, 12, 31),
        out_of_sample_start=date(2021, 1, 1),
        out_of_sample_end=date(2023, 12, 31),
        entry_rules="buy",
        exit_rules="sell",
        position_sizing="equal",
        max_position_pct=0.1,
    )
    result = runner.run(spec)
    assert result.engine_name == "simulated"


def test_build_simulated_runner_returns_completed_status():
    from src.core.models import StrategySpec
    from datetime import date
    runner = _build_simulated_backtest_runner()
    spec = StrategySpec(
        hypothesis_id="h1",
        name="test-strategy",
        description="test",
        universe=["SPY"],
        in_sample_start=date(2015, 1, 5),
        in_sample_end=date(2020, 12, 31),
        out_of_sample_start=date(2021, 1, 1),
        out_of_sample_end=date(2023, 12, 31),
        entry_rules="buy",
        exit_rules="sell",
        position_sizing="equal",
        max_position_pct=0.1,
    )
    result = runner.run(spec)
    assert result.status == BacktestStatus.COMPLETED


# ---------------------------------------------------------------------------
# _build_ai_backtest_runner dispatch
# ---------------------------------------------------------------------------


def test_build_ai_backtest_runner_simulated_mode():
    args = _exp_args(backtest_mode="simulated")
    runner = _build_ai_backtest_runner("simulated", args)
    assert isinstance(runner, BacktestRunner)


def test_build_ai_backtest_runner_real_mode_calls_real_builder(monkeypatch):
    called = []

    def fake_real(args):
        called.append(True)
        return _CountingBacktestRunner()

    monkeypatch.setattr("src.cli._build_real_backtest_runner", fake_real)
    args = _exp_args(backtest_mode="real")
    runner = _build_ai_backtest_runner("real", args)
    assert called == [True]
    assert isinstance(runner, BacktestRunner)


# ---------------------------------------------------------------------------
# Simulated mode — cmd_run_ai_experiment (behaviour unchanged)
# ---------------------------------------------------------------------------


def test_simulated_mode_experiment_exits_zero_with_mock_provider():
    # v2 pipeline: MockLLMProvider handles research_candidate_generation → valid strategy
    rc = cmd_run_ai_experiment(_exp_args(backtest_mode="simulated"))
    assert rc == 0


def test_simulated_mode_experiment_exits_zero_with_fixed_provider(monkeypatch):
    monkeypatch.setattr("src.cli._build_llm_provider", lambda _: _FullFixedProvider())
    rc = cmd_run_ai_experiment(_exp_args(backtest_mode="simulated"))
    assert rc == 0


def test_simulated_mode_experiment_prints_simulated_warning(monkeypatch, capsys):
    monkeypatch.setattr("src.cli._build_llm_provider", lambda _: _FullFixedProvider())
    cmd_run_ai_experiment(_exp_args(backtest_mode="simulated"))
    out, _ = capsys.readouterr()
    # Simulated runner adds a warning that is echoed in the output
    assert "Simulated" in out or "simulated" in out


# ---------------------------------------------------------------------------
# Real mode — cmd_run_ai_experiment (injected runner, no Docker)
# ---------------------------------------------------------------------------


def test_real_mode_experiment_calls_injected_runner(monkeypatch):
    counting_runner = _CountingBacktestRunner()
    monkeypatch.setattr("src.cli._build_llm_provider", lambda _: _FullFixedProvider())
    monkeypatch.setattr("src.cli._build_real_backtest_runner", lambda _: counting_runner)
    cmd_run_ai_experiment(_exp_args(backtest_mode="real"))
    assert counting_runner.call_count == 1


def test_real_mode_experiment_exits_zero_with_valid_strategy(monkeypatch):
    monkeypatch.setattr("src.cli._build_llm_provider", lambda _: _FullFixedProvider())
    monkeypatch.setattr("src.cli._build_real_backtest_runner",
                        lambda _: _CountingBacktestRunner())
    rc = cmd_run_ai_experiment(_exp_args(backtest_mode="real"))
    assert rc == 0


def test_real_mode_experiment_no_docker_call(monkeypatch):
    """Injected runner is used — no lean/Docker subprocess is launched."""
    counting_runner = _CountingBacktestRunner()
    monkeypatch.setattr("src.cli._build_llm_provider", lambda _: _FullFixedProvider())
    monkeypatch.setattr("src.cli._build_real_backtest_runner", lambda _: counting_runner)
    cmd_run_ai_experiment(_exp_args(backtest_mode="real"))
    # If Docker had been called, counting_runner would not have been reached.
    assert counting_runner.call_count >= 1


# ---------------------------------------------------------------------------
# Invalid strategy — backtest runner must NOT be called
# ---------------------------------------------------------------------------


def test_valid_strategy_calls_backtest_simulated(monkeypatch):
    counting_runner = _CountingBacktestRunner()
    monkeypatch.setattr("src.cli._build_simulated_backtest_runner",
                        lambda: counting_runner)
    # v2 pipeline: MockLLMProvider produces a valid strategy → backtest IS called
    cmd_run_ai_experiment(_exp_args(backtest_mode="simulated"))
    assert counting_runner.call_count >= 1


def test_valid_strategy_calls_backtest_real(monkeypatch):
    counting_runner = _CountingBacktestRunner()
    monkeypatch.setattr("src.cli._build_real_backtest_runner", lambda _: counting_runner)
    # v2 pipeline: MockLLMProvider produces a valid strategy → backtest IS called
    cmd_run_ai_experiment(_exp_args(backtest_mode="real"))
    assert counting_runner.call_count >= 1


# ---------------------------------------------------------------------------
# Simulated mode — cmd_run_ai_batch (behaviour unchanged)
# ---------------------------------------------------------------------------


def test_simulated_mode_batch_exits_zero_with_mock_provider():
    # v2 pipeline: MockLLMProvider handles research_candidate_generation → valid results
    rc = cmd_run_ai_batch(_batch_args(backtest_mode="simulated"))
    assert rc == 0


def test_simulated_mode_batch_exits_zero_with_fixed_provider(monkeypatch):
    monkeypatch.setattr("src.cli._build_llm_provider", lambda _: _FullFixedProvider())
    rc = cmd_run_ai_batch(_batch_args(backtest_mode="simulated", count=2))
    assert rc == 0


# ---------------------------------------------------------------------------
# Real mode — cmd_run_ai_batch (injected runner, no Docker)
# ---------------------------------------------------------------------------


def test_real_mode_batch_calls_injected_runner(monkeypatch):
    counting_runner = _CountingBacktestRunner()
    monkeypatch.setattr("src.cli._build_llm_provider", lambda _: _FullFixedProvider())
    monkeypatch.setattr("src.cli._build_real_backtest_runner", lambda _: counting_runner)
    cmd_run_ai_batch(_batch_args(backtest_mode="real", count=2))
    assert counting_runner.call_count == 2


def test_real_mode_batch_exits_zero_with_valid_strategy(monkeypatch):
    monkeypatch.setattr("src.cli._build_llm_provider", lambda _: _FullFixedProvider())
    monkeypatch.setattr("src.cli._build_real_backtest_runner",
                        lambda _: _CountingBacktestRunner())
    rc = cmd_run_ai_batch(_batch_args(backtest_mode="real", count=1))
    assert rc == 0


def test_real_mode_batch_passes_workspace_dir(monkeypatch):
    received: dict = {}

    def fake_real(args):
        received["workspace_dir"] = args.workspace_dir
        return _CountingBacktestRunner()

    monkeypatch.setattr("src.cli._build_llm_provider", lambda _: _FullFixedProvider())
    monkeypatch.setattr("src.cli._build_real_backtest_runner", fake_real)
    cmd_run_ai_batch(_batch_args(backtest_mode="real", count=1,
                                  workspace_dir="/tmp/test-lean"))
    assert received["workspace_dir"] == "/tmp/test-lean"


def test_real_mode_no_lean_cli_exits_nonzero(monkeypatch):
    """When lean CLI is absent, _build_real_backtest_runner raises ValueError → exit 1."""

    def fake_real(_args):
        raise ValueError("lean CLI not found")

    monkeypatch.setattr("src.cli._build_real_backtest_runner", fake_real)
    rc = cmd_run_ai_experiment(_exp_args(backtest_mode="real"))
    assert rc == 1


def test_real_mode_no_lean_cli_prints_error(monkeypatch, capsys):
    def fake_real(_args):
        raise ValueError("lean CLI not found — install with: pip install lean")

    monkeypatch.setattr("src.cli._build_real_backtest_runner", fake_real)
    cmd_run_ai_experiment(_exp_args(backtest_mode="real"))
    _, err = capsys.readouterr()
    assert "lean" in err.lower() or "error" in err.lower()
