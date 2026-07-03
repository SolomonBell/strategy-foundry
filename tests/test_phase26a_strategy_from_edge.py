"""Phase 26A — Strategy-from-Edge workflow.

Tests:
  A. Preamble wrapping — build_strategy_from_edge_hypothesis preserves the user's edge.
  B. CLI argument structure — strategy-from-edge subcommand is well-formed.
  C. Command integration — runner receives the preamble-wrapped hypothesis with the
     original edge text preserved, and the command returns the right exit code.
"""

from __future__ import annotations

import argparse

from src.cli import build_parser
from src.llm.prompt_builder import (
    STRATEGY_FROM_EDGE_PREAMBLE,
    build_strategy_from_edge_hypothesis,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_execution_result(valid: bool = True, score: float = 60.0):
    """Return a minimal ResearchExecutionResult for integration tests."""
    from src.backtesting.results import BacktestExecutionResult, BacktestStatus
    from src.llm.contracts import StrategyGenerationInput
    from src.research_pipeline.research_execution_service import ResearchExecutionResult
    from src.research_pipeline.research_pipeline_run import ResearchPipelineRun
    from src.research_pipeline.research_pipeline_service import ResearchPipelineResult
    from src.scoring.score_engine import ScoringResult

    inp = StrategyGenerationInput(hypothesis="test", universe=["SPY"])
    pipeline_result = ResearchPipelineResult(
        hypothesis=None, research_candidate=None, strategy_spec=None
    )
    pipeline_run = ResearchPipelineRun.create(input=inp, result=pipeline_result)

    if not valid:
        return ResearchExecutionResult(
            pipeline_run=pipeline_run,
            execution_result=None,
            score_result=None,
            analysis_report=None,
            errors=["simulated error"],
        )

    bt = BacktestExecutionResult(
        engine_name="simulated",
        strategy_name="test",
        status=BacktestStatus.COMPLETED,
        metrics={
            "sharpe_ratio": 0.8,
            "cagr_pct": 12.5,
            "max_drawdown_pct": 15.0,
            "win_rate_pct": 55.0,
            "total_trades": 30,
        },
    )
    sr = ScoringResult(
        score=score,
        passed=True,
        metric_scores={},
        failure_reasons=[],
        warnings=[],
        strategy_return_pct=12.5,
        benchmark_symbol="SPY",
        benchmark_return_pct=None,
        excess_return_pct=None,
        outperformed_benchmark=None,
    )
    return ResearchExecutionResult(
        pipeline_run=pipeline_run,
        execution_result=bt,
        score_result=sr,
        analysis_report=None,
        errors=[],
    )


class _FakeRunner:
    """Records calls and returns pre-programmed results."""

    def __init__(self, result):
        self._result = result
        self.calls: list[tuple] = []

    def run(self, hypothesis: str, universe: list, metadata=None):
        self.calls.append((hypothesis, universe, metadata))
        return self._result


# ---------------------------------------------------------------------------
# Section A: Preamble wrapping
# ---------------------------------------------------------------------------


class TestPreambleWrapping:
    """build_strategy_from_edge_hypothesis wraps the edge in a preservation directive."""

    def test_wrapped_hypothesis_contains_original_edge(self):
        edge = "Buy SPY when RSI crosses above 30."
        wrapped = build_strategy_from_edge_hypothesis(edge)
        assert edge in wrapped

    def test_preamble_instructs_faithful_implementation(self):
        edge = "Enter long when momentum is positive."
        wrapped = build_strategy_from_edge_hypothesis(edge)
        text = wrapped.lower()
        assert "faithfully" in text or "preserve" in text or "exactly" in text

    def test_preamble_prohibits_signal_substitution(self):
        edge = "Enter when RSI < 30."
        wrapped = build_strategy_from_edge_hypothesis(edge)
        text = wrapped.lower()
        assert "do not" in text or "must not" in text or "not replace" in text

    def test_preamble_mentions_entry_logic_preservation(self):
        edge = "Buy when 20-day return is positive."
        wrapped = build_strategy_from_edge_hypothesis(edge)
        assert "entry" in wrapped.lower()

    def test_preamble_mentions_exit_logic_preservation(self):
        edge = "Sell when momentum turns negative."
        wrapped = build_strategy_from_edge_hypothesis(edge)
        assert "exit" in wrapped.lower()

    def test_edge_text_is_at_end_of_wrapped_hypothesis(self):
        edge = "UNIQUE_SENTINEL_EDGE_TEXT_XYZ"
        wrapped = build_strategy_from_edge_hypothesis(edge)
        assert wrapped.endswith(edge)

    def test_preamble_constant_is_non_empty(self):
        assert len(STRATEGY_FROM_EDGE_PREAMBLE) > 50

    def test_two_different_edges_produce_different_hypotheses(self):
        w1 = build_strategy_from_edge_hypothesis("RSI strategy")
        w2 = build_strategy_from_edge_hypothesis("Momentum strategy")
        assert w1 != w2

    def test_same_edge_produces_deterministic_output(self):
        edge = "Buy when 12-month momentum is positive."
        assert build_strategy_from_edge_hypothesis(edge) == build_strategy_from_edge_hypothesis(edge)


# ---------------------------------------------------------------------------
# Section B: CLI argument structure
# ---------------------------------------------------------------------------


class TestCLIArgStructure:
    """strategy-from-edge subcommand is well-formed in build_parser()."""

    def test_subcommand_exists(self):
        parser = build_parser()
        args = parser.parse_args(["strategy-from-edge", "my edge", "--universe", "SPY"])
        assert args.command == "strategy-from-edge"

    def test_positional_edge_argument(self):
        parser = build_parser()
        args = parser.parse_args(["strategy-from-edge", "Buy SPY when RSI < 30"])
        assert args.edge == "Buy SPY when RSI < 30"

    def test_universe_default_is_spy(self):
        parser = build_parser()
        args = parser.parse_args(["strategy-from-edge", "edge"])
        assert args.universe == ["SPY"]

    def test_provider_default_is_mock(self):
        parser = build_parser()
        args = parser.parse_args(["strategy-from-edge", "edge"])
        assert args.provider == "mock"

    def test_backtest_mode_default_is_simulated(self):
        parser = build_parser()
        args = parser.parse_args(["strategy-from-edge", "edge"])
        assert args.backtest_mode == "simulated"

    def test_store_dir_default_contains_research_execution_results(self):
        parser = build_parser()
        args = parser.parse_args(["strategy-from-edge", "edge"])
        assert "research_execution_results" in args.store_dir

    def test_provider_accepts_claude(self):
        parser = build_parser()
        args = parser.parse_args(["strategy-from-edge", "edge", "--provider", "claude"])
        assert args.provider == "claude"

    def test_backtest_mode_accepts_real(self):
        parser = build_parser()
        args = parser.parse_args(["strategy-from-edge", "edge", "--backtest-mode", "real"])
        assert args.backtest_mode == "real"

    def test_universe_accepts_multiple_symbols(self):
        parser = build_parser()
        args = parser.parse_args([
            "strategy-from-edge", "edge", "--universe", "SPY", "QQQ", "TLT"
        ])
        assert args.universe == ["SPY", "QQQ", "TLT"]

    def test_start_date_and_end_date_args_exist(self):
        parser = build_parser()
        args = parser.parse_args([
            "strategy-from-edge", "edge",
            "--start-date", "2020-01-01",
            "--end-date", "2023-12-31",
        ])
        assert args.start_date == "2020-01-01"
        assert args.end_date == "2023-12-31"


# ---------------------------------------------------------------------------
# Section C: Command integration
# ---------------------------------------------------------------------------


class TestCommandIntegration:
    """cmd_strategy_from_edge passes the preamble-wrapped hypothesis to the runner."""

    def _make_args(
        self,
        edge: str = "Buy SPY when RSI is below 30.",
        universe: list[str] | None = None,
        provider: str = "mock",
        backtest_mode: str = "simulated",
        store_dir: str = "data/research_execution_results",
    ) -> argparse.Namespace:
        return argparse.Namespace(
            command="strategy-from-edge",
            edge=edge,
            universe=universe if universe is not None else ["SPY"],
            provider=provider,
            model="claude-haiku-4-5-20251001",
            backtest_mode=backtest_mode,
            store_dir=store_dir,
            start_date=None,
            end_date=None,
        )

    def test_runner_receives_preamble_wrapped_hypothesis(self, monkeypatch):
        from src.cli import cmd_strategy_from_edge

        fake_runner = _FakeRunner(_make_execution_result(valid=True))
        monkeypatch.setattr("src.cli._build_research_demo_runner", lambda args: fake_runner)

        args = self._make_args(edge="Enter long when 20-day return is positive.")
        cmd_strategy_from_edge(args)

        assert len(fake_runner.calls) == 1
        hypothesis_sent, _, _ = fake_runner.calls[0]
        assert "Enter long when 20-day return is positive." in hypothesis_sent

    def test_hypothesis_includes_preamble_text(self, monkeypatch):
        from src.cli import cmd_strategy_from_edge

        fake_runner = _FakeRunner(_make_execution_result(valid=True))
        monkeypatch.setattr("src.cli._build_research_demo_runner", lambda args: fake_runner)

        args = self._make_args()
        cmd_strategy_from_edge(args)

        hypothesis_sent = fake_runner.calls[0][0]
        preamble_excerpt = STRATEGY_FROM_EDGE_PREAMBLE[:40].lower()
        assert preamble_excerpt in hypothesis_sent.lower()

    def test_runner_receives_correct_universe(self, monkeypatch):
        from src.cli import cmd_strategy_from_edge

        fake_runner = _FakeRunner(_make_execution_result(valid=True))
        monkeypatch.setattr("src.cli._build_research_demo_runner", lambda args: fake_runner)

        args = self._make_args(universe=["SPY", "QQQ"])
        cmd_strategy_from_edge(args)

        _, universe_sent, _ = fake_runner.calls[0]
        assert set(universe_sent) == {"SPY", "QQQ"}

    def test_metadata_contains_workflow_key(self, monkeypatch):
        from src.cli import cmd_strategy_from_edge

        fake_runner = _FakeRunner(_make_execution_result(valid=True))
        monkeypatch.setattr("src.cli._build_research_demo_runner", lambda args: fake_runner)

        args = self._make_args()
        cmd_strategy_from_edge(args)

        _, _, metadata = fake_runner.calls[0]
        assert metadata is not None
        assert metadata.get("workflow") == "strategy-from-edge"

    def test_metadata_contains_original_edge(self, monkeypatch):
        from src.cli import cmd_strategy_from_edge

        edge_text = "Unique edge description for this test."
        fake_runner = _FakeRunner(_make_execution_result(valid=True))
        monkeypatch.setattr("src.cli._build_research_demo_runner", lambda args: fake_runner)

        args = self._make_args(edge=edge_text)
        cmd_strategy_from_edge(args)

        _, _, metadata = fake_runner.calls[0]
        assert metadata.get("original_edge") == edge_text

    def test_valid_result_returns_exit_code_zero(self, monkeypatch):
        from src.cli import cmd_strategy_from_edge

        monkeypatch.setattr(
            "src.cli._build_research_demo_runner",
            lambda args: _FakeRunner(_make_execution_result(valid=True)),
        )
        args = self._make_args()
        assert cmd_strategy_from_edge(args) == 0

    def test_invalid_result_returns_exit_code_one(self, monkeypatch):
        from src.cli import cmd_strategy_from_edge

        monkeypatch.setattr(
            "src.cli._build_research_demo_runner",
            lambda args: _FakeRunner(_make_execution_result(valid=False)),
        )
        args = self._make_args()
        assert cmd_strategy_from_edge(args) == 1
