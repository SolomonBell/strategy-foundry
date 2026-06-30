"""Tests for ResearchDemoRunner and the research-demo CLI command.

All cmd_research_demo tests call the function directly (not via subprocess).
For full-pipeline integration tests, the MockLLMProvider is used — no API key
or network required.  For failure-path tests, _build_research_demo_runner is
monkeypatched to inject a controlled fake.

Sections:
    A. ResearchDemoRunner unit tests (fakes only)
    B. Parser / subcommand registration
    C. Full integration — mock provider, exits 0, output assertions
    D. Failure paths and error handling
"""

from __future__ import annotations

import argparse
from pathlib import Path

from src.cli import cmd_research_demo

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _make_args(**overrides) -> argparse.Namespace:
    """Build a minimal Namespace matching the research-demo parser defaults."""
    defaults = dict(
        hypothesis="Find a robust multi-factor strategy for SPY",
        universe=["SPY"],
        provider="mock",
        model="claude-sonnet-4-5",
        start_date=None,
        end_date=None,
        store_dir="/tmp/foundry_test_research_demo",
        backtest_mode="simulated",
        workspace_dir="lean-workspace",
        benchmark_symbol=None,
        benchmark_return=None,
    )
    defaults.update(overrides)
    return argparse.Namespace(**defaults)


def _make_fake_pipeline_run(valid: bool = True):
    """Return a minimal ResearchPipelineRun for testing."""
    from src.llm.contracts import StrategyGenerationInput
    from src.research_pipeline.research_pipeline_run import ResearchPipelineRun
    from src.research_pipeline.research_pipeline_service import ResearchPipelineResult

    inp = StrategyGenerationInput(hypothesis="test hypothesis", universe=["SPY"])
    errors = [] if valid else ["pipeline stage failed: fake error"]
    result = ResearchPipelineResult(
        hypothesis=None,
        research_candidate=None,
        strategy_spec=None,
        errors=errors,
    )
    return ResearchPipelineRun.create(input=inp, result=result)


def _make_fake_execution_result(valid: bool = True):
    """Return a minimal ResearchExecutionResult for testing."""
    from src.research_pipeline.research_execution_service import ResearchExecutionResult

    pipeline_run = _make_fake_pipeline_run(valid=valid)
    errors = [] if valid else ["fake execution error"]
    return ResearchExecutionResult(
        pipeline_run=pipeline_run,
        execution_result=None,
        score_result=None,
        analysis_report=None,
        errors=errors,
    )


# ---------------------------------------------------------------------------
# Section A: ResearchDemoRunner unit tests
# ---------------------------------------------------------------------------


class _FakeExecutionService:
    """Records execute() calls and returns a fixed result."""

    def __init__(self, result):
        self._result = result
        self.calls: list = []

    def execute(self, inp, metadata=None):
        self.calls.append((inp, metadata))
        return self._result


class _FakeStore:
    """Records save() calls and returns a fake path."""

    def __init__(self):
        self.saved: list = []

    def save(self, result):
        self.saved.append(result)
        return Path("/fake") / f"{result.id}.json"


class TestResearchDemoRunnerUnit:
    def test_run_calls_execution_service(self):
        from src.research_pipeline.research_demo_runner import ResearchDemoRunner

        expected = _make_fake_execution_result()
        svc = _FakeExecutionService(expected)
        store = _FakeStore()
        runner = ResearchDemoRunner(execution_service=svc, store=store)

        runner.run("momentum hypothesis", ["SPY"])

        assert len(svc.calls) == 1

    def test_run_returns_execution_result(self):
        from src.research_pipeline.research_execution_service import ResearchExecutionResult
        from src.research_pipeline.research_demo_runner import ResearchDemoRunner

        expected = _make_fake_execution_result()
        svc = _FakeExecutionService(expected)
        store = _FakeStore()
        runner = ResearchDemoRunner(execution_service=svc, store=store)

        result = runner.run("test", ["SPY"])

        assert isinstance(result, ResearchExecutionResult)
        assert result is expected

    def test_run_persists_result_to_store(self):
        from src.research_pipeline.research_demo_runner import ResearchDemoRunner

        expected = _make_fake_execution_result()
        svc = _FakeExecutionService(expected)
        store = _FakeStore()
        runner = ResearchDemoRunner(execution_service=svc, store=store)

        runner.run("test", ["SPY"])

        assert len(store.saved) == 1
        assert store.saved[0] is expected

    def test_run_failure_result_still_persisted(self):
        from src.research_pipeline.research_demo_runner import ResearchDemoRunner

        failure = _make_fake_execution_result(valid=False)
        svc = _FakeExecutionService(failure)
        store = _FakeStore()
        runner = ResearchDemoRunner(execution_service=svc, store=store)

        runner.run("test", ["SPY"])

        assert len(store.saved) == 1

    def test_run_passes_hypothesis_to_service(self):
        from src.research_pipeline.research_demo_runner import ResearchDemoRunner

        svc = _FakeExecutionService(_make_fake_execution_result())
        runner = ResearchDemoRunner(execution_service=svc, store=_FakeStore())

        runner.run("momentum predicts returns", ["SPY"])

        called_inp, _ = svc.calls[0]
        assert called_inp.hypothesis == "momentum predicts returns"

    def test_run_passes_universe_to_service(self):
        from src.research_pipeline.research_demo_runner import ResearchDemoRunner

        svc = _FakeExecutionService(_make_fake_execution_result())
        runner = ResearchDemoRunner(execution_service=svc, store=_FakeStore())

        runner.run("test", ["SPY", "QQQ"])

        called_inp, _ = svc.calls[0]
        assert list(called_inp.universe) == ["SPY", "QQQ"]

    def test_run_passes_metadata_to_service(self):
        from src.research_pipeline.research_demo_runner import ResearchDemoRunner

        svc = _FakeExecutionService(_make_fake_execution_result())
        runner = ResearchDemoRunner(execution_service=svc, store=_FakeStore())

        runner.run("test", ["SPY"], metadata={"start_date": "2020-01-01"})

        _, called_meta = svc.calls[0]
        assert called_meta == {"start_date": "2020-01-01"}

    def test_run_without_metadata_passes_none(self):
        from src.research_pipeline.research_demo_runner import ResearchDemoRunner

        svc = _FakeExecutionService(_make_fake_execution_result())
        runner = ResearchDemoRunner(execution_service=svc, store=_FakeStore())

        runner.run("test", ["SPY"])

        _, called_meta = svc.calls[0]
        assert called_meta is None


# ---------------------------------------------------------------------------
# Section B: Parser / subcommand registration
# ---------------------------------------------------------------------------


class TestResearchDemoParser:
    def _parse(self, *extra):
        from src.cli import build_parser

        return build_parser().parse_args(
            ["research-demo", "My hypothesis"] + list(extra)
        )

    def test_research_demo_subcommand_registered(self):
        from src.cli import build_parser

        parser = build_parser()
        args = parser.parse_args(["research-demo", "test hypothesis"])
        assert args.command == "research-demo"

    def test_hypothesis_is_positional_argument(self):
        args = self._parse()
        assert args.hypothesis == "My hypothesis"

    def test_default_provider_is_mock(self):
        args = self._parse()
        assert args.provider == "mock"

    def test_default_universe_is_spy(self):
        args = self._parse()
        assert args.universe == ["SPY"]

    def test_default_store_dir(self):
        args = self._parse()
        assert args.store_dir == "data/research_execution_results"

    def test_default_backtest_mode_is_simulated(self):
        args = self._parse()
        assert args.backtest_mode == "simulated"

    def test_accepts_start_date(self):
        args = self._parse("--start-date", "2020-01-01")
        assert args.start_date == "2020-01-01"

    def test_accepts_end_date(self):
        args = self._parse("--end-date", "2024-12-31")
        assert args.end_date == "2024-12-31"

    def test_accepts_universe_symbols(self):
        args = self._parse("--universe", "SPY", "QQQ")
        assert args.universe == ["SPY", "QQQ"]

    def test_accepts_claude_provider(self):
        args = self._parse("--provider", "claude")
        assert args.provider == "claude"


# ---------------------------------------------------------------------------
# Section C: Full integration — mock provider (no monkeypatching)
# ---------------------------------------------------------------------------


class TestResearchDemoMockIntegration:
    """Integration tests that run the full pipeline with MockLLMProvider.

    No network calls.  No API key required.  MockLLMProvider returns canned
    responses for both hypothesis_generation and research_candidate_generation.
    The simulated backtest runner returns synthetic metrics deterministically.
    """

    def test_mock_provider_exits_zero(self, tmp_path):
        rc = cmd_research_demo(_make_args(store_dir=str(tmp_path / "store")))
        assert rc == 0

    def test_output_includes_run_id(self, tmp_path, capsys):
        cmd_research_demo(_make_args(store_dir=str(tmp_path / "store")))
        out, _ = capsys.readouterr()
        assert "Run ID:" in out

    def test_output_includes_strategy_name(self, tmp_path, capsys):
        cmd_research_demo(_make_args(store_dir=str(tmp_path / "store")))
        out, _ = capsys.readouterr()
        assert "mock-momentum-rsi-atr-v1" in out

    def test_output_includes_factors(self, tmp_path, capsys):
        cmd_research_demo(_make_args(store_dir=str(tmp_path / "store")))
        out, _ = capsys.readouterr()
        # The mock RC has momentum, rsi, atr factors
        assert "momentum" in out
        assert "rsi" in out or "Factors" in out

    def test_output_includes_backtest_status(self, tmp_path, capsys):
        cmd_research_demo(_make_args(store_dir=str(tmp_path / "store")))
        out, _ = capsys.readouterr()
        assert "Backtest:" in out
        assert "COMPLETED" in out

    def test_output_includes_score(self, tmp_path, capsys):
        cmd_research_demo(_make_args(store_dir=str(tmp_path / "store")))
        out, _ = capsys.readouterr()
        assert "Score:" in out

    def test_output_includes_pass_or_fail(self, tmp_path, capsys):
        cmd_research_demo(_make_args(store_dir=str(tmp_path / "store")))
        out, _ = capsys.readouterr()
        assert "PASS" in out or "FAIL" in out

    def test_output_includes_sharpe(self, tmp_path, capsys):
        cmd_research_demo(_make_args(store_dir=str(tmp_path / "store")))
        out, _ = capsys.readouterr()
        assert "Sharpe:" in out

    def test_output_includes_saved_path(self, tmp_path, capsys):
        cmd_research_demo(_make_args(store_dir=str(tmp_path / "store")))
        out, _ = capsys.readouterr()
        assert "Saved:" in out

    def test_result_file_saved_to_store_dir(self, tmp_path):
        store_dir = tmp_path / "store"
        cmd_research_demo(_make_args(store_dir=str(store_dir)))
        json_files = list(store_dir.glob("*.json"))
        assert len(json_files) >= 1

    def test_custom_store_dir_honored(self, tmp_path):
        custom_dir = tmp_path / "custom_results"
        cmd_research_demo(_make_args(store_dir=str(custom_dir)))
        assert custom_dir.exists()
        json_files = list(custom_dir.glob("*.json"))
        assert len(json_files) >= 1

    def test_no_api_key_required_with_mock(self, tmp_path):
        import os

        backup = os.environ.pop("ANTHROPIC_API_KEY", None)
        try:
            rc = cmd_research_demo(_make_args(store_dir=str(tmp_path / "store")))
            assert rc == 0
        finally:
            if backup is not None:
                os.environ["ANTHROPIC_API_KEY"] = backup

    def test_output_includes_provider_label(self, tmp_path, capsys):
        cmd_research_demo(_make_args(store_dir=str(tmp_path / "store")))
        out, _ = capsys.readouterr()
        assert "mock" in out

    def test_output_has_research_demo_header(self, tmp_path, capsys):
        cmd_research_demo(_make_args(store_dir=str(tmp_path / "store")))
        out, _ = capsys.readouterr()
        assert "Research Demo" in out

    def test_result_file_is_valid_json(self, tmp_path):
        import json

        store_dir = tmp_path / "store"
        cmd_research_demo(_make_args(store_dir=str(store_dir)))
        json_file = next(store_dir.glob("*.json"))
        data = json.loads(json_file.read_text())
        assert "id" in data
        assert "pipeline_run" in data

    def test_result_file_deserializes_as_execution_result(self, tmp_path):
        import json

        from src.research_pipeline.research_execution_service import ResearchExecutionResult

        store_dir = tmp_path / "store"
        cmd_research_demo(_make_args(store_dir=str(store_dir)))
        json_file = next(store_dir.glob("*.json"))
        data = json.loads(json_file.read_text())
        result = ResearchExecutionResult.from_dict(data)
        assert result.valid


# ---------------------------------------------------------------------------
# Section D: Failure paths and error handling
# ---------------------------------------------------------------------------


class _FakeFailingRunner:
    """A ResearchDemoRunner stand-in that always returns a failure result."""

    def __init__(self, store_dir: str):
        self._store_dir = store_dir

    def run(self, hypothesis, universe, metadata=None):
        return _make_fake_execution_result(valid=False)


class TestResearchDemoFailurePaths:
    def test_failure_exits_nonzero(self, tmp_path, monkeypatch):
        from src.research_pipeline.research_demo_runner import ResearchDemoRunner

        failure = _make_fake_execution_result(valid=False)
        store = _FakeStore()
        fake_runner = ResearchDemoRunner(
            execution_service=_FakeExecutionService(failure),
            store=store,
        )
        monkeypatch.setattr("src.cli._build_research_demo_runner", lambda _: fake_runner)

        rc = cmd_research_demo(_make_args(store_dir=str(tmp_path / "store")))
        assert rc != 0

    def test_failure_prints_errors(self, tmp_path, monkeypatch, capsys):
        from src.research_pipeline.research_demo_runner import ResearchDemoRunner

        failure = _make_fake_execution_result(valid=False)
        store = _FakeStore()
        fake_runner = ResearchDemoRunner(
            execution_service=_FakeExecutionService(failure),
            store=store,
        )
        monkeypatch.setattr("src.cli._build_research_demo_runner", lambda _: fake_runner)

        cmd_research_demo(_make_args(store_dir=str(tmp_path / "store")))
        _, err = capsys.readouterr()
        assert "error" in err.lower() or "fake execution error" in err.lower()

    def test_empty_universe_exits_nonzero(self, tmp_path):
        rc = cmd_research_demo(_make_args(universe=[], store_dir=str(tmp_path / "store")))
        assert rc == 1

    def test_empty_universe_prints_error(self, tmp_path, capsys):
        cmd_research_demo(_make_args(universe=[], store_dir=str(tmp_path / "store")))
        _, err = capsys.readouterr()
        assert "universe" in err.lower()

    def test_no_duplicate_orchestration_in_cli(self):
        """cmd_research_demo delegates to ResearchDemoRunner, not inlining the pipeline."""
        import inspect

        from src.cli import cmd_research_demo as _cmd

        source = inspect.getsource(_cmd)
        # The function should call runner.run(), not execute() directly
        assert "runner.run(" in source
        assert "_execution_service.execute(" not in source
