"""Tests proving run-ai-experiment and run-ai-batch route through ResearchExecutionService (v2).

Tests call cmd_run_ai_experiment and cmd_run_ai_batch directly (not via subprocess)
with a minimal argparse.Namespace and monkeypatched _build_research_execution_service.

No real Claude calls.  No real LEAN/Docker calls.
"""

from __future__ import annotations

import argparse
import json


# ---------------------------------------------------------------------------
# Shared test helpers
# ---------------------------------------------------------------------------


def _minimal_corpus_file(tmp_path) -> str:
    """Write a minimal ResearchCorpus JSON and return its path as a string."""
    corpus = {
        "documents": [
            {
                "id": "doc-wiring-001",
                "title": "Wiring test document",
                "document_type": "academic_paper",
                "source": "manual",
                "content": "SMA crossover strategies exhibit momentum-like behaviour.",
                "symbols": ["SPY"],
                "tags": [],
            }
        ]
    }
    path = tmp_path / "corpus.json"
    path.write_text(json.dumps(corpus))
    return str(path)


def _experiment_args(corpus_path: str, **overrides) -> argparse.Namespace:
    """Build a minimal argparse.Namespace for cmd_run_ai_experiment."""
    defaults = dict(
        corpus_path=corpus_path,
        universe=["SPY"],
        provider="mock",
        model=None,
        backtest_mode="simulated",
        workspace_dir=None,
        benchmark_symbol=None,
        benchmark_return=None,
        output=None,
        output_spec=None,
        store_dir="/tmp/foundry_test_pipeline_runs",
    )
    defaults.update(overrides)
    return argparse.Namespace(**defaults)


def _batch_args(corpus_path: str, **overrides) -> argparse.Namespace:
    """Build a minimal argparse.Namespace for cmd_run_ai_batch."""
    defaults = dict(
        corpus_path=corpus_path,
        universe=["SPY"],
        provider="mock",
        model=None,
        backtest_mode="simulated",
        workspace_dir=None,
        benchmark_symbol=None,
        benchmark_return=None,
        count=1,
        output=None,
        output_dir=None,
        store_dir="/tmp/foundry_test_pipeline_runs",
    )
    defaults.update(overrides)
    return argparse.Namespace(**defaults)


# ---------------------------------------------------------------------------
# Wiring proof — run-ai-experiment (v2: ResearchExecutionService)
# ---------------------------------------------------------------------------


def test_run_ai_experiment_uses_research_execution_service(tmp_path, monkeypatch):
    """cmd_run_ai_experiment routes through ResearchExecutionService (v2 path)."""
    from src.cli import cmd_run_ai_experiment

    called = [0]

    class _FakeService:
        def execute(self, input, metadata=None):
            called[0] += 1
            from tests.test_ai_experiment_cli_v2 import _FakeResearchExecutionResult
            return _FakeResearchExecutionResult()

    monkeypatch.setattr("src.cli._build_research_execution_service", lambda _args: _FakeService())
    cmd_run_ai_experiment(_experiment_args(_minimal_corpus_file(tmp_path)))
    assert called[0] == 1


def test_run_ai_experiment_service_receives_corpus_as_hypothesis(tmp_path, monkeypatch):
    """cmd_run_ai_experiment serializes the corpus to text for StrategyGenerationInput."""
    from src.cli import cmd_run_ai_experiment

    received = [None]

    class _FakeService:
        def execute(self, input, metadata=None):
            received[0] = input
            from tests.test_ai_experiment_cli_v2 import _FakeResearchExecutionResult
            return _FakeResearchExecutionResult()

    monkeypatch.setattr("src.cli._build_research_execution_service", lambda _args: _FakeService())
    cmd_run_ai_experiment(_experiment_args(_minimal_corpus_file(tmp_path)))
    assert received[0] is not None
    assert len(received[0].hypothesis) > 0


# ---------------------------------------------------------------------------
# Wiring proof — run-ai-batch (v2: ResearchExecutionBatchRunner)
# ---------------------------------------------------------------------------


def test_run_ai_batch_uses_research_execution_service(tmp_path, monkeypatch):
    """cmd_run_ai_batch routes through ResearchExecutionService (v2 path)."""
    from src.cli import cmd_run_ai_batch

    called = [0]

    class _FakeService:
        def execute(self, input, metadata=None):
            called[0] += 1
            from tests.test_ai_experiment_cli_v2 import _FakeResearchExecutionResult
            return _FakeResearchExecutionResult()

    monkeypatch.setattr("src.cli._build_research_execution_service", lambda _args: _FakeService())
    cmd_run_ai_batch(_batch_args(_minimal_corpus_file(tmp_path)))
    assert called[0] >= 1


def test_run_ai_batch_calls_service_once_per_count(tmp_path, monkeypatch):
    """cmd_run_ai_batch calls ResearchExecutionService.execute() once per batch item."""
    from src.cli import cmd_run_ai_batch

    called = [0]

    class _FakeService:
        def execute(self, input, metadata=None):
            called[0] += 1
            from tests.test_ai_experiment_cli_v2 import _FakeResearchExecutionResult
            return _FakeResearchExecutionResult()

    monkeypatch.setattr("src.cli._build_research_execution_service", lambda _args: _FakeService())
    cmd_run_ai_batch(_batch_args(_minimal_corpus_file(tmp_path), count=3))
    assert called[0] == 3


# ---------------------------------------------------------------------------
# Invalid result handling
# ---------------------------------------------------------------------------


def test_invalid_pipeline_result_cli_experiment_exits_nonzero(tmp_path, monkeypatch):
    """cmd_run_ai_experiment returns non-zero when ResearchExecutionService reports errors."""
    from src.cli import cmd_run_ai_experiment

    class _InvalidService:
        def execute(self, input, metadata=None):
            from tests.test_ai_experiment_cli_v2 import (
                _FakePipelineRun,
                _FakeResearchExecutionResult,
            )
            return _FakeResearchExecutionResult(
                pipeline_run=_FakePipelineRun(),
                execution_result=None,
                score_result=None,
                analysis_report=None,
                errors=["pipeline failed: invalid research candidate"],
            )

    monkeypatch.setattr("src.cli._build_research_execution_service", lambda _args: _InvalidService())
    args = _experiment_args(_minimal_corpus_file(tmp_path))
    exit_code = cmd_run_ai_experiment(args)
    assert exit_code == 1
