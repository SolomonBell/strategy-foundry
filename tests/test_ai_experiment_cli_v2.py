"""Integration tests for run-ai-experiment and run-ai-batch v2 migration.

These tests verify that both commands execute through ResearchExecutionService
(v2 architecture) and that output remains backward compatible.

The factory _build_research_execution_service is monkeypatched with a fake
that records calls and returns deterministic results without LLM/LEAN calls.

Full-chain tests (no monkeypatching) verify that the real MockLLMProvider
end-to-end stack works with provider="mock".
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from typing import Any

from src.cli import cmd_run_ai_batch, cmd_run_ai_experiment


# ---------------------------------------------------------------------------
# Minimal corpus fixture
# ---------------------------------------------------------------------------


def _write_corpus(path) -> str:
    """Write a minimal valid corpus JSON and return the path string."""
    corpus_data = {
        "documents": [
            {
                "id": "doc-001",
                "title": "Momentum Research",
                "document_type": "internal_note",
                "source": "test",
                "content": "12-month momentum in equities has been well-documented.",
                "published_at": None,
                "symbols": ["SPY"],
                "authors": [],
                "metadata": {},
            }
        ]
    }
    corpus_file = path / "corpus.json"
    corpus_file.write_text(json.dumps(corpus_data))
    return str(corpus_file)


# ---------------------------------------------------------------------------
# Fake ResearchExecutionService and ResearchExecutionResult
# ---------------------------------------------------------------------------


class _FakeHypothesis:
    hypothesis = "12-month momentum persists in large-cap equities."


class _FakePipelineResult:
    hypothesis = _FakeHypothesis()

    class _FakeSpec:
        name = "mock-momentum-v1"
        id = "mock-spec-id-001"

        def to_dict(self) -> dict[str, Any]:
            return {"name": self.name, "id": self.id}

    strategy_spec = _FakeSpec()
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


class _FakePipelineRun:
    id = "mock-run-id-001"
    result = _FakePipelineResult()
    errors: list[str] = []
    warnings: list[str] = []

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id}


class _FakeScoringResult:
    score = 72.5
    warnings: list[str] = []

    def to_dict(self) -> dict[str, Any]:
        return {"score": self.score}


class _FakeAnalysisReport:
    warnings: list[str] = []

    def to_dict(self) -> dict[str, Any]:
        return {}


class _FakeExecutionResult:
    warnings: list[str] = []

    def to_dict(self) -> dict[str, Any]:
        return {}


@dataclass
class _FakeResearchExecutionResult:
    pipeline_run: Any = field(default_factory=_FakePipelineRun)
    execution_result: Any = field(default_factory=_FakeExecutionResult)
    score_result: Any = field(default_factory=_FakeScoringResult)
    analysis_report: Any = field(default_factory=_FakeAnalysisReport)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def valid(self) -> bool:
        return len(self.errors) == 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "pipeline_run": self.pipeline_run.to_dict(),
            "errors": list(self.errors),
            "warnings": list(self.warnings),
        }


class _FakeResearchExecutionService:
    """Fake ResearchExecutionService that records calls and returns deterministic results."""

    def __init__(self) -> None:
        self.call_count = 0
        self.last_input = None

    def execute(self, input, metadata=None):
        self.call_count += 1
        self.last_input = input
        return _FakeResearchExecutionResult(
            pipeline_run=_FakePipelineRun(),
            execution_result=_FakeExecutionResult(),
            score_result=_FakeScoringResult(),
            analysis_report=_FakeAnalysisReport(),
        )


# ---------------------------------------------------------------------------
# Arg factory helpers
# ---------------------------------------------------------------------------


def _make_exp_args(corpus_path: str, store_dir: str, **overrides) -> argparse.Namespace:
    defaults = dict(
        corpus_path=corpus_path,
        universe=["SPY"],
        provider="mock",
        model="claude-sonnet-4-5",
        backtest_mode="simulated",
        workspace_dir="lean-workspace",
        store_dir=store_dir,
        benchmark_symbol=None,
        benchmark_return=None,
        output=None,
        output_spec=None,
    )
    defaults.update(overrides)
    return argparse.Namespace(**defaults)


def _make_batch_args(corpus_path: str, store_dir: str, **overrides) -> argparse.Namespace:
    defaults = dict(
        corpus_path=corpus_path,
        universe=["SPY"],
        provider="mock",
        model="claude-sonnet-4-5",
        count=2,
        backtest_mode="simulated",
        workspace_dir="lean-workspace",
        store_dir=store_dir,
        benchmark_symbol=None,
        benchmark_return=None,
        output=None,
    )
    defaults.update(overrides)
    return argparse.Namespace(**defaults)


# ---------------------------------------------------------------------------
# run-ai-experiment: service invocation count
# ---------------------------------------------------------------------------


def test_run_ai_experiment_calls_execution_service_once(tmp_path, monkeypatch):
    corpus_path = _write_corpus(tmp_path)
    fake_svc = _FakeResearchExecutionService()
    monkeypatch.setattr("src.cli._build_research_execution_service", lambda _args: fake_svc)

    args = _make_exp_args(corpus_path, store_dir=str(tmp_path))
    cmd_run_ai_experiment(args)

    assert fake_svc.call_count == 1


def test_run_ai_experiment_passes_corpus_text_as_hypothesis(tmp_path, monkeypatch):
    corpus_path = _write_corpus(tmp_path)
    fake_svc = _FakeResearchExecutionService()
    monkeypatch.setattr("src.cli._build_research_execution_service", lambda _args: fake_svc)

    args = _make_exp_args(corpus_path, store_dir=str(tmp_path))
    cmd_run_ai_experiment(args)

    assert fake_svc.last_input is not None
    assert "momentum" in fake_svc.last_input.hypothesis.lower()


# ---------------------------------------------------------------------------
# run-ai-experiment: output format
# ---------------------------------------------------------------------------


def test_run_ai_experiment_prints_header(tmp_path, capsys, monkeypatch):
    corpus_path = _write_corpus(tmp_path)
    monkeypatch.setattr(
        "src.cli._build_research_execution_service",
        lambda _args: _FakeResearchExecutionService(),
    )
    cmd_run_ai_experiment(_make_exp_args(corpus_path, store_dir=str(tmp_path)))
    out, _ = capsys.readouterr()
    assert "AI Experiment Run" in out


def test_run_ai_experiment_prints_provider(tmp_path, capsys, monkeypatch):
    corpus_path = _write_corpus(tmp_path)
    monkeypatch.setattr(
        "src.cli._build_research_execution_service",
        lambda _args: _FakeResearchExecutionService(),
    )
    cmd_run_ai_experiment(_make_exp_args(corpus_path, store_dir=str(tmp_path)))
    out, _ = capsys.readouterr()
    assert "Provider:" in out
    assert "mock" in out


def test_run_ai_experiment_prints_result_label(tmp_path, capsys, monkeypatch):
    corpus_path = _write_corpus(tmp_path)
    monkeypatch.setattr(
        "src.cli._build_research_execution_service",
        lambda _args: _FakeResearchExecutionService(),
    )
    cmd_run_ai_experiment(_make_exp_args(corpus_path, store_dir=str(tmp_path)))
    out, _ = capsys.readouterr()
    assert "Result:" in out
    assert "VALID" in out


def test_run_ai_experiment_prints_hypothesis(tmp_path, capsys, monkeypatch):
    corpus_path = _write_corpus(tmp_path)
    monkeypatch.setattr(
        "src.cli._build_research_execution_service",
        lambda _args: _FakeResearchExecutionService(),
    )
    cmd_run_ai_experiment(_make_exp_args(corpus_path, store_dir=str(tmp_path)))
    out, _ = capsys.readouterr()
    assert "Hypothesis:" in out


def test_run_ai_experiment_prints_strategy(tmp_path, capsys, monkeypatch):
    corpus_path = _write_corpus(tmp_path)
    monkeypatch.setattr(
        "src.cli._build_research_execution_service",
        lambda _args: _FakeResearchExecutionService(),
    )
    cmd_run_ai_experiment(_make_exp_args(corpus_path, store_dir=str(tmp_path)))
    out, _ = capsys.readouterr()
    assert "Strategy:" in out
    assert "mock-momentum-v1" in out


def test_run_ai_experiment_exits_zero_on_valid(tmp_path, monkeypatch):
    corpus_path = _write_corpus(tmp_path)
    monkeypatch.setattr(
        "src.cli._build_research_execution_service",
        lambda _args: _FakeResearchExecutionService(),
    )
    rc = cmd_run_ai_experiment(_make_exp_args(corpus_path, store_dir=str(tmp_path)))
    assert rc == 0


def test_run_ai_experiment_exits_one_on_invalid(tmp_path, monkeypatch):
    corpus_path = _write_corpus(tmp_path)

    class _InvalidService:
        def execute(self, input, metadata=None):
            return _FakeResearchExecutionResult(
                pipeline_run=_FakePipelineRun(),
                execution_result=None,
                score_result=None,
                analysis_report=None,
                errors=["pipeline failed: hypothesis rejected"],
            )

    monkeypatch.setattr("src.cli._build_research_execution_service", lambda _args: _InvalidService())
    rc = cmd_run_ai_experiment(_make_exp_args(corpus_path, store_dir=str(tmp_path)))
    assert rc == 1


def test_run_ai_experiment_missing_corpus_exits_one(tmp_path):
    args = _make_exp_args(
        corpus_path=str(tmp_path / "nonexistent.json"),
        store_dir=str(tmp_path),
    )
    rc = cmd_run_ai_experiment(args)
    assert rc == 1


def test_run_ai_experiment_saves_output_json(tmp_path, monkeypatch):
    corpus_path = _write_corpus(tmp_path)
    monkeypatch.setattr(
        "src.cli._build_research_execution_service",
        lambda _args: _FakeResearchExecutionService(),
    )
    out_file = tmp_path / "result.json"
    args = _make_exp_args(corpus_path, store_dir=str(tmp_path), output=str(out_file))
    cmd_run_ai_experiment(args)
    assert out_file.exists()
    data = json.loads(out_file.read_text())
    assert isinstance(data, dict)


def test_run_ai_experiment_saves_output_spec(tmp_path, monkeypatch):
    corpus_path = _write_corpus(tmp_path)
    monkeypatch.setattr(
        "src.cli._build_research_execution_service",
        lambda _args: _FakeResearchExecutionService(),
    )
    spec_file = tmp_path / "spec.json"
    args = _make_exp_args(corpus_path, store_dir=str(tmp_path), output_spec=str(spec_file))
    cmd_run_ai_experiment(args)
    assert spec_file.exists()


# ---------------------------------------------------------------------------
# run-ai-batch: service invocation count
# ---------------------------------------------------------------------------


def test_run_ai_batch_calls_execution_service_n_times(tmp_path, monkeypatch):
    corpus_path = _write_corpus(tmp_path)
    fake_svc = _FakeResearchExecutionService()
    monkeypatch.setattr("src.cli._build_research_execution_service", lambda _args: fake_svc)

    args = _make_batch_args(corpus_path, store_dir=str(tmp_path), count=3)
    cmd_run_ai_batch(args)

    assert fake_svc.call_count == 3


def test_run_ai_batch_calls_execution_service_once_per_count_one(tmp_path, monkeypatch):
    corpus_path = _write_corpus(tmp_path)
    fake_svc = _FakeResearchExecutionService()
    monkeypatch.setattr("src.cli._build_research_execution_service", lambda _args: fake_svc)

    args = _make_batch_args(corpus_path, store_dir=str(tmp_path), count=1)
    cmd_run_ai_batch(args)

    assert fake_svc.call_count == 1


# ---------------------------------------------------------------------------
# run-ai-batch: output format
# ---------------------------------------------------------------------------


def test_run_ai_batch_prints_header(tmp_path, capsys, monkeypatch):
    corpus_path = _write_corpus(tmp_path)
    monkeypatch.setattr(
        "src.cli._build_research_execution_service",
        lambda _args: _FakeResearchExecutionService(),
    )
    cmd_run_ai_batch(_make_batch_args(corpus_path, store_dir=str(tmp_path)))
    out, _ = capsys.readouterr()
    assert "AI Batch Run" in out


def test_run_ai_batch_prints_provider(tmp_path, capsys, monkeypatch):
    corpus_path = _write_corpus(tmp_path)
    monkeypatch.setattr(
        "src.cli._build_research_execution_service",
        lambda _args: _FakeResearchExecutionService(),
    )
    cmd_run_ai_batch(_make_batch_args(corpus_path, store_dir=str(tmp_path)))
    out, _ = capsys.readouterr()
    assert "Provider:" in out


def test_run_ai_batch_prints_count_valid_invalid(tmp_path, capsys, monkeypatch):
    corpus_path = _write_corpus(tmp_path)
    monkeypatch.setattr(
        "src.cli._build_research_execution_service",
        lambda _args: _FakeResearchExecutionService(),
    )
    cmd_run_ai_batch(_make_batch_args(corpus_path, store_dir=str(tmp_path), count=2))
    out, _ = capsys.readouterr()
    assert "Count:" in out
    assert "Valid:" in out
    assert "Invalid:" in out


def test_run_ai_batch_prints_best_score(tmp_path, capsys, monkeypatch):
    corpus_path = _write_corpus(tmp_path)
    monkeypatch.setattr(
        "src.cli._build_research_execution_service",
        lambda _args: _FakeResearchExecutionService(),
    )
    cmd_run_ai_batch(_make_batch_args(corpus_path, store_dir=str(tmp_path)))
    out, _ = capsys.readouterr()
    assert "Best Score:" in out


def test_run_ai_batch_exits_zero_on_valid(tmp_path, monkeypatch):
    corpus_path = _write_corpus(tmp_path)
    monkeypatch.setattr(
        "src.cli._build_research_execution_service",
        lambda _args: _FakeResearchExecutionService(),
    )
    rc = cmd_run_ai_batch(_make_batch_args(corpus_path, store_dir=str(tmp_path)))
    assert rc == 0


def test_run_ai_batch_exits_one_when_all_invalid(tmp_path, monkeypatch):
    corpus_path = _write_corpus(tmp_path)

    class _AlwaysInvalidService:
        def execute(self, input, metadata=None):
            return _FakeResearchExecutionResult(
                pipeline_run=_FakePipelineRun(),
                execution_result=None,
                score_result=None,
                analysis_report=None,
                errors=["pipeline failed"],
            )

    monkeypatch.setattr("src.cli._build_research_execution_service", lambda _args: _AlwaysInvalidService())
    rc = cmd_run_ai_batch(_make_batch_args(corpus_path, store_dir=str(tmp_path)))
    assert rc == 1


def test_run_ai_batch_saves_output_json(tmp_path, monkeypatch):
    corpus_path = _write_corpus(tmp_path)
    monkeypatch.setattr(
        "src.cli._build_research_execution_service",
        lambda _args: _FakeResearchExecutionService(),
    )
    out_file = tmp_path / "batch.json"
    args = _make_batch_args(corpus_path, store_dir=str(tmp_path), output=str(out_file))
    cmd_run_ai_batch(args)
    assert out_file.exists()
    data = json.loads(out_file.read_text())
    assert "items" in data
    assert "valid_count" in data


# ---------------------------------------------------------------------------
# No network calls
# ---------------------------------------------------------------------------


def test_run_ai_experiment_no_network_calls(tmp_path, monkeypatch):
    import socket
    corpus_path = _write_corpus(tmp_path)
    monkeypatch.setattr(
        "src.cli._build_research_execution_service",
        lambda _args: _FakeResearchExecutionService(),
    )
    original = socket.socket

    class _BlockSocket(socket.socket):
        def connect(self, *args, **kwargs):
            raise RuntimeError("Network call attempted in test")

        def connect_ex(self, *args, **kwargs):
            raise RuntimeError("Network call attempted in test")

    socket.socket = _BlockSocket
    try:
        rc = cmd_run_ai_experiment(_make_exp_args(corpus_path, store_dir=str(tmp_path)))
        assert rc == 0
    finally:
        socket.socket = original


def test_run_ai_batch_no_network_calls(tmp_path, monkeypatch):
    import socket
    corpus_path = _write_corpus(tmp_path)
    monkeypatch.setattr(
        "src.cli._build_research_execution_service",
        lambda _args: _FakeResearchExecutionService(),
    )
    original = socket.socket

    class _BlockSocket(socket.socket):
        def connect(self, *args, **kwargs):
            raise RuntimeError("Network call attempted in test")

        def connect_ex(self, *args, **kwargs):
            raise RuntimeError("Network call attempted in test")

    socket.socket = _BlockSocket
    try:
        rc = cmd_run_ai_batch(_make_batch_args(corpus_path, store_dir=str(tmp_path)))
        assert rc == 0
    finally:
        socket.socket = original


# ---------------------------------------------------------------------------
# Full-chain: MockLLMProvider end-to-end (no monkeypatching)
# ---------------------------------------------------------------------------


def test_run_ai_experiment_fullchain_mock_provider(tmp_path, capsys):
    corpus_path = _write_corpus(tmp_path)
    args = _make_exp_args(corpus_path, store_dir=str(tmp_path))
    rc = cmd_run_ai_experiment(args)
    assert rc == 0
    out, _ = capsys.readouterr()
    assert "AI Experiment Run" in out
    assert "VALID" in out


def test_run_ai_experiment_fullchain_no_network(tmp_path):
    import socket
    corpus_path = _write_corpus(tmp_path)
    original = socket.socket

    class _BlockSocket(socket.socket):
        def connect(self, *args, **kwargs):
            raise RuntimeError("Network call attempted in test")

        def connect_ex(self, *args, **kwargs):
            raise RuntimeError("Network call attempted in test")

    socket.socket = _BlockSocket
    try:
        rc = cmd_run_ai_experiment(
            _make_exp_args(corpus_path, store_dir=str(tmp_path))
        )
        assert rc == 0
    finally:
        socket.socket = original


def test_run_ai_batch_fullchain_mock_provider(tmp_path, capsys):
    corpus_path = _write_corpus(tmp_path)
    args = _make_batch_args(corpus_path, store_dir=str(tmp_path), count=2)
    rc = cmd_run_ai_batch(args)
    assert rc == 0
    out, _ = capsys.readouterr()
    assert "AI Batch Run" in out
    assert "Valid:" in out
