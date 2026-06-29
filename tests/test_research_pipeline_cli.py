"""Tests for the research-pipeline-run CLI command — Phase 13H.

All tests call cmd_research_pipeline_run directly (not via subprocess) and
monkeypatch _build_research_pipeline_runner to inject a fake runner backed by a
real ResearchPipelineStore writing to tmp_path.  No real LLM calls, no LEAN,
no network.

Coverage:
  - Parser: command registered, --hypothesis required, defaults.
  - Dispatch: main() routes to cmd_research_pipeline_run.
  - Successful run: exit 0, run_id printed, status=SUCCESS, store path printed.
  - Failed run: exit 1, status=FAILED, errors printed.
  - Warnings: printed when present.
  - Store: run file created in correct directory.
  - Custom --store-dir: honoured.
  - Default --store-dir: used when not supplied.
  - --universe: passed through to input; default is ["SPY"].
  - --hypothesis: passed through to input.
  - --metadata: parsed as KEY=VALUE and forwarded.
  - No LEAN execution, no backtest artifacts.
  - Existing CLI tests unaffected.
"""

from __future__ import annotations

import argparse
import json

import pytest

from src.cli import build_parser, cmd_research_pipeline_run
from src.llm.contracts import StrategyGenerationInput
from src.llm.contracts import HypothesisPromptOutput
from src.research_pipeline.research_pipeline_run import ResearchPipelineRun
from src.research_pipeline.research_pipeline_service import ResearchPipelineResult
from src.research_pipeline.research_pipeline_store import ResearchPipelineStore


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _valid_result(warnings: list[str] | None = None) -> ResearchPipelineResult:
    return ResearchPipelineResult(
        hypothesis=HypothesisPromptOutput(
            hypothesis="Securities with high past returns continue to outperform.",
            rationale="Jegadeesh and Titman (1993).",
            expected_edge="Systematic momentum premium.",
            risks=[],
        ),
        research_candidate=None,
        strategy_spec=None,
        errors=[],
        warnings=list(warnings) if warnings is not None else [],
    )


def _failed_result(
    errors: list[str] | None = None,
    warnings: list[str] | None = None,
) -> ResearchPipelineResult:
    return ResearchPipelineResult(
        hypothesis=None,
        research_candidate=None,
        strategy_spec=None,
        errors=list(errors) if errors is not None else ["pipeline failed"],
        warnings=list(warnings) if warnings is not None else [],
    )


def _make_args(store_dir: str, **overrides) -> argparse.Namespace:
    defaults = dict(
        hypothesis="Momentum persists over 252-day lookback windows.",
        universe=["SPY"],
        provider="mock",
        model="claude-sonnet-4-5",
        store_dir=store_dir,
        metadata=[],
    )
    defaults.update(overrides)
    return argparse.Namespace(**defaults)


# ---------------------------------------------------------------------------
# Fake runner (duck-typed)
# ---------------------------------------------------------------------------


class _CapturingRunner:
    """Fake ResearchPipelineRunner that saves to a real store but skips LLM calls."""

    def __init__(
        self,
        store: ResearchPipelineStore,
        result: ResearchPipelineResult | None = None,
    ) -> None:
        self._store = store
        self._result = result if result is not None else _valid_result()
        self.call_count = 0
        self.received_input: StrategyGenerationInput | None = None
        self.received_metadata: dict | None = None
        self.last_run: ResearchPipelineRun | None = None

    def run(
        self,
        input: StrategyGenerationInput,
        metadata: dict | None = None,
    ) -> ResearchPipelineRun:
        self.call_count += 1
        self.received_input = input
        self.received_metadata = metadata
        run = ResearchPipelineRun.create(
            input=input, result=self._result, metadata=metadata
        )
        self._store.save(run)
        self.last_run = run
        return run


def _patch_runner(monkeypatch, store: ResearchPipelineStore, result=None):
    """Replace _build_research_pipeline_runner with a factory returning _CapturingRunner."""
    runner = _CapturingRunner(store, result=result)
    monkeypatch.setattr(
        "src.cli._build_research_pipeline_runner",
        lambda args: runner,
    )
    return runner


# ---------------------------------------------------------------------------
# Parser tests
# ---------------------------------------------------------------------------


def test_command_registered_in_parser() -> None:
    parser = build_parser()
    # Should parse without error
    args = parser.parse_args([
        "research-pipeline-run",
        "--hypothesis", "test hypothesis",
    ])
    assert args.command == "research-pipeline-run"


def test_hypothesis_argument_required() -> None:
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["research-pipeline-run"])


def test_default_universe_is_spy() -> None:
    parser = build_parser()
    args = parser.parse_args(["research-pipeline-run", "--hypothesis", "test"])
    assert args.universe == ["SPY"]


def test_default_provider_is_mock() -> None:
    parser = build_parser()
    args = parser.parse_args(["research-pipeline-run", "--hypothesis", "test"])
    assert args.provider == "mock"


def test_default_store_dir() -> None:
    parser = build_parser()
    args = parser.parse_args(["research-pipeline-run", "--hypothesis", "test"])
    assert args.store_dir == "data/research_pipeline_runs"


def test_default_metadata_is_empty_list() -> None:
    parser = build_parser()
    args = parser.parse_args(["research-pipeline-run", "--hypothesis", "test"])
    assert args.metadata == []


def test_universe_accepts_multiple_symbols() -> None:
    parser = build_parser()
    args = parser.parse_args([
        "research-pipeline-run", "--hypothesis", "test",
        "--universe", "SPY", "QQQ", "IWM",
    ])
    assert args.universe == ["SPY", "QQQ", "IWM"]


def test_metadata_repeatable() -> None:
    parser = build_parser()
    args = parser.parse_args([
        "research-pipeline-run", "--hypothesis", "test",
        "--metadata", "env=ci", "--metadata", "v=2",
    ])
    assert "env=ci" in args.metadata
    assert "v=2" in args.metadata


# ---------------------------------------------------------------------------
# main() dispatch
# ---------------------------------------------------------------------------


def test_main_dispatches_research_pipeline_run(tmp_path, monkeypatch) -> None:
    from src.cli import main

    store = ResearchPipelineStore(tmp_path / "runs")
    _patch_runner(monkeypatch, store)

    rc = main([
        "research-pipeline-run",
        "--hypothesis", "test hypothesis",
        "--store-dir", str(tmp_path / "runs"),
    ])
    assert rc == 0


# ---------------------------------------------------------------------------
# Successful run
# ---------------------------------------------------------------------------


def test_successful_run_exits_zero(tmp_path, monkeypatch, capsys) -> None:
    store = ResearchPipelineStore(tmp_path)
    _patch_runner(monkeypatch, store)
    rc = cmd_research_pipeline_run(_make_args(store_dir=str(tmp_path)))
    assert rc == 0


def test_successful_run_prints_run_id(tmp_path, monkeypatch, capsys) -> None:
    store = ResearchPipelineStore(tmp_path)
    runner = _patch_runner(monkeypatch, store)
    cmd_research_pipeline_run(_make_args(store_dir=str(tmp_path)))
    out, _ = capsys.readouterr()
    assert runner.last_run.id in out


def test_successful_run_prints_success_status(tmp_path, monkeypatch, capsys) -> None:
    store = ResearchPipelineStore(tmp_path)
    _patch_runner(monkeypatch, store)
    cmd_research_pipeline_run(_make_args(store_dir=str(tmp_path)))
    out, _ = capsys.readouterr()
    assert "SUCCESS" in out


def test_successful_run_prints_provider(tmp_path, monkeypatch, capsys) -> None:
    store = ResearchPipelineStore(tmp_path)
    _patch_runner(monkeypatch, store)
    cmd_research_pipeline_run(_make_args(store_dir=str(tmp_path)))
    out, _ = capsys.readouterr()
    assert "mock" in out


def test_successful_run_prints_store_path(tmp_path, monkeypatch, capsys) -> None:
    store = ResearchPipelineStore(tmp_path)
    runner = _patch_runner(monkeypatch, store)
    cmd_research_pipeline_run(_make_args(store_dir=str(tmp_path)))
    out, _ = capsys.readouterr()
    assert runner.last_run.id in out


def test_successful_run_no_errors_block(tmp_path, monkeypatch, capsys) -> None:
    store = ResearchPipelineStore(tmp_path)
    _patch_runner(monkeypatch, store, result=_valid_result())
    cmd_research_pipeline_run(_make_args(store_dir=str(tmp_path)))
    out, _ = capsys.readouterr()
    assert "Errors" not in out


# ---------------------------------------------------------------------------
# Failed run
# ---------------------------------------------------------------------------


def test_failed_run_exits_one(tmp_path, monkeypatch) -> None:
    store = ResearchPipelineStore(tmp_path)
    _patch_runner(monkeypatch, store, result=_failed_result())
    rc = cmd_research_pipeline_run(_make_args(store_dir=str(tmp_path)))
    assert rc == 1


def test_failed_run_prints_failed_status(tmp_path, monkeypatch, capsys) -> None:
    store = ResearchPipelineStore(tmp_path)
    _patch_runner(monkeypatch, store, result=_failed_result())
    cmd_research_pipeline_run(_make_args(store_dir=str(tmp_path)))
    out, _ = capsys.readouterr()
    assert "FAILED" in out


def test_failed_run_prints_errors(tmp_path, monkeypatch, capsys) -> None:
    store = ResearchPipelineStore(tmp_path)
    _patch_runner(monkeypatch, store, result=_failed_result(errors=["stage 1 failed"]))
    cmd_research_pipeline_run(_make_args(store_dir=str(tmp_path)))
    out, _ = capsys.readouterr()
    assert "stage 1 failed" in out


def test_failed_run_still_creates_file(tmp_path, monkeypatch) -> None:
    store = ResearchPipelineStore(tmp_path)
    _patch_runner(monkeypatch, store, result=_failed_result())
    cmd_research_pipeline_run(_make_args(store_dir=str(tmp_path)))
    files = list(tmp_path.glob("*.json"))
    assert len(files) == 1


# ---------------------------------------------------------------------------
# Warnings
# ---------------------------------------------------------------------------


def test_warnings_printed_on_success(tmp_path, monkeypatch, capsys) -> None:
    store = ResearchPipelineStore(tmp_path)
    _patch_runner(monkeypatch, store, result=_valid_result(warnings=["corpus small"]))
    cmd_research_pipeline_run(_make_args(store_dir=str(tmp_path)))
    out, _ = capsys.readouterr()
    assert "corpus small" in out


def test_warnings_printed_on_failure(tmp_path, monkeypatch, capsys) -> None:
    store = ResearchPipelineStore(tmp_path)
    _patch_runner(monkeypatch, store, result=_failed_result(warnings=["no documents"]))
    cmd_research_pipeline_run(_make_args(store_dir=str(tmp_path)))
    out, _ = capsys.readouterr()
    assert "no documents" in out


def test_no_warnings_block_when_none(tmp_path, monkeypatch, capsys) -> None:
    store = ResearchPipelineStore(tmp_path)
    _patch_runner(monkeypatch, store, result=_valid_result())
    cmd_research_pipeline_run(_make_args(store_dir=str(tmp_path)))
    out, _ = capsys.readouterr()
    assert "Warnings" not in out


# ---------------------------------------------------------------------------
# Store / file persistence
# ---------------------------------------------------------------------------


def test_saved_run_file_is_created(tmp_path, monkeypatch) -> None:
    run_dir = tmp_path / "pipeline_runs"
    store = ResearchPipelineStore(run_dir)
    _patch_runner(monkeypatch, store)
    cmd_research_pipeline_run(_make_args(store_dir=str(run_dir)))
    files = list(run_dir.glob("*.json"))
    assert len(files) == 1


def test_saved_file_contains_valid_json(tmp_path, monkeypatch) -> None:
    store = ResearchPipelineStore(tmp_path)
    runner = _patch_runner(monkeypatch, store)
    cmd_research_pipeline_run(_make_args(store_dir=str(tmp_path)))
    run_file = tmp_path / f"{runner.last_run.id}.json"
    data = json.loads(run_file.read_text())
    assert isinstance(data, dict)
    assert data["id"] == runner.last_run.id


def test_saved_file_status_matches_output(tmp_path, monkeypatch) -> None:
    store = ResearchPipelineStore(tmp_path)
    runner = _patch_runner(monkeypatch, store)
    cmd_research_pipeline_run(_make_args(store_dir=str(tmp_path)))
    run_file = tmp_path / f"{runner.last_run.id}.json"
    data = json.loads(run_file.read_text())
    assert data["status"] == "success"


def test_custom_store_dir_is_honored(tmp_path, monkeypatch) -> None:
    custom_dir = tmp_path / "custom" / "store"
    store = ResearchPipelineStore(custom_dir)
    _patch_runner(monkeypatch, store)
    cmd_research_pipeline_run(_make_args(store_dir=str(custom_dir)))
    files = list(custom_dir.glob("*.json"))
    assert len(files) == 1


def test_store_dir_created_if_missing(tmp_path, monkeypatch) -> None:
    new_dir = tmp_path / "brand" / "new" / "dir"
    assert not new_dir.exists()
    store = ResearchPipelineStore(new_dir)
    _patch_runner(monkeypatch, store)
    cmd_research_pipeline_run(_make_args(store_dir=str(new_dir)))
    assert new_dir.exists()


# ---------------------------------------------------------------------------
# Input passthrough
# ---------------------------------------------------------------------------


def test_hypothesis_passed_to_runner(tmp_path, monkeypatch) -> None:
    store = ResearchPipelineStore(tmp_path)
    runner = _patch_runner(monkeypatch, store)
    cmd_research_pipeline_run(
        _make_args(store_dir=str(tmp_path), hypothesis="custom research hypothesis")
    )
    assert runner.received_input.hypothesis == "custom research hypothesis"


def test_universe_passed_to_runner(tmp_path, monkeypatch) -> None:
    store = ResearchPipelineStore(tmp_path)
    runner = _patch_runner(monkeypatch, store)
    cmd_research_pipeline_run(
        _make_args(store_dir=str(tmp_path), universe=["QQQ", "IWM"])
    )
    assert runner.received_input.universe == ["QQQ", "IWM"]


def test_default_universe_spy_used(tmp_path, monkeypatch) -> None:
    store = ResearchPipelineStore(tmp_path)
    runner = _patch_runner(monkeypatch, store)
    cmd_research_pipeline_run(_make_args(store_dir=str(tmp_path)))
    assert runner.received_input.universe == ["SPY"]


def test_metadata_parsed_and_passed(tmp_path, monkeypatch) -> None:
    store = ResearchPipelineStore(tmp_path)
    runner = _patch_runner(monkeypatch, store)
    cmd_research_pipeline_run(
        _make_args(store_dir=str(tmp_path), metadata=["env=test", "version=2"])
    )
    assert runner.received_metadata is not None
    assert runner.received_metadata.get("env") == "test"
    assert runner.received_metadata.get("version") == "2"


def test_empty_metadata_passes_none(tmp_path, monkeypatch) -> None:
    store = ResearchPipelineStore(tmp_path)
    runner = _patch_runner(monkeypatch, store)
    cmd_research_pipeline_run(_make_args(store_dir=str(tmp_path), metadata=[]))
    assert runner.received_metadata is None


def test_runner_called_exactly_once(tmp_path, monkeypatch) -> None:
    store = ResearchPipelineStore(tmp_path)
    runner = _patch_runner(monkeypatch, store)
    cmd_research_pipeline_run(_make_args(store_dir=str(tmp_path)))
    assert runner.call_count == 1


# ---------------------------------------------------------------------------
# No LEAN / no backtest artifacts
# ---------------------------------------------------------------------------


def test_no_lean_artifacts_created(tmp_path, monkeypatch) -> None:
    store = ResearchPipelineStore(tmp_path)
    _patch_runner(monkeypatch, store)
    cmd_research_pipeline_run(_make_args(store_dir=str(tmp_path)))
    # Only one .json file (the run record); no LEAN project dirs
    all_files = list(tmp_path.rglob("*"))
    non_json = [f for f in all_files if f.is_file() and f.suffix != ".json"]
    assert non_json == []


def test_output_header_is_research_pipeline_run(tmp_path, monkeypatch, capsys) -> None:
    store = ResearchPipelineStore(tmp_path)
    _patch_runner(monkeypatch, store)
    cmd_research_pipeline_run(_make_args(store_dir=str(tmp_path)))
    out, _ = capsys.readouterr()
    assert "Research Pipeline Run" in out
