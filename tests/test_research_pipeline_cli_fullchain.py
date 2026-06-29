"""Full-chain integration tests for the research-pipeline-run CLI command.

These tests call cmd_research_pipeline_run (and main()) directly with
provider="mock" but do NOT monkeypatch _build_research_pipeline_runner.
The entire stack — MockLLMProvider → LLMTaskService → AIHypothesisService
→ AIResearchCandidateGenerationService → ResearchPipelineService →
ResearchPipelineStore — runs unmodified.  No network calls, no LEAN.

Coverage:
  - Full chain exits 0 on success.
  - Run ID printed in output.
  - SUCCESS printed in output.
  - Store path printed in output.
  - Persisted JSON file created in store_dir.
  - Persisted file contains valid JSON with correct run_id.
  - Status in persisted file is "success".
  - No non-JSON artifacts created.
  - Provider label printed.
  - main() dispatch works end-to-end.
"""

from __future__ import annotations

import argparse
import json

from src.cli import cmd_research_pipeline_run, main


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_args(store_dir: str, **overrides) -> argparse.Namespace:
    defaults = dict(
        hypothesis="Momentum in large-cap equities persists over 252-day lookback.",
        universe=["SPY"],
        provider="mock",
        model="claude-sonnet-4-5",
        store_dir=store_dir,
        metadata=[],
    )
    defaults.update(overrides)
    return argparse.Namespace(**defaults)


# ---------------------------------------------------------------------------
# Full-chain: exit code and output
# ---------------------------------------------------------------------------


def test_fullchain_exits_zero(tmp_path, capsys) -> None:
    rc = cmd_research_pipeline_run(_make_args(store_dir=str(tmp_path)))
    assert rc == 0


def test_fullchain_prints_success(tmp_path, capsys) -> None:
    cmd_research_pipeline_run(_make_args(store_dir=str(tmp_path)))
    out, _ = capsys.readouterr()
    assert "SUCCESS" in out


def test_fullchain_prints_run_id(tmp_path, capsys) -> None:
    cmd_research_pipeline_run(_make_args(store_dir=str(tmp_path)))
    out, _ = capsys.readouterr()
    files = list(tmp_path.glob("*.json"))
    assert len(files) == 1
    run_id = files[0].stem
    assert run_id in out


def test_fullchain_prints_store_path(tmp_path, capsys) -> None:
    cmd_research_pipeline_run(_make_args(store_dir=str(tmp_path)))
    out, _ = capsys.readouterr()
    assert str(tmp_path) in out


def test_fullchain_prints_provider_label(tmp_path, capsys) -> None:
    cmd_research_pipeline_run(_make_args(store_dir=str(tmp_path)))
    out, _ = capsys.readouterr()
    assert "mock" in out


def test_fullchain_prints_research_pipeline_run_header(tmp_path, capsys) -> None:
    cmd_research_pipeline_run(_make_args(store_dir=str(tmp_path)))
    out, _ = capsys.readouterr()
    assert "Research Pipeline Run" in out


def test_fullchain_no_errors_block_on_success(tmp_path, capsys) -> None:
    cmd_research_pipeline_run(_make_args(store_dir=str(tmp_path)))
    out, _ = capsys.readouterr()
    assert "Errors" not in out


# ---------------------------------------------------------------------------
# Full-chain: persistence
# ---------------------------------------------------------------------------


def test_fullchain_creates_json_file(tmp_path) -> None:
    cmd_research_pipeline_run(_make_args(store_dir=str(tmp_path)))
    files = list(tmp_path.glob("*.json"))
    assert len(files) == 1


def test_fullchain_persisted_file_is_valid_json(tmp_path) -> None:
    cmd_research_pipeline_run(_make_args(store_dir=str(tmp_path)))
    run_file = next(tmp_path.glob("*.json"))
    data = json.loads(run_file.read_text())
    assert isinstance(data, dict)


def test_fullchain_persisted_status_is_success(tmp_path) -> None:
    cmd_research_pipeline_run(_make_args(store_dir=str(tmp_path)))
    run_file = next(tmp_path.glob("*.json"))
    data = json.loads(run_file.read_text())
    assert data["status"] == "success"


def test_fullchain_persisted_run_id_matches_filename(tmp_path) -> None:
    cmd_research_pipeline_run(_make_args(store_dir=str(tmp_path)))
    run_file = next(tmp_path.glob("*.json"))
    data = json.loads(run_file.read_text())
    assert data["id"] == run_file.stem


def test_fullchain_persisted_file_has_input(tmp_path) -> None:
    cmd_research_pipeline_run(_make_args(store_dir=str(tmp_path)))
    run_file = next(tmp_path.glob("*.json"))
    data = json.loads(run_file.read_text())
    assert "input" in data
    assert "hypothesis" in data["input"]


def test_fullchain_only_json_files_created(tmp_path) -> None:
    cmd_research_pipeline_run(_make_args(store_dir=str(tmp_path)))
    non_json = [f for f in tmp_path.rglob("*") if f.is_file() and f.suffix != ".json"]
    assert non_json == []


# ---------------------------------------------------------------------------
# Full-chain: store dir created on demand
# ---------------------------------------------------------------------------


def test_fullchain_creates_store_dir_if_missing(tmp_path) -> None:
    new_dir = tmp_path / "auto" / "created"
    assert not new_dir.exists()
    cmd_research_pipeline_run(_make_args(store_dir=str(new_dir)))
    assert new_dir.exists()


# ---------------------------------------------------------------------------
# Full-chain: main() dispatch
# ---------------------------------------------------------------------------


def test_fullchain_main_dispatch(tmp_path, capsys) -> None:
    rc = main([
        "research-pipeline-run",
        "--hypothesis", "Momentum persists over 252 days.",
        "--provider", "mock",
        "--store-dir", str(tmp_path),
    ])
    assert rc == 0
    out, _ = capsys.readouterr()
    assert "SUCCESS" in out


# ---------------------------------------------------------------------------
# No network calls
# ---------------------------------------------------------------------------


def test_fullchain_no_network_calls(tmp_path) -> None:
    import socket

    original = socket.socket

    class _BlockSocket(socket.socket):
        def connect(self, *args, **kwargs):
            raise RuntimeError("Network call attempted in test")

        def connect_ex(self, *args, **kwargs):
            raise RuntimeError("Network call attempted in test")

    socket.socket = _BlockSocket
    try:
        rc = cmd_research_pipeline_run(_make_args(store_dir=str(tmp_path)))
        assert rc == 0
    finally:
        socket.socket = original
