"""Tests for src/cli.py.

Uses subprocess so each test exercises the real CLI entry point, including
argparse, ExperimentManager, and ExperimentStore.  The --experiments-dir flag
is passed on every call so tests never touch the project-level experiments/
directory.
"""

import json
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
PYTHON = sys.executable


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def cli(*args, experiments_dir=None):
    """Run `python -m src.cli` and return the CompletedProcess."""
    cmd = [PYTHON, "-m", "src.cli"]
    if experiments_dir is not None:
        cmd += ["--experiments-dir", str(experiments_dir)]
    cmd += [str(a) for a in args]
    return subprocess.run(cmd, capture_output=True, text=True, cwd=PROJECT_ROOT)


def _extract_id(stdout: str) -> str:
    """Parse 'Experiment ID:   <uuid>' from create output."""
    for line in stdout.splitlines():
        stripped = line.strip()
        if stripped.startswith("Experiment ID:"):
            return stripped.split(":", 1)[1].strip()
    raise ValueError(f"'Experiment ID:' not found in output:\n{stdout}")


# ---------------------------------------------------------------------------
# create
# ---------------------------------------------------------------------------


def test_create_exits_zero(tmp_path):
    result = cli("create", experiments_dir=tmp_path)
    assert result.returncode == 0


def test_create_prints_success_message(tmp_path):
    result = cli("create", experiments_dir=tmp_path)
    assert "Experiment created successfully" in result.stdout


def test_create_prints_experiment_id_line(tmp_path):
    result = cli("create", experiments_dir=tmp_path)
    assert "Experiment ID:" in result.stdout


def test_create_prints_storage_path_line(tmp_path):
    result = cli("create", experiments_dir=tmp_path)
    assert "Storage Path:" in result.stdout


def test_create_id_is_parseable(tmp_path):
    result = cli("create", experiments_dir=tmp_path)
    exp_id = _extract_id(result.stdout)
    assert exp_id  # non-empty


def test_create_produces_metadata_file(tmp_path):
    result = cli("create", experiments_dir=tmp_path)
    exp_id = _extract_id(result.stdout)
    metadata = tmp_path / exp_id / "metadata.json"
    assert metadata.exists()


def test_create_metadata_is_valid_json(tmp_path):
    result = cli("create", experiments_dir=tmp_path)
    exp_id = _extract_id(result.stdout)
    metadata = tmp_path / exp_id / "metadata.json"
    data = json.loads(metadata.read_text())
    assert data["id"] == exp_id


def test_create_default_name(tmp_path):
    result = cli("create", experiments_dir=tmp_path)
    exp_id = _extract_id(result.stdout)
    data = json.loads((tmp_path / exp_id / "metadata.json").read_text())
    assert data["name"] == "experiment"


def test_create_custom_name(tmp_path):
    result = cli("create", "--name", "sma-crossover-v1", experiments_dir=tmp_path)
    assert result.returncode == 0
    exp_id = _extract_id(result.stdout)
    data = json.loads((tmp_path / exp_id / "metadata.json").read_text())
    assert data["name"] == "sma-crossover-v1"


def test_create_custom_hypothesis_id(tmp_path):
    result = cli("create", "--hypothesis-id", "hyp-abc", experiments_dir=tmp_path)
    assert result.returncode == 0
    exp_id = _extract_id(result.stdout)
    data = json.loads((tmp_path / exp_id / "metadata.json").read_text())
    assert data["hypothesis_id"] == "hyp-abc"


def test_create_custom_spec_id(tmp_path):
    result = cli("create", "--spec-id", "spec-xyz", experiments_dir=tmp_path)
    assert result.returncode == 0
    exp_id = _extract_id(result.stdout)
    data = json.loads((tmp_path / exp_id / "metadata.json").read_text())
    assert data["spec_id"] == "spec-xyz"


def test_create_status_is_running(tmp_path):
    result = cli("create", experiments_dir=tmp_path)
    exp_id = _extract_id(result.stdout)
    data = json.loads((tmp_path / exp_id / "metadata.json").read_text())
    assert data["status"] == "running"


def test_create_twice_produces_different_ids(tmp_path):
    r1 = cli("create", experiments_dir=tmp_path)
    r2 = cli("create", experiments_dir=tmp_path)
    id1 = _extract_id(r1.stdout)
    id2 = _extract_id(r2.stdout)
    assert id1 != id2


# ---------------------------------------------------------------------------
# list
# ---------------------------------------------------------------------------


def test_list_exits_zero(tmp_path):
    result = cli("list", experiments_dir=tmp_path)
    assert result.returncode == 0


def test_list_empty_dir(tmp_path):
    result = cli("list", experiments_dir=tmp_path)
    assert "No experiments found." in result.stdout


def test_list_shows_created_id(tmp_path):
    create_result = cli("create", experiments_dir=tmp_path)
    exp_id = _extract_id(create_result.stdout)
    list_result = cli("list", experiments_dir=tmp_path)
    assert exp_id in list_result.stdout


def test_list_count_matches_created(tmp_path):
    for i in range(3):
        cli("create", "--name", f"exp-{i}", experiments_dir=tmp_path)
    result = cli("list", experiments_dir=tmp_path)
    assert "3 experiment(s)" in result.stdout


def test_list_shows_all_ids(tmp_path):
    ids = []
    for i in range(3):
        r = cli("create", "--name", f"exp-{i}", experiments_dir=tmp_path)
        ids.append(_extract_id(r.stdout))
    list_result = cli("list", experiments_dir=tmp_path)
    for exp_id in ids:
        assert exp_id in list_result.stdout


# ---------------------------------------------------------------------------
# show
# ---------------------------------------------------------------------------


def test_show_exits_zero(tmp_path):
    create_result = cli("create", experiments_dir=tmp_path)
    exp_id = _extract_id(create_result.stdout)
    result = cli("show", exp_id, experiments_dir=tmp_path)
    assert result.returncode == 0


def test_show_stdout_is_valid_json(tmp_path):
    create_result = cli("create", experiments_dir=tmp_path)
    exp_id = _extract_id(create_result.stdout)
    result = cli("show", exp_id, experiments_dir=tmp_path)
    data = json.loads(result.stdout)
    assert isinstance(data, dict)


def test_show_json_id_matches(tmp_path):
    create_result = cli("create", experiments_dir=tmp_path)
    exp_id = _extract_id(create_result.stdout)
    result = cli("show", exp_id, experiments_dir=tmp_path)
    data = json.loads(result.stdout)
    assert data["id"] == exp_id


def test_show_json_contains_expected_fields(tmp_path):
    create_result = cli("create", "--name", "my-exp", experiments_dir=tmp_path)
    exp_id = _extract_id(create_result.stdout)
    result = cli("show", exp_id, experiments_dir=tmp_path)
    data = json.loads(result.stdout)
    assert data["name"] == "my-exp"
    assert data["status"] == "running"
    assert "created_at" in data


def test_show_unknown_id_exits_nonzero(tmp_path):
    result = cli("show", "nonexistent-id", experiments_dir=tmp_path)
    assert result.returncode != 0


def test_show_unknown_id_writes_to_stderr(tmp_path):
    result = cli("show", "nonexistent-id", experiments_dir=tmp_path)
    assert "Error" in result.stderr


def test_show_unknown_id_names_missing_id(tmp_path):
    result = cli("show", "nonexistent-id", experiments_dir=tmp_path)
    assert "nonexistent-id" in result.stderr


def test_show_no_stdout_on_missing_id(tmp_path):
    result = cli("show", "nonexistent-id", experiments_dir=tmp_path)
    assert result.stdout.strip() == ""


# ---------------------------------------------------------------------------
# help / no command
# ---------------------------------------------------------------------------


def test_no_command_exits_zero(tmp_path):
    result = cli(experiments_dir=tmp_path)
    assert result.returncode == 0


def test_no_command_prints_usage(tmp_path):
    result = cli(experiments_dir=tmp_path)
    assert "usage" in result.stdout.lower() or "Strategy Foundry" in result.stdout


def test_help_flag_exits_zero(tmp_path):
    result = cli("--help", experiments_dir=tmp_path)
    assert result.returncode == 0


def test_help_flag_prints_usage(tmp_path):
    result = cli("--help", experiments_dir=tmp_path)
    assert "usage" in result.stdout.lower()


def test_help_command_exits_zero(tmp_path):
    result = cli("help", experiments_dir=tmp_path)
    assert result.returncode == 0


def test_help_command_prints_usage(tmp_path):
    result = cli("help", experiments_dir=tmp_path)
    assert "usage" in result.stdout.lower()


# ---------------------------------------------------------------------------
# demo-experiment
# ---------------------------------------------------------------------------


def _run_demo(tmp_path):
    """Run demo-experiment and return (result, exp_id)."""
    result = cli("demo-experiment", experiments_dir=tmp_path)
    exp_id = _extract_id(result.stdout)
    return result, exp_id


def test_demo_exits_zero(tmp_path):
    result, _ = _run_demo(tmp_path)
    assert result.returncode == 0


def test_demo_prints_success_message(tmp_path):
    result, _ = _run_demo(tmp_path)
    assert "Manual demo experiment created successfully" in result.stdout


def test_demo_prints_experiment_id(tmp_path):
    result, _ = _run_demo(tmp_path)
    assert "Experiment ID:" in result.stdout


def test_demo_prints_status(tmp_path):
    result, _ = _run_demo(tmp_path)
    assert "Status:" in result.stdout


def test_demo_prints_passed(tmp_path):
    result, _ = _run_demo(tmp_path)
    assert "Passed:" in result.stdout


def test_demo_prints_storage_path(tmp_path):
    result, _ = _run_demo(tmp_path)
    assert "Storage Path:" in result.stdout


def test_demo_experiment_directory_created(tmp_path):
    _, exp_id = _run_demo(tmp_path)
    assert (tmp_path / exp_id).is_dir()


def test_demo_metadata_json_exists(tmp_path):
    _, exp_id = _run_demo(tmp_path)
    assert (tmp_path / exp_id / "metadata.json").exists()


def test_demo_status_is_completed(tmp_path):
    _, exp_id = _run_demo(tmp_path)
    data = json.loads((tmp_path / exp_id / "metadata.json").read_text())
    assert data["status"] == "completed"


def test_demo_passed_is_true(tmp_path):
    _, exp_id = _run_demo(tmp_path)
    data = json.loads((tmp_path / exp_id / "metadata.json").read_text())
    assert data["passed"] is True


def test_demo_scorecard_attached(tmp_path):
    _, exp_id = _run_demo(tmp_path)
    data = json.loads((tmp_path / exp_id / "metadata.json").read_text())
    assert data["scorecard_id"] is not None


def test_demo_strategy_attached(tmp_path):
    _, exp_id = _run_demo(tmp_path)
    data = json.loads((tmp_path / exp_id / "metadata.json").read_text())
    assert data["strategy_id"] is not None


def test_demo_backtest_result_attached(tmp_path):
    _, exp_id = _run_demo(tmp_path)
    data = json.loads((tmp_path / exp_id / "metadata.json").read_text())
    assert data["backtest_result_id"] is not None


def test_demo_source_note_linked(tmp_path):
    _, exp_id = _run_demo(tmp_path)
    data = json.loads((tmp_path / exp_id / "metadata.json").read_text())
    assert len(data["source_note_ids"]) == 1


def test_demo_completed_at_set(tmp_path):
    _, exp_id = _run_demo(tmp_path)
    data = json.loads((tmp_path / exp_id / "metadata.json").read_text())
    assert data["completed_at"] is not None


def test_demo_lifecycle_all_pipeline_ids_set(tmp_path):
    _, exp_id = _run_demo(tmp_path)
    data = json.loads((tmp_path / exp_id / "metadata.json").read_text())
    assert data["strategy_id"] is not None
    assert data["backtest_result_id"] is not None
    assert data["scorecard_id"] is not None
    assert data["passed"] is True
    assert data["status"] == "completed"


def test_demo_companion_artifacts_saved(tmp_path):
    _, exp_id = _run_demo(tmp_path)
    exp_dir = tmp_path / exp_id
    for filename in [
        "research_note.json",
        "hypothesis.json",
        "strategy_spec.json",
        "generated_strategy.json",
        "backtest_result.json",
        "scorecard.json",
    ]:
        assert (exp_dir / filename).exists(), f"Missing {filename}"


def test_demo_companion_artifacts_are_valid_json(tmp_path):
    _, exp_id = _run_demo(tmp_path)
    exp_dir = tmp_path / exp_id
    for filename in [
        "research_note.json",
        "hypothesis.json",
        "strategy_spec.json",
        "generated_strategy.json",
        "backtest_result.json",
        "scorecard.json",
    ]:
        data = json.loads((exp_dir / filename).read_text())
        assert isinstance(data, dict), f"{filename} did not parse as a dict"


def test_demo_hypothesis_links_to_note(tmp_path):
    _, exp_id = _run_demo(tmp_path)
    exp_dir = tmp_path / exp_id
    note = json.loads((exp_dir / "research_note.json").read_text())
    hyp = json.loads((exp_dir / "hypothesis.json").read_text())
    assert note["id"] in hyp["source_note_ids"]


def test_demo_spec_links_to_hypothesis(tmp_path):
    _, exp_id = _run_demo(tmp_path)
    exp_dir = tmp_path / exp_id
    hyp = json.loads((exp_dir / "hypothesis.json").read_text())
    spec = json.loads((exp_dir / "strategy_spec.json").read_text())
    assert spec["hypothesis_id"] == hyp["id"]


def test_demo_backtest_links_to_strategy(tmp_path):
    _, exp_id = _run_demo(tmp_path)
    exp_dir = tmp_path / exp_id
    strat = json.loads((exp_dir / "generated_strategy.json").read_text())
    bt = json.loads((exp_dir / "backtest_result.json").read_text())
    assert bt["strategy_id"] == strat["id"]


def test_demo_scorecard_links_to_backtest(tmp_path):
    _, exp_id = _run_demo(tmp_path)
    exp_dir = tmp_path / exp_id
    bt = json.loads((exp_dir / "backtest_result.json").read_text())
    sc = json.loads((exp_dir / "scorecard.json").read_text())
    assert sc["backtest_result_id"] == bt["id"]


def test_demo_appears_in_list(tmp_path):
    _, exp_id = _run_demo(tmp_path)
    list_result = cli("list", experiments_dir=tmp_path)
    assert exp_id in list_result.stdout


def test_demo_show_returns_completed_experiment(tmp_path):
    _, exp_id = _run_demo(tmp_path)
    show_result = cli("show", exp_id, experiments_dir=tmp_path)
    assert show_result.returncode == 0
    data = json.loads(show_result.stdout)
    assert data["status"] == "completed"
    assert data["passed"] is True


# ---------------------------------------------------------------------------
# validate-spec
# ---------------------------------------------------------------------------

EXAMPLE_SPEC = str(PROJECT_ROOT / "examples" / "specs" / "spy_momentum_demo.json")


def test_validate_spec_exits_zero_for_valid_file():
    result = cli("validate-spec", EXAMPLE_SPEC)
    assert result.returncode == 0


def test_validate_spec_prints_valid_result():
    result = cli("validate-spec", EXAMPLE_SPEC)
    assert "VALID" in result.stdout


def test_validate_spec_shows_spec_name():
    result = cli("validate-spec", EXAMPLE_SPEC)
    assert "spy-momentum-demo-v1" in result.stdout


def test_validate_spec_shows_universe():
    result = cli("validate-spec", EXAMPLE_SPEC)
    assert "SPY" in result.stdout


def test_validate_spec_shows_signal_count():
    result = cli("validate-spec", EXAMPLE_SPEC)
    assert "2" in result.stdout  # 2 signals


def test_validate_spec_shows_period_info():
    result = cli("validate-spec", EXAMPLE_SPEC)
    assert "2015" in result.stdout
    assert "2022" in result.stdout


def test_validate_spec_missing_file_exits_nonzero():
    result = cli("validate-spec", "nonexistent/path/spec.json")
    assert result.returncode != 0


def test_validate_spec_missing_file_writes_stderr():
    result = cli("validate-spec", "nonexistent/path/spec.json")
    assert "Error" in result.stderr


def test_validate_spec_invalid_spec_exits_nonzero(tmp_path):
    # Write a JSON file missing required fields
    bad = tmp_path / "bad.json"
    bad.write_text('{"name": "incomplete", "universe": []}')
    result = cli("validate-spec", str(bad))
    assert result.returncode != 0


def test_validate_spec_does_not_need_experiments_dir():
    # validate-spec should work without --experiments-dir
    result = subprocess.run(
        [PYTHON, "-m", "src.cli", "validate-spec", EXAMPLE_SPEC],
        capture_output=True,
        text=True,
        cwd=PROJECT_ROOT,
    )
    assert result.returncode == 0


# ---------------------------------------------------------------------------
# show-spec
# ---------------------------------------------------------------------------


def test_show_spec_exits_zero():
    result = cli("show-spec", EXAMPLE_SPEC)
    assert result.returncode == 0


def test_show_spec_stdout_is_valid_json():
    result = cli("show-spec", EXAMPLE_SPEC)
    data = json.loads(result.stdout)
    assert isinstance(data, dict)


def test_show_spec_json_contains_name():
    result = cli("show-spec", EXAMPLE_SPEC)
    data = json.loads(result.stdout)
    assert data["name"] == "spy-momentum-demo-v1"


def test_show_spec_json_contains_signals():
    result = cli("show-spec", EXAMPLE_SPEC)
    data = json.loads(result.stdout)
    assert len(data["signals"]) == 2


def test_show_spec_missing_file_exits_nonzero():
    result = cli("show-spec", "nonexistent/path/spec.json")
    assert result.returncode != 0


def test_show_spec_missing_file_writes_stderr():
    result = cli("show-spec", "nonexistent/path/spec.json")
    assert "Error" in result.stderr


# ---------------------------------------------------------------------------
# compile-spec
# ---------------------------------------------------------------------------


def test_compile_spec_exits_zero():
    result = cli("compile-spec", EXAMPLE_SPEC)
    assert result.returncode == 0


def test_compile_spec_prints_header():
    result = cli("compile-spec", EXAMPLE_SPEC)
    assert "Compiled Strategy IR" in result.stdout


def test_compile_spec_shows_spec_name():
    result = cli("compile-spec", EXAMPLE_SPEC)
    assert "spy-momentum-demo-v1" in result.stdout


def test_compile_spec_shows_symbols():
    result = cli("compile-spec", EXAMPLE_SPEC)
    assert "SPY" in result.stdout


def test_compile_spec_shows_frequency():
    result = cli("compile-spec", EXAMPLE_SPEC)
    assert "daily" in result.stdout


def test_compile_spec_shows_position_sizing_type():
    result = cli("compile-spec", EXAMPLE_SPEC)
    assert "full_position" in result.stdout


def test_compile_spec_shows_entry_conditions():
    result = cli("compile-spec", EXAMPLE_SPEC)
    assert "Entry conditions" in result.stdout


def test_compile_spec_shows_exit_conditions():
    result = cli("compile-spec", EXAMPLE_SPEC)
    assert "Exit conditions" in result.stdout


def test_compile_spec_ir_json_section_present():
    result = cli("compile-spec", EXAMPLE_SPEC)
    assert "IR JSON" in result.stdout


def test_compile_spec_stdout_contains_valid_json_block(tmp_path):
    result = cli("compile-spec", EXAMPLE_SPEC)
    # Extract the JSON block that starts after "--- IR JSON ---"
    lines = result.stdout.split("\n")
    json_start = next(i for i, line in enumerate(lines) if "IR JSON" in line) + 2
    json_text = "\n".join(lines[json_start:])
    data = json.loads(json_text)
    assert data["spec_name"] == "spy-momentum-demo-v1"
    assert "signals" in data
    assert "entry_conditions" in data
    assert "exit_conditions" in data


def test_compile_spec_missing_file_exits_nonzero():
    result = cli("compile-spec", "nonexistent/spec.json")
    assert result.returncode != 0


def test_compile_spec_missing_file_writes_stderr():
    result = cli("compile-spec", "nonexistent/spec.json")
    assert "Error" in result.stderr


def test_compile_spec_invalid_spec_exits_nonzero(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text('{"name": "incomplete-spec", "universe": []}')
    result = cli("compile-spec", str(bad))
    assert result.returncode != 0


def test_compile_spec_does_not_need_experiments_dir():
    result = subprocess.run(
        [PYTHON, "-m", "src.cli", "compile-spec", EXAMPLE_SPEC],
        capture_output=True,
        text=True,
        cwd=PROJECT_ROOT,
    )
    assert result.returncode == 0
