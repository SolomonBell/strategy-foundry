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
