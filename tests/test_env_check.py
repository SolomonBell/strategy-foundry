"""Tests for src/environment/checks.py and the env-check CLI command.

All subprocess calls are mocked so these tests pass without Docker, lean-cli,
or any other external tool installed.  Each check function is tested in isolation.
"""

import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

from src.environment import (
    CheckResult,
    CheckStatus,
    check_docker_installed,
    check_docker_running,
    check_git_available,
    check_gitignore,
    check_lean_installed,
    check_project_writable,
    check_python_version,
    run_all_checks,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _proc(returncode: int = 0, stdout: str = "", stderr: str = "") -> MagicMock:
    """Build a mock subprocess.CompletedProcess."""
    m = MagicMock()
    m.returncode = returncode
    m.stdout = stdout
    m.stderr = stderr
    return m


def _cli(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "src.cli", *args],
        capture_output=True,
        text=True,
    )


# ---------------------------------------------------------------------------
# CheckStatus — shape
# ---------------------------------------------------------------------------


def test_check_status_is_str_enum():
    assert isinstance(CheckStatus.PASS, str)


def test_check_status_pass_value():
    assert CheckStatus.PASS.value == "pass"


def test_check_status_warn_value():
    assert CheckStatus.WARN.value == "warn"


def test_check_status_fail_value():
    assert CheckStatus.FAIL.value == "fail"


def test_check_status_three_members():
    assert len(CheckStatus) == 3


def test_check_status_round_trips():
    for m in CheckStatus:
        assert CheckStatus(m.value) == m


# ---------------------------------------------------------------------------
# CheckResult — construction
# ---------------------------------------------------------------------------


def test_check_result_required_fields():
    r = CheckResult("Test", CheckStatus.PASS, "ok")
    assert r.name == "Test"
    assert r.status == CheckStatus.PASS
    assert r.message == "ok"
    assert r.detail == ""


def test_check_result_with_detail():
    r = CheckResult("Test", CheckStatus.WARN, "missing", "Install it")
    assert r.detail == "Install it"


# ---------------------------------------------------------------------------
# check_python_version
# ---------------------------------------------------------------------------


def test_python_version_current_is_pass_or_warn():
    # Whatever Python is running this test, we get a valid status.
    result = check_python_version()
    assert result.status in (CheckStatus.PASS, CheckStatus.WARN)
    assert "." in result.message


def test_python_version_high_is_pass():
    with patch.object(sys, "version_info") as mock_vi:
        mock_vi.major, mock_vi.minor, mock_vi.micro = 3, 13, 0
        result = check_python_version()
    assert result.status == CheckStatus.PASS
    assert "3.13.0" in result.message


def test_python_version_311_is_pass():
    with patch.object(sys, "version_info") as mock_vi:
        mock_vi.major, mock_vi.minor, mock_vi.micro = 3, 11, 0
        result = check_python_version()
    assert result.status == CheckStatus.PASS


def test_python_version_310_is_warn():
    with patch.object(sys, "version_info") as mock_vi:
        mock_vi.major, mock_vi.minor, mock_vi.micro = 3, 10, 9
        result = check_python_version()
    assert result.status == CheckStatus.WARN
    assert "3.10.9" in result.message


def test_python_version_38_is_warn():
    with patch.object(sys, "version_info") as mock_vi:
        mock_vi.major, mock_vi.minor, mock_vi.micro = 3, 8, 0
        result = check_python_version()
    assert result.status == CheckStatus.WARN


def test_python_version_37_is_fail():
    with patch.object(sys, "version_info") as mock_vi:
        mock_vi.major, mock_vi.minor, mock_vi.micro = 3, 7, 16
        result = check_python_version()
    assert result.status == CheckStatus.FAIL


def test_python_version_fail_has_detail():
    with patch.object(sys, "version_info") as mock_vi:
        mock_vi.major, mock_vi.minor, mock_vi.micro = 3, 6, 0
        result = check_python_version()
    assert result.detail != ""


# ---------------------------------------------------------------------------
# check_docker_installed
# ---------------------------------------------------------------------------


def test_docker_installed_pass():
    with patch("shutil.which", return_value="/usr/local/bin/docker"):
        with patch("subprocess.run", return_value=_proc(0, "Docker version 24.0.5")):
            result = check_docker_installed()
    assert result.status == CheckStatus.PASS
    assert "Docker version 24.0.5" in result.message


def test_docker_installed_fail_not_in_path():
    with patch("shutil.which", return_value=None):
        result = check_docker_installed()
    assert result.status == CheckStatus.FAIL
    assert "Not found" in result.message


def test_docker_installed_fail_nonzero_exit():
    with patch("shutil.which", return_value="/usr/bin/docker"):
        with patch("subprocess.run", return_value=_proc(1, "", "error")):
            result = check_docker_installed()
    assert result.status == CheckStatus.FAIL


def test_docker_installed_fail_on_timeout():
    with patch("shutil.which", return_value="/usr/bin/docker"):
        with patch("subprocess.run", side_effect=subprocess.TimeoutExpired("docker", 5)):
            result = check_docker_installed()
    assert result.status == CheckStatus.FAIL
    assert "timed out" in result.message


def test_docker_installed_fail_on_file_not_found():
    with patch("shutil.which", return_value="/usr/bin/docker"):
        with patch("subprocess.run", side_effect=FileNotFoundError):
            result = check_docker_installed()
    assert result.status == CheckStatus.FAIL


def test_docker_installed_has_hint_when_not_found():
    with patch("shutil.which", return_value=None):
        result = check_docker_installed()
    assert result.detail != ""


# ---------------------------------------------------------------------------
# check_docker_running
# ---------------------------------------------------------------------------


def test_docker_running_pass():
    with patch("shutil.which", return_value="/usr/bin/docker"):
        with patch("subprocess.run", return_value=_proc(0)):
            result = check_docker_running()
    assert result.status == CheckStatus.PASS
    assert "responding" in result.message


def test_docker_running_fail_daemon_not_running():
    with patch("shutil.which", return_value="/usr/bin/docker"):
        with patch("subprocess.run", return_value=_proc(1)):
            result = check_docker_running()
    assert result.status == CheckStatus.FAIL
    assert "not running" in result.message.lower()


def test_docker_running_fail_docker_not_installed():
    with patch("shutil.which", return_value=None):
        result = check_docker_running()
    assert result.status == CheckStatus.FAIL


def test_docker_running_fail_on_timeout():
    with patch("shutil.which", return_value="/usr/bin/docker"):
        with patch("subprocess.run", side_effect=subprocess.TimeoutExpired("docker", 10)):
            result = check_docker_running()
    assert result.status == CheckStatus.FAIL
    assert "timed out" in result.message


def test_docker_running_fail_on_file_not_found():
    with patch("shutil.which", return_value="/usr/bin/docker"):
        with patch("subprocess.run", side_effect=FileNotFoundError):
            result = check_docker_running()
    assert result.status == CheckStatus.FAIL


def test_docker_running_fail_has_hint():
    with patch("shutil.which", return_value="/usr/bin/docker"):
        with patch("subprocess.run", return_value=_proc(1)):
            result = check_docker_running()
    assert result.detail != ""


# ---------------------------------------------------------------------------
# check_lean_installed
# ---------------------------------------------------------------------------


def test_lean_installed_pass():
    with patch("shutil.which", return_value="/usr/bin/lean"):
        with patch("subprocess.run", return_value=_proc(0, "1.0.0")):
            result = check_lean_installed()
    assert result.status == CheckStatus.PASS
    assert "1.0.0" in result.message


def test_lean_installed_warn_not_in_path():
    with patch("shutil.which", return_value=None):
        result = check_lean_installed()
    assert result.status == CheckStatus.WARN
    assert "Not installed" in result.message


def test_lean_installed_warn_nonzero_exit():
    with patch("shutil.which", return_value="/usr/bin/lean"):
        with patch("subprocess.run", return_value=_proc(1)):
            result = check_lean_installed()
    assert result.status == CheckStatus.WARN


def test_lean_installed_warn_on_timeout():
    with patch("shutil.which", return_value="/usr/bin/lean"):
        with patch("subprocess.run", side_effect=subprocess.TimeoutExpired("lean", 10)):
            result = check_lean_installed()
    assert result.status == CheckStatus.WARN


def test_lean_installed_warn_has_install_hint():
    with patch("shutil.which", return_value=None):
        result = check_lean_installed()
    assert "pip install lean" in result.detail


def test_lean_installed_uses_stderr_when_stdout_empty():
    with patch("shutil.which", return_value="/usr/bin/lean"):
        with patch("subprocess.run", return_value=_proc(0, stdout="", stderr="lean 1.2.3")):
            result = check_lean_installed()
    assert result.status == CheckStatus.PASS
    assert "1.2.3" in result.message


# ---------------------------------------------------------------------------
# check_git_available
# ---------------------------------------------------------------------------


def test_git_available_pass():
    with patch("shutil.which", return_value="/usr/bin/git"):
        with patch("subprocess.run", return_value=_proc(0, "git version 2.43.0")):
            result = check_git_available()
    assert result.status == CheckStatus.PASS
    assert "2.43.0" in result.message


def test_git_available_warn_not_in_path():
    with patch("shutil.which", return_value=None):
        result = check_git_available()
    assert result.status == CheckStatus.WARN


def test_git_available_warn_nonzero_exit():
    with patch("shutil.which", return_value="/usr/bin/git"):
        with patch("subprocess.run", return_value=_proc(1)):
            result = check_git_available()
    assert result.status == CheckStatus.WARN


def test_git_available_warn_on_timeout():
    with patch("shutil.which", return_value="/usr/bin/git"):
        with patch("subprocess.run", side_effect=subprocess.TimeoutExpired("git", 5)):
            result = check_git_available()
    assert result.status == CheckStatus.WARN


def test_git_available_warn_has_detail():
    with patch("shutil.which", return_value=None):
        result = check_git_available()
    assert result.detail != ""


# ---------------------------------------------------------------------------
# check_project_writable
# ---------------------------------------------------------------------------


def test_project_writable_pass(tmp_path):
    result = check_project_writable(tmp_path)
    assert result.status == CheckStatus.PASS
    assert str(tmp_path) in result.message


def test_project_writable_fail_nonexistent():
    result = check_project_writable(Path("/nonexistent/path/xyz123"))
    assert result.status == CheckStatus.FAIL
    assert "not found" in result.message.lower()


def test_project_writable_fail_not_writable(tmp_path):
    with patch("os.access", return_value=False):
        result = check_project_writable(tmp_path)
    assert result.status == CheckStatus.FAIL
    assert "Not writable" in result.message


def test_project_writable_fail_has_detail(tmp_path):
    with patch("os.access", return_value=False):
        result = check_project_writable(tmp_path)
    assert result.detail != ""


# ---------------------------------------------------------------------------
# check_gitignore
# ---------------------------------------------------------------------------


def test_gitignore_pass(tmp_path):
    with patch("shutil.which", return_value="/usr/bin/git"):
        with patch("subprocess.run", return_value=_proc(0)):
            result = check_gitignore("generated/", tmp_path)
    assert result.status == CheckStatus.PASS
    assert "Ignored" in result.message


def test_gitignore_fail_not_ignored(tmp_path):
    with patch("shutil.which", return_value="/usr/bin/git"):
        with patch("subprocess.run", return_value=_proc(1)):
            result = check_gitignore("generated/", tmp_path)
    assert result.status == CheckStatus.FAIL
    assert "Not in .gitignore" in result.message


def test_gitignore_fail_has_remediation(tmp_path):
    with patch("shutil.which", return_value="/usr/bin/git"):
        with patch("subprocess.run", return_value=_proc(1)):
            result = check_gitignore("generated/", tmp_path)
    assert "generated/" in result.detail


def test_gitignore_warn_not_in_git_repo(tmp_path):
    with patch("shutil.which", return_value="/usr/bin/git"):
        with patch("subprocess.run", return_value=_proc(128)):
            result = check_gitignore("generated/", tmp_path)
    assert result.status == CheckStatus.WARN


def test_gitignore_warn_git_not_available(tmp_path):
    with patch("shutil.which", return_value=None):
        result = check_gitignore("generated/", tmp_path)
    assert result.status == CheckStatus.WARN
    assert "git not available" in result.message


def test_gitignore_warn_on_timeout(tmp_path):
    with patch("shutil.which", return_value="/usr/bin/git"):
        with patch("subprocess.run", side_effect=subprocess.TimeoutExpired("git", 5)):
            result = check_gitignore("generated/", tmp_path)
    assert result.status == CheckStatus.WARN


def test_gitignore_name_includes_path(tmp_path):
    with patch("shutil.which", return_value="/usr/bin/git"):
        with patch("subprocess.run", return_value=_proc(0)):
            result = check_gitignore("experiments/", tmp_path)
    assert "experiments/" in result.name


# ---------------------------------------------------------------------------
# run_all_checks
# ---------------------------------------------------------------------------


def test_run_all_checks_returns_eight_results(tmp_path):
    with patch("shutil.which", return_value="/usr/bin/git"):
        with patch("subprocess.run", return_value=_proc(0, "ok")):
            results = run_all_checks(project_root=tmp_path)
    assert len(results) == 8


def test_run_all_checks_all_check_results(tmp_path):
    with patch("shutil.which", return_value="/usr/bin/git"):
        with patch("subprocess.run", return_value=_proc(0, "ok")):
            results = run_all_checks(project_root=tmp_path)
    for r in results:
        assert isinstance(r, CheckResult)


def test_run_all_checks_default_project_root():
    # Should not raise even with real subprocess calls mocked out.
    with patch("shutil.which", return_value=None):
        results = run_all_checks()
    assert len(results) == 8


def test_run_all_checks_names_are_unique(tmp_path):
    with patch("shutil.which", return_value=None):
        results = run_all_checks(project_root=tmp_path)
    names = [r.name for r in results]
    assert len(names) == len(set(names))


def test_run_all_checks_statuses_are_valid(tmp_path):
    with patch("shutil.which", return_value=None):
        results = run_all_checks(project_root=tmp_path)
    for r in results:
        assert r.status in (CheckStatus.PASS, CheckStatus.WARN, CheckStatus.FAIL)


# ---------------------------------------------------------------------------
# CLI: env-check
# ---------------------------------------------------------------------------


def test_cli_env_check_runs():
    result = _cli("env-check")
    assert result.returncode in (0, 1)  # 0=all ok, 1=some failed


def test_cli_env_check_contains_header():
    result = _cli("env-check")
    assert "Environment Check" in result.stdout


def test_cli_env_check_shows_python_version():
    result = _cli("env-check")
    assert "Python version" in result.stdout


def test_cli_env_check_shows_docker_installed():
    result = _cli("env-check")
    assert "Docker installed" in result.stdout


def test_cli_env_check_shows_docker_running():
    result = _cli("env-check")
    assert "Docker running" in result.stdout


def test_cli_env_check_shows_lean():
    result = _cli("env-check")
    assert "lean CLI" in result.stdout


def test_cli_env_check_shows_git():
    result = _cli("env-check")
    assert "git" in result.stdout


def test_cli_env_check_shows_project_writable():
    result = _cli("env-check")
    assert "Project root writable" in result.stdout


def test_cli_env_check_shows_gitignore_checks():
    result = _cli("env-check")
    assert "generated/" in result.stdout
    assert "experiments/" in result.stdout


def test_cli_env_check_shows_summary_line():
    result = _cli("env-check")
    assert "passed" in result.stdout
    assert "warning" in result.stdout
    assert "failed" in result.stdout


def test_cli_env_check_shows_pass_or_warn_or_fail():
    result = _cli("env-check")
    has_status = any(label in result.stdout for label in ("PASS", "WARN", "FAIL"))
    assert has_status


def test_cli_env_check_no_stderr():
    result = _cli("env-check")
    assert result.stderr == ""


def test_cli_env_check_python_version_passes():
    # The test Python itself must be >= 3.11, so PASS is expected.
    result = _cli("env-check")
    lines = result.stdout.splitlines()
    python_line = next((line for line in lines if "Python version" in line), "")
    assert "PASS" in python_line


def test_cli_env_check_gitignore_generated_passes():
    # generated/ is in .gitignore, so this should PASS if git is available.
    result = _cli("env-check")
    lines = result.stdout.splitlines()
    gen_line = next((line for line in lines if "generated/" in line), "")
    # Either PASS (git available, ignored) or WARN (git unavailable)
    assert "PASS" in gen_line or "WARN" in gen_line


def test_cli_env_check_gitignore_experiments_passes():
    result = _cli("env-check")
    lines = result.stdout.splitlines()
    exp_line = next((line for line in lines if "experiments/" in line), "")
    assert "PASS" in exp_line or "WARN" in exp_line
