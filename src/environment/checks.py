"""Environment readiness checks for Strategy Foundry.

Each check is a pure, independently callable function that returns a
CheckResult.  Checks never install anything, never start services, and
never require API keys.

Checks covered:
  - Python version        (>= 3.11 required)
  - Docker installed      (docker --version)
  - Docker running        (docker info)
  - lean CLI installed    (lean --version; WARN only — optional for real backtesting)
  - git available         (git --version; WARN only)
  - Project root writable (os.access)
  - generated/ ignored    (git check-ignore)
  - experiments/ ignored  (git check-ignore)
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

# Resolved when the module is imported; stable for the lifetime of the process.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


# ---------------------------------------------------------------------------
# Result types
# ---------------------------------------------------------------------------


class CheckStatus(str, Enum):
    PASS = "pass"
    WARN = "warn"
    FAIL = "fail"


@dataclass
class CheckResult:
    """Outcome of a single environment check.

    Attributes:
        name:    Short human-readable label displayed in the report.
        status:  PASS, WARN, or FAIL.
        message: One-line result text (version string, error reason, etc.).
        detail:  Optional second line with a hint or remediation step.
    """

    name: str
    status: CheckStatus
    message: str
    detail: str = field(default="")


# ---------------------------------------------------------------------------
# Individual checks
# ---------------------------------------------------------------------------


def check_python_version() -> CheckResult:
    """PASS if Python >= 3.11, WARN for 3.8–3.10, FAIL for < 3.8."""
    major = sys.version_info.major
    minor = sys.version_info.minor
    micro = sys.version_info.micro
    version_str = f"{major}.{minor}.{micro}"

    if (major, minor) >= (3, 11):
        return CheckResult("Python version", CheckStatus.PASS, version_str)
    if (major, minor) >= (3, 8):
        return CheckResult(
            "Python version",
            CheckStatus.WARN,
            version_str,
            "Python 3.11+ is recommended; 3.8–3.10 may work but are untested",
        )
    return CheckResult(
        "Python version",
        CheckStatus.FAIL,
        version_str,
        "Python 3.11 or higher is required",
    )


def check_docker_installed() -> CheckResult:
    """PASS if 'docker --version' succeeds, FAIL otherwise."""
    if shutil.which("docker") is None:
        return CheckResult(
            "Docker installed",
            CheckStatus.FAIL,
            "Not found",
            "Install Docker Desktop: https://www.docker.com/products/docker-desktop",
        )
    try:
        result = subprocess.run(
            ["docker", "--version"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if result.returncode == 0:
            return CheckResult(
                "Docker installed",
                CheckStatus.PASS,
                result.stdout.strip() or "docker found",
            )
        return CheckResult(
            "Docker installed",
            CheckStatus.FAIL,
            f"docker --version exited {result.returncode}",
            result.stderr.strip(),
        )
    except subprocess.TimeoutExpired:
        return CheckResult(
            "Docker installed",
            CheckStatus.FAIL,
            "docker --version timed out",
        )
    except FileNotFoundError:
        return CheckResult(
            "Docker installed",
            CheckStatus.FAIL,
            "docker command not found",
        )


def check_docker_running() -> CheckResult:
    """PASS if the Docker daemon responds to 'docker info', FAIL otherwise."""
    if shutil.which("docker") is None:
        return CheckResult(
            "Docker running",
            CheckStatus.FAIL,
            "Docker not installed",
        )
    try:
        result = subprocess.run(
            ["docker", "info"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if result.returncode == 0:
            return CheckResult(
                "Docker running",
                CheckStatus.PASS,
                "Docker daemon responding",
            )
        return CheckResult(
            "Docker running",
            CheckStatus.FAIL,
            "Docker daemon not running",
            "Start Docker Desktop and retry",
        )
    except subprocess.TimeoutExpired:
        return CheckResult(
            "Docker running",
            CheckStatus.FAIL,
            "docker info timed out after 10 s",
        )
    except FileNotFoundError:
        return CheckResult(
            "Docker running",
            CheckStatus.FAIL,
            "docker command not found",
        )


def check_lean_installed() -> CheckResult:
    """WARN (not FAIL) if lean-cli is absent — required for real LEAN backtesting."""
    if shutil.which("lean") is None:
        return CheckResult(
            "lean CLI",
            CheckStatus.WARN,
            "Not installed",
            "Required for real LEAN backtesting. Install: pip install lean",
        )
    try:
        result = subprocess.run(
            ["lean", "--version"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if result.returncode == 0:
            version = result.stdout.strip() or result.stderr.strip() or "lean found"
            return CheckResult("lean CLI", CheckStatus.PASS, version)
        return CheckResult(
            "lean CLI",
            CheckStatus.WARN,
            f"lean --version exited {result.returncode}",
            "Reinstall with: pip install --upgrade lean",
        )
    except subprocess.TimeoutExpired:
        return CheckResult(
            "lean CLI",
            CheckStatus.WARN,
            "lean --version timed out",
        )
    except FileNotFoundError:
        return CheckResult(
            "lean CLI",
            CheckStatus.WARN,
            "lean command not found",
        )


def check_git_available() -> CheckResult:
    """WARN (not FAIL) if git is absent — needed only for gitignore checks."""
    if shutil.which("git") is None:
        return CheckResult(
            "git",
            CheckStatus.WARN,
            "Not installed",
            "git is needed for .gitignore verification and version control",
        )
    try:
        result = subprocess.run(
            ["git", "--version"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if result.returncode == 0:
            return CheckResult("git", CheckStatus.PASS, result.stdout.strip())
        return CheckResult(
            "git",
            CheckStatus.WARN,
            f"git --version exited {result.returncode}",
        )
    except subprocess.TimeoutExpired:
        return CheckResult("git", CheckStatus.WARN, "git --version timed out")
    except FileNotFoundError:
        return CheckResult("git", CheckStatus.WARN, "git command not found")


def check_project_writable(project_root: Path) -> CheckResult:
    """PASS if project_root exists and is writable."""
    if not project_root.exists():
        return CheckResult(
            "Project root writable",
            CheckStatus.FAIL,
            f"Directory not found: {project_root}",
        )
    if os.access(project_root, os.W_OK):
        return CheckResult(
            "Project root writable",
            CheckStatus.PASS,
            str(project_root),
        )
    return CheckResult(
        "Project root writable",
        CheckStatus.FAIL,
        f"Not writable: {project_root}",
        "Check directory permissions",
    )


def check_gitignore(path: str, project_root: Path) -> CheckResult:
    """PASS if 'path' is listed in .gitignore, FAIL if not, WARN if git unavailable."""
    name = f"{path} git-ignored"
    if shutil.which("git") is None:
        return CheckResult(
            name,
            CheckStatus.WARN,
            "git not available — cannot verify",
        )
    try:
        result = subprocess.run(
            ["git", "check-ignore", "-q", path],
            capture_output=True,
            text=True,
            timeout=5,
            cwd=str(project_root),
        )
        if result.returncode == 0:
            return CheckResult(name, CheckStatus.PASS, "Ignored by .gitignore")
        if result.returncode == 1:
            return CheckResult(
                name,
                CheckStatus.FAIL,
                "Not in .gitignore",
                f"Add '{path}' to .gitignore",
            )
        # Exit code 128 means not in a git repo; other non-zero codes are unexpected.
        return CheckResult(
            name,
            CheckStatus.WARN,
            f"git check-ignore exited {result.returncode}",
            "Is this directory inside a git repository?",
        )
    except subprocess.TimeoutExpired:
        return CheckResult(name, CheckStatus.WARN, "git check-ignore timed out")
    except FileNotFoundError:
        return CheckResult(name, CheckStatus.WARN, "git command not found")


# ---------------------------------------------------------------------------
# Aggregate runner
# ---------------------------------------------------------------------------


def run_all_checks(project_root: Path | None = None) -> list[CheckResult]:
    """Run all environment checks and return results in display order.

    Args:
        project_root: Repository root used for writability and gitignore checks.
                      Defaults to the auto-detected project root.
    """
    root = project_root if project_root is not None else _PROJECT_ROOT
    return [
        check_python_version(),
        check_docker_installed(),
        check_docker_running(),
        check_lean_installed(),
        check_git_available(),
        check_project_writable(root),
        check_gitignore("generated/", root),
        check_gitignore("experiments/", root),
    ]
