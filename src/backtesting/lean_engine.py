"""LeanBacktestEngine — runs a generated LEAN project using the lean CLI.

Lifecycle
---------
    engine = LeanBacktestEngine(workspace_dir=Path("lean-workspace"))
    engine.prepare(ir, gc)        # writes project files + ensures workspace
    engine.run()                  # calls 'lean backtest' via subprocess
    result = engine.collect_results()
    engine.cleanup()              # no-op by default

Workspace requirements
----------------------
The lean CLI (v1.0.x+) requires a ``lean.json`` in the workspace root that
includes a ``job-organization-id`` field.  ``prepare()`` calls
``ensure_lean_workspace()`` which:

  * Creates the directory if missing.
  * Writes a new ``lean.json`` (with ``job-organization-id: "local"``) if none
    exists.
  * Patches an existing ``lean.json`` that is missing ``job-organization-id``
    (old format) by adding the field — preserving all other content.
  * Leaves an existing, fully-initialized ``lean.json`` untouched (e.g. one
    created by ``lean init`` with a real org ID).

The ``"local"`` sentinel satisfies the lean CLI validation for purely local
backtests.  It is never sent to the QuantConnect API unless you pass
``--data-provider-historical``.

``lean backtest`` is invoked with ``cwd=workspace_dir``, so the CLI discovers
``lean.json`` by walking up from the current directory — the same way a user
would run it manually.  Projects are written directly into the workspace root
so that ``lean backtest <project-name>`` (no subdirectory prefix) works.

Result parsing
--------------
After a successful run, LEAN writes a JSON result file to the output directory:
  ``<output_dir>/config``  — JSON with ``{"id": <int>}``
  ``<output_dir>/<id>.json`` — full backtest result including Statistics dict

Parsed metric keys (from LEAN ``Statistics`` dict):
  total_trades, net_profit_pct, cagr_pct, sharpe_ratio, max_drawdown_pct

All metric values are stored as floats in
``BacktestExecutionResult.metrics``.  Unparseable or missing values are
silently omitted rather than raising.

Docker image
------------
lean CLI pulls ``quantconnect/lean:latest`` on first use (≈5 GB).
Pass ``no_pull=True`` to skip the pull and use whatever image is cached.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.backtesting.base import BacktestEngine
from src.backtesting.results import BacktestExecutionResult, BacktestStatus
from src.compiler.ir import StrategyIR
from src.generators.base import GeneratedCode
from src.generators.lean import write_lean_project


# ---------------------------------------------------------------------------
# Workspace helpers
# ---------------------------------------------------------------------------

_MINIMAL_LEAN_JSON: dict[str, Any] = {
    "data-folder": "data",
    # Required by lean CLI v1.0.x+ to distinguish a modern workspace from an
    # old-format root.  The value "local" is a sentinel for purely local
    # backtests — it is never sent to the QC API unless a data provider is
    # explicitly configured.
    "job-organization-id": "local",
}


def is_lean_workspace_initialized(workspace_dir: Path) -> bool:
    """Return True if workspace_dir contains a lean.json with an organization ID.

    The lean CLI (v1.0.x+) requires ``job-organization-id`` (or the legacy
    ``organization-id``) in the workspace ``lean.json``.  An existing file
    without this field is considered "old format" and will be patched by
    ``ensure_lean_workspace()``.

    Args:
        workspace_dir: Directory to inspect.

    Returns:
        True if the workspace is properly initialized, False otherwise.
    """
    lean_json = workspace_dir / "lean.json"
    if not lean_json.exists():
        return False
    try:
        cfg = json.loads(lean_json.read_text(encoding="utf-8"))
        return bool(cfg.get("job-organization-id") or cfg.get("organization-id"))
    except (json.JSONDecodeError, OSError):
        return False


def ensure_lean_workspace(workspace_dir: Path) -> Path:
    """Create or repair a lean CLI workspace at workspace_dir.

    Behaviour:
      * Creates workspace_dir if it does not exist.
      * If no ``lean.json`` exists: writes ``_MINIMAL_LEAN_JSON``.
      * If ``lean.json`` exists but lacks ``job-organization-id`` (old format):
        patches the file in place, preserving all existing keys.
      * If ``lean.json`` exists and already has ``job-organization-id``: leaves
        it untouched (respects a ``lean init``-created config).
      * Always ensures ``data/`` exists inside the workspace.

    Args:
        workspace_dir: Directory that will serve as the LEAN CLI root.

    Returns:
        Path to the lean.json file.
    """
    workspace_dir.mkdir(parents=True, exist_ok=True)
    lean_json_path = workspace_dir / "lean.json"

    if lean_json_path.exists():
        try:
            cfg: dict[str, Any] = json.loads(lean_json_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            cfg = {}

        if not (cfg.get("job-organization-id") or cfg.get("organization-id")):
            # Old-format workspace — patch in the required field
            cfg["job-organization-id"] = "local"
            lean_json_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        # else: already initialized — leave it alone
    else:
        lean_json_path.write_text(
            json.dumps(_MINIMAL_LEAN_JSON, indent=2), encoding="utf-8"
        )

    (workspace_dir / "data").mkdir(exist_ok=True)
    return lean_json_path


# ---------------------------------------------------------------------------
# Result-file parser
# ---------------------------------------------------------------------------

def _parse_pct(value: str) -> float:
    """Convert '12.34%' or '-5.00%' to a plain float (12.34 or -5.0)."""
    cleaned = value.strip().rstrip("%").replace(",", "")
    return float(cleaned)


# Maps statistics dict keys (string-formatted) to (metric_name, converter).
# Note: LEAN uses "Total Orders" (not "Total Trades") for trade count.
_STAT_PARSERS: dict[str, tuple[str, Any]] = {
    "Total Orders":              ("total_trades",      float),
    "Net Profit":                ("net_profit_pct",    _parse_pct),
    "Compounding Annual Return": ("cagr_pct",          _parse_pct),
    "Sharpe Ratio":              ("sharpe_ratio",      float),
    "Drawdown":                  ("max_drawdown_pct",  _parse_pct),
}

# Maps totalPerformance.portfolioStatistics keys (decimal form) to
# (metric_name, converter).  Used to fill any metrics absent from statistics.
_PORTFOLIO_STAT_PARSERS: dict[str, tuple[str, Any]] = {
    "totalNetProfit":          ("net_profit_pct",  lambda v: float(v) * 100),
    "compoundingAnnualReturn": ("cagr_pct",        lambda v: float(v) * 100),
    "sharpeRatio":             ("sharpe_ratio",    float),
    "drawdown":                ("max_drawdown_pct", lambda v: float(v) * 100),
}


def find_result_file(output_dir: Path) -> Path | None:
    """Locate the LEAN backtest result JSON inside output_dir.

    LEAN writes:
      output_dir/config   — ``{"id": <int>}``
      output_dir/<id>.json — full result

    Falls back to scanning for the first .json file if config is absent.

    Returns:
        Path to the result file, or None if not found.
    """
    config_path = output_dir / "config"
    if config_path.exists():
        try:
            cfg = json.loads(config_path.read_text(encoding="utf-8"))
            backtest_id = cfg.get("id")
            if backtest_id is not None:
                candidate = output_dir / f"{backtest_id}.json"
                if candidate.exists():
                    return candidate
        except (json.JSONDecodeError, KeyError):
            pass

    # Fallback: first .json file that is not named "config"
    for p in sorted(output_dir.glob("*.json")):
        if p.stem != "config":
            return p
    return None


def parse_lean_result(result_file: Path) -> dict[str, float]:
    """Extract numeric metrics from a LEAN backtest result JSON.

    Parsing order (later sources override earlier ones for the same key):

    1. ``statistics`` / ``Statistics`` dict — string-formatted values such as
       ``"4.891%"``.  Covers net_profit_pct, cagr_pct, sharpe_ratio,
       max_drawdown_pct, and total_trades (via ``"Total Orders"`` key).

    2. ``totalPerformance.tradeStatistics.totalNumberOfTrades`` — integer
       count of *completed* round-trip trades.  This is the preferred source
       for ``total_trades`` and overrides the ``"Total Orders"`` value from
       statistics (which counts individual order legs, not round-trips).

    3. ``totalPerformance.portfolioStatistics`` — decimal values that fill any
       metrics not already parsed from statistics.  Does *not* override values
       already present.

    Returns:
        Dict of metric_name → float.  Keys with unparseable values are
        silently omitted.
    """
    try:
        data = json.loads(result_file.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}

    metrics: dict[str, float] = {}

    # 1. statistics dict (string-formatted, covers all standard metrics)
    statistics: dict[str, str] = {}
    for key in ("Statistics", "statistics"):
        if key in data and isinstance(data[key], dict):
            statistics = data[key]
            break

    for stat_key, (metric_name, converter) in _STAT_PARSERS.items():
        raw = statistics.get(stat_key)
        if raw is None:
            continue
        try:
            metrics[metric_name] = converter(str(raw))
        except (ValueError, TypeError):
            pass

    # 2. Prefer tradeStatistics.totalNumberOfTrades (completed round-trips)
    total_performance = data.get("totalPerformance", {})
    trade_stats = total_performance.get("tradeStatistics", {})
    raw_n = trade_stats.get("totalNumberOfTrades")
    if raw_n is not None:
        try:
            metrics["total_trades"] = float(raw_n)
        except (ValueError, TypeError):
            pass

    # 3. portfolioStatistics fills any metrics not yet parsed (decimal form)
    portfolio_stats = total_performance.get("portfolioStatistics", {})
    for ps_key, (metric_name, converter) in _PORTFOLIO_STAT_PARSERS.items():
        if metric_name in metrics:
            continue  # already populated; don't override
        raw = portfolio_stats.get(ps_key)
        if raw is None:
            continue
        try:
            metrics[metric_name] = converter(str(raw))
        except (ValueError, TypeError):
            pass

    return metrics


# ---------------------------------------------------------------------------
# LeanBacktestEngine
# ---------------------------------------------------------------------------


class LeanBacktestEngine(BacktestEngine):
    """Runs a generated LEAN project locally using the lean CLI + Docker.

    Args:
        workspace_dir: Directory for the lean.json and data/ folder.
            Defaults to ``lean-workspace/`` next to the generated project.
        projects_dir: Directory where LEAN projects are written.
            Defaults to ``workspace_dir/projects``.
        no_pull: If True, pass ``--no-update`` to lean so Docker does not
            pull the latest LEAN image before running.  Useful for offline
            use or tests.
        lean_executable: Path to the lean CLI binary.  Defaults to ``lean``
            (resolved from PATH).
        timeout: Maximum seconds to wait for the backtest subprocess.
            None means no timeout.
    """

    def __init__(
        self,
        workspace_dir: Path | None = None,
        projects_dir: Path | None = None,
        no_pull: bool = False,
        lean_executable: str = "lean",
        timeout: int | None = 600,
    ) -> None:
        self._workspace_dir = workspace_dir
        self._projects_dir = projects_dir
        self._no_pull = no_pull
        self._lean_executable = lean_executable
        self._timeout = timeout

        # State set by prepare()
        self._ir: StrategyIR | None = None
        self._gc: GeneratedCode | None = None
        self._project_dir: Path | None = None
        self._output_dir: Path | None = None
        self._lean_config_path: Path | None = None

        # State set by run()
        self._proc_result: subprocess.CompletedProcess | None = None
        self._start_time: datetime | None = None
        self._end_time: datetime | None = None

    # ------------------------------------------------------------------
    # BacktestEngine interface
    # ------------------------------------------------------------------

    @property
    def engine_name(self) -> str:
        return "lean"

    @property
    def is_executable(self) -> bool:
        return True

    def prepare(self, ir: StrategyIR, gc: GeneratedCode) -> None:
        """Write the LEAN project and ensure the workspace lean.json exists.

        Projects are written directly into the workspace root (or into
        ``projects_dir`` if provided) so that ``lean backtest <project-name>``
        works without any subdirectory prefix when run from the workspace.

        Args:
            ir: The StrategyIR to backtest.
            gc: Generated LEAN code from LeanProjectGenerator.generate(ir).

        Raises:
            ValueError: If gc.target != 'lean'.
        """
        if gc.target != "lean":
            raise ValueError(
                f"LeanBacktestEngine requires GeneratedCode with target='lean', "
                f"got target='{gc.target}'"
            )

        self._ir = ir
        self._gc = gc

        # Resolve workspace and ensure it is a valid lean CLI root
        ws = (self._workspace_dir or Path("lean-workspace")).resolve()
        self._lean_config_path = ensure_lean_workspace(ws)

        # Write project into workspace root (or custom projects_dir for tests)
        projects_root = self._projects_dir if self._projects_dir is not None else ws
        self._project_dir = write_lean_project(ir, gc, projects_root)

        # Output directory: <project>/backtests/<timestamp>
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%d_%H-%M-%S")
        self._output_dir = self._project_dir / "backtests" / ts

    def run(self) -> None:
        """Execute the LEAN backtest via subprocess.

        Runs ``lean backtest <project>`` from the workspace directory so the
        CLI discovers ``lean.json`` naturally by walking up from ``cwd``.
        If the project lives inside the workspace, a relative name is used
        (matching what a user would type manually).  If ``projects_dir`` was
        set to a path outside the workspace, the absolute path is used.

        Raises:
            RuntimeError: If prepare() has not been called.
            subprocess.TimeoutExpired: If the backtest exceeds timeout.
        """
        if self._project_dir is None or self._lean_config_path is None:
            raise RuntimeError("prepare() must be called before run()")

        workspace = self._lean_config_path.parent

        # Use a relative project name when the project is inside the workspace
        # so the invocation mirrors what a user would type manually.
        if self._project_dir.is_relative_to(workspace):
            project_arg = str(self._project_dir.relative_to(workspace))
        else:
            project_arg = str(self._project_dir)

        cmd = [
            self._lean_executable,
            "backtest",
            project_arg,
            "--output", str(self._output_dir),
        ]
        if self._no_pull:
            cmd.append("--no-update")

        self._start_time = datetime.now(timezone.utc)
        try:
            self._proc_result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=self._timeout,
                cwd=str(workspace),
            )
        finally:
            self._end_time = datetime.now(timezone.utc)

    def collect_results(self) -> BacktestExecutionResult:
        """Build a BacktestExecutionResult from the subprocess output and result files.

        Returns:
            BacktestExecutionResult with status, metrics, stdout, stderr, timing.

        Raises:
            RuntimeError: If run() has not been called.
        """
        if self._proc_result is None or self._ir is None:
            raise RuntimeError("run() must be called before collect_results()")

        proc = self._proc_result
        exit_code = proc.returncode

        # Determine status
        if exit_code == 0:
            status = BacktestStatus.COMPLETED
        else:
            status = BacktestStatus.FAILED

        # Parse metrics from result file
        metrics: dict[str, float] = {}
        artifacts: dict[str, str] = {}
        warnings: list[str] = []
        errors: list[str] = []

        if self._output_dir and self._output_dir.exists():
            result_file = find_result_file(self._output_dir)
            if result_file is not None:
                metrics = parse_lean_result(result_file)
                artifacts["result_json"] = str(result_file)
            else:
                warnings.append(
                    f"No result JSON found in output directory: {self._output_dir}"
                )
        elif status == BacktestStatus.COMPLETED:
            warnings.append("Output directory does not exist after successful run")

        if exit_code != 0:
            errors.append(f"lean backtest exited with code {exit_code}")

        # Capture lean error lines from stderr
        for line in (proc.stderr or "").splitlines():
            stripped = line.strip()
            if stripped.lower().startswith("error"):
                errors.append(stripped)

        return BacktestExecutionResult(
            engine_name=self.engine_name,
            strategy_name=self._ir.spec_name,
            status=status,
            start_time=self._start_time,
            end_time=self._end_time,
            stdout=proc.stdout or "",
            stderr=proc.stderr or "",
            artifacts=artifacts,
            metrics=metrics,
            warnings=warnings,
            errors=errors,
        )

    def cleanup(self) -> None:
        """No-op — output files are kept for inspection."""


# ---------------------------------------------------------------------------
# Availability check
# ---------------------------------------------------------------------------


def lean_cli_available() -> bool:
    """Return True if the lean CLI is installed and on PATH."""
    return shutil.which("lean") is not None


def lean_docker_image_available() -> bool:
    """Return True if the quantconnect/lean Docker image is cached locally."""
    docker = shutil.which("docker")
    if not docker:
        return False
    try:
        result = subprocess.run(
            [docker, "images", "quantconnect/lean", "-q"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        return bool(result.stdout.strip())
    except (subprocess.TimeoutExpired, OSError):
        return False
