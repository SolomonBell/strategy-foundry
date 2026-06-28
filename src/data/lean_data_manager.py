"""LeanDataManager — detects required LEAN data files before backtesting.

Phase 3B.4: data detection only.  This module does NOT download data,
call the QuantConnect API, or require credentials of any kind.

LEAN data directory structure (equities, USA)
---------------------------------------------
Daily bars:   data/equity/usa/daily/<symbol>.zip
Hourly bars:  data/equity/usa/hour/<symbol>.zip
Minute bars:  data/equity/usa/minute/<symbol>/      (directory-per-symbol)
Support:      data/equity/usa/map_files/            (ticker rename history)
              data/equity/usa/factor_files/         (split/dividend adjustments)

Usage
-----
    manager = LeanDataManager(Path("lean-workspace/data"))
    reqs    = manager.requirements_from_ir(ir)
    missing = manager.missing_requirements(reqs)
    print(manager.summarize_requirements(reqs))
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from src.compiler.ir import StrategyIR


# ---------------------------------------------------------------------------
# Resolution mapping (mirrors LeanProjectGenerator._resolution_from_frequency)
# ---------------------------------------------------------------------------

_FREQUENCY_TO_RESOLUTION: dict[str, str] = {
    "tick":    "tick",
    "second":  "second",
    "minute":  "minute",
    "hourly":  "hour",
    "hour":    "hour",
    "daily":   "daily",
    "weekly":  "daily",
    "monthly": "daily",
}

# Only equities/usa are supported in Phase 3B.4.
_DEFAULT_SECURITY_TYPE = "equity"
_DEFAULT_MARKET = "usa"


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LeanDataRequirement:
    """A single data file required by a strategy.

    Attributes:
        symbol:        Ticker, upper-cased (e.g. "SPY").
        market:        LEAN market identifier (e.g. "usa").
        security_type: LEAN security type (e.g. "equity").
        resolution:    LEAN resolution string (e.g. "daily", "hour").
        expected_path: Path to the data file/directory, relative to the LEAN
                       data root (e.g. "equity/usa/daily/spy.zip").
    """

    symbol: str
    market: str
    security_type: str
    resolution: str
    expected_path: str


@dataclass(frozen=True)
class LeanSupportRequirement:
    """A support-file directory required by LEAN (map_files, factor_files).

    Attributes:
        name:          Human-readable name (e.g. "map_files").
        expected_path: Directory path relative to the LEAN data root
                       (e.g. "equity/usa/map_files").
    """

    name: str
    expected_path: str


# ---------------------------------------------------------------------------
# Path builder
# ---------------------------------------------------------------------------


def _build_data_path(security_type: str, market: str, resolution: str, symbol: str) -> str:
    """Return the expected LEAN data path (relative to workspace root) for a symbol.

    The returned path always starts with ``data/`` so it can be joined directly
    onto the workspace root:  ``workspace_root / expected_path``.

    Daily and hourly data live in a single ZIP per symbol.
    Sub-daily resolutions (minute, second, tick) use a directory per symbol.
    """
    if resolution in ("daily", "hour"):
        return f"data/{security_type}/{market}/{resolution}/{symbol.lower()}.zip"
    # minute / second / tick — directory-based structure
    return f"data/{security_type}/{market}/{resolution}/{symbol.lower()}"


# ---------------------------------------------------------------------------
# LeanDataManager
# ---------------------------------------------------------------------------


class LeanDataManager:
    """Detects which LEAN data files are present or missing for a strategy.

    Args:
        lean_data_dir: Path to the LEAN workspace root — the directory that
                       contains ``lean.json`` and the ``data/`` subdirectory.
                       ``expected_path`` values on requirements are relative to
                       this root (they start with ``data/``).
    """

    def __init__(self, lean_data_dir: Path) -> None:
        self._lean_data_dir = Path(lean_data_dir)

    @property
    def lean_data_dir(self) -> Path:
        return self._lean_data_dir

    # ------------------------------------------------------------------
    # Requirements derivation
    # ------------------------------------------------------------------

    def requirements_from_ir(self, ir: StrategyIR) -> list[LeanDataRequirement]:
        """Return one LeanDataRequirement per symbol in the IR.

        All symbols are assumed to be USA equities.  Resolution is derived from
        ``ir.frequency`` using the same mapping used by the LEAN code generator.

        Args:
            ir: Compiled strategy IR.

        Returns:
            List of requirements, one per symbol, in IR order.
        """
        resolution = _FREQUENCY_TO_RESOLUTION.get(ir.frequency.lower(), "daily")
        reqs: list[LeanDataRequirement] = []
        for symbol in ir.symbols:
            path = _build_data_path(_DEFAULT_SECURITY_TYPE, _DEFAULT_MARKET, resolution, symbol)
            reqs.append(
                LeanDataRequirement(
                    symbol=symbol.upper(),
                    market=_DEFAULT_MARKET,
                    security_type=_DEFAULT_SECURITY_TYPE,
                    resolution=resolution,
                    expected_path=path,
                )
            )
        return reqs

    def support_requirements_from_ir(self, ir: StrategyIR) -> list[LeanSupportRequirement]:
        """Return support-file requirements inferred from the IR.

        For any strategy with equity symbols, LEAN needs ``map_files/`` and
        ``factor_files/`` directories for the USA equity market.

        Args:
            ir: Compiled strategy IR.

        Returns:
            List of LeanSupportRequirement instances (may be empty if the IR
            contains no equity symbols).
        """
        if not ir.symbols:
            return []
        base = f"data/{_DEFAULT_SECURITY_TYPE}/{_DEFAULT_MARKET}"
        return [
            LeanSupportRequirement(name="map_files", expected_path=f"{base}/map_files"),
            LeanSupportRequirement(name="factor_files", expected_path=f"{base}/factor_files"),
        ]

    # ------------------------------------------------------------------
    # Existence checks
    # ------------------------------------------------------------------

    def data_exists(self, requirement: LeanDataRequirement) -> bool:
        """Return True if the data file or directory for this requirement exists."""
        return (self._lean_data_dir / requirement.expected_path).exists()

    def support_exists(self, requirement: LeanSupportRequirement) -> bool:
        """Return True if the support directory exists."""
        return (self._lean_data_dir / requirement.expected_path).is_dir()

    # ------------------------------------------------------------------
    # Missing filters
    # ------------------------------------------------------------------

    def missing_requirements(
        self, requirements: list[LeanDataRequirement]
    ) -> list[LeanDataRequirement]:
        """Return only the requirements whose data files are absent."""
        return [r for r in requirements if not self.data_exists(r)]

    def missing_support_requirements(
        self, requirements: list[LeanSupportRequirement]
    ) -> list[LeanSupportRequirement]:
        """Return only the support requirements whose directories are absent."""
        return [r for r in requirements if not self.support_exists(r)]

    # ------------------------------------------------------------------
    # Formatting
    # ------------------------------------------------------------------

    def summarize_requirements(self, requirements: list[LeanDataRequirement]) -> str:
        """Format a human-readable list of data requirements and their status.

        Each line shows:
            ``  {symbol} {security_type} {market} {resolution}: {OK|MISSING} {expected_path}``

        Args:
            requirements: List of LeanDataRequirement instances.

        Returns:
            Multi-line string.  Returns ``"  (none)"`` when the list is empty.
        """
        if not requirements:
            return "  (none)"
        lines: list[str] = []
        for req in requirements:
            status = "OK" if self.data_exists(req) else "MISSING"
            lines.append(
                f"  {req.symbol} {req.security_type} {req.market} {req.resolution}:"
                f" {status} {req.expected_path}"
            )
        return "\n".join(lines)

    def summarize_support_requirements(self, requirements: list[LeanSupportRequirement]) -> str:
        """Format a human-readable list of support requirements and their status.

        Each line shows:
            ``  {name}: {OK|MISSING}``

        Args:
            requirements: List of LeanSupportRequirement instances.

        Returns:
            Multi-line string.  Returns ``"  (none)"`` when the list is empty.
        """
        if not requirements:
            return "  (none)"
        lines: list[str] = []
        for req in requirements:
            status = "OK" if self.support_exists(req) else "MISSING"
            lines.append(f"  {req.name}: {status}")
        return "\n".join(lines)
