"""Curated universe catalog for Strategy Foundry.

Defines the approved set of ticker symbols and named universe baskets that
AI-generated strategies are allowed to use. The LLM must choose from this
catalog — arbitrary tickers are rejected by the validator.

Public API:
    approved_symbols()           -> set[str]
    approved_universes()         -> dict[str, UniverseModel]
    get_universe(name)           -> UniverseModel
    validate_symbols(symbols)    -> list[str]
    resolve_universe_choice(...)  -> UniverseModel
"""

from __future__ import annotations

import copy
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

from src.universe.model import UniverseModel


# ---------------------------------------------------------------------------
# Symbol sets
# ---------------------------------------------------------------------------

_SINGLE_SYMBOL_ETFS: frozenset[str] = frozenset(
    {"SPY", "QQQ", "IWM", "DIA", "TLT", "GLD"}
)

_SECTOR_ETFS: frozenset[str] = frozenset(
    {"XLK", "XLF", "XLE", "XLV", "XLU", "XLP", "XLY", "XLI", "XLB", "XLC", "XLRE"}
)

_ALL_APPROVED: frozenset[str] = _SINGLE_SYMBOL_ETFS | _SECTOR_ETFS


# ---------------------------------------------------------------------------
# Named basket definitions
# ---------------------------------------------------------------------------

_BASKET_DEFINITIONS: dict[str, dict] = {
    "core_us_equity": {
        "description": "Core US equity ETF basket covering large, mid, and small caps.",
        "universe_type": "etf_basket",
        "symbols": ["SPY", "QQQ", "IWM", "DIA"],
        "benchmark": "SPY",
    },
    "risk_on_off": {
        "description": "Risk-on / risk-off basket: US equities, Treasuries, and gold.",
        "universe_type": "etf_basket",
        "symbols": ["SPY", "QQQ", "TLT", "GLD"],
        "benchmark": "SPY",
    },
    "sector_rotation": {
        "description": "Full GICS sector ETF basket for sector rotation strategies.",
        "universe_type": "sector_etf",
        "symbols": [
            "XLK", "XLF", "XLE", "XLV", "XLU",
            "XLP", "XLY", "XLI", "XLB", "XLC", "XLRE",
        ],
        "benchmark": "SPY",
    },
    "defensive_sectors": {
        "description": "Defensive sector ETFs: Utilities, Consumer Staples, Healthcare.",
        "universe_type": "sector_etf",
        "symbols": ["XLU", "XLP", "XLV"],
        "benchmark": "XLU",
    },
    "growth_sectors": {
        "description": (
            "Growth sector ETFs: Technology, Consumer Discretionary, Communication."
        ),
        "universe_type": "sector_etf",
        "symbols": ["XLK", "XLY", "XLC"],
        "benchmark": "XLK",
    },
}


def _build_catalog() -> dict[str, UniverseModel]:
    return {
        name: UniverseModel(
            name=name,
            description=defn["description"],
            universe_type=defn["universe_type"],
            symbols=list(defn["symbols"]),
            benchmark=defn["benchmark"],
        )
        for name, defn in _BASKET_DEFINITIONS.items()
    }


_CATALOG: dict[str, UniverseModel] = _build_catalog()


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


_EXTRA = ContextVar("extra_symbols", default=frozenset())


@contextmanager
def with_watchlist(symbols):
    """Allow only explicitly requested watchlist additions for this execution."""
    from src.data.providers import checked_symbol
    source = Path(__file__).resolve().parents[2] / "examples" / "us-watchlist.txt"
    watchlist = {checked_symbol(line) for line in source.read_text().splitlines() if line.strip()}
    requested = frozenset(checked_symbol(s) for s in symbols)
    unknown = requested - watchlist - _ALL_APPROVED
    if unknown:
        raise ValueError(f"Outside extended watchlist: {sorted(unknown)}")
    token = _EXTRA.set(requested - _ALL_APPROVED)
    try:
        yield
    finally:
        _EXTRA.reset(token)


def approved_symbols() -> set[str]:
    """Return the set of all approved ticker symbols (uppercase)."""
    return set(_ALL_APPROVED | _EXTRA.get())


def approved_universes() -> dict[str, UniverseModel]:
    """Return deep copies of all approved named universe baskets keyed by name."""
    return {name: copy.deepcopy(um) for name, um in _CATALOG.items()}


def get_universe(name: str) -> UniverseModel:
    """Return a deep copy of the named universe basket.

    Args:
        name: Catalog basket name (exact, case-sensitive).

    Returns:
        A deep copy of the UniverseModel (mutating the copy is safe).

    Raises:
        KeyError: If name is not in the catalog.
    """
    if name not in _CATALOG:
        raise KeyError(
            f"Universe {name!r} not found in catalog. "
            f"Available: {sorted(_CATALOG)}"
        )
    return copy.deepcopy(_CATALOG[name])


def validate_symbols(symbols: list[str]) -> list[str]:
    """Return a list of error strings for symbols not in the approved catalog.

    Matching is case-insensitive (each symbol is normalised to uppercase
    before checking). An empty list means all symbols are approved.

    Args:
        symbols: Ticker strings to validate.

    Returns:
        One error string per unknown symbol; empty list when all are approved.
    """
    errors: list[str] = []
    for s in symbols:
        if s.strip().upper() not in approved_symbols():
            errors.append(
                f"symbol {s!r} is not in the approved universe catalog; "
                f"use one of: {sorted(approved_symbols())}"
            )
    return errors


def resolve_universe_choice(choice: str | list[str]) -> UniverseModel:
    """Resolve a universe choice string or symbol list to a UniverseModel.

    Resolution order for a str argument:
        1. Case-insensitive catalog basket name lookup (e.g. "risk_on_off").
        2. Case-insensitive single approved symbol (e.g. "SPY").

    For a list argument every symbol must be in the approved set.

    Args:
        choice: A basket name, a single ticker, or a list of approved tickers.

    Returns:
        A UniverseModel (copied from catalog for named baskets; new object for
        symbol lists and single-symbol strings).

    Raises:
        ValueError: If choice is unrecognised or contains unapproved symbols.
    """
    if isinstance(choice, str):
        stripped = choice.strip()
        # Case-insensitive basket lookup (catalog keys are lowercase)
        lower = stripped.lower()
        if lower in _CATALOG:
            return copy.deepcopy(_CATALOG[lower])
        # Case-insensitive single-symbol lookup
        upper = stripped.upper()
        if upper in approved_symbols():
            return UniverseModel.create_single_symbol(upper)
        raise ValueError(
            f"Unknown universe choice {choice!r}: not a catalog basket name "
            f"({sorted(_CATALOG)}) and not an approved symbol ({sorted(approved_symbols())})"
        )

    # List of symbols
    errors = validate_symbols(list(choice))
    if errors:
        raise ValueError(
            f"resolve_universe_choice: {len(errors)} unknown symbol(s): "
            + "; ".join(errors)
        )
    normalised = [s.strip().upper() for s in choice]
    if len(normalised) == 1:
        return UniverseModel.create_single_symbol(normalised[0])
    return UniverseModel.create_etf_basket(normalised)
