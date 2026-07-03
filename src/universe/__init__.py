"""Universe package — structured investable universe models for Strategy Foundry.

Public surface:
    UniverseModel              — structured universe specification (from .model)
    approved_symbols()         — set of all approved ticker symbols
    approved_universes()       — dict of named basket UniverseModels
    get_universe(name)         — named basket lookup (KeyError on unknown)
    validate_symbols(symbols)  — list of errors for unapproved tickers
    resolve_universe_choice()  — resolve a basket name or symbol list
"""

from src.universe.catalog import (
    approved_symbols,
    approved_universes,
    get_universe,
    resolve_universe_choice,
    validate_symbols,
)
from src.universe.model import UniverseModel

__all__ = [
    "UniverseModel",
    "approved_symbols",
    "approved_universes",
    "get_universe",
    "resolve_universe_choice",
    "validate_symbols",
]
