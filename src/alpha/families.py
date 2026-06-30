"""Alpha factor family classification — Phase 18B.

Maps each AlphaFactorType to a broad investment-thesis family.
The mapping is deterministic: identical inputs always produce identical output.

No LLM calls.  No network.  No side effects.

Exports:
    AlphaFactorFamily   Enum of broad factor families.
    FACTOR_FAMILY       Mapping from AlphaFactorType → AlphaFactorFamily.
    factor_family       Helper that returns the family for a given type.
"""

from __future__ import annotations

from enum import Enum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.alpha.model import AlphaFactorType


class AlphaFactorFamily(str, Enum):
    """Broad investment-thesis family for an AlphaFactor.

    Values:
        TREND:           Factors that exploit persistent price direction
                         (MOMENTUM, RETURN_LOOKBACK, SMA_DISTANCE).
        MEAN_REVERSION:  Factors that exploit price reversion to equilibrium
                         (RSI, MEAN_REVERSION).
        VOLATILITY:      Factors that measure or respond to price variability
                         (HISTORICAL_VOLATILITY, ATR, VOLATILITY).
        VOLUME:          Factors based on trading-volume signals
                         (VOLUME_SURPRISE).
    """

    TREND = "trend"
    MEAN_REVERSION = "mean_reversion"
    VOLATILITY = "volatility"
    VOLUME = "volume"


def _build_family_map() -> "dict[AlphaFactorType, AlphaFactorFamily]":
    """Build the factor-type → family mapping lazily to avoid circular imports."""
    from src.alpha.model import AlphaFactorType

    return {
        AlphaFactorType.MOMENTUM: AlphaFactorFamily.TREND,
        AlphaFactorType.RETURN_LOOKBACK: AlphaFactorFamily.TREND,
        AlphaFactorType.SMA_DISTANCE: AlphaFactorFamily.TREND,
        AlphaFactorType.MEAN_REVERSION: AlphaFactorFamily.MEAN_REVERSION,
        AlphaFactorType.RSI: AlphaFactorFamily.MEAN_REVERSION,
        AlphaFactorType.VOLATILITY: AlphaFactorFamily.VOLATILITY,
        AlphaFactorType.HISTORICAL_VOLATILITY: AlphaFactorFamily.VOLATILITY,
        AlphaFactorType.ATR: AlphaFactorFamily.VOLATILITY,
        AlphaFactorType.VOLUME_SURPRISE: AlphaFactorFamily.VOLUME,
    }


_FAMILY_MAP: "dict[AlphaFactorType, AlphaFactorFamily] | None" = None


def _get_family_map() -> "dict[AlphaFactorType, AlphaFactorFamily]":
    global _FAMILY_MAP
    if _FAMILY_MAP is None:
        _FAMILY_MAP = _build_family_map()
    return _FAMILY_MAP


def factor_family(factor_type: "AlphaFactorType") -> AlphaFactorFamily | None:
    """Return the AlphaFactorFamily for *factor_type*, or None if unknown."""
    return _get_family_map().get(factor_type)


# Public mapping — populated on first access via the module-level singleton.
# Prefer calling factor_family() directly; this dict is provided for
# iteration / inspection.
class _FamilyMapProxy:
    """Lazy proxy that exposes FACTOR_FAMILY as a plain dict after first import."""

    def get(self, key: "AlphaFactorType", default: AlphaFactorFamily | None = None) -> AlphaFactorFamily | None:
        return _get_family_map().get(key, default)

    def __getitem__(self, key: "AlphaFactorType") -> AlphaFactorFamily:
        return _get_family_map()[key]

    def __contains__(self, key: object) -> bool:
        return key in _get_family_map()

    def items(self):  # type: ignore[override]
        return _get_family_map().items()

    def keys(self):  # type: ignore[override]
        return _get_family_map().keys()

    def values(self):  # type: ignore[override]
        return _get_family_map().values()


FACTOR_FAMILY: "_FamilyMapProxy" = _FamilyMapProxy()
