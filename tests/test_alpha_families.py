"""Tests for AlphaFactorFamily and FACTOR_FAMILY mapping — Phase 18B.

Coverage:
  - AlphaFactorFamily enum values (all four families).
  - FACTOR_FAMILY maps all AlphaFactorType values.
  - Correct family assignments for each factor type.
  - factor_family() helper returns same result as FACTOR_FAMILY mapping.
  - Package-level exports work.
  - Deterministic: same input always returns same family.
  - No LLM calls.  No network.
"""

from __future__ import annotations

import socket

from src.alpha.families import FACTOR_FAMILY, AlphaFactorFamily, factor_family
from src.alpha.model import AlphaFactorType


# ---------------------------------------------------------------------------
# AlphaFactorFamily enum
# ---------------------------------------------------------------------------


def test_family_trend_value():
    assert AlphaFactorFamily.TREND.value == "trend"


def test_family_mean_reversion_value():
    assert AlphaFactorFamily.MEAN_REVERSION.value == "mean_reversion"


def test_family_volatility_value():
    assert AlphaFactorFamily.VOLATILITY.value == "volatility"


def test_family_volume_value():
    assert AlphaFactorFamily.VOLUME.value == "volume"


def test_family_enum_has_exactly_four_members():
    assert len(AlphaFactorFamily) == 4


def test_family_enum_round_trips_from_value():
    assert AlphaFactorFamily("trend") is AlphaFactorFamily.TREND
    assert AlphaFactorFamily("mean_reversion") is AlphaFactorFamily.MEAN_REVERSION
    assert AlphaFactorFamily("volatility") is AlphaFactorFamily.VOLATILITY
    assert AlphaFactorFamily("volume") is AlphaFactorFamily.VOLUME


# ---------------------------------------------------------------------------
# FACTOR_FAMILY mapping — trend family
# ---------------------------------------------------------------------------


def test_momentum_is_trend():
    assert FACTOR_FAMILY[AlphaFactorType.MOMENTUM] is AlphaFactorFamily.TREND


def test_return_lookback_is_trend():
    assert FACTOR_FAMILY[AlphaFactorType.RETURN_LOOKBACK] is AlphaFactorFamily.TREND


def test_sma_distance_is_trend():
    assert FACTOR_FAMILY[AlphaFactorType.SMA_DISTANCE] is AlphaFactorFamily.TREND


# ---------------------------------------------------------------------------
# FACTOR_FAMILY mapping — mean-reversion family
# ---------------------------------------------------------------------------


def test_rsi_is_mean_reversion():
    assert FACTOR_FAMILY[AlphaFactorType.RSI] is AlphaFactorFamily.MEAN_REVERSION


def test_mean_reversion_type_is_mean_reversion():
    assert FACTOR_FAMILY[AlphaFactorType.MEAN_REVERSION] is AlphaFactorFamily.MEAN_REVERSION


# ---------------------------------------------------------------------------
# FACTOR_FAMILY mapping — volatility family
# ---------------------------------------------------------------------------


def test_historical_volatility_is_volatility():
    assert FACTOR_FAMILY[AlphaFactorType.HISTORICAL_VOLATILITY] is AlphaFactorFamily.VOLATILITY


def test_atr_is_volatility():
    assert FACTOR_FAMILY[AlphaFactorType.ATR] is AlphaFactorFamily.VOLATILITY


def test_volatility_type_is_volatility():
    assert FACTOR_FAMILY[AlphaFactorType.VOLATILITY] is AlphaFactorFamily.VOLATILITY


# ---------------------------------------------------------------------------
# FACTOR_FAMILY mapping — volume family
# ---------------------------------------------------------------------------


def test_volume_surprise_is_volume():
    assert FACTOR_FAMILY[AlphaFactorType.VOLUME_SURPRISE] is AlphaFactorFamily.VOLUME


# ---------------------------------------------------------------------------
# FACTOR_FAMILY — coverage of all types
# ---------------------------------------------------------------------------


def test_all_alpha_factor_types_are_mapped():
    for ft in AlphaFactorType:
        assert ft in FACTOR_FAMILY, f"{ft} is not mapped in FACTOR_FAMILY"


def test_factor_family_maps_to_valid_family():
    for ft in AlphaFactorType:
        fam = FACTOR_FAMILY[ft]
        assert isinstance(fam, AlphaFactorFamily)


# ---------------------------------------------------------------------------
# factor_family() helper
# ---------------------------------------------------------------------------


def test_factor_family_helper_matches_map_for_momentum():
    assert factor_family(AlphaFactorType.MOMENTUM) is FACTOR_FAMILY[AlphaFactorType.MOMENTUM]


def test_factor_family_helper_matches_map_for_rsi():
    assert factor_family(AlphaFactorType.RSI) is FACTOR_FAMILY[AlphaFactorType.RSI]


def test_factor_family_helper_matches_map_for_atr():
    assert factor_family(AlphaFactorType.ATR) is FACTOR_FAMILY[AlphaFactorType.ATR]


def test_factor_family_helper_all_types_match_map():
    for ft in AlphaFactorType:
        assert factor_family(ft) is FACTOR_FAMILY[ft]


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------


def test_factor_family_is_deterministic():
    r1 = factor_family(AlphaFactorType.RSI)
    r2 = factor_family(AlphaFactorType.RSI)
    assert r1 is r2


# ---------------------------------------------------------------------------
# Package-level exports
# ---------------------------------------------------------------------------


def test_family_importable_from_alpha_package():
    from src.alpha import AlphaFactorFamily as AFF, FACTOR_FAMILY as FM, factor_family as ff
    assert AFF is AlphaFactorFamily
    assert ff is factor_family
    assert FM is FACTOR_FAMILY


# ---------------------------------------------------------------------------
# No network calls
# ---------------------------------------------------------------------------


def test_no_network_calls():
    original = socket.getaddrinfo

    def _block(*args, **kwargs):
        raise AssertionError("Network call in family lookup")

    socket.getaddrinfo = _block  # type: ignore[assignment]
    try:
        for ft in AlphaFactorType:
            _ = factor_family(ft)
    finally:
        socket.getaddrinfo = original
