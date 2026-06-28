"""Pluggable data-provider interface for Strategy Foundry.

Phase 4A: detection + free-data download layer.  No QuantConnect paid data,
no LEAN format conversion, no AI — just raw OHLCV into a local cache.

Provider registry
-----------------
    from src.data.providers import get_provider, available_providers

    provider = get_provider("yahoo")
    df = provider.fetch(request)

Adding a new provider
---------------------
Subclass BaseDataProvider, implement ``provider_name``, ``fetch``, and
``supports``.  Register with ``register_provider(name, cls)``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import date

import pandas as pd


# ---------------------------------------------------------------------------
# OHLCV column contract
# ---------------------------------------------------------------------------

REQUIRED_OHLCV_COLUMNS: frozenset[str] = frozenset({"open", "high", "low", "close", "volume"})
OPTIONAL_OHLCV_COLUMNS: frozenset[str] = frozenset({"adj_close"})
ALL_OHLCV_COLUMNS: frozenset[str] = REQUIRED_OHLCV_COLUMNS | OPTIONAL_OHLCV_COLUMNS

SUPPORTED_FREQUENCIES: frozenset[str] = frozenset({"daily", "weekly", "monthly"})


def validate_ohlcv_dataframe(df: pd.DataFrame) -> None:
    """Raise ValueError if *df* is missing any required OHLCV columns.

    Required columns (lowercase): open, high, low, close, volume.
    Optional: adj_close.

    Args:
        df: DataFrame to validate.

    Raises:
        ValueError: If required columns are absent or df is empty.
    """
    if df.empty:
        raise ValueError("DataFrame is empty — no market data was returned")
    missing = REQUIRED_OHLCV_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(
            f"DataFrame missing required OHLCV columns: {sorted(missing)}"
        )


# ---------------------------------------------------------------------------
# MarketDataRequest
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MarketDataRequest:
    """Describes a single market-data fetch request.

    Attributes:
        symbol:     Ticker symbol (case-insensitive; stored upper-cased).
        start_date: First bar date, inclusive.
        end_date:   Last bar date, inclusive.
        frequency:  Bar frequency — one of "daily", "weekly", "monthly".
        adjusted:   If True, request price-adjusted data when available.
    """

    symbol: str
    start_date: date
    end_date: date
    frequency: str = field(default="daily")
    adjusted: bool = field(default=True)

    def __post_init__(self) -> None:
        if not self.symbol or not self.symbol.strip():
            raise ValueError("symbol must not be empty")
        # Coerce symbol to upper-case (frozen dataclass needs object.__setattr__)
        object.__setattr__(self, "symbol", self.symbol.strip().upper())
        if self.start_date > self.end_date:
            raise ValueError(
                f"start_date ({self.start_date}) must be <= end_date ({self.end_date})"
            )
        if self.frequency not in SUPPORTED_FREQUENCIES:
            raise ValueError(
                f"frequency {self.frequency!r} not supported; "
                f"choose from {sorted(SUPPORTED_FREQUENCIES)}"
            )


# ---------------------------------------------------------------------------
# BaseDataProvider
# ---------------------------------------------------------------------------


class BaseDataProvider(ABC):
    """Abstract base class for all market-data providers.

    Concrete subclasses implement ``provider_name``, ``fetch``, and
    ``supports``.  ``fetch`` must return a pandas DataFrame with:
      - A ``DatetimeIndex`` named ``"date"``
      - Lowercase columns: open, high, low, close, volume (required)
      - Optional column: adj_close
      - No NaN rows
    """

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Short identifier for this provider (e.g. "yahoo")."""

    @abstractmethod
    def fetch(self, request: MarketDataRequest) -> pd.DataFrame:
        """Download and return OHLCV data for *request*.

        Args:
            request: Describes the symbol, date range, and frequency.

        Returns:
            DataFrame with DatetimeIndex named ``"date"`` and lowercase
            OHLCV columns.  Guaranteed to pass ``validate_ohlcv_dataframe``.

        Raises:
            ValueError: If no data is available or the request is unsupported.
        """

    @abstractmethod
    def supports(self, request: MarketDataRequest) -> bool:
        """Return True if this provider can satisfy *request*.

        Implementations should check frequency, security type, etc. without
        making any network calls.
        """


# ---------------------------------------------------------------------------
# Provider registry
# ---------------------------------------------------------------------------

_PROVIDER_REGISTRY: dict[str, type[BaseDataProvider]] = {}


def register_provider(name: str, cls: type[BaseDataProvider]) -> None:
    """Register a provider class under *name*.

    Args:
        name: Short identifier (e.g. ``"yahoo"``).
        cls:  Concrete subclass of BaseDataProvider.
    """
    _PROVIDER_REGISTRY[name] = cls


def get_provider(name: str) -> BaseDataProvider:
    """Return a new instance of the named provider.

    Args:
        name: Provider identifier (e.g. ``"yahoo"``).

    Raises:
        ValueError: If *name* is not registered.
    """
    if name not in _PROVIDER_REGISTRY:
        raise ValueError(
            f"Unknown data provider: {name!r}. "
            f"Available: {sorted(_PROVIDER_REGISTRY)}"
        )
    return _PROVIDER_REGISTRY[name]()


def available_providers() -> list[str]:
    """Return the sorted list of registered provider names."""
    return sorted(_PROVIDER_REGISTRY)
