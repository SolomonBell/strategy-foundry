"""Data management layer for Strategy Foundry.

Phase 3B.4 — detection:   LeanDataManager, LeanDataRequirement, LeanSupportRequirement
Phase 4A   — download:    BaseDataProvider, MarketDataRequest, DataCache,
                          get_provider, available_providers
Phase 4B   — conversion:  LeanConverter, write_lean_daily_zip
"""

from .cache import DataCache
from .lean_converter import LeanConverter, write_lean_daily_zip
from .lean_data_manager import (
    LeanDataManager,
    LeanDataRequirement,
    LeanSupportRequirement,
)
from .providers import (
    BaseDataProvider,
    MarketDataRequest,
    available_providers,
    get_provider,
    register_provider,
    validate_ohlcv_dataframe,
)

# Import yahoo_provider to trigger its register_provider("yahoo", ...) call
from . import yahoo_provider as _yahoo_provider  # noqa: F401

__all__ = [
    # Phase 3B.4
    "LeanDataManager",
    "LeanDataRequirement",
    "LeanSupportRequirement",
    # Phase 4A
    "BaseDataProvider",
    "DataCache",
    "MarketDataRequest",
    "available_providers",
    "get_provider",
    "register_provider",
    "validate_ohlcv_dataframe",
    # Phase 4B
    "LeanConverter",
    "write_lean_daily_zip",
]
