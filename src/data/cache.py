"""DataCache — local parquet cache for downloaded OHLCV market data.

Phase 4A: raw OHLCV storage only.  No LEAN-format conversion.

Cache layout (relative to cache_dir)
--------------------------------------
    <cache_dir>/
      daily/
        SPY.parquet
        QQQ.parquet
      weekly/
        SPY.parquet

Usage
-----
    from src.data.cache import DataCache
    from src.data.providers import MarketDataRequest

    cache = DataCache(Path("data/cache"))
    if not cache.exists(request):
        df = provider.fetch(request)
        cache.save(df, request)
    df = cache.load(request)
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.data.providers import MarketDataRequest


class DataCache:
    """Local parquet-based cache for OHLCV market data.

    Each (symbol, frequency) pair maps to one ``.parquet`` file.  The cache
    stores the full DataFrame as-is; no date-range clipping is performed on
    read.  Use ``save()`` to overwrite a stale cache entry.

    Args:
        cache_dir: Root directory for cached files.  Subdirectories for each
                   frequency are created automatically on first write.
    """

    def __init__(self, cache_dir: Path) -> None:
        self._cache_dir = Path(cache_dir)

    @property
    def cache_dir(self) -> Path:
        return self._cache_dir

    # ------------------------------------------------------------------
    # Path helpers
    # ------------------------------------------------------------------

    def cache_path(self, symbol: str, frequency: str = "daily") -> Path:
        """Return the parquet file path for *symbol* / *frequency*.

        The path is ``<cache_dir>/<frequency>/<SYMBOL>.parquet``.

        Args:
            symbol:    Ticker (case-insensitive; stored upper-cased).
            frequency: Bar frequency string (e.g. "daily").

        Returns:
            Absolute Path object (file may not exist yet).
        """
        return self._cache_dir / frequency / f"{symbol.upper()}.parquet"

    def cache_path_for_request(self, request: MarketDataRequest) -> Path:
        """Convenience wrapper: derive cache path from a MarketDataRequest."""
        return self.cache_path(request.symbol, request.frequency)

    # ------------------------------------------------------------------
    # Cache operations
    # ------------------------------------------------------------------

    def exists(self, request: MarketDataRequest) -> bool:
        """Return True if a cached parquet file exists for *request*.

        Note: existence does not guarantee the cached date range covers the
        request's date range.  Use ``load()`` and inspect the index if you
        need range validation.
        """
        return self.cache_path_for_request(request).exists()

    def save(self, df: pd.DataFrame, request: MarketDataRequest) -> Path:
        """Write *df* to the cache as a parquet file.

        Creates intermediate directories if they do not exist.  Overwrites
        any existing cache file for the same (symbol, frequency) pair.

        Args:
            df:      OHLCV DataFrame to cache.
            request: Identifies the (symbol, frequency) cache slot.

        Returns:
            Path of the written parquet file.
        """
        path = self.cache_path_for_request(request)
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(path)
        return path

    def load(self, request: MarketDataRequest) -> pd.DataFrame | None:
        """Load and return the cached DataFrame for *request*, or None.

        Returns:
            DataFrame if the cache file exists, None otherwise.
        """
        path = self.cache_path_for_request(request)
        if not path.exists():
            return None
        return pd.read_parquet(path)

    def delete(self, request: MarketDataRequest) -> bool:
        """Delete the cached file for *request*.

        Returns:
            True if the file existed and was deleted, False if it was absent.
        """
        path = self.cache_path_for_request(request)
        if path.exists():
            path.unlink()
            return True
        return False
