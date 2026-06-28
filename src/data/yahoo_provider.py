"""YahooFinanceProvider — free daily OHLCV data via yfinance.

Phase 4A: download and normalize only.  No LEAN-format conversion.

yfinance 1.4.x column contract (auto_adjust=False, multi_level_index=False)
---------------------------------------------------------------------------
    Adj Close, Close, High, Low, Open, Volume

We rename these to lowercase OHLCV names and drop any extra columns
(Dividends, Stock Splits, etc.) that yfinance may include.

Date-range note
---------------
yfinance's ``end`` parameter is exclusive.  ``MarketDataRequest.end_date``
is inclusive.  The provider adds one calendar day internally so the user
sees a fully-inclusive range.
"""

from __future__ import annotations

from datetime import timedelta

import pandas as pd

from src.data.providers import (
    BaseDataProvider,
    MarketDataRequest,
    register_provider,
    validate_ohlcv_dataframe,
)

# yfinance column → normalized lowercase name
_COLUMN_MAP: dict[str, str] = {
    "Open":      "open",
    "High":      "high",
    "Low":       "low",
    "Close":     "close",
    "Adj Close": "adj_close",
    "Volume":    "volume",
}

# Ordered output columns (present in result only if available after normalization)
_OUTPUT_COLUMNS: list[str] = ["open", "high", "low", "close", "adj_close", "volume"]

_INTERVAL_MAP: dict[str, str] = {
    "daily":   "1d",
    "weekly":  "1wk",
    "monthly": "1mo",
}


class YahooFinanceProvider(BaseDataProvider):
    """Downloads daily/weekly/monthly OHLCV data from Yahoo Finance (free).

    Uses ``yfinance.download()`` with ``auto_adjust=False`` and
    ``multi_level_index=False`` to get a flat DataFrame including a separate
    "Adj Close" column alongside the raw "Close".
    """

    @property
    def provider_name(self) -> str:
        return "yahoo"

    def supports(self, request: MarketDataRequest) -> bool:
        """Yahoo Finance supports daily, weekly, and monthly equity data."""
        return request.frequency in _INTERVAL_MAP

    def fetch(self, request: MarketDataRequest) -> pd.DataFrame:
        """Download and return OHLCV data for *request*.

        Args:
            request: Symbol, date range, and frequency.  ``end_date`` is
                     treated as inclusive; one day is added internally before
                     passing to yfinance.

        Returns:
            DataFrame with a ``DatetimeIndex`` named ``"date"`` and lowercase
            OHLCV columns (open, high, low, close, adj_close, volume).

        Raises:
            ValueError: If no data is returned for the symbol/date range.
            ImportError: If yfinance is not installed.
        """
        try:
            import yfinance as yf
        except ImportError as exc:
            raise ImportError(
                "yfinance is required for YahooFinanceProvider. "
                "Install with: pip install yfinance"
            ) from exc

        interval = _INTERVAL_MAP[request.frequency]
        # yfinance end is exclusive — add one day to make our end_date inclusive
        end_exclusive = request.end_date + timedelta(days=1)

        raw = yf.download(
            request.symbol,
            start=request.start_date.isoformat(),
            end=end_exclusive.isoformat(),
            interval=interval,
            auto_adjust=False,
            multi_level_index=False,
            progress=False,
        )

        if raw.empty:
            raise ValueError(
                f"No data returned by Yahoo Finance for "
                f"{request.symbol!r} ({request.start_date} – {request.end_date})"
            )

        df = _normalize(raw)
        validate_ohlcv_dataframe(df)
        return df


def _normalize(raw: pd.DataFrame) -> pd.DataFrame:
    """Rename and select columns; ensure a clean DatetimeIndex named 'date'."""
    # Flatten MultiIndex columns if present (safety net for yfinance edge cases)
    if isinstance(raw.columns, pd.MultiIndex):
        raw = raw.copy()
        raw.columns = raw.columns.get_level_values(0)

    df = raw.rename(columns=_COLUMN_MAP)
    # Keep only the columns we care about, in order
    keep = [c for c in _OUTPUT_COLUMNS if c in df.columns]
    df = df[keep].copy()

    # Ensure index is named "date"
    df.index.name = "date"
    if not isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.to_datetime(df.index)

    return df


# Register this provider so get_provider("yahoo") works
register_provider("yahoo", YahooFinanceProvider)
