"""LeanConverter — converts cached OHLCV DataFrames into LEAN daily equity ZIP files.

Phase 4B: data conversion only.  This module does NOT download data,
call the QuantConnect API, or require credentials of any kind.

LEAN daily equity format
------------------------
File location (workspace-relative): data/equity/usa/daily/{symbol_lower}.zip
ZIP contents: a single CSV named {symbol_lower}.csv

CSV format (no header row):
  {ms_since_epoch},{open_scaled},{high_scaled},{low_scaled},{close_scaled},{volume}

  - ms_since_epoch: milliseconds since Unix epoch, midnight UTC of the bar date
  - open/high/low/close: price * 10,000, rounded to integer (e.g. $204.00 → 2040000)
  - volume: rounded to integer, unscaled

Usage
-----
    converter = LeanConverter()
    output_path = converter.convert_daily_equity(df, "SPY", Path("lean-workspace"))
    # → lean-workspace/data/equity/usa/daily/spy.zip
"""

from __future__ import annotations

import zipfile
from pathlib import Path

import pandas as pd

# LEAN equity price multiplier: prices are stored as integer * 10,000
_PRICE_SCALE: int = 10_000


# ---------------------------------------------------------------------------
# Internal CSV builder
# ---------------------------------------------------------------------------


def _df_to_lean_csv(df: pd.DataFrame) -> str:
    """Convert an OHLCV DataFrame to LEAN daily equity CSV format.

    Args:
        df: DataFrame with columns open, high, low, close, volume and a
            DatetimeIndex.  Extra columns (e.g. adj_close) are ignored.

    Returns:
        CSV string with no header row, one bar per line, sorted by date.

    Raises:
        ValueError: If the DataFrame is empty or missing required columns.
        TypeError:  If the index is not a DatetimeIndex.
    """
    if df.empty:
        raise ValueError("DataFrame is empty — cannot convert to LEAN format")

    required = {"open", "high", "low", "close", "volume"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"DataFrame missing required columns: {sorted(missing)}"
        )

    if not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError(
            f"DataFrame index must be a DatetimeIndex, got {type(df.index).__name__}"
        )

    df = df.sort_index()

    # Milliseconds since Unix epoch (midnight UTC).
    # We cast to datetime64[ms] explicitly so the result is always in
    # milliseconds regardless of the index's internal resolution (pandas 3.x
    # may store daily DatetimeIndexes as microseconds or seconds rather than
    # nanoseconds, making a raw astype("int64") // 1_000_000 incorrect).
    ms = df.index.astype("datetime64[ms]").astype("int64").values

    out = pd.DataFrame(
        {
            "ms":     ms,
            "open":   (df["open"].values   * _PRICE_SCALE).round().astype("int64"),
            "high":   (df["high"].values   * _PRICE_SCALE).round().astype("int64"),
            "low":    (df["low"].values    * _PRICE_SCALE).round().astype("int64"),
            "close":  (df["close"].values  * _PRICE_SCALE).round().astype("int64"),
            "volume": df["volume"].values.round().astype("int64"),
        }
    )
    return out.to_csv(header=False, index=False)


# ---------------------------------------------------------------------------
# ZIP writer
# ---------------------------------------------------------------------------


def write_lean_daily_zip(
    df: pd.DataFrame,
    symbol: str,
    output_path: Path,
) -> Path:
    """Write an OHLCV DataFrame as a LEAN daily equity ZIP file.

    Creates ``output_path.parent`` if it does not exist.
    The ZIP contains exactly one file: ``{symbol.lower()}.csv``.

    Args:
        df:          OHLCV DataFrame with DatetimeIndex.
        symbol:      Ticker symbol (used to name the inner CSV file).
        output_path: Full path for the output ZIP file.

    Returns:
        ``output_path`` (the path that was written).
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    csv_content = _df_to_lean_csv(df)
    inner_name = f"{symbol.lower()}.csv"
    with zipfile.ZipFile(output_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(inner_name, csv_content)
    return output_path


# ---------------------------------------------------------------------------
# LeanConverter
# ---------------------------------------------------------------------------


class LeanConverter:
    """Converts cached OHLCV DataFrames into LEAN-compatible data files.

    Currently supports daily equity bars for US equities only.
    No network calls, no credentials required.
    """

    def convert_daily_equity(
        self,
        df: pd.DataFrame,
        symbol: str,
        workspace_dir: Path,
        market: str = "usa",
        security_type: str = "equity",
    ) -> Path:
        """Convert an OHLCV DataFrame to a LEAN daily equity ZIP file.

        Output path: ``{workspace_dir}/data/{security_type}/{market}/daily/{symbol_lower}.zip``

        Args:
            df:            OHLCV DataFrame with DatetimeIndex.
            symbol:        Ticker symbol (e.g. "SPY").
            workspace_dir: LEAN workspace root (contains ``lean.json`` and ``data/``).
            market:        LEAN market identifier (default: ``"usa"``).
            security_type: LEAN security type (default: ``"equity"``).

        Returns:
            Path to the written ZIP file.
        """
        output_path = (
            Path(workspace_dir)
            / "data"
            / security_type
            / market
            / "daily"
            / f"{symbol.lower()}.zip"
        )
        return write_lean_daily_zip(df, symbol, output_path)
