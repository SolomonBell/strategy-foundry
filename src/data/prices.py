"""Explicit price basis for backtests and export."""

from .providers import validate_bars
from .sessions import expected


def prepare_daily(frame, *, adjusted):
    validate_bars(frame)
    df = frame.sort_index()
    if not df.index.equals(expected(df.index.min(), df.index.max())):
        raise ValueError("Daily data has missing or unexpected trading sessions")
    if adjusted:
        if "adj_close" not in df:
            raise ValueError("Adjusted closes required")
        cols = ["open", "high", "low", "close"]
        df[cols] = df[cols].mul(df.adj_close / df.close, axis=0)
        validate_bars(df)
    return df
