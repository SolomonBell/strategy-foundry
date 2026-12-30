"""Validated local OHLCV storage. A file alone is never proof of coverage."""

from __future__ import annotations

import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd

from src.data.providers import (
    SUPPORTED_FREQUENCIES,
    MarketDataRequest,
    checked_symbol,
    validate_bars,
)
from src.data.sessions import missing, select


class DataCache:
    def __init__(self, cache_dir: Path) -> None:
        self.cache_dir = Path(cache_dir)

    def cache_path(self, symbol: str, frequency: str = "daily") -> Path:
        if frequency not in SUPPORTED_FREQUENCIES:
            raise ValueError("Unsupported bar frequency")
        return self.cache_dir / frequency / f"{checked_symbol(symbol)}.parquet"

    def cache_path_for_request(self, request: MarketDataRequest) -> Path:
        return self.cache_path(request.symbol, request.frequency)

    def read_all(self, request):
        path = self.cache_path_for_request(request)
        if not path.is_file():
            return None
        frame = pd.read_parquet(path)
        validate_bars(frame, request.frequency)
        return frame.sort_index()

    def exists(self, request: MarketDataRequest) -> bool:
        return self.load(request) is not None

    def load(self, request: MarketDataRequest) -> pd.DataFrame | None:
        frame = self.read_all(request)
        if frame is None or len(missing(frame, request)):
            return None
        return select(frame, request)

    def save(self, df: pd.DataFrame, request: MarketDataRequest) -> Path:
        """Atomically replace a symbol's complete stored history, which can have gaps."""
        validate_bars(df, request.frequency)
        path = self.cache_path_for_request(request)
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as f:
            temp = Path(f.name)
        try:
            df.sort_index().to_parquet(temp)
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)
        return path

    def delete(self, request: MarketDataRequest) -> bool:
        try:
            self.cache_path_for_request(request).unlink()
        except FileNotFoundError:
            return False
        return True
