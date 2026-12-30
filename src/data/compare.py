"""Independent daily close checks. Never write a comparison feed into the cache."""

import math
import os

import pandas as pd
import requests

from .providers import MarketDataRequest, checked_symbol
from .sessions import expected


def alpha_daily(symbol):
    key = os.environ.get("ALPHAVANTAGE_API_KEY")
    if not key:
        raise ValueError("Set ALPHAVANTAGE_API_KEY or supply --csv")
    try:
        response = requests.get(
            "https://www.alphavantage.co/query",
            params={
                "function": "TIME_SERIES_DAILY",
                "symbol": checked_symbol(symbol),
                "outputsize": "compact",
                "apikey": key,
            },
            timeout=20,
            allow_redirects=False,
        )
        response.raise_for_status()
        payload = response.json()
        if payload["Meta Data"]["2. Symbol"].upper() != symbol.upper():
            raise ValueError
        rows = payload["Time Series (Daily)"]
        return pd.DataFrame(
            [(day, row["4. close"]) for day, row in rows.items()],
            columns=["date", "close"],
        )
    except (requests.RequestException, ValueError, TypeError, AttributeError, KeyError):
        raise ValueError(
            "Alpha Vantage daily response unavailable. Check symbol, access and rate limits."
        ) from None


def compare(cache, symbol, reference, tolerance_bps=5):
    if not math.isfinite(tolerance_bps) or not 0 <= tolerance_bps <= 10000:
        raise ValueError("Invalid tolerance")
    ref = reference.rename(columns=lambda c: c.strip().lower())
    if not ref.columns.is_unique or not {"date", "close"} <= set(ref):
        raise ValueError("Reference must contain date and close")
    if "symbol" in ref and not ref.symbol.str.upper().eq(symbol.upper()).all():
        raise ValueError("Reference symbol mismatch")
    ref = ref.set_index(pd.to_datetime(ref.date, format="%Y-%m-%d")).sort_index()
    close = pd.to_numeric(ref.close, errors="raise")
    if (
        len(ref) < 2
        or ref.index.has_duplicates
        or ref.index.hasnans
        or not (close.gt(0) & close.lt(math.inf)).fillna(False).all()
    ):
        raise ValueError("Require unique dates and positive finite reference closes")
    req = MarketDataRequest(symbol, ref.index.min().date(), ref.index.max().date())
    primary = cache.read_all(req)
    if primary is None:
        raise ValueError("Missing daily cache")
    days = expected(req.start_date, req.end_date)
    if not ref.index.difference(days).empty:
        raise ValueError("Unexpected reference sessions")
    prices = primary.close.reindex(days)
    other = close.reindex(days)
    error = (prices / other - 1).abs() * 10000

    def dates(index):
        return index.strftime("%Y-%m-%d").tolist()

    return dict(
        symbol=req.symbol,
        compared=int(error.count()),
        missing_primary=dates(days[prices.isna()]),
        missing_reference=dates(days[other.isna()]),
        mismatches=dates(days[error > tolerance_bps + 1e-9]),
        max_bps=round(float(error.max()), 4) if error.count() else None,
        passed=bool(error.notna().all() and (error <= tolerance_bps + 1e-9).all()),
    )
