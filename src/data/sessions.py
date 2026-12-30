"""Expected regular US equity sessions. All intraday timestamps are bar starts in UTC."""

from datetime import date
from functools import lru_cache

import exchange_calendars as xc
import pandas as pd

INTRADAY = {"1m": 1, "5m": 5, "15m": 15, "30m": 30, "1h": 60}


@lru_cache(maxsize=1)
def calendar():
    return xc.get_calendar(
        "XNYS", start="1970-01-01", end=f"{date.today().year + 2}-12-31"
    )


def expected(start, end, frequency="daily"):
    cal = calendar()
    first, last = pd.Timestamp(start), pd.Timestamp(end)
    if first < pd.Timestamp("1970-01-01") or last.year > date.today().year + 2:
        raise ValueError("Date range outside supported XNYS calendar")
    days = cal.schedule.loc[first:last]
    if frequency in INTRADAY:
        if (last - first).days > 60:
            raise ValueError("Request intraday data in windows of at most 60 days")
        blocks = [
            pd.date_range(a, b, freq=f"{INTRADAY[frequency]}min", inclusive="left")
            for a, b in zip(days.open, days.close, strict=True)
        ]
        return (
            blocks[0].append(blocks[1:]) if blocks else pd.DatetimeIndex([], tz="UTC")
        )
    if frequency == "daily":
        return days.index
    return periods(days.index, frequency).unique()


def periods(index, frequency):
    if frequency == "weekly":
        return index.to_period("W-FRI")
    if frequency == "monthly":
        return index.to_period("M")
    return index


def select(frame, request):
    """Clip to the requested session/period keys without filling missing dates."""
    keys = periods(frame.index, request.frequency)
    wanted = expected(request.start_date, request.end_date, request.frequency)
    return frame.loc[keys.isin(wanted)]


def missing(frame, request):
    wanted = expected(request.start_date, request.end_date, request.frequency)
    if wanted.empty:
        raise ValueError("No trading sessions in this range")
    if frame is None:
        return wanted
    return wanted.difference(periods(frame.index, request.frequency))
