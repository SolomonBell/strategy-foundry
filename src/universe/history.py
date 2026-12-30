"""Audit interval membership against daily prices, including former constituents."""

import csv
from collections import defaultdict
from datetime import date, timedelta

from src.data.providers import MarketDataRequest, checked_symbol
from src.data.sessions import expected, missing


def intervals(path):
    groups = defaultdict(list)
    with open(path, encoding="utf-8-sig", newline="") as file:
        rows = csv.DictReader(file)
        if not {"ticker", "company", "start_date", "end_date"} <= set(
            rows.fieldnames or ()
        ):
            raise ValueError("Require ticker,company,start_date,end_date")
        for row in rows:
            symbol = checked_symbol(row["ticker"])
            first = date.fromisoformat(row["start_date"])
            stop = date.fromisoformat(row["end_date"]) if row["end_date"] else date.max
            if stop <= first or not row["company"].strip():
                raise ValueError(f"Invalid membership for {symbol}")
            groups[symbol].append((first, stop, row["company"]))
    for symbol, windows in groups.items():
        windows.sort()
        if any(a[1] > b[0] for a, b in zip(windows, windows[1:])):
            raise ValueError(f"Overlapping membership for {symbol}")
    return groups


def audit(path, start, end, cache):
    if expected(start, end).empty:
        raise ValueError("No trading days")
    for symbol, windows in sorted(intervals(path).items()):
        ambiguous = len({item[2] for item in windows}) > 1
        for first, stop, company in windows:
            lo, hi = max(first, start), min(stop - timedelta(days=1), end)
            if hi < lo or expected(lo, hi).empty:
                continue
            req = MarketDataRequest(symbol.replace(".", "-"), lo, hi)
            row = dict(
                ticker=symbol,
                company=company,
                cache_symbol=req.symbol,
                first=str(lo),
                last=str(hi),
                exited=stop <= end,
            )
            if ambiguous:
                yield dict(**row, status="verify_identity")
                continue
            frame = cache.read_all(req)
            gaps = missing(frame, req)
            status = "complete"
            if len(gaps):
                status = "unavailable" if frame is None else "partial"
            elif "adj_close" not in frame:
                status = "missing_adjustments"
            yield dict(
                **row,
                status=status,
                missing=len(gaps),
                first_missing=str(gaps[0].date()) if len(gaps) else None,
            )
