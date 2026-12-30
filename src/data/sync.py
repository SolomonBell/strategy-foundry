"""Incremental, single-writer ingestion of US equity bars."""

from __future__ import annotations

import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from .cache import DataCache
from .providers import MarketDataRequest, validate_bars
from .sessions import expected, missing, periods, select


def _windows(request, current, force):
    # Include one known session on each side of a repair. If the vendor has
    # restated history since our last fetch, merging would splice price bases.
    days = expected(request.start_date, request.end_date, request.frequency)
    if days.empty:
        raise ValueError("No trading sessions in range")
    if current is None or force:
        return [request]
    absent = days.difference(periods(current.index, request.frequency))
    if absent.empty:
        return []
    if request.frequency != "daily":
        return [request]
    positions = days.get_indexer(absent)
    groups = np.split(positions, np.flatnonzero(np.diff(positions) > 1) + 1)
    windows = []
    for group in groups:
        lo, hi = days[group[0]], days[group[-1]]
        left = current.index[current.index < lo]
        right = current.index[current.index > hi]
        if len(left):
            lo = left[-1]
        if len(right):
            hi = right[0]
        if windows and lo.date() <= windows[-1].end_date:
            lo = pd.Timestamp(windows.pop().start_date)
        windows.append(replace(request, start_date=lo.date(), end_date=hi.date()))
    if len(windows) > 8:
        return [
            replace(
                request, start_date=windows[0].start_date, end_date=windows[-1].end_date
            )
        ]
    return windows


def _fetch(provider, request):
    data = provider.fetch(request)
    validate_bars(data, request.frequency)
    data = select(data, request).sort_index()
    if data.empty:
        raise ValueError(
            "Provider returned no regular-session bars in the requested window"
        )
    return data


def _revised(a, b):
    overlap = a.index.intersection(b.index)
    if ("adj_close" in a) != ("adj_close" in b):
        return True
    return any(
        not np.allclose(a.loc[overlap, col], b.loc[overlap, col], rtol=1e-5, atol=1e-7)
        for col in ("close", "adj_close")
        if col in a
    )


def sync(cache, request, provider, force=False):
    """Save genuine observations, even for a late listing. Report partial coverage."""
    if not provider.supports(request):
        raise ValueError("Unsupported provider frequency")
    old = cache.read_all(request)
    if old is not None and old.attrs.get("source", "yahoo") != provider.provider_name:
        raise ValueError("Use a separate cache for each provider")
    changes = _windows(request, old, force)
    if not changes:
        return select(old, request), 0, True
    data = old
    for window in changes:
        fresh = _fetch(provider, window)
        if data is None:
            data = fresh
            continue
        if request.frequency == "daily" and (
            _revised(data, fresh) or data.index.intersection(fresh.index).empty
        ):
            # Full refresh must retain every old session, even outside the request.
            full = replace(
                request,
                start_date=min(request.start_date, old.index.min().date()),
                end_date=max(request.end_date, old.index.max().date()),
            )
            data = _fetch(provider, full)
            if len(old.index.difference(data.index)):
                raise ValueError("Revised history incomplete; retained previous cache")
            break
        if request.frequency != "daily" and _revised(data, fresh):
            raise ValueError("Inconsistent adjustment basis; rebuild into a new cache")
        keep = ~periods(data.index, request.frequency).isin(
            periods(fresh.index, request.frequency)
        )
        data = pd.concat([data.loc[keep], fresh]).sort_index()
    data.attrs = {"source": provider.provider_name}
    selected = select(data, request)
    if selected.empty:
        raise ValueError("No bars available inside requested dates")
    cache.save(data, request)
    return selected, len(missing(data, request)), False


def bulk(
    symbols,
    start,
    end,
    cache_dir,
    provider,
    *,
    frequency="daily",
    force=False,
    delay=1.0,
):
    """Stream a resumable batch. A failure for one symbol never fills another."""
    cache = DataCache(Path(cache_dir))
    pause = False
    for symbol in dict.fromkeys(s.strip().upper() for s in symbols if s.strip()):
        try:
            req = MarketDataRequest(symbol, start, end, frequency)
            if pause:
                time.sleep(delay)
            pause = True
            data, gaps, hit = sync(cache, req, provider, force)
            pause = not hit
            yield dict(
                symbol=symbol,
                rows=len(data),
                first=str(data.index[0]),
                last=str(data.index[-1]),
                missing=gaps,
                status="partial" if gaps else ("cached" if hit else "complete"),
            )
        except Exception as exc:
            yield dict(symbol=symbol, status="failed", error=str(exc)[:240])
            if (
                "rate limit" in str(exc).lower()
                or "too many requests" in str(exc).lower()
            ):
                break
