"""Offline rolling windows for a fixed momentum rule."""

import math
from dataclasses import replace

from .baseline import _period
from .prices import prepare_daily
from .providers import checked_symbol


def rolling(
    cache, request, benchmark="SPY", lookback=20, costs=(0, 5, 10), window=252, step=63
):
    if request.frequency != "daily" or lookback < 1 or window < 2 or step < 1:
        raise ValueError(
            "Use daily data, a positive lookback and step, and at least two sessions per window"
        )
    costs = sorted(set(costs))
    if not 1 <= len(costs) <= 12 or any(
        not math.isfinite(c) or not 0 <= c < 10000 for c in costs
    ):
        raise ValueError("Specify 1 to 12 costs in [0, 10000) basis points")

    def load(req):
        frame = cache.load(req)
        if frame is None:
            raise ValueError(f"Missing or incomplete daily history for {req.symbol}")
        return prepare_daily(frame, adjusted=True).close

    benchmark = checked_symbol(benchmark)
    close = load(request)
    ref = load(replace(request, symbol=benchmark))
    warmup = lookback + 1
    starts = range(len(close) - window, warmup - 1, -step)
    if not starts:
        raise ValueError("Need lookback + 1 warmup sessions plus one full window")
    if len(starts) * len(costs) > 10000:
        raise ValueError(
            "Increase the step or reduce the cost scenarios to stay under 10,000 evaluations"
        )
    scenarios = []
    for cost in costs:
        rows = []
        for start in reversed(starts):
            span = slice(start - warmup, start + window)
            rows.append(
                _period(
                    close.iloc[span],
                    ref.iloc[span],
                    request.symbol,
                    benchmark,
                    lookback,
                    cost,
                    start=warmup,
                )
            )
        scenarios.append(
            dict(
                cost_bps=cost,
                windows=rows,
                outperforming=sum(row["excess_return_pct"] > 0 for row in rows),
                worst_drawdown_pct=max(row["max_drawdown_pct"] for row in rows),
            )
        )
    return dict(
        symbol=request.symbol,
        benchmark=benchmark,
        lookback=lookback,
        window=window,
        step=step,
        scenarios=scenarios,
    )
