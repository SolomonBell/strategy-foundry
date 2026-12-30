"""Offline single-asset momentum reference calculation on actual cached prices."""

import math

import numpy as np

from .prices import prepare_daily
from .providers import MarketDataRequest


def baseline(cache, request, benchmark="SPY", lookback=20, cost_bps=5):
    if (
        request.frequency != "daily"
        or lookback < 1
        or not math.isfinite(cost_bps)
        or not 0 <= cost_bps < 10000
    ):
        raise ValueError(
            "Use daily bars, positive lookback and costs in [0, 10000) bps"
        )

    def prices(req):
        frame = cache.load(req)
        if frame is None:
            raise ValueError(f"Missing or incomplete daily history for {req.symbol}")
        return prepare_daily(frame, adjusted=True).close

    close = prices(request)
    ref = prices(MarketDataRequest(benchmark, request.start_date, request.end_date))
    if len(close) < lookback + 3:
        raise ValueError("Too few sessions for signal, next close fill and return")
    # Observe signal after close t, fill at close t+1, earn t+1 to t+2.
    position = (close > close.shift(lookback)).astype(float).shift(1, fill_value=0)
    position.iloc[-1] = 0.0
    turnover = position.diff().abs().fillna(0)
    gross = 1 + position.shift(1, fill_value=0) * close.pct_change(
        fill_method=None
    ).fillna(0)
    equity = (gross * (1 - turnover * cost_bps / 10000)).cumprod()
    if not np.isfinite(equity).all():
        raise ValueError("Nonfinite equity")
    return dict(
        engine="offline-momentum",
        symbol=request.symbol,
        benchmark=benchmark.upper(),
        start=str(close.index[0].date()),
        end=str(close.index[-1].date()),
        sessions=len(close),
        lookback=lookback,
        cost_bps=cost_bps,
        round_trips=int(turnover.sum() / 2),
        net_return_pct=float((equity.iloc[-1] - 1) * 100),
        max_drawdown_pct=float((1 - equity / equity.cummax()).max() * 100),
        benchmark_return_pct=float((ref.iloc[-1] / ref.iloc[0] - 1) * 100),
    )
