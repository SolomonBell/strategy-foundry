"""Optional dollar-volume participation and one-way trading frictions."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.data.providers import MarketDataRequest


@dataclass
class Execution:
    commission: float
    capital: float
    spread: float
    impact: float
    limit: float
    adv: pd.DataFrame

    def __post_init__(self):
        if not (
            0 < self.capital <= 1e12
            and 0 <= self.commission <= 1000
            and 0 <= self.spread <= 1000
            and 0 <= self.impact <= 5000
            and 0 < self.limit <= 100
        ):
            raise ValueError("Invalid execution settings")

    def charge(self, orders, nav, date):
        liquidity = self.adv.loc[date].to_numpy(float)
        active = orders > 1e-12
        if not active.any():
            return 0.0, 0.0
        if not np.isfinite(liquidity[active]).all() or (liquidity[active] <= 0).any():
            raise ValueError(f"Missing trailing dollar volume on {date.date()}")
        fractions = orders[active] * nav / liquidity[active]
        peak = float(fractions.max() * 100)
        if peak > self.limit + 1e-10:
            raise ValueError(
                f"Order on {date.date()} requires {peak:.3f}% of average dollar volume, above {self.limit:g}%. Reduce capital or change the universe."
            )
        bps = self.commission + self.spread / 2 + self.impact * np.sqrt(fractions)
        return float(orders[active] @ bps / 10000), peak


def liquidity(cache, names, start, end):
    values = {}
    for symbol in names:
        bars = cache.load(MarketDataRequest(symbol, start, end))
        if bars is None:
            raise ValueError(f"Missing prices for {symbol}")
        values[symbol] = (bars.close * bars.volume).rolling(20).mean().shift(1)
    return pd.DataFrame(values)
