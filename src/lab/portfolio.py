"""Fractional-share portfolio simulation with next-close fills."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.data.prices import prepare_daily
from src.data.providers import MarketDataRequest, checked_symbol

from .styles import EXTRA, allocation


@dataclass(frozen=True, order=True)
class Rule:
    lookback: int = 63
    holdings: int = 2
    rebalance: int = 21
    style: str = "momentum"

    def __post_init__(self):
        if self.style not in {"momentum", "reversal", "equal", *EXTRA} or any(
            type(x) != int or x < 1
            for x in (self.lookback, self.holdings, self.rebalance)
        ):
            raise ValueError("Invalid rule or nonpositive integer parameter")

    @property
    def name(self):
        if self.style == "equal":
            return f"Equal weight / {self.rebalance}d"
        unit = "asset" if self.holdings == 1 else "assets"
        return f"{self.style.replace('_', ' ').title()} / {self.lookback}d / {self.holdings} {unit} / {self.rebalance}d"


def panel(cache, symbols, benchmark, start, end):
    names = list(dict.fromkeys(checked_symbol(s) for s in symbols))
    if not names:
        raise ValueError("Select at least one asset")
    benchmark = checked_symbol(benchmark)
    values = {}
    for s in dict.fromkeys([*names, benchmark]):
        df = cache.load(MarketDataRequest(s, start, end))
        if df is None:
            raise ValueError(
                f"Incomplete history for {s}. Sync the requested dates or shorten the study."
            )
        values[s] = prepare_daily(df, adjusted=True).close
    frame = pd.DataFrame(values)
    if frame.isna().any().any():
        raise ValueError("Mismatched sessions")
    return frame[names], frame[benchmark]


def target(prices, i, rule):
    if rule.style == "equal":
        return np.full(prices.shape[1], 1 / prices.shape[1])
    if rule.style in EXTRA:
        return allocation(prices[i - 1 - rule.lookback : i], rule.style, rule.holdings)
    scores = prices[i - 1] / prices[i - 1 - rule.lookback] - 1
    if rule.style == "reversal":
        scores = -scores
    picks = np.argsort(-scores, kind="stable")[: rule.holdings]
    weights = np.zeros(len(scores))
    weights[picks[scores[picks] > 0]] = 1 / rule.holdings
    return weights


def simulate(frame, rule, start, stop, cost_bps=5):
    """Index interval [start, stop). Each independent run enters and exits in cash."""
    from .execution import Execution

    model = cost_bps if isinstance(cost_bps, Execution) else None
    if model is not None:
        if list(model.adv.columns) != list(frame.columns):
            raise ValueError("Mismatched volume assets")
        cost_bps = model.commission
    nav = model.capital if model else 1.0
    prices = frame.to_numpy(dtype=float)
    if (
        frame.empty
        or not frame.index.is_monotonic_increasing
        or not frame.index.is_unique
        or not frame.columns.is_unique
        or not np.isfinite(prices).all()
        or (prices <= 0).any()
    ):
        raise ValueError(
            "Expected positive finite prices with unique sorted sessions and assets"
        )
    if (
        not 0 <= cost_bps < 10000
        or not 0 <= start < stop <= len(frame)
        or stop - start < 2
    ):
        raise ValueError("Invalid costs or simulation window")
    if rule.style != "equal" and (
        start <= rule.lookback or rule.holdings > len(frame.columns)
    ):
        raise ValueError("Insufficient warmup or asset count")
    weights = np.zeros(prices.shape[1])
    records = []
    for i in range(start, stop):
        growth = 1.0
        if i > start:
            marked = weights * prices[i] / prices[i - 1]
            growth = 1 - weights.sum() + marked.sum()
            if rule.style == "pairs":
                growth -= np.maximum(-weights, 0).sum() * 0.03 / 252
            if growth <= 0:
                raise ValueError("Portfolio depleted")
            weights = marked / growth
        turnover = fee = peak = 0.0
        if i == stop - 1 or (i - start) % rule.rebalance == 0:
            desired = (
                np.zeros_like(weights) if i == stop - 1 else target(prices, i, rule)
            )
            orders = np.abs(desired - weights)
            turnover = orders.sum()
            fee, peak = (
                model.charge(orders, nav * growth, frame.index[i])
                if model
                else (turnover * cost_bps / 10000, 0.0)
            )
            weights = desired
        nav *= growth * (1 - fee)
        if fee >= 1:
            raise ValueError("Trading costs exhaust capital")
        records.append(
            (growth * (1 - fee) - 1, turnover, fee, np.abs(weights).sum(), peak)
        )
    return pd.DataFrame(
        records,
        index=frame.index[start:stop],
        columns=["return", "turnover", "fee", "exposure", "participation"],
    )
