"""Shared command and dashboard study entry point."""

from datetime import date
from pathlib import Path

from src.data.cache import DataCache

from .campaign import campaign, expand
from .compare import compare
from .portfolio import panel
from .scenarios import bootstrap
from .search import candidates


def study(
    cache_dir,
    symbols,
    start,
    end,
    benchmark="SPY",
    holdings=2,
    style="both",
    rebalance=21,
    train=504,
    test=126,
    cost=5.0,
    trials=6,
    rounds=1,
    paths=1000,
    seed=42,
    lookback=0,
    capital=0.0,
    spread=0.0,
    impact=0.0,
    participation=1.0,
):
    if (
        not isinstance(symbols, list)
        or not 1 <= len(symbols) <= 500
        or not all(isinstance(s, str) for s in symbols)
    ):
        raise ValueError("Provide 1–500 tickers")
    if not all(
        type(v) == int for v in (holdings, rebalance, train, test, trials, paths, seed)
    ) or type(cost) not in (float, int):
        raise ValueError("Invalid numeric settings")
    if (
        not 21 <= test <= 1260
        or not 126 <= train <= 5040
        or not 1 <= rebalance <= 252
        or not 0 <= cost <= 1000
    ):
        raise ValueError("Check windows, rebalance interval and costs")
    a, b = date.fromisoformat(start), date.fromisoformat(end)
    if a >= b or (b - a).days > 15000:
        raise ValueError("Use a study between 1 day and 41 years")
    prices, ref = panel(DataCache(Path(cache_dir)), symbols, benchmark, a, b)
    if type(lookback) != int or not 0 <= lookback <= 1260:
        raise ValueError("Lookback must be 0–1260")
    rules = candidates(len(prices.columns), holdings, style, rebalance, lookback)
    from .execution import Execution, liquidity

    if (
        not all(
            type(x) in (int, float) for x in (capital, spread, impact, participation)
        )
        or not 0 < participation <= 100
    ):
        raise ValueError("Invalid liquidity settings")
    if not capital and (spread or impact):
        raise ValueError("Provide capital to enable spread and impact")
    execution = (
        Execution(
            cost,
            capital,
            spread,
            impact,
            participation,
            liquidity(DataCache(Path(cache_dir)), prices.columns, a, b),
        )
        if capital
        else cost
    )
    if rounds != 1 and lookback:
        raise ValueError("Set lookback to 0 to enable refinement")
    select = campaign(rules, trials, rounds)
    result = compare(
        prices,
        ref,
        expand(rules) if rounds > 1 else rules,
        train,
        test,
        execution,
        select,
    )
    result["scenarios"] = bootstrap(result, paths=paths, seed=seed)
    result["settings"] = {
        "symbols": list(prices.columns),
        "benchmark": benchmark.upper(),
        "start": start,
        "end": end,
        "train": train,
        "test": test,
        "cost": cost,
        "holdings": holdings,
        "rebalance": rebalance,
        "trials": trials,
        "rounds": rounds,
        "paths": paths,
        "seed": seed,
        "lookback": lookback,
        "capital": capital,
        "spread": spread,
        "impact": impact,
        "participation": participation,
        "style": style,
    }
    from .diagnostics import diagnostics

    result["diagnostics"] = diagnostics(result, seed)
    return result
