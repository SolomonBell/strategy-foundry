"""Trailing training windows and disjoint evaluation blocks."""

from dataclasses import asdict

from .execution import Execution
from .portfolio import simulate
from .risk import metrics


def benchmark_returns(reference, start, end):
    return reference.iloc[start:end].pct_change(fill_method=None).fillna(0.0)


def select_grid(evaluate, rules):
    for rule in rules:
        evaluate(rule)
    return []


def score(m):
    # Non-varying series have no defined Sharpe ratio.
    return m["sharpe"] if m["sharpe"] is not None else float("-inf")


def walk(prices, reference, rules, train=504, test=126, cost=5, selector=select_grid):
    rules = list(dict.fromkeys(rules))
    if (
        not rules
        or len(rules) > 64
        or train < 2
        or test < 2
        or not reference.index.equals(prices.index)
    ):
        raise ValueError(
            "Need aligned panels, 1–64 rules and windows of at least two sessions"
        )
    warmup = max(r.lookback for r in rules) + 1
    if isinstance(cost, Execution):
        warmup = max(warmup, 20)  # Prior 20 closes for dollar volume
    first = warmup + train
    if first + test > len(prices):
        raise ValueError(f"Need at least {first + test} trading sessions")
    folds = []
    # Anchor at the first eligible date. New observations cannot move earlier folds.
    for split in range(first, len(prices) - test + 1, test):
        start, end = split - train, split + test
        search = {}
        market = benchmark_returns(reference, start, split)

        def evaluate(rule, *, start=start, split=split, search=search, market=market):
            if rule not in rules:
                raise ValueError("Outside the predeclared search grid")
            if rule not in search:
                path = simulate(prices.iloc[:split], rule, start, split, cost)
                search[rule] = metrics(path["return"], market)
            return dict(search[rule])

        trace = selector(evaluate, rules)
        if not search:
            raise ValueError("No candidates tested")
        winner = max(search, key=lambda rule: score(search[rule]))
        path = simulate(prices.iloc[:end], winner, split, end, cost)
        out_market = benchmark_returns(reference, split, end)
        folds.append(
            {
                "train_start": str(prices.index[start].date()),
                "train_end": str(prices.index[split - 1].date()),
                "start": str(prices.index[split].date()),
                "end": str(prices.index[end - 1].date()),
                "selected": asdict(winner),
                "name": winner.name,
                "train_metrics": search[winner],
                "trials": len(search),
                "test_metrics": metrics(path["return"], out_market),
                "trace": trace,
            }
        )
    return {"folds": folds, "first": first, "unused": (len(prices) - first) % test}
