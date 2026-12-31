"""Compare the adaptive rule and fixed alternatives on identical test windows."""

import pandas as pd

from .portfolio import Rule, simulate
from .risk import metrics
from .walk import benchmark_returns, score, select_grid, walk


def compare(
    prices, reference, rules, train=504, test=126, cost=5, selector=select_grid
):
    study = walk(prices, reference, rules, train, test, cost, selector)
    choices = [Rule(**f["selected"]) for f in study["folds"]]
    fixed = list(dict.fromkeys([*rules, Rule(1, 1, 21, "equal")]))
    labels = [r.name for r in fixed]
    if len(labels) != len(set(labels)):
        raise ValueError("Duplicate strategy labels")
    paths = {"Walk-forward": [], **{s: [] for s in labels}}
    market = []
    for n, choice in enumerate(choices):
        a = study["first"] + n * test
        b = a + test
        market.append(benchmark_returns(reference, a, b))
        for rule in fixed:
            p = simulate(prices.iloc[:b], rule, a, b, cost)
            paths[rule.name].append(p)
            if rule == choice:
                paths["Walk-forward"].append(p)
    benchmark = pd.concat(market)
    base = metrics(benchmark, benchmark)
    ranking = []
    curves = {"Benchmark": (1 + benchmark).cumprod().tolist()}
    for name, blocks in paths.items():
        path = pd.concat(blocks)
        ret = path["return"]
        m = metrics(ret, benchmark)
        curves[name] = (1 + ret).cumprod().tolist()
        ranking.append(
            dict(
                name=name,
                **m,
                excess_pp=m["total_pct"] - base["total_pct"],
                turnover=float(path.turnover.sum()),
                peak_participation_pct=float(path.participation.max()),
                cost_drag_pct=float(100 * (1 - (1 - path.fee).prod())),
                exposure_pct=float(path.exposure.mean() * 100),
            )
        )
    ranking.sort(key=score, reverse=True)
    return dict(
        **study,
        ranking=ranking,
        benchmark=base,
        curves=curves,
        dates=benchmark.index.strftime("%Y-%m-%d").tolist(),
    )
