"""Seeded paired circular block bootstrap of realized out-of-sample returns."""

import numpy as np


def bootstrap(report, paths=1000, block=21, seed=42, horizon=252):
    a, b = (
        np.diff(np.log(np.r_[1.0, report["curves"][key]]))
        for key in ("Walk-forward", "Benchmark")
    )
    if (
        len(a) != len(b)
        or not np.isfinite([a, b]).all()
        or not (
            1 <= block <= min(len(a), horizon)
            and 1 <= paths <= 20000
            and 2 <= horizon <= 2520
            and 0 <= seed < 2**32
        )
    ):
        raise ValueError("Invalid scenario dimensions, seed or equity")
    rng = np.random.default_rng(seed)
    chunks = []
    for start in range(0, paths, 250):
        n = min(250, paths - start)
        origin = rng.integers(len(a), size=(n, (horizon + block - 1) // block, 1))
        idx = (origin + np.arange(block)).reshape(n, -1)[:, :horizon] % len(a)
        wealth = np.exp(a[idx].cumsum(axis=1))
        peak = np.maximum.accumulate(np.maximum(wealth, 1), axis=1)
        chunks.append(
            np.column_stack(
                [
                    wealth[:, -1] - 1,
                    np.exp(b[idx].sum(axis=1)) - 1,
                    (1 - wealth / peak).max(axis=1),
                ]
            )
        )
    returns, market, loss = np.concatenate(chunks).T
    if not np.isfinite([returns, market, loss]).all():
        raise ValueError("Scenario overflow")
    return {
        "paths": paths,
        "seed": seed,
        "block": block,
        "horizon": horizon,
        "return_pct": np.percentile(100 * returns, [5, 50, 95]).tolist(),
        "drawdown_p95_pct": float(np.percentile(100 * loss, 95)),
        "loss_pct": float(100 * np.mean(returns < 0)),
        "beat_pct": float(100 * np.mean(returns > market + 1e-12)),
    }
