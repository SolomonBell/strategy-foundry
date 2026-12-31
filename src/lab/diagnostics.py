"""Exploratory one-sided paired block tests and training degradation checks."""

import numpy as np


def inference(active, seed=42, reps=1999, block=21):
    x = np.asarray(active, float)
    if x.ndim != 2 or not x.size or not np.isfinite(x).all() or reps < 1 or block < 1:
        raise ValueError("Invalid return matrix")
    n, k = x.shape
    if n < 5 * block:
        return [None] * k
    # Circular block sums with common indices preserve cross-strategy dependence.
    mean = x.mean(axis=0)
    centered = x - mean
    prefix = np.vstack(
        [np.zeros(k), np.vstack([centered, centered[:block]]).cumsum(axis=0)]
    )
    rng = np.random.default_rng(seed)
    full, tail = divmod(n, block)
    exceed = np.zeros(k)
    for first in range(0, reps, 64):
        starts = rng.integers(n, size=(min(64, reps - first), full + 1))
        u = starts[:, :full]
        sums = (prefix[u + block] - prefix[u]).sum(axis=1)
        v = starts[:, -1]
        sums += prefix[v + tail] - prefix[v]
        exceed += (sums >= mean * n - 1e-12).sum(axis=0)
    return [
        float((num + 1) / (reps + 1)) if sd > 1e-12 else None
        for num, sd in zip(exceed, x.std(axis=0))
    ]


def diagnostics(study, seed=42):
    names = [r["name"] for r in study["ranking"]]

    def log_returns(key):
        return np.diff(np.log(np.r_[1.0, study["curves"][key]]))

    active = (
        np.column_stack([log_returns(key) for key in names])
        - log_returns("Benchmark")[:, None]
    )
    raw = inference(active, seed)
    for row, p in zip(study["ranking"], raw):
        row.update(
            p_value=p, adjusted_p=None if p is None else min(1.0, p * len(names))
        )
    pairs = [
        (f["train_metrics"]["sharpe"], f["test_metrics"]["sharpe"])
        for f in study["folds"]
    ]
    gaps = [a - b for a, b in pairs if a is not None and b is not None]
    gap = float(np.median(gaps)) if gaps else None
    adaptive = next(r for r in study["ranking"] if r["name"] == "Walk-forward")
    flags = []
    singles = sum(f.get("selected", {}).get("holdings") == 1 for f in study["folds"])
    if singles and len(study.get("settings", {}).get("symbols", [])) > 1:
        flags.append(
            f"Single-position rules selected in {singles} of {len(pairs)} test windows"
        )
    if len(gaps) < 5:
        flags.append("Fewer than five comparable test windows")
    if gap is not None and gap > 0.5:
        flags.append("Median Sharpe fell by more than 0.5 in forward tests")
    if adaptive["adjusted_p"] is None:
        flags.append("Insufficient data or variation for inference")
    elif adaptive["adjusted_p"] >= 0.05:
        flags.append("No significant excess return after multiple comparisons")
    return {
        "tests": len(names),
        "single_position_windows": singles,
        "median_sharpe_drop": gap,
        "comparable_windows": len(gaps),
        "flags": flags,
        "repetitions": 1999,
        "block": 21,
        "adjustment": "Bonferroni",
        "seed": seed,
    }
