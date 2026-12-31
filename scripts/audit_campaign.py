"""Cross-check stored daily curves, selectors, time boundaries and campaign totals."""

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.stock_campaign import BASKET, STYLES
from src.lab.diagnostics import inference


def verify(result, symbols):
    settings = result["settings"]
    if settings["symbols"] != symbols:
        raise ValueError("Universe changed")
    dates = result["dates"]
    if (
        sorted(set(dates)) != dates
        or len(dates) != len(result["folds"]) * settings["test"]
    ):
        raise ValueError("Duplicate or missing test dates")
    returns = {}
    for label, curve in result["curves"].items():
        equity = np.r_[1.0, curve]
        if (
            len(curve) != len(dates)
            or not np.isfinite(equity).all()
            or equity.min() <= 0
        ):
            raise ValueError("Invalid equity curve")
        returns[label] = equity[1:] / equity[:-1] - 1
        row = (
            result["benchmark"]
            if label == "Benchmark"
            else next(r for r in result["ranking"] if r["name"] == label)
        )
        annual = 100 * (equity[-1] ** (252 / len(curve)) - 1)
        loss = 100 * max(1 - equity / np.maximum.accumulate(equity))
        np.testing.assert_allclose(
            [annual, loss], [row["cagr_pct"], row["drawdown_pct"]], atol=1e-9
        )
    for i, fold in enumerate(result["folds"]):
        start = i * settings["test"]
        stop = start + settings["test"]
        if not (
            fold["train_start"] < fold["train_end"] < fold["start"] == dates[start]
            and fold["end"] == dates[stop - 1]
        ):
            raise ValueError("Overlapping training or wrong test dates")
        scores = {e["rule"]: e["training_sharpe"] for e in fold["trace"]}
        if len(scores) != fold["trials"] or fold["name"] != max(
            scores, key=lambda k: scores[k] if scores[k] is not None else -np.inf
        ):
            raise ValueError("Training decision disagrees with trial log")
        actual = returns["Walk-forward"][start:stop]
        np.testing.assert_allclose(
            actual, returns[fold["name"]][start:stop], atol=1e-10
        )
        np.testing.assert_allclose(
            100 * (np.prod(1 + actual) - 1),
            fold["test_metrics"]["total_pct"],
            atol=1e-9,
        )
    return returns["Benchmark"]


def audit(directory):
    universe = BASKET.read_text().split()
    summary = json.loads((directory / "summary.json").read_text())
    labels = [s + k for s in STYLES for k in ("", "-stress")]
    if [r["experiment"] for r in summary] != labels:
        raise ValueError("Incomplete campaign")
    active = []
    baseline = None
    tests = sum(r["tests"] for r in summary)
    for row in summary:
        data = json.loads((directory / (row["experiment"] + ".json")).read_text())
        benchmark = verify(data, universe)
        curves = data["curves"]
        active.append(
            np.diff(np.log(np.r_[1.0, curves["Walk-forward"]])) - np.log1p(benchmark)
        )
        if baseline is not None:
            np.testing.assert_array_equal(baseline, benchmark)
        baseline = benchmark
        adaptive = next(r for r in data["ranking"] if r["name"] == "Walk-forward")
        p = adaptive["p_value"]
        if row["adaptive"] != adaptive or row["campaign_adjusted_p"] != (
            None if p is None else min(1, p * tests)
        ):
            raise ValueError("Summary or multiple-testing mismatch")
        print(row["experiment"], "verified", len(benchmark), "daily returns")

    for length in (5, 21, 63):
        p = inference(np.column_stack(active), seed=42, reps=19999, block=length)
        print(
            "Block",
            length,
            "raw",
            p,
            "adjusted",
            [min(1, x * tests) if x is not None else None for x in p],
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    audit(parser.parse_args().directory)
