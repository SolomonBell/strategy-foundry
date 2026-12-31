"""Repeat the four-family study with a frozen, survivor-biased stock list."""

import argparse
import json
from pathlib import Path

from src.lab.portfolio import Rule
from src.lab.report import render
from src.lab.research import study

ROOT = Path(__file__).resolve().parents[1]
STYLES = ("momentum", "reversal", "mean_reversion", "factor")
BASKET = ROOT / "docs" / "stock-universe.txt"


def experiment(directory, cache, symbols, style, stress=False):
    label = style + ("-stress" if stress else "")
    result = study(
        cache,
        symbols,
        "2015-01-01",
        "2026-12-29",
        style=style,
        holdings=20,
        rounds=3,
        trials=6,
        capital=1000,
        cost=10 if stress else 5,
        spread=8 if stress else 4,
        impact=60 if stress else 30,
        participation=1,
        paths=2000,
        seed=42,
    )
    (directory / f"{label}.json").write_text(json.dumps(result, allow_nan=False))
    (directory / f"{label}.html").write_text(render(result), encoding="utf-8")
    fixed = Rule(63, 20, 21, style).name
    rows = {r["name"]: r for r in result["ranking"]}
    adaptive = rows["Walk-forward"]
    return {
        "experiment": label,
        "first": result["dates"][0],
        "last": result["dates"][-1],
        "windows": len(result["folds"]),
        "unused_sessions": result["unused"],
        "trials": sum(f["trials"] for f in result["folds"]),
        "adaptive": adaptive,
        "fixed_63": rows[fixed],
        "equal": rows["Equal weight / 21d"],
        "benchmark": result["benchmark"],
        "single_position_windows": sum(
            f["selected"]["holdings"] == 1 for f in result["folds"]
        ),
        "gap": result["diagnostics"]["median_sharpe_drop"],
        "tests": len(rows),
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cache-dir", type=Path, default=Path("data/cache"))
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    names = BASKET.read_text().split()
    if len(set(names)) != len(names) or len(names) < 250 or "SPY" in names:
        raise ValueError("Expected at least 250 distinct stocks, excluding SPY")
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    for style in STYLES:
        for stress in (False, True):
            row = experiment(args.output, args.cache_dir, names, style, stress)
            if rows and (row["first"], row["last"]) != (
                rows[0]["first"],
                rows[0]["last"],
            ):
                raise ValueError("Forward windows differ")
            rows.append(row)
            print(row["experiment"], row["adaptive"]["cagr_pct"], flush=True)
    total = sum(r["tests"] for r in rows)
    for row in rows:
        p = row["adaptive"]["p_value"]
        row["campaign_adjusted_p"] = None if p is None else min(1, p * total)
    (args.output / "summary.json").write_text(
        json.dumps(rows, indent=2, allow_nan=False)
    )


if __name__ == "__main__":
    main()
