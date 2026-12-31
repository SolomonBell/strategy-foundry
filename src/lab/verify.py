"""Optional LEAN parity check. Builds in a temporary directory outside the repository."""

import json
import shutil
import subprocess
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from src.data.cache import DataCache

from .portfolio import Rule, panel, simulate


def compare_equity(actual, expected, dates, tolerance=1e-7):
    a, b = np.asarray(actual, float), np.asarray(expected, float)
    if (
        not len(a)
        or a.shape != b.shape
        or len(a) != len(dates)
        or not np.isfinite([a, b]).all()
    ):
        raise ValueError("Missing or invalid parity series")
    delta = np.abs(a - b)
    failures = np.flatnonzero(delta > tolerance)
    return {
        "passed": not len(failures),
        "sessions": len(a),
        "max_error": float(delta.max()),
        "tolerance": tolerance,
        "first_mismatch": str(dates[failures[0]].date()) if len(failures) else None,
    }


def check(prices, rule, cost):
    if rule.style not in ("momentum", "reversal"):
        raise ValueError("Choose momentum or reversal")
    path = simulate(prices, rule, rule.lookback + 1, len(prices), cost)
    payload = {
        "Names": prices.columns.tolist(),
        "Dates": prices.index.strftime("%Y-%m-%dT21:00:00Z").tolist(),
        "Prices": prices.values.tolist(),
        "Lookback": rule.lookback,
        "Count": rule.holdings,
        "Interval": rule.rebalance,
        "Style": rule.style,
        "Cost": cost,
    }
    with TemporaryDirectory() as work:
        source = Path(__file__).with_name("lean")
        for name in ("Program.cs", "LeanCheck.csproj"):
            shutil.copy(source / name, work)
        proc = subprocess.run(
            ["dotnet", "run", "--project", "LeanCheck.csproj"],
            check=False,
            cwd=work,
            input=json.dumps(payload),
            capture_output=True,
            text=True,
            timeout=240,
        )
    if proc.returncode:
        raise ValueError((proc.stderr or proc.stdout)[-1000:])
    values = next(
        json.loads(line[7:])
        for line in proc.stdout.splitlines()
        if line.startswith("EQUITY=")
    )
    return compare_equity((1 + path["return"]).cumprod(), values, path.index)


def run(args):
    import sys

    try:
        prices, _ = panel(
            DataCache(Path(args.cache_dir)),
            args.symbols,
            args.symbols[0],
            date.fromisoformat(args.start),
            date.fromisoformat(args.end),
        )
        result = check(
            prices,
            Rule(args.lookback, args.holdings, args.rebalance, args.style),
            args.cost,
        )
        print(json.dumps(result))
        return int(not result["passed"])
    except (ValueError, OSError, subprocess.TimeoutExpired, StopIteration) as exc:
        print(
            f"LEAN comparison unavailable. Check .NET 10 and data. {exc}",
            file=sys.stderr,
        )
        return 2
