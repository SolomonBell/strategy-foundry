"""Local market research commands."""

import json
import sys
from datetime import date
from pathlib import Path


def configure(subparsers):
    from src.lab.cli import configure as configure_lab

    configure_lab(subparsers)
    check = subparsers.add_parser(
        "compare-data", help="Check vendor closes against a separate daily source"
    )
    check.add_argument("symbol")
    source = check.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--csv", type=Path, help="Reference CSV with Date and Close columns"
    )
    source.add_argument(
        "--alpha-vantage",
        action="store_true",
        help="Compact daily only, requires ALPHAVANTAGE_API_KEY",
    )
    check.add_argument("--tolerance-bps", type=float, default=5)
    test = subparsers.add_parser(
        "baseline", help="Offline daily momentum reference backtest"
    )
    test.add_argument("symbol")
    test.add_argument("--benchmark", default="SPY")
    test.add_argument("--lookback", type=int, default=20)
    test.add_argument("--cost-bps", type=float, default=5)
    test.add_argument(
        "--holdout-start",
        type=date.fromisoformat,
        help="Report separate results starting on the first session on or after this date",
    )
    roll = subparsers.add_parser(
        "rolling-baseline",
        help="Compare a fixed momentum rule over multiple windows and costs",
    )
    roll.add_argument("symbol")
    roll.add_argument("--benchmark", default="SPY")
    roll.add_argument("--lookback", type=int, default=20)
    roll.add_argument("--window", type=int, default=252)
    roll.add_argument("--step", type=int, default=63)
    roll.add_argument("--costs-bps", nargs="+", type=float, default=[0, 5, 10])
    roll.add_argument("--html", type=Path, help="Save a new standalone local report")
    audit = subparsers.add_parser(
        "audit-universe",
        help="Check historical membership intervals against cached prices",
    )
    audit.add_argument("intervals", type=Path)
    for cmd in [test, audit, roll]:
        cmd.add_argument("--start", required=True, type=date.fromisoformat)
        cmd.add_argument("--end", required=True, type=date.fromisoformat)
    for cmd in [check, test, audit, roll]:
        cmd.add_argument("--cache-dir", default=Path("data/cache"), type=Path)
        cmd.set_defaults(market_command=run)


def run(args):
    import pandas as pd

    from src.data.baseline import baseline
    from src.data.cache import DataCache
    from src.data.compare import alpha_daily, compare
    from src.data.providers import MarketDataRequest, checked_symbol
    from src.universe.history import audit

    cache = DataCache(args.cache_dir)
    try:
        if args.command == "compare-data":
            args.symbol = checked_symbol(args.symbol)
            ref = pd.read_csv(args.csv) if args.csv else alpha_daily(args.symbol)
            result = compare(cache, args.symbol, ref, args.tolerance_bps)
            print(json.dumps(result))
            return int(not result["passed"])
        if args.command == "rolling-baseline":
            from src.data.rolling import rolling
            from src.data.rolling_report import render

            req = MarketDataRequest(args.symbol, args.start, args.end)
            result = rolling(
                cache,
                req,
                args.benchmark,
                args.lookback,
                args.costs_bps,
                args.window,
                args.step,
            )
            if args.html:
                if args.html.suffix.lower() != ".html":
                    raise ValueError("Report must end in .html")
                html = render(result)
                with args.html.open("x", encoding="utf-8") as out:
                    out.write(html)
            print(json.dumps(result, allow_nan=False))
            return 0
        if args.command == "baseline":
            req = MarketDataRequest(args.symbol, args.start, args.end)
            print(
                json.dumps(
                    baseline(
                        cache,
                        req,
                        args.benchmark,
                        args.lookback,
                        args.cost_bps,
                        holdout_start=args.holdout_start,
                    )
                )
            )
            return 0
        seen = 0
        failures = 0
        for row in audit(args.intervals, args.start, args.end, cache):
            seen += 1
            failures += row["status"] != "complete"
            print(json.dumps(row))
        print(f"{seen} membership intervals, {failures} unresolved", file=sys.stderr)
        return int(bool(failures) or not seen)
    except (OSError, ValueError, TypeError, AttributeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
