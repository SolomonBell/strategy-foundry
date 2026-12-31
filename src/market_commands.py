"""Local market research commands."""

import json
import sys
from datetime import date
from pathlib import Path


def configure(subparsers):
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
    audit = subparsers.add_parser(
        "audit-universe",
        help="Check historical membership intervals against cached prices",
    )
    audit.add_argument("intervals", type=Path)
    for cmd in [test, audit]:
        cmd.add_argument("--start", required=True, type=date.fromisoformat)
        cmd.add_argument("--end", required=True, type=date.fromisoformat)
    for cmd in [check, test, audit]:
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
