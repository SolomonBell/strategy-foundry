import json
import sys


def configure(parser):
    verify = parser.add_parser(
        "verify-lab",
        help="Compare a fixed rule with LEAN portfolio and indicator libraries (.NET 10)",
    )
    verify.add_argument("symbols", nargs="+")
    verify.add_argument("--cache-dir", default="data/cache")
    verify.add_argument("--start", required=True)
    verify.add_argument("--end", required=True)
    verify.add_argument("--cost", type=float, default=5.0)
    verify.add_argument("--lookback", type=int, default=63)
    verify.add_argument("--holdings", type=int, default=1)
    verify.add_argument("--rebalance", type=int, default=21)
    verify.add_argument("--style", choices=["momentum", "reversal"], default="momentum")
    verify.set_defaults(market_command=verify_run)
    viewer = parser.add_parser("lab", help="Open a local-only research dashboard")
    viewer.add_argument("--cache-dir", default="data/cache")
    viewer.add_argument("--port", type=int, default=8765)
    viewer.add_argument("--history", default="~/.strategy-foundry/lab.sqlite3")
    viewer.set_defaults(market_command=launch)
    cmd = parser.add_parser(
        "portfolio-study",
        help="Offline walk-forward portfolio study with local model search",
    )
    cmd.add_argument("symbols", nargs="+")
    cmd.add_argument("--start", required=True)
    cmd.add_argument("--end", required=True)
    cmd.add_argument("--benchmark", default="SPY")
    cmd.add_argument("--cache-dir", default="data/cache")
    cmd.add_argument(
        "--style",
        choices=["momentum", "reversal", "both", "pairs", "mean_reversion", "factor"],
        default="both",
    )
    cmd.add_argument("--cost", type=float, default=5.0, help="Basis points per side")
    cmd.add_argument(
        "--capital",
        type=float,
        default=0.0,
        help="Initial dollars per block, zero for flat fees only",
    )
    cmd.add_argument("--spread", type=float, default=0.0, help="Full spread in bps")
    cmd.add_argument(
        "--impact",
        type=float,
        default=0.0,
        help="Square-root impact coefficient in bps",
    )
    cmd.add_argument(
        "--participation",
        type=float,
        default=1.0,
        help="Maximum percent of 20-session dollar volume",
    )
    cmd.add_argument("--lookback", type=int, default=0)
    for k, v in {
        "holdings": 2,
        "rebalance": 21,
        "train": 504,
        "test": 126,
        "trials": 6,
        "rounds": 1,
        "paths": 1000,
        "seed": 42,
    }.items():
        cmd.add_argument("--" + k, type=int, default=v)
    cmd.set_defaults(market_command=run)


def verify_run(args):
    from .verify import run as verify_portfolio

    return verify_portfolio(args)


def launch(args):
    from .server import serve

    return serve(args)


def run(args):
    from .research import study

    try:
        options = {
            k: v
            for k, v in vars(args).items()
            if k not in ("command", "market_command", "experiments_dir")
        }
        print(json.dumps(study(**options), allow_nan=False))
        return 0
    except (ValueError, TypeError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
