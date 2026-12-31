import json
import sys


def configure(parser):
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
        "--style", choices=["momentum", "reversal", "both"], default="both"
    )
    cmd.add_argument("--cost", type=float, default=5.0, help="Basis points per side")
    for k, v in dict(
        holdings=2, rebalance=21, train=504, test=126, trials=6, paths=1000, seed=42
    ).items():
        cmd.add_argument("--" + k, type=int, default=v)
    cmd.set_defaults(market_command=run)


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
