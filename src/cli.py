"""Strategy Foundry command-line interface.

Usage:
    python -m src.cli [--experiments-dir DIR] COMMAND [args]

Commands:
    create    Create a new experiment
    list      List all stored experiment IDs
    show ID   Display experiment metadata as JSON
    help      Show this help message
"""

import argparse
import json
import sys
from pathlib import Path

from src.agents import ExperimentManager
from src.database import ExperimentStore


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.cli",
        description="Strategy Foundry — experiment management CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "examples:\n"
            "  python -m src.cli create\n"
            "  python -m src.cli create --name sma-crossover-v1\n"
            "  python -m src.cli list\n"
            "  python -m src.cli show <experiment-id>\n"
        ),
    )
    parser.add_argument(
        "--experiments-dir",
        default="experiments",
        metavar="DIR",
        help="Base directory for experiment storage (default: experiments/)",
    )

    subparsers = parser.add_subparsers(dest="command", metavar="COMMAND")
    subparsers.required = False  # No command → print help, exit 0

    # create
    create_p = subparsers.add_parser("create", help="Create a new experiment")
    create_p.add_argument(
        "--name",
        default="experiment",
        help='Human-readable experiment name (default: "experiment")',
    )
    create_p.add_argument(
        "--hypothesis-id",
        default="tbd",
        metavar="ID",
        help='Hypothesis ID (default: "tbd")',
    )
    create_p.add_argument(
        "--spec-id",
        default="tbd",
        metavar="ID",
        help='Strategy spec ID (default: "tbd")',
    )

    # list
    subparsers.add_parser("list", help="List all stored experiment IDs")

    # show
    show_p = subparsers.add_parser("show", help="Display experiment metadata as JSON")
    show_p.add_argument("experiment_id", help="UUID of the experiment to display")

    # help (explicit subcommand — same as --help but friendlier)
    subparsers.add_parser("help", help="Show this help message and exit")

    return parser


# ---------------------------------------------------------------------------
# Command handlers
# ---------------------------------------------------------------------------


def cmd_create(args: argparse.Namespace, manager: ExperimentManager) -> int:
    exp = manager.create_experiment(
        name=args.name,
        hypothesis_id=args.hypothesis_id,
        spec_id=args.spec_id,
    )
    storage_path = Path(args.experiments_dir) / exp.id / "metadata.json"
    print("Experiment created successfully")
    print()
    print(f"Experiment ID:   {exp.id}")
    print(f"Storage Path:    {storage_path}")
    return 0


def cmd_list(manager: ExperimentManager) -> int:
    ids = manager.list_experiments()
    if not ids:
        print("No experiments found.")
        return 0
    count = len(ids)
    print(f"{count} experiment(s) found:\n")
    for exp_id in ids:
        print(f"  {exp_id}")
    return 0


def cmd_show(args: argparse.Namespace, manager: ExperimentManager) -> int:
    try:
        data = manager.load_experiment(args.experiment_id)
    except FileNotFoundError:
        print(
            f"Error: Experiment '{args.experiment_id}' not found.",
            file=sys.stderr,
        )
        return 1
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(data, indent=2))
    return 0


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command is None or args.command == "help":
        parser.print_help()
        return 0

    store = ExperimentStore(base_dir=args.experiments_dir)
    manager = ExperimentManager(store=store)

    if args.command == "create":
        return cmd_create(args, manager)
    if args.command == "list":
        return cmd_list(manager)
    if args.command == "show":
        return cmd_show(args, manager)

    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
