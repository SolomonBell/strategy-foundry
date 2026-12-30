"""Strategy Foundry command-line interface.

Primary workflows:
    strategy-from-edge    Translate a trading edge into a scored, backtested strategy
    research-campaign     Autonomous multi-iteration strategy research with failure learning

Run any command with --help for full argument documentation.
"""

import argparse
import json
import os
import sys
from datetime import date
from pathlib import Path

from dotenv import load_dotenv

from src.agents import ExperimentManager
from src.core.enums import (
    ConfidenceLevel,
    DataFrequency,
    GenerationMethod,
    HypothesisStatus,
    OverfittingRisk,
    SourceType,
    ValidationStatus,
)
from src.core.models import (
    BacktestResult,
    GeneratedStrategy,
    Hypothesis,
    ResearchNote,
    Scorecard,
    SignalDefinition,
    StrategySpec,
)
from src.backtesting import LeanBacktestEngine
from src.backtesting import available_engines as available_backtest_engines
from src.backtesting import get_engine as get_backtest_engine
from src.backtesting.lean_engine import lean_cli_available, lean_docker_image_available
from src.compiler import CompilationError, StrategyCompiler
from src.environment import CheckStatus, run_all_checks
from src.database import ExperimentStore
from src.generators import available_targets, get_generator
from src.generators.lean import LeanProjectGenerator, write_lean_project
from src.strategies import StrategySpecValidator, load_strategy_spec

load_dotenv()  # load .env from project root (no-op if file absent)

# Model used by all --provider claude subcommands.
# Override per-project via ANTHROPIC_MODEL in .env or the shell.
_DEFAULT_CLAUDE_MODEL: str = os.environ.get("ANTHROPIC_MODEL", "claude-haiku-4-5-20251001")


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------


class _ResearchParser(argparse.ArgumentParser):
    def parse_args(self, args=None, namespace=None):
        parsed = super().parse_args(args, namespace)
        if hasattr(parsed, "backtest_mode") and parsed.backtest_mode is None:
            parsed.backtest_mode = "simulated" if parsed.provider == "mock" else "real"
        return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = _ResearchParser(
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

    # demo-experiment
    subparsers.add_parser(
        "demo-experiment",
        help="Run a full-lifecycle demo experiment (offline, deterministic)",
    )

    # validate-spec
    validate_p = subparsers.add_parser(
        "validate-spec",
        help="Validate a StrategySpec JSON file and report errors/warnings",
    )
    validate_p.add_argument("spec_path", metavar="PATH", help="Path to the spec JSON file")

    # show-spec
    show_spec_p = subparsers.add_parser(
        "show-spec",
        help="Pretty-print a StrategySpec JSON file",
    )
    show_spec_p.add_argument("spec_path", metavar="PATH", help="Path to the spec JSON file")

    # compile-spec
    compile_p = subparsers.add_parser(
        "compile-spec",
        help="Compile a StrategySpec to a StrategyIR and print the result",
    )
    compile_p.add_argument("spec_path", metavar="PATH", help="Path to the spec JSON file")

    # generate-code
    gen_p = subparsers.add_parser(
        "generate-code",
        help="Generate a strategy skeleton from a StrategySpec JSON file",
    )
    gen_p.add_argument("spec_path", metavar="PATH", help="Path to the spec JSON file")
    gen_p.add_argument(
        "--target",
        default="python_template",
        metavar="TARGET",
        help=f"Generator target (default: python_template). Available: {', '.join(available_targets())}",
    )
    gen_p.add_argument(
        "--output",
        default=None,
        metavar="FILE",
        help="Write generated code to FILE instead of stdout",
    )

    # generate-lean-project
    gen_lean_p = subparsers.add_parser(
        "generate-lean-project",
        help="Generate a complete LEAN project folder from a StrategySpec JSON file",
    )
    gen_lean_p.add_argument(
        "spec_path", metavar="PATH", help="Path to the StrategySpec JSON file"
    )
    gen_lean_p.add_argument(
        "--output-dir",
        default="generated/lean",
        metavar="DIR",
        help="Base directory for generated LEAN projects (default: generated/lean)",
    )

    # backtest-engines
    subparsers.add_parser(
        "backtest-engines",
        help="List available backtesting engines and their executable status",
    )

    # run-backtest
    run_bt_p = subparsers.add_parser(
        "run-backtest",
        help="Generate a LEAN project from a StrategySpec and run it with the lean CLI",
    )
    run_bt_p.add_argument("spec_path", metavar="PATH", help="Path to the StrategySpec JSON file")
    run_bt_p.add_argument(
        "--workspace-dir",
        default="lean-workspace",
        metavar="DIR",
        help="LEAN workspace directory containing lean.json (default: lean-workspace/)",
    )
    run_bt_p.add_argument(
        "--output-dir",
        default=None,
        metavar="DIR",
        help="Directory for generated LEAN projects (default: <workspace-dir>/projects/)",
    )
    run_bt_p.add_argument(
        "--no-pull",
        action="store_true",
        default=False,
        help="Skip pulling the latest LEAN Docker image before running",
    )
    run_bt_p.add_argument(
        "--timeout",
        type=int,
        default=600,
        metavar="SECONDS",
        help="Backtest subprocess timeout in seconds (default: 600)",
    )

    # fetch-data
    fetch_data_p = subparsers.add_parser(
        "fetch-data",
        help="Download OHLCV market data and save to local parquet cache",
    )
    fetch_data_p.add_argument("symbol", metavar="SYMBOL", help="Ticker symbol (e.g. SPY)")
    fetch_data_p.add_argument(
        "--start", required=True, metavar="YYYY-MM-DD", help="Start date (inclusive)"
    )
    fetch_data_p.add_argument(
        "--end", required=True, metavar="YYYY-MM-DD", help="End date (inclusive)"
    )
    fetch_data_p.add_argument(
        "--provider",
        default="yahoo",
        metavar="NAME",
        help="Data provider to use (default: yahoo)",
    )
    fetch_data_p.add_argument(
        "--frequency",
        default="daily",
        metavar="FREQ",
        help="US equities: daily, weekly, monthly, 1m, 5m, 15m, 30m, 1h",
    )
    fetch_data_p.add_argument(
        "--cache-dir",
        default="data/cache",
        metavar="DIR",
        help="Root directory for the parquet cache (default: data/cache/)",
    )
    fetch_data_p.add_argument(
        "--force",
        action="store_true",
        default=False,
        help="Re-download even if cached data already exists",
    )

    from src.market_commands import configure
    configure(subparsers)

    batch = subparsers.add_parser("sync-data", help="Resume a multi-symbol Yahoo download")
    batch.add_argument("symbols", nargs="*", help="Space-separated ticker symbols")
    batch.add_argument("--symbols-file", type=Path, help="One ticker per line")
    batch.add_argument("--start", required=True)
    batch.add_argument("--end", required=True)
    batch.add_argument("--frequency", default="daily")
    batch.add_argument("--cache-dir", default="data/cache")
    batch.add_argument("--force", action="store_true")

    # convert-data
    convert_data_p = subparsers.add_parser(
        "convert-data",
        help="Convert cached OHLCV parquet data to LEAN daily equity ZIP format",
    )
    convert_data_p.add_argument("symbol", metavar="SYMBOL", help="Ticker symbol (e.g. SPY)")
    convert_data_p.add_argument(
        "--workspace-dir",
        default="lean-workspace",
        metavar="DIR",
        help="LEAN workspace directory (default: lean-workspace/)",
    )
    convert_data_p.add_argument(
        "--cache-dir",
        default="data/cache",
        metavar="DIR",
        help="Root directory of the parquet cache (default: data/cache/)",
    )
    convert_data_p.add_argument(
        "--frequency",
        default="daily",
        metavar="FREQ",
        help="Bar frequency (default: daily; only daily is supported for LEAN conversion)",
    )

    convert_data_p.add_argument("--price-basis", choices=["vendor", "adjusted"], default="vendor",
                                help="Use Yahoo OHLC or scale OHLC with adjusted close")

    # data-check
    data_check_p = subparsers.add_parser(
        "data-check",
        help="Report which LEAN data files are present or missing for a strategy spec",
    )
    data_check_p.add_argument(
        "spec_path", metavar="PATH", help="Path to the StrategySpec JSON file"
    )
    data_check_p.add_argument(
        "--workspace-dir",
        default="lean-workspace",
        metavar="DIR",
        help="LEAN workspace directory; data is expected at <workspace-dir>/data/ (default: lean-workspace/)",
    )

    # score-backtest
    score_bt_p = subparsers.add_parser(
        "score-backtest",
        help="Score a BacktestExecutionResult JSON on a 0–100 scale",
    )
    score_bt_p.add_argument(
        "result_json_path",
        metavar="RESULT_JSON",
        help="Path to execution_result.json produced by run-backtest",
    )
    score_bt_p.add_argument(
        "--benchmark-symbol",
        default=None,
        metavar="SYMBOL",
        help="Benchmark ticker for comparison (default: from spec.benchmark, or SPY)",
    )
    score_bt_p.add_argument(
        "--benchmark-return",
        type=float,
        default=None,
        metavar="PCT",
        help=(
            "Benchmark total return %% over the backtest period "
            "(e.g. 46.0 for +46%%). "
            "If omitted, will be computed from cache when --spec-path is provided."
        ),
    )
    score_bt_p.add_argument(
        "--spec-path",
        default=None,
        metavar="PATH",
        help=(
            "Path to the StrategySpec JSON used for this backtest. "
            "Required for auto-computing benchmark return from cache."
        ),
    )
    score_bt_p.add_argument(
        "--cache-dir",
        default="data/cache",
        metavar="DIR",
        help="Root directory of the parquet cache (default: data/cache/)",
    )

    # analyze-backtest
    analyze_bt_p = subparsers.add_parser(
        "analyze-backtest",
        help="Generate a rule-based analysis report from a BacktestExecutionResult JSON",
    )
    analyze_bt_p.add_argument(
        "result_json_path",
        metavar="RESULT_JSON",
        help="Path to execution_result.json produced by run-backtest",
    )
    analyze_bt_p.add_argument(
        "--spec-path",
        default=None,
        metavar="PATH",
        help="Path to the StrategySpec JSON (provides strategy name and benchmark info)",
    )
    analyze_bt_p.add_argument(
        "--score-json",
        default=None,
        metavar="PATH",
        help="Path to a pre-computed ScoringResult JSON (skips re-scoring)",
    )
    analyze_bt_p.add_argument(
        "--benchmark-return",
        type=float,
        default=None,
        metavar="PCT",
        help="Benchmark total return %% over the backtest period (e.g. 46.0 for +46%%)",
    )
    analyze_bt_p.add_argument(
        "--benchmark-symbol",
        default=None,
        metavar="SYMBOL",
        help="Benchmark ticker for comparison (default: from spec.benchmark, or SPY)",
    )
    analyze_bt_p.add_argument(
        "--cache-dir",
        default="data/cache",
        metavar="DIR",
        help="Root directory of the parquet cache (default: data/cache/)",
    )
    analyze_bt_p.add_argument(
        "--output",
        default=None,
        metavar="FILE",
        help="Write the AnalysisReport JSON to FILE",
    )

    # plan-improvements
    plan_p = subparsers.add_parser(
        "plan-improvements",
        help=(
            "Generate a rule-based improvement plan from a BacktestExecutionResult JSON. "
            "Proposes spec changes only — does not mutate any strategy files."
        ),
    )
    plan_p.add_argument(
        "result_json_path",
        metavar="RESULT_JSON",
        help="Path to execution_result.json produced by run-backtest",
    )
    plan_p.add_argument(
        "--spec-path",
        default=None,
        metavar="PATH",
        help="Path to the StrategySpec JSON (provides strategy name and signal details)",
    )
    plan_p.add_argument(
        "--analysis-json",
        default=None,
        metavar="PATH",
        help="Path to a pre-computed AnalysisReport JSON (skips re-analysis)",
    )
    plan_p.add_argument(
        "--score-json",
        default=None,
        metavar="PATH",
        help="Path to a pre-computed ScoringResult JSON (skips re-scoring)",
    )
    plan_p.add_argument(
        "--benchmark-return",
        type=float,
        default=None,
        metavar="PCT",
        help="Benchmark total return %% over the backtest period (e.g. 46.0 for +46%%)",
    )
    plan_p.add_argument(
        "--benchmark-symbol",
        default=None,
        metavar="SYMBOL",
        help="Benchmark ticker for comparison (default: from spec.benchmark, or SPY)",
    )
    plan_p.add_argument(
        "--cache-dir",
        default="data/cache",
        metavar="DIR",
        help="Root directory of the parquet cache (default: data/cache/)",
    )
    plan_p.add_argument(
        "--output",
        default=None,
        metavar="FILE",
        help="Write the ImprovementPlan JSON to FILE",
    )

    # mutate-strategy
    mutate_p = subparsers.add_parser(
        "mutate-strategy",
        help=(
            "Apply an ImprovementPlan to a StrategySpec and save a new mutated spec. "
            "Does not run a backtest or modify the original file."
        ),
    )
    mutate_p.add_argument(
        "spec_path",
        metavar="SPEC_PATH",
        help="Path to the source StrategySpec JSON file",
    )
    mutate_p.add_argument(
        "--plan-path",
        required=True,
        metavar="PLAN_PATH",
        help="Path to an ImprovementPlan JSON file (produced by plan-improvements)",
    )
    mutate_p.add_argument(
        "--output",
        required=True,
        metavar="OUTPUT_PATH",
        help="Destination path for the mutated StrategySpec JSON",
    )

    # run-improvement-cycle
    cycle_p = subparsers.add_parser(
        "run-improvement-cycle",
        help=(
            "Run a full one-cycle improvement pipeline: score → analyze → plan → mutate. "
            "Requires an existing BacktestExecutionResult JSON. Does not execute backtests."
        ),
    )
    cycle_p.add_argument(
        "spec_path",
        metavar="SPEC_PATH",
        help="Path to the source StrategySpec JSON file",
    )
    cycle_p.add_argument(
        "result_json_path",
        metavar="RESULT_JSON",
        help="Path to execution_result.json produced by run-backtest",
    )
    cycle_p.add_argument(
        "--benchmark-symbol",
        default=None,
        metavar="SYMBOL",
        help="Benchmark ticker for comparison (default: from spec.benchmark, or SPY)",
    )
    cycle_p.add_argument(
        "--benchmark-return",
        type=float,
        default=None,
        metavar="PCT",
        help=(
            "Benchmark total return %% over the backtest period (e.g. 46.0 for +46%%). "
            "If omitted, benchmark comparison is skipped."
        ),
    )
    cycle_p.add_argument(
        "--output",
        default=None,
        metavar="FILE",
        help="Write the full ImprovementCycleResult JSON to FILE",
    )
    cycle_p.add_argument(
        "--output-spec",
        default=None,
        metavar="FILE",
        help="Write the mutated StrategySpec JSON to FILE",
    )

    # history-summary
    summary_p = subparsers.add_parser(
        "history-summary",
        help="Print a summary of a saved ExperimentHistory JSON file",
    )
    summary_p.add_argument(
        "--history-path",
        required=True,
        metavar="PATH",
        help="Path to the experiment history JSON file",
    )

    # history-lineage
    lineage_p = subparsers.add_parser(
        "history-lineage",
        help="Print the ancestor chain for a strategy in a saved ExperimentHistory",
    )
    lineage_p.add_argument(
        "strategy_id",
        metavar="STRATEGY_ID",
        help="UUID of the strategy whose lineage to display",
    )
    lineage_p.add_argument(
        "--history-path",
        required=True,
        metavar="PATH",
        help="Path to the experiment history JSON file",
    )

    # run-ai-experiment
    ai_exp_p = subparsers.add_parser(
        "run-ai-experiment",
        help=(
            "[DEPRECATED] Use 'research-demo' instead. "
            "Generate a strategy from a ResearchCorpus using AI, then run a full "
            "deterministic experiment: backtest → score → analyze → plan → mutate."
        ),
    )
    ai_exp_p.add_argument(
        "--corpus-path",
        required=True,
        metavar="PATH",
        help="Path to a ResearchCorpus JSON file (see examples/research/sample_corpus.json)",
    )
    ai_exp_p.add_argument(
        "--universe",
        nargs="+",
        required=True,
        metavar="SYMBOL",
        help="One or more ticker symbols defining the strategy universe (e.g. SPY QQQ)",
    )
    ai_exp_p.add_argument(
        "--provider",
        default="mock",
        choices=["mock", "claude"],
        help="LLM provider to use: mock (no API key) or claude (requires ANTHROPIC_API_KEY). "
             "Default: mock",
    )
    ai_exp_p.add_argument(
        "--model",
        default=_DEFAULT_CLAUDE_MODEL,
        metavar="MODEL",
        help="Model name when --provider claude is selected (default: $ANTHROPIC_MODEL or claude-haiku-4-5-20251001)",
    )
    ai_exp_p.add_argument(
        "--output",
        default=None,
        metavar="FILE",
        help="Write the full AIExperimentRunResult JSON to FILE",
    )
    ai_exp_p.add_argument(
        "--output-spec",
        default=None,
        metavar="FILE",
        help="Write the generated StrategySpec JSON to FILE (only written when result is valid)",
    )
    ai_exp_p.add_argument(
        "--benchmark-symbol",
        default=None,
        metavar="SYMBOL",
        help="Benchmark ticker for comparison passed to ExperimentRunner (default: None)",
    )
    ai_exp_p.add_argument(
        "--benchmark-return",
        type=float,
        default=None,
        metavar="PCT",
        help="Pre-computed benchmark total return %% for ExperimentRunner (e.g. 46.0 for +46%%)",
    )
    ai_exp_p.add_argument(
        "--backtest-mode",
        default=None,
        choices=["simulated", "real"],
        dest="backtest_mode",
        help="Backtest engine to use: simulated (fast, synthetic metrics) or real "
             "(requires lean CLI + Docker). Default: simulated for mock, real for Claude",
    )
    ai_exp_p.add_argument(
        "--store-dir",
        default="data/research_pipeline_runs",
        metavar="DIR",
        dest="store_dir",
        help="Directory for persisting ResearchPipelineRun records. "
             "Default: data/research_pipeline_runs",
    )
    ai_exp_p.add_argument(
        "--workspace-dir",
        default="lean-workspace",
        metavar="DIR",
        dest="workspace_dir",
        help="LEAN workspace directory (only used when --backtest-mode real). "
             "Default: lean-workspace",
    )

    # run-ai-batch
    ai_batch_p = subparsers.add_parser(
        "run-ai-batch",
        help=(
            "[DEPRECATED] Use 'research-campaign' instead. "
            "Generate and evaluate N AI strategies from a ResearchCorpus, then report "
            "the best result by score."
        ),
    )
    ai_batch_p.add_argument(
        "--corpus-path",
        required=True,
        metavar="PATH",
        help="Path to a ResearchCorpus JSON file (see examples/research/sample_corpus.json)",
    )
    ai_batch_p.add_argument(
        "--universe",
        nargs="+",
        required=True,
        metavar="SYMBOL",
        help="One or more ticker symbols defining the strategy universe (e.g. SPY QQQ)",
    )
    ai_batch_p.add_argument(
        "--provider",
        default="mock",
        choices=["mock", "claude"],
        help="LLM provider to use: mock (no API key) or claude (requires ANTHROPIC_API_KEY). "
             "Default: mock",
    )
    ai_batch_p.add_argument(
        "--model",
        default=_DEFAULT_CLAUDE_MODEL,
        metavar="MODEL",
        help="Model name when --provider claude is selected (default: $ANTHROPIC_MODEL or claude-haiku-4-5-20251001)",
    )
    ai_batch_p.add_argument(
        "--count",
        type=int,
        default=5,
        metavar="N",
        help="Number of independent AI experiment runs (default: 5)",
    )
    ai_batch_p.add_argument(
        "--output",
        default=None,
        metavar="FILE",
        help="Write the full AIBatchRunResult JSON to FILE",
    )
    ai_batch_p.add_argument(
        "--benchmark-symbol",
        default=None,
        metavar="SYMBOL",
        help="Benchmark ticker for comparison forwarded to each run (default: None)",
    )
    ai_batch_p.add_argument(
        "--benchmark-return",
        type=float,
        default=None,
        metavar="PCT",
        help="Pre-computed benchmark total return %% forwarded to each run (e.g. 46.0 for +46%%)",
    )
    ai_batch_p.add_argument(
        "--backtest-mode",
        default=None,
        choices=["simulated", "real"],
        dest="backtest_mode",
        help="Backtest engine to use: simulated (fast, synthetic metrics) or real "
             "(requires lean CLI + Docker). Default: simulated for mock, real for Claude",
    )
    ai_batch_p.add_argument(
        "--store-dir",
        default="data/research_pipeline_runs",
        metavar="DIR",
        dest="store_dir",
        help="Directory for persisting ResearchPipelineRun records. "
             "Default: data/research_pipeline_runs",
    )
    ai_batch_p.add_argument(
        "--workspace-dir",
        default="lean-workspace",
        metavar="DIR",
        dest="workspace_dir",
        help="LEAN workspace directory (only used when --backtest-mode real). "
             "Default: lean-workspace",
    )

    # inspect-ai-batch
    inspect_p = subparsers.add_parser(
        "inspect-ai-batch",
        help="Inspect an AI batch result file and evaluate strategy diversity.",
    )
    inspect_p.add_argument(
        "batch_result",
        metavar="FILE",
        help="Path to an AIBatchRunResult JSON file (produced by run-ai-batch --output)",
    )

    # env-check
    subparsers.add_parser(
        "env-check",
        help="Check that the local environment is ready for Strategy Foundry",
    )

    # research-pipeline-run
    rpr_p = subparsers.add_parser(
        "research-pipeline-run",
        help=(
            "Run the v2 research pipeline once: hypothesis → ResearchCandidate → StrategySpec. "
            "Persists the run record to --store-dir."
        ),
    )
    rpr_p.add_argument(
        "--hypothesis",
        required=True,
        metavar="TEXT",
        help="Research hypothesis or prompt for the pipeline",
    )
    rpr_p.add_argument(
        "--universe",
        nargs="+",
        default=["SPY"],
        metavar="SYMBOL",
        help="Ticker symbols defining the strategy universe (default: SPY)",
    )
    rpr_p.add_argument(
        "--provider",
        default="mock",
        choices=["mock", "claude"],
        help=(
            "LLM provider to use: mock (no API key) or claude "
            "(requires ANTHROPIC_API_KEY). Default: mock"
        ),
    )
    rpr_p.add_argument(
        "--model",
        default=_DEFAULT_CLAUDE_MODEL,
        metavar="MODEL",
        help="Model name when --provider claude is selected (default: $ANTHROPIC_MODEL or claude-haiku-4-5-20251001)",
    )
    rpr_p.add_argument(
        "--store-dir",
        default="data/research_pipeline_runs",
        metavar="DIR",
        dest="store_dir",
        help=(
            "Directory for persisting pipeline run records "
            "(default: data/research_pipeline_runs)"
        ),
    )
    rpr_p.add_argument(
        "--metadata",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help=(
            "Optional metadata key=value pairs stored on the run record "
            "(repeatable, e.g. --metadata env=dev --metadata version=1)"
        ),
    )

    # research-demo
    research_demo_p = subparsers.add_parser(
        "research-demo",
        help=(
            "Run the full Strategy Foundry research pipeline end-to-end: "
            "AI hypothesis → AI candidate generation → StrategySpec → backtest → "
            "score → analysis → persist."
        ),
    )
    research_demo_p.add_argument(
        "hypothesis",
        metavar="HYPOTHESIS",
        help="Research hypothesis or prompt for the AI pipeline",
    )
    research_demo_p.add_argument(
        "--universe",
        nargs="+",
        default=["SPY"],
        metavar="SYMBOL",
        help="Ticker symbols for the strategy universe (default: SPY)",
    )
    research_demo_p.add_argument(
        "--provider",
        default="mock",
        choices=["mock", "claude"],
        help=(
            "LLM provider: mock (no API key) or claude "
            "(requires ANTHROPIC_API_KEY). Default: mock"
        ),
    )
    research_demo_p.add_argument(
        "--model",
        default=_DEFAULT_CLAUDE_MODEL,
        metavar="MODEL",
        help="Model name when --provider claude is selected (default: $ANTHROPIC_MODEL or claude-haiku-4-5-20251001)",
    )
    research_demo_p.add_argument(
        "--start-date",
        default=None,
        metavar="YYYY-MM-DD",
        dest="start_date",
        help="Evaluation start date (stored as run metadata)",
    )
    research_demo_p.add_argument(
        "--end-date",
        default=None,
        metavar="YYYY-MM-DD",
        dest="end_date",
        help="Evaluation end date (stored as run metadata)",
    )
    research_demo_p.add_argument(
        "--store-dir",
        default="data/research_execution_results",
        metavar="DIR",
        dest="store_dir",
        help=(
            "Directory for persisting ResearchExecutionResult records "
            "(default: data/research_execution_results)"
        ),
    )
    research_demo_p.add_argument(
        "--backtest-mode",
        default=None,
        choices=["simulated", "real"],
        dest="backtest_mode",
        help=(
            "Backtest engine: simulated (fast, synthetic metrics) or real "
            "(requires lean CLI + Docker). Default: simulated for mock, real for Claude"
        ),
    )

    # research-campaign
    research_campaign_p = subparsers.add_parser(
        "research-campaign",
        help=(
            "Run an autonomous multi-iteration research campaign: repeatedly generate, "
            "execute, score, and rank strategies; persist a campaign summary."
        ),
    )
    research_campaign_p.add_argument(
        "hypothesis",
        metavar="HYPOTHESIS",
        help="Research hypothesis or prompt to drive all campaign iterations",
    )
    research_campaign_p.add_argument(
        "--universe",
        nargs="+",
        default=["SPY"],
        metavar="SYMBOL",
        help="Ticker symbols for the strategy universe (default: SPY)",
    )
    research_campaign_p.add_argument(
        "--provider",
        default="mock",
        choices=["mock", "claude"],
        help=(
            "LLM provider: mock (no API key) or claude "
            "(requires ANTHROPIC_API_KEY). Default: mock"
        ),
    )
    research_campaign_p.add_argument(
        "--model",
        default=_DEFAULT_CLAUDE_MODEL,
        metavar="MODEL",
        help="Model name when --provider claude is selected (default: $ANTHROPIC_MODEL or claude-haiku-4-5-20251001)",
    )
    research_campaign_p.add_argument(
        "--iterations",
        type=int,
        default=10,
        metavar="N",
        help="Number of research iterations to run (default: 10)",
    )
    research_campaign_p.add_argument(
        "--execution-store-dir",
        default="data/research_execution_results",
        metavar="DIR",
        dest="execution_store_dir",
        help=(
            "Directory for individual execution results "
            "(default: data/research_execution_results)"
        ),
    )
    research_campaign_p.add_argument(
        "--campaign-store-dir",
        default="data/research_campaigns",
        metavar="DIR",
        dest="campaign_store_dir",
        help="Directory for campaign summary records (default: data/research_campaigns)",
    )
    research_campaign_p.add_argument(
        "--knowledge-store-dir",
        default=None,
        metavar="DIR",
        dest="knowledge_store_dir",
        help=(
            "Directory for extracted knowledge entries (optional). "
            "When provided, a knowledge entry is saved after each successful iteration."
        ),
    )
    research_campaign_p.add_argument(
        "--top-k",
        type=int,
        default=5,
        metavar="K",
        dest="top_k",
        help="Number of top-ranked results to include in the campaign summary (default: 5)",
    )
    research_campaign_p.add_argument(
        "--backtest-mode",
        default=None,
        choices=["simulated", "real"],
        dest="backtest_mode",
        help=(
            "Backtest engine: simulated (fast, synthetic metrics) or real "
            "(requires lean CLI + Docker). Default: simulated for mock, real for Claude"
        ),
    )
    research_campaign_p.add_argument(
        "--workspace-dir",
        default="lean-workspace",
        metavar="DIR",
        dest="workspace_dir",
        help=(
            "LEAN workspace directory containing lean.json "
            "(only used when --backtest-mode real). Default: lean-workspace"
        ),
    )

    # strategy-from-edge
    sfe_p = subparsers.add_parser(
        "strategy-from-edge",
        help=(
            "Translate a user-described trading edge into a ResearchCandidate and run "
            "the full pipeline: repair → validate → backtest → score → analysis."
        ),
    )
    sfe_p.add_argument(
        "edge",
        metavar="EDGE_DESCRIPTION",
        help=(
            'Natural language description of your trading edge, e.g. '
            '"Buy SPY when the 20-day return is positive and RSI is above 50."'
        ),
    )
    sfe_p.add_argument(
        "--universe",
        nargs="+",
        default=["SPY"],
        metavar="SYMBOL",
        help="Ticker symbols for the strategy universe (default: SPY)",
    )
    sfe_p.add_argument(
        "--provider",
        default="mock",
        choices=["mock", "claude"],
        help="LLM provider: mock (no API key) or claude (requires ANTHROPIC_API_KEY). Default: mock",
    )
    sfe_p.add_argument(
        "--model",
        default=_DEFAULT_CLAUDE_MODEL,
        metavar="MODEL",
        help=(
            "Model name when --provider claude is selected "
            "(default: $ANTHROPIC_MODEL or claude-haiku-4-5-20251001)"
        ),
    )
    sfe_p.add_argument(
        "--backtest-mode",
        default=None,
        choices=["simulated", "real"],
        dest="backtest_mode",
        help=(
            "Backtest engine: simulated (fast, synthetic metrics) or real "
            "(requires lean CLI + Docker). Default: simulated for mock, real for Claude"
        ),
    )
    sfe_p.add_argument(
        "--store-dir",
        default="data/research_execution_results",
        metavar="DIR",
        dest="store_dir",
        help="Directory for persisting results (default: data/research_execution_results)",
    )
    sfe_p.add_argument(
        "--start-date",
        default=None,
        metavar="YYYY-MM-DD",
        dest="start_date",
        help="Evaluation start date (stored as run metadata)",
    )
    sfe_p.add_argument(
        "--end-date",
        default=None,
        metavar="YYYY-MM-DD",
        dest="end_date",
        help="Evaluation end date (stored as run metadata)",
    )

    # help (explicit subcommand — same as --help but friendlier)
    for command in (ai_exp_p, ai_batch_p, rpr_p, research_demo_p, research_campaign_p, sfe_p):
        command.add_argument("--extended-universe", action="store_true",
                             help="Also approve requested tickers from examples/us-watchlist.txt for this run")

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
# demo-experiment — full offline lifecycle
# ---------------------------------------------------------------------------


def cmd_demo_experiment(args: argparse.Namespace, manager: ExperimentManager) -> int:
    """Build every pipeline object with placeholder data and run the full lifecycle."""

    # 1. ResearchNote --------------------------------------------------------
    note = ResearchNote(
        source_type=SourceType.MANUAL,
        source_ref="manual:sma-crossover-academic-review",
        title="Simple Moving Average Crossover: Literature Review",
        summary=(
            "A review of SMA crossover strategies on US large-cap equities. "
            "The 50/200-day golden-cross signal has documented positive alpha "
            "over full market cycles in several peer-reviewed studies, though "
            "efficacy diminishes post-2010 in highly liquid markets."
        ),
        key_hypotheses=[
            "Golden cross predicts positive momentum over a 12-month horizon.",
            "Signal degrades in low-volatility, trending regimes.",
        ],
        signals=["50-day SMA", "200-day SMA"],
        asset_class="US Equities",
        frequency=DataFrequency.DAILY,
        tags=["sma", "momentum", "crossover", "demo"],
    )

    # 2. Hypothesis ----------------------------------------------------------
    hyp = Hypothesis(
        thesis=(
            "A 50/200-day SMA crossover generates positive alpha on US "
            "large-cap equities when applied to SPY over a full market cycle."
        ),
        expected_edge=(
            "Trend-following momentum captures sustained directional moves "
            "after major market regime changes, reducing exposure during "
            "prolonged bear markets."
        ),
        null_hypothesis=(
            "The 50/200-day crossover produces returns statistically "
            "indistinguishable from buy-and-hold SPY after transaction costs."
        ),
        signal_description=(
            "Buy when the 50-day SMA crosses above the 200-day SMA "
            "(golden cross). Sell when it crosses below (death cross). "
            "100% long SPY or flat; no shorting."
        ),
        asset_class="US Equities",
        frequency=DataFrequency.DAILY,
        confidence_prior=ConfidenceLevel.MEDIUM,
        status=HypothesisStatus.ACTIVE,
        source_note_ids=[note.id],
    )

    # 3. StrategySpec --------------------------------------------------------
    spec = StrategySpec(
        hypothesis_id=hyp.id,
        name="sma-crossover-50-200-v1",
        description=(
            "50/200-day SMA crossover on SPY. "
            "In-sample: 2010–2018. Out-of-sample: 2019–2023."
        ),
        universe=["SPY"],
        in_sample_start=date(2010, 1, 4),
        in_sample_end=date(2018, 12, 31),
        out_of_sample_start=date(2019, 1, 2),
        out_of_sample_end=date(2023, 12, 29),
        entry_rules=(
            "Go long SPY when the 50-day SMA crosses above the 200-day SMA. "
            "Evaluate signal at market close; execute at next open."
        ),
        exit_rules=(
            "Exit long when the 50-day SMA crosses below the 200-day SMA. "
            "Evaluate signal at market close; execute at next open."
        ),
        position_sizing="100% of portfolio allocated to SPY when in position; 0% (cash) when flat.",
        max_position_pct=1.0,
        data_frequency=DataFrequency.DAILY,
        benchmark="SPY",
        stop_loss_pct=-0.12,
        rebalance_frequency="event-driven",
        signals=[
            SignalDefinition(name="sma_50", description="50-day simple moving average of close", lookback=50),
            SignalDefinition(name="sma_200", description="200-day simple moving average of close", lookback=200),
        ],
    )

    # 4. GeneratedStrategy ---------------------------------------------------
    strategy = GeneratedStrategy(
        spec_id=spec.id,
        code_path="strategies/sma_crossover_50_200_v1.py",
        code_hash="demo_placeholder_sha256_not_a_real_hash",
        generation_method=GenerationMethod.MANUAL,
        validation_status=ValidationStatus.PASSED,
    )

    # 5. BacktestResult — realistic but entirely fake metrics ----------------
    result = BacktestResult(
        strategy_id=strategy.id,
        spec_id=spec.id,
        data_source="local:data/raw/spy_daily.csv",
        data_hash="demo_placeholder_data_hash_not_real",
        date_range_start=date(2010, 1, 4),
        date_range_end=date(2023, 12, 29),
        universe_realized=["SPY"],
        benchmark="SPY",
        slippage_bps=5.0,
        commission_per_trade=1.0,
        equity_curve_path="results/sma50_200_equity_curve.csv",
        trade_log_path="results/sma50_200_trade_log.csv",
        total_return=1.87,
        annualized_return=0.088,
        benchmark_return=1.41,
        alpha=0.029,
        sharpe_ratio=0.81,
        sortino_ratio=1.12,
        calmar_ratio=0.39,
        max_drawdown=-0.248,
        max_drawdown_duration_days=328,
        win_rate=0.57,
        profit_factor=1.41,
        num_trades=20,
    )

    # 6. Scorecard -----------------------------------------------------------
    scorecard = Scorecard(
        backtest_result_id=result.id,
        thresholds_config_path="configs/scoring_thresholds_v1.yaml",
        metric_scores={
            "sharpe_ratio": 0.71,
            "max_drawdown": 0.63,
            "win_rate": 0.67,
            "alpha": 0.73,
            "oos_degradation": 0.78,
        },
        aggregate_score=0.70,
        passed=True,
        failure_reasons=[],
        in_sample_sharpe=0.94,
        out_of_sample_sharpe=0.81,
        oos_degradation_pct=13.8,
        overfitting_risk=OverfittingRisk.LOW,
        notes="Demo scorecard. Metrics are illustrative, not from a real backtest.",
    )

    # 7. Experiment lifecycle via ExperimentManager --------------------------
    exp = manager.create_experiment(
        name="sma-crossover-50-200-v1",
        hypothesis_id=hyp.id,
        spec_id=spec.id,
        tags=["demo", "sma", "momentum"],
        notes="Full-lifecycle demo experiment. No real market data or trading.",
    )

    manager.attach_research_note(exp.id, note)
    manager.attach_hypothesis(exp.id, hyp)
    manager.attach_strategy_spec(exp.id, spec)
    manager.attach_generated_strategy(exp.id, strategy)
    manager.attach_backtest_result(exp.id, result)
    manager.attach_scorecard(exp.id, scorecard)

    exp = manager.finalize_experiment(
        exp.id,
        notes="All pipeline stages completed. Demo lifecycle verified end-to-end.",
        next_steps=(
            "Replace placeholder data with real OHLCV data. "
            "Replace code_hash with a real SHA-256 of generated strategy code."
        ),
    )

    # 8. Save companion artifacts alongside metadata.json --------------------
    exp_dir = Path(args.experiments_dir) / exp.id
    artifacts = {
        "research_note.json": note.to_dict(),
        "hypothesis.json": hyp.to_dict(),
        "strategy_spec.json": spec.to_dict(),
        "generated_strategy.json": strategy.to_dict(),
        "backtest_result.json": result.to_dict(),
        "scorecard.json": scorecard.to_dict(),
    }
    for filename, payload in artifacts.items():
        (exp_dir / filename).write_text(json.dumps(payload, indent=2))

    # Output -----------------------------------------------------------------
    storage_path = exp_dir / "metadata.json"
    print("Manual demo experiment created successfully")
    print()
    print(f"Experiment ID:   {exp.id}")
    print(f"Status:          {exp.status.value}")
    print(f"Passed:          {exp.passed}")
    print()
    print(f"Storage Path:    {storage_path}")
    return 0


# ---------------------------------------------------------------------------
# validate-spec / show-spec — operate on files, no experiment store needed
# ---------------------------------------------------------------------------


def cmd_validate_spec(args: argparse.Namespace) -> int:
    path = Path(args.spec_path)
    print(f"Validating: {path}")
    print()

    try:
        spec = load_strategy_spec(path)
    except FileNotFoundError:
        print(f"Error: File not found — {path}", file=sys.stderr)
        return 1
    except (KeyError, ValueError) as exc:
        print(f"Error: Failed to load spec — {exc}", file=sys.stderr)
        return 1

    validator = StrategySpecValidator()
    result = validator.validate(spec)

    status = "VALID" if result.is_valid else "INVALID"
    print(f"Result:    {status}")
    print()

    if result.is_valid:
        is_days = (spec.in_sample_end - spec.in_sample_start).days
        oos_days = (spec.out_of_sample_end - spec.out_of_sample_start).days
        print(f"  Name:          {spec.name}")
        print(f"  Hypothesis ID: {spec.hypothesis_id}")
        print(f"  Universe:      {', '.join(spec.universe)}")
        print(f"  Signals:       {len(spec.signals)}")
        print(f"  In-sample:     {spec.in_sample_start} → {spec.in_sample_end} ({is_days} days)")
        print(f"  Out-of-sample: {spec.out_of_sample_start} → {spec.out_of_sample_end} ({oos_days} days)")
        print()

    if result.errors:
        print(f"Errors ({len(result.errors)}):")
        for err in result.errors:
            print(f"  • {err}")
        print()

    if result.warnings:
        print(f"Warnings ({len(result.warnings)}):")
        for warn in result.warnings:
            print(f"  • {warn}")
        print()
    elif result.is_valid:
        print("No warnings.")

    return 0 if result.is_valid else 1


def cmd_show_spec(args: argparse.Namespace) -> int:
    path = Path(args.spec_path)
    try:
        spec = load_strategy_spec(path)
    except FileNotFoundError:
        print(f"Error: File not found — {path}", file=sys.stderr)
        return 1
    except (KeyError, ValueError) as exc:
        print(f"Error: Failed to load spec — {exc}", file=sys.stderr)
        return 1

    print(json.dumps(spec.to_dict(), indent=2))
    return 0


def cmd_generate_code(args: argparse.Namespace) -> int:
    path = Path(args.spec_path)
    try:
        spec = load_strategy_spec(path)
    except FileNotFoundError:
        print(f"Error: File not found — {path}", file=sys.stderr)
        return 1
    except (KeyError, ValueError) as exc:
        print(f"Error: Failed to load spec — {exc}", file=sys.stderr)
        return 1

    try:
        ir = StrategyCompiler().compile(spec)
    except CompilationError as exc:
        print("Compilation failed\n", file=sys.stderr)
        for err in exc.errors:
            print(f"  • {err}", file=sys.stderr)
        return 1

    try:
        generator = get_generator(args.target)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    gc = generator.generate(ir)

    if gc.warnings:
        for warn in gc.warnings:
            print(f"Warning: {warn}", file=sys.stderr)

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(gc.code)
        print(f"Generated: {out_path}  ({len(gc.code)} chars, target={gc.target})")
    else:
        print(gc.code)

    return 0


def cmd_compile_spec(args: argparse.Namespace) -> int:
    path = Path(args.spec_path)
    try:
        spec = load_strategy_spec(path)
    except FileNotFoundError:
        print(f"Error: File not found — {path}", file=sys.stderr)
        return 1
    except (KeyError, ValueError) as exc:
        print(f"Error: Failed to load spec — {exc}", file=sys.stderr)
        return 1

    try:
        ir = StrategyCompiler().compile(spec)
    except CompilationError as exc:
        print("Compilation failed\n", file=sys.stderr)
        for err in exc.errors:
            print(f"  • {err}", file=sys.stderr)
        return 1

    # Summary header
    stop = f"{ir.risk_management.stop_loss_pct * 100:.1f}%" if ir.risk_management.stop_loss_pct is not None else "none"
    signal_summary = ", ".join(f"{s.name} ({s.lookback})" for s in ir.signals) or "none"

    print("Compiled Strategy IR")
    print()
    print(f"Spec:        {ir.spec_name} (v{ir.spec_version})")
    print(f"Hypothesis:  {ir.hypothesis_id}")
    print(f"Symbols:     {', '.join(ir.symbols)}")
    print(f"Benchmark:   {ir.benchmark}")
    print(f"Frequency:   {ir.frequency}")
    print(f"Signals:     {signal_summary}")
    print(f"Sizing:      {ir.position_sizing_type}  (max {ir.max_position_pct * 100:.0f}%)")
    print(f"Stop-loss:   {stop}")
    print()

    print(f"Entry conditions ({len(ir.entry_conditions)}):")
    for i, cond in enumerate(ir.entry_conditions, 1):
        print(f"  {i}. {cond}")
    print()

    print(f"Exit conditions ({len(ir.exit_conditions)}):")
    for i, cond in enumerate(ir.exit_conditions, 1):
        print(f"  {i}. {cond}")
    print()

    print("--- IR JSON ---")
    print()
    print(json.dumps(ir.to_dict(), indent=2))
    return 0


# ---------------------------------------------------------------------------
# generate-lean-project
# ---------------------------------------------------------------------------


def cmd_generate_lean_project(args: argparse.Namespace) -> int:
    path = Path(args.spec_path)
    try:
        spec = load_strategy_spec(path)
    except FileNotFoundError:
        print(f"Error: File not found — {path}", file=sys.stderr)
        return 1
    except (KeyError, ValueError) as exc:
        print(f"Error: Failed to load spec — {exc}", file=sys.stderr)
        return 1

    try:
        ir = StrategyCompiler().compile(spec)
    except CompilationError as exc:
        print("Compilation failed\n", file=sys.stderr)
        for err in exc.errors:
            print(f"  • {err}", file=sys.stderr)
        return 1

    generator = LeanProjectGenerator()
    gc = generator.generate(ir)

    if gc.warnings:
        for warn in gc.warnings:
            print(f"Warning: {warn}", file=sys.stderr)

    base_dir = Path(args.output_dir)
    project_dir = write_lean_project(ir, gc, base_dir)

    print("LEAN project generated successfully")
    print()
    print(f"Project Path:    {project_dir}")
    print(f"Algorithm File:  {project_dir / 'main.py'}")
    print(f"Config File:     {project_dir / 'config.json'}")
    print(f"IR Snapshot:     {project_dir / 'strategy_ir.json'}")
    print()
    print(
        "Next step: install lean-cli and run 'lean backtest' inside the project directory."
    )
    print("Note: This project requires the lean CLI and Docker to execute real backtests.")
    return 0


# ---------------------------------------------------------------------------
# backtest-engines
# ---------------------------------------------------------------------------


def cmd_backtest_engines() -> int:
    engines = available_backtest_engines()
    print(f"Available backtest engines ({len(engines)}):\n")
    for name in engines:
        engine = get_backtest_engine(name)
        label = "executable" if engine.is_executable else "non-executable"
        print(f"  {name:<24} [{label}]")
    print()
    print("To run a backtest: python -m src.cli run-backtest <spec.json>")
    print("Note: lean engine requires Docker and the lean CLI. Run 'env-check' first.")
    return 0


# ---------------------------------------------------------------------------
# run-backtest
# ---------------------------------------------------------------------------


def cmd_run_backtest(args: argparse.Namespace) -> int:
    """Full pipeline: StrategySpec → StrategyIR → LEAN project → lean backtest."""
    path = Path(args.spec_path)

    # Pre-flight checks
    if not lean_cli_available():
        print(
            "Error: lean CLI not found. Install with: pip install lean",
            file=sys.stderr,
        )
        return 1

    # Load and compile spec
    try:
        spec = load_strategy_spec(path)
    except FileNotFoundError:
        print(f"Error: File not found — {path}", file=sys.stderr)
        return 1
    except (KeyError, ValueError) as exc:
        print(f"Error: Failed to load spec — {exc}", file=sys.stderr)
        return 1

    try:
        ir = StrategyCompiler().compile(spec)
    except CompilationError as exc:
        print("Compilation failed\n", file=sys.stderr)
        for err in exc.errors:
            print(f"  • {err}", file=sys.stderr)
        return 1

    # Generate LEAN project
    from src.generators.lean import LeanProjectGenerator

    gc = LeanProjectGenerator().generate(ir)
    if gc.warnings:
        for warn in gc.warnings:
            print(f"Warning: {warn}", file=sys.stderr)

    workspace_dir = Path(args.workspace_dir).resolve()
    projects_dir = Path(args.output_dir).resolve() if args.output_dir else None

    engine = LeanBacktestEngine(
        workspace_dir=workspace_dir,
        projects_dir=projects_dir,
        no_pull=args.no_pull,
        timeout=args.timeout,
    )

    print(f"Preparing LEAN project for: {ir.spec_name}")
    engine.prepare(ir, gc)

    print(f"Workspace:       {workspace_dir}")
    print(f"Project:         {engine._project_dir}")
    print(f"Output:          {engine._output_dir}")
    print()

    if not lean_docker_image_available():
        print(
            "Note: quantconnect/lean Docker image not found locally. "
            "lean will pull it on first run (≈5 GB)."
        )
        print()

    print("Running backtest (this may take several minutes)...")
    try:
        engine.run()
    except Exception as exc:
        print(f"Error: Backtest subprocess failed — {exc}", file=sys.stderr)
        return 1

    result = engine.collect_results()

    # Persist execution result JSON alongside LEAN artifacts
    output_dir = getattr(engine, "_output_dir", None)
    if output_dir is not None:
        exec_result_path = Path(output_dir) / "execution_result.json"
        exec_result_path.write_text(json.dumps(result.to_dict(), indent=2))

    engine.cleanup()

    # Print result summary
    status_label = result.status.value.upper()
    print(f"\nBacktest {status_label}")
    print()

    if result.metrics:
        print("Statistics:")
        metric_labels = {
            "total_trades":      "Total Trades",
            "net_profit_pct":    "Net Profit",
            "cagr_pct":          "CAGR",
            "sharpe_ratio":      "Sharpe Ratio",
            "max_drawdown_pct":  "Max Drawdown",
        }
        for key, label in metric_labels.items():
            if key in result.metrics:
                val = result.metrics[key]
                if key in ("net_profit_pct", "cagr_pct", "max_drawdown_pct"):
                    print(f"  {label:<22}  {val:.2f}%")
                elif key == "total_trades":
                    print(f"  {label:<22}  {int(val)}")
                else:
                    print(f"  {label:<22}  {val:.4f}")
    else:
        print("No statistics parsed. Check output directory for result files.")

    if result.warnings:
        print()
        for warn in result.warnings:
            print(f"  Warning: {warn}", file=sys.stderr)

    if result.errors:
        print()
        for err in result.errors:
            print(f"  Error: {err}", file=sys.stderr)

    if result.artifacts.get("result_json"):
        print()
        print(f"Result file: {result.artifacts['result_json']}")

    return 0 if result.status.value == "completed" else 1


# ---------------------------------------------------------------------------
# fetch-data
# ---------------------------------------------------------------------------


def cmd_fetch_data(args: argparse.Namespace) -> int:
    """Download OHLCV data for a symbol and save it to the local parquet cache.

    Does not convert data to LEAN format.  Does not run a backtest.
    """
    from datetime import date as _date

    from src.data import DataCache, get_provider
    from src.data.providers import MarketDataRequest

    # Parse dates
    try:
        start = _date.fromisoformat(args.start)
        end = _date.fromisoformat(args.end)
    except ValueError as exc:
        print(f"Error: Invalid date — {exc}", file=sys.stderr)
        return 1

    # Build request
    try:
        request = MarketDataRequest(
            symbol=args.symbol,
            start_date=start,
            end_date=end,
            frequency=args.frequency,
        )
    except ValueError as exc:
        print(f"Error: Invalid request — {exc}", file=sys.stderr)
        return 1

    from src.data.sync import sync
    try:
        provider = get_provider(args.provider)
        cache = DataCache(Path(args.cache_dir))
        data, missing, hit = sync(cache, request, provider, args.force)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(f"{'Cached' if hit else 'Downloaded'} {request.symbol} {request.frequency}")
    print(f"Rows: {len(data)} | {data.index.min()} to {data.index.max()}")
    print(f"Cache: {cache.cache_path_for_request(request)}")
    if missing:
        print(f"Partial history: {missing} missing bars. No prices were invented.", file=sys.stderr)
        return 1
    return 0


# ---------------------------------------------------------------------------
# convert-data
# ---------------------------------------------------------------------------


def cmd_convert_data(args: argparse.Namespace) -> int:
    """Convert cached OHLCV parquet data to a LEAN daily equity ZIP file.

    Reads from:  <cache-dir>/<frequency>/<SYMBOL>.parquet
    Writes to:   <workspace-dir>/data/equity/usa/daily/<symbol_lower>.zip

    Does NOT download anything or call the QuantConnect API.
    """
    import pandas as pd

    from src.data.cache import DataCache
    from src.data.lean_converter import LeanConverter

    symbol = args.symbol.upper()
    cache = DataCache(Path(args.cache_dir))
    try:
        if args.frequency != "daily":
            raise ValueError("LEAN equity conversion requires daily bars")
        cache_path = cache.cache_path(symbol, args.frequency)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if not cache_path.exists():
        print(
            f"Error: No cached data found for {symbol} {args.frequency}.",
            file=sys.stderr,
        )
        print(
            f"  Fetch first:  python -m src.cli fetch-data {symbol} "
            f"--start YYYY-MM-DD --end YYYY-MM-DD",
            file=sys.stderr,
        )
        return 1

    from src.data.prices import prepare_daily
    workspace_dir = Path(args.workspace_dir)
    try:
        basis = getattr(args, "price_basis", "vendor")
        factors = workspace_dir / "data/equity/usa/factor_files"
        if basis == "adjusted" and any(factors.glob(f"{symbol.lower()}.*")):
            raise ValueError("Use a separate workspace without factor files for adjusted bars")
        df = prepare_daily(pd.read_parquet(cache_path), adjusted=basis == "adjusted")
        output_path = LeanConverter().convert_daily_equity(df, symbol, workspace_dir)
    except (ValueError, TypeError, OSError) as exc:
        print(f"Error: Conversion failed — {exc}", file=sys.stderr)
        return 1

    print(f"Price basis: {basis}. Ensure LEAN does not apply corporate actions twice.")
    print(f"Converted {symbol} {args.frequency} → LEAN format")
    print(f"Rows:    {len(df)}")
    print(f"Output:  {output_path}")
    print()
    print("Verify with:")
    print(f"  python -m src.cli data-check <spec.json> --workspace-dir {args.workspace_dir}")
    return 0


# ---------------------------------------------------------------------------
# data-check
# ---------------------------------------------------------------------------


def cmd_data_check(args: argparse.Namespace) -> int:
    """Detect which LEAN data files are present or missing for a strategy spec.

    Does NOT download anything or call the QuantConnect API.
    Exits with code 1 if any required data or support files are missing.
    """
    from src.data import LeanDataManager

    path = Path(args.spec_path)
    workspace_dir = Path(args.workspace_dir).resolve()

    try:
        spec = load_strategy_spec(path)
    except FileNotFoundError:
        print(f"Error: File not found — {path}", file=sys.stderr)
        return 1
    except (KeyError, ValueError) as exc:
        print(f"Error: Failed to load spec — {exc}", file=sys.stderr)
        return 1

    try:
        ir = StrategyCompiler().compile(spec)
    except CompilationError as exc:
        print("Compilation failed", file=sys.stderr)
        for err in exc.errors:
            print(f"  • {err}", file=sys.stderr)
        return 1

    # expected_paths are relative to workspace root (e.g. "data/equity/usa/daily/spy.zip")
    manager = LeanDataManager(workspace_dir)
    reqs = manager.requirements_from_ir(ir)
    support_reqs = manager.support_requirements_from_ir(ir)

    print(f"Data Check — {ir.spec_name}")
    print()
    print(f"Workspace: {workspace_dir}")
    print()
    print("Required:")
    print(manager.summarize_requirements(reqs))
    print()
    print("Support files:")
    print(manager.summarize_support_requirements(support_reqs))

    missing_data = manager.missing_requirements(reqs)
    missing_support = manager.missing_support_requirements(support_reqs)

    if missing_data or missing_support:
        print()
        total = len(missing_data) + len(missing_support)
        print(
            f"  {total} item(s) missing. Run 'lean data download' or supply data manually.",
            file=sys.stderr,
        )
        return 1
    return 0


# ---------------------------------------------------------------------------
# score-backtest
# ---------------------------------------------------------------------------


def cmd_score_backtest(args: argparse.Namespace) -> int:
    """Load an execution_result.json and score it on a 0–100 scale."""
    from src.backtesting.results import BacktestExecutionResult
    from src.scoring import ScoringEngine, compute_benchmark_return

    # Load result JSON
    result_path = Path(args.result_json_path)
    if not result_path.exists():
        print(f"Error: File not found — {result_path}", file=sys.stderr)
        return 1
    try:
        data = json.loads(result_path.read_text())
        execution_result = BacktestExecutionResult.from_dict(data)
    except (KeyError, ValueError) as exc:
        print(f"Error: Failed to parse result JSON — {exc}", file=sys.stderr)
        return 1

    # Resolve benchmark symbol: explicit flag > spec.benchmark > "SPY"
    spec_for_score = None
    if args.spec_path is not None:
        spec_file = Path(args.spec_path)
        if spec_file.exists():
            try:
                spec_for_score = load_strategy_spec(spec_file)
            except (KeyError, ValueError):
                pass

    benchmark_symbol = (
        args.benchmark_symbol
        or (spec_for_score.benchmark if spec_for_score is not None else None)
        or "SPY"
    )

    # Resolve benchmark return
    benchmark_return_pct = args.benchmark_return

    if execution_result.engine_name == "simulated" and benchmark_return_pct is None:
        print("Synthetic results. Automatic market comparison skipped.", file=sys.stderr)
    elif benchmark_return_pct is None and spec_for_score is not None:
        benchmark_return_pct = compute_benchmark_return(
            symbol=benchmark_symbol,
            cache_dir=args.cache_dir,
            start_date=spec_for_score.in_sample_start,
            end_date=spec_for_score.in_sample_end,
        )
        if benchmark_return_pct is None:
            print(
                f"Warning: No complete adjusted history for {benchmark_symbol}; "
                "benchmark comparison skipped.",
                file=sys.stderr,
            )

    # Score
    engine = ScoringEngine()
    sr = engine.score(
        execution_result,
        benchmark_symbol=benchmark_symbol,
        benchmark_return_pct=benchmark_return_pct,
    )

    # Display
    status_label = "PASS" if sr.passed else "FAIL"
    print(f"Scoring Result — {execution_result.strategy_name}")
    print()
    print(f"Score:   {sr.score:.1f} / 100")
    print(f"Result:  {status_label}")
    print()

    # Benchmark comparison block
    if sr.benchmark_return_pct is not None:
        print(f"Benchmark Return:        {sr.benchmark_return_pct:+.2f}%  ({sr.benchmark_symbol})")
    else:
        print(f"Benchmark Return:        N/A  ({sr.benchmark_symbol or 'none'})")

    strat_ret = sr.strategy_return_pct
    print(f"Strategy Return:         {strat_ret:+.2f}%" if strat_ret is not None else "Strategy Return:         N/A")

    exc_ret = sr.excess_return_pct
    print(f"Excess Return:           {exc_ret:+.2f}%" if exc_ret is not None else "Excess Return:           N/A")

    if sr.outperformed_benchmark is not None:
        print(f"Outperformed Benchmark:  {sr.outperformed_benchmark}")
    else:
        print("Outperformed Benchmark:  N/A")

    print()

    # Component scores
    comp_labels = {
        "cagr":             "CAGR",
        "sharpe":           "Sharpe Ratio",
        "drawdown":         "Max Drawdown",
        "benchmark_excess": "Benchmark Excess",
        "trade_count":      "Trade Count",
    }
    print("Component Scores:")
    for key, label in comp_labels.items():
        pts = sr.metric_scores.get(key, 0.0)
        print(f"  {label:<22}  {pts:.1f}")
    print()

    if sr.failure_reasons:
        print(f"Failures ({len(sr.failure_reasons)}):")
        for reason in sr.failure_reasons:
            print(f"  • {reason}")
        print()

    if sr.warnings:
        print(f"Warnings ({len(sr.warnings)}):")
        for warn in sr.warnings:
            print(f"  • {warn}")
        print()

    return 0 if sr.passed else 1


# ---------------------------------------------------------------------------
# analyze-backtest
# ---------------------------------------------------------------------------


def cmd_analyze_backtest(args: argparse.Namespace) -> int:
    """Generate a rule-based analysis report for a BacktestExecutionResult."""
    from src.analysis import AnalysisAgent
    from src.backtesting.results import BacktestExecutionResult
    from src.scoring import ScoringEngine, compute_benchmark_return
    from src.scoring.score_engine import ScoringResult

    # --- Load execution result ---
    result_path = Path(args.result_json_path)
    if not result_path.exists():
        print(f"Error: File not found — {result_path}", file=sys.stderr)
        return 1
    try:
        execution_result = BacktestExecutionResult.from_dict(
            json.loads(result_path.read_text())
        )
    except (KeyError, ValueError) as exc:
        print(f"Error: Failed to parse result JSON — {exc}", file=sys.stderr)
        return 1

    # --- Load spec (optional) ---
    spec = None
    if args.spec_path is not None:
        spec_file = Path(args.spec_path)
        if not spec_file.exists():
            print(f"Error: Spec file not found — {spec_file}", file=sys.stderr)
            return 1
        try:
            spec = load_strategy_spec(spec_file)
        except (KeyError, ValueError) as exc:
            print(f"Error: Failed to load spec — {exc}", file=sys.stderr)
            return 1

    # --- Resolve benchmark symbol: explicit flag > spec.benchmark > "SPY" ---
    benchmark_symbol = (
        args.benchmark_symbol
        or (spec.benchmark if spec is not None else None)
        or "SPY"
    )

    # --- Resolve benchmark return ---
    benchmark_return_pct = args.benchmark_return
    if execution_result.engine_name == "simulated" and benchmark_return_pct is None:
        print("Synthetic results. Automatic market comparison skipped.", file=sys.stderr)
    elif benchmark_return_pct is None and spec is not None:
        benchmark_return_pct = compute_benchmark_return(
            symbol=benchmark_symbol,
            cache_dir=args.cache_dir,
            start_date=spec.in_sample_start,
            end_date=spec.in_sample_end,
        )
        if benchmark_return_pct is None:
            print(
                f"Warning: No complete adjusted history for {benchmark_symbol}; "
                "benchmark comparison skipped.",
                file=sys.stderr,
            )

    # --- Scoring result ---
    if args.score_json is not None:
        score_file = Path(args.score_json)
        if not score_file.exists():
            print(f"Error: Score JSON not found — {score_file}", file=sys.stderr)
            return 1
        try:
            scoring_result = ScoringResult.from_dict(json.loads(score_file.read_text()))
        except (KeyError, ValueError) as exc:
            print(f"Error: Failed to parse score JSON — {exc}", file=sys.stderr)
            return 1
    else:
        scoring_result = ScoringEngine().score(
            execution_result,
            benchmark_symbol=benchmark_symbol,
            benchmark_return_pct=benchmark_return_pct,
        )

    # --- Analyse ---
    report = AnalysisAgent().analyze(spec, execution_result, scoring_result)

    # --- Print ---
    print(f"Analysis Report — {report.strategy_name}")
    print()

    print("Executive Summary:")
    for line in report.executive_summary.split(". "):
        line = line.strip()
        if line:
            print(f"  {line}{'.' if not line.endswith('.') else ''}")
    print()

    print(f"Overall Assessment: {report.overall_assessment.upper()}")
    print(f"Confidence Score:   {report.confidence_score:.2f}")
    print()

    if report.strengths:
        print(f"Strengths ({len(report.strengths)}):")
        for s in report.strengths:
            print(f"  • {s}")
        print()

    if report.weaknesses:
        print(f"Weaknesses ({len(report.weaknesses)}):")
        for w in report.weaknesses:
            print(f"  • {w}")
        print()

    print("Risk Assessment:")
    print(f"  {report.risk_assessment}")
    print()

    print("Benchmark Assessment:")
    print(f"  {report.benchmark_assessment}")
    print()

    if report.suggested_improvements:
        print(f"Suggested Improvements ({len(report.suggested_improvements)}):")
        for i, imp in enumerate(report.suggested_improvements, 1):
            print(f"  {i}. {imp}")
        print()

    if report.warnings:
        print(f"Warnings ({len(report.warnings)}):")
        for w in report.warnings:
            print(f"  • {w}")
        print()

    # --- Save ---
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report.to_dict(), indent=2))
        print(f"Report saved: {out_path}")

    return 0 if scoring_result.passed else 1


# ---------------------------------------------------------------------------
# plan-improvements
# ---------------------------------------------------------------------------


def cmd_plan_improvements(args: argparse.Namespace) -> int:
    """Generate a rule-based improvement plan for a BacktestExecutionResult."""
    from src.analysis import AnalysisAgent
    from src.analysis.analysis_report import AnalysisReport
    from src.backtesting.results import BacktestExecutionResult
    from src.improvement import ImprovementPlanner
    from src.scoring import ScoringEngine, compute_benchmark_return
    from src.scoring.score_engine import ScoringResult

    # --- Load execution result ---
    result_path = Path(args.result_json_path)
    if not result_path.exists():
        print(f"Error: File not found — {result_path}", file=sys.stderr)
        return 1
    try:
        execution_result = BacktestExecutionResult.from_dict(
            json.loads(result_path.read_text())
        )
    except (KeyError, ValueError) as exc:
        print(f"Error: Failed to parse result JSON — {exc}", file=sys.stderr)
        return 1

    # --- Load spec (optional) ---
    spec = None
    if args.spec_path is not None:
        spec_file = Path(args.spec_path)
        if not spec_file.exists():
            print(f"Error: Spec file not found — {spec_file}", file=sys.stderr)
            return 1
        try:
            spec = load_strategy_spec(spec_file)
        except (KeyError, ValueError) as exc:
            print(f"Error: Failed to load spec — {exc}", file=sys.stderr)
            return 1

    # --- Resolve benchmark symbol: explicit flag > spec.benchmark > "SPY" ---
    benchmark_symbol = (
        args.benchmark_symbol
        or (spec.benchmark if spec is not None else None)
        or "SPY"
    )

    # --- Resolve benchmark return ---
    benchmark_return_pct = args.benchmark_return
    if execution_result.engine_name == "simulated" and benchmark_return_pct is None:
        print("Synthetic results. Automatic market comparison skipped.", file=sys.stderr)
    elif benchmark_return_pct is None and spec is not None:
        benchmark_return_pct = compute_benchmark_return(
            symbol=benchmark_symbol,
            cache_dir=args.cache_dir,
            start_date=spec.in_sample_start,
            end_date=spec.in_sample_end,
        )
        if benchmark_return_pct is None:
            print(
                f"Warning: No complete adjusted history for {benchmark_symbol}; "
                "benchmark comparison skipped.",
                file=sys.stderr,
            )

    # --- Scoring result ---
    if args.score_json is not None:
        score_file = Path(args.score_json)
        if not score_file.exists():
            print(f"Error: Score JSON not found — {score_file}", file=sys.stderr)
            return 1
        try:
            scoring_result = ScoringResult.from_dict(json.loads(score_file.read_text()))
        except (KeyError, ValueError) as exc:
            print(f"Error: Failed to parse score JSON — {exc}", file=sys.stderr)
            return 1
    else:
        scoring_result = ScoringEngine().score(
            execution_result,
            benchmark_symbol=benchmark_symbol,
            benchmark_return_pct=benchmark_return_pct,
        )

    # --- Analysis report ---
    if args.analysis_json is not None:
        analysis_file = Path(args.analysis_json)
        if not analysis_file.exists():
            print(f"Error: Analysis JSON not found — {analysis_file}", file=sys.stderr)
            return 1
        try:
            analysis_report = AnalysisReport.from_dict(
                json.loads(analysis_file.read_text())
            )
        except (KeyError, ValueError) as exc:
            print(f"Error: Failed to parse analysis JSON — {exc}", file=sys.stderr)
            return 1
    else:
        analysis_report = AnalysisAgent().analyze(spec, execution_result, scoring_result)

    # --- Generate plan ---
    plan = ImprovementPlanner().plan(
        spec, execution_result, scoring_result, analysis_report
    )

    # --- Print ---
    print(f"Improvement Plan — {plan.source_strategy_name}")
    print()
    status_label = "PASS" if plan.source_passed else "FAIL"
    print(f"Source Score:      {plan.source_score:.1f} / 100  ({status_label})")
    print(f"Expected Impact:   {plan.expected_overall_impact.upper()}")
    print(f"Confidence:        {plan.confidence_score:.2f}")
    print()

    print("Rationale:")
    for sentence in plan.rationale.split(". "):
        sentence = sentence.strip()
        if sentence:
            print(f"  {sentence}{'.' if not sentence.endswith('.') else ''}")
    print()

    if plan.changes:
        print(f"Changes ({len(plan.changes)}):")
        for i, change in enumerate(plan.changes, 1):
            old_repr = repr(change.old_value) if change.old_value is not None else "none"
            new_repr = repr(change.proposed_value)
            print(f"  {i}. {change.field_path}: {old_repr} → {new_repr}")
            print(f"     Reason: {change.reason}")
            if i < len(plan.changes):
                print()
        print()
    else:
        print("Changes:  None")
        print()

    if plan.warnings:
        print(f"Warnings ({len(plan.warnings)}):")
        for w in plan.warnings:
            print(f"  • {w}")
        print()

    # --- Save ---
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(plan.to_dict(), indent=2))
        print(f"Plan saved: {out_path}")

    return 0


# ---------------------------------------------------------------------------
# mutate-strategy
# ---------------------------------------------------------------------------


def cmd_mutate_strategy(args: argparse.Namespace) -> int:
    """Apply an ImprovementPlan to a StrategySpec and write the mutated spec."""
    from src.improvement import StrategyMutator
    from src.improvement.improvement_plan import ImprovementPlan
    from src.strategies import save_strategy_spec

    # --- Load spec ---
    spec_file = Path(args.spec_path)
    if not spec_file.exists():
        print(f"Error: Spec file not found — {spec_file}", file=sys.stderr)
        return 1
    try:
        spec = load_strategy_spec(spec_file)
    except (KeyError, ValueError) as exc:
        print(f"Error: Failed to load spec — {exc}", file=sys.stderr)
        return 1

    # --- Load plan ---
    plan_file = Path(args.plan_path)
    if not plan_file.exists():
        print(f"Error: Plan file not found — {plan_file}", file=sys.stderr)
        return 1
    try:
        plan = ImprovementPlan.from_dict(json.loads(plan_file.read_text()))
    except (KeyError, ValueError) as exc:
        print(f"Error: Failed to parse improvement plan — {exc}", file=sys.stderr)
        return 1

    # --- Mutate ---
    result = StrategyMutator().mutate(spec, plan)

    # --- Save mutated spec ---
    out_path = Path(args.output)
    try:
        save_strategy_spec(result.mutated_spec, out_path)
    except OSError as exc:
        print(f"Error: Failed to write output — {exc}", file=sys.stderr)
        return 1

    # --- Print summary ---
    print(f"Mutated Strategy — {result.mutated_spec.name}")
    print()
    print(f"Original ID:  {result.original_strategy_id}")
    print(f"Mutated ID:   {result.mutated_spec.id}")
    print(f"Version:      {spec.version} → {result.mutated_spec.version}")
    print(f"Output:       {out_path.resolve()}")
    print()
    print(f"Applied:  {len(result.applied_changes)}")
    print(f"Skipped:  {len(result.skipped_changes)}")

    if result.applied_changes:
        print()
        print("Applied changes:")
        for i, change in enumerate(result.applied_changes, 1):
            old_repr = repr(change.old_value) if change.old_value is not None else "none"
            new_repr = repr(change.proposed_value)
            print(f"  {i}. {change.field_path}: {old_repr} → {new_repr}")

    if result.skipped_changes:
        print()
        print("Skipped changes:")
        for change in result.skipped_changes:
            print(f"  • {change.field_path} (unsupported or invalid)")

    if result.warnings:
        print()
        print(f"Warnings ({len(result.warnings)}):")
        for w in result.warnings:
            print(f"  • {w}")

    return 0


# ---------------------------------------------------------------------------
# run-improvement-cycle
# ---------------------------------------------------------------------------


def cmd_run_improvement_cycle(args: argparse.Namespace) -> int:
    """Score → analyze → plan → mutate in one pass, starting from an existing backtest."""
    from src.backtesting.results import BacktestExecutionResult
    from src.orchestration import ImprovementCycleOrchestrator
    from src.strategies import save_strategy_spec

    # --- Load spec ---
    spec_file = Path(args.spec_path)
    if not spec_file.exists():
        print(f"Error: Spec file not found — {spec_file}", file=sys.stderr)
        return 1
    try:
        spec = load_strategy_spec(spec_file)
    except (KeyError, ValueError) as exc:
        print(f"Error: Failed to load spec — {exc}", file=sys.stderr)
        return 1

    # --- Load execution result ---
    result_path = Path(args.result_json_path)
    if not result_path.exists():
        print(f"Error: File not found — {result_path}", file=sys.stderr)
        return 1
    try:
        execution_result = BacktestExecutionResult.from_dict(
            json.loads(result_path.read_text())
        )
    except (KeyError, ValueError) as exc:
        print(f"Error: Failed to parse result JSON — {exc}", file=sys.stderr)
        return 1

    # --- Resolve benchmark ---
    benchmark_symbol = (
        args.benchmark_symbol
        or (spec.benchmark if spec.benchmark else None)
        or "SPY"
    )
    benchmark_return_pct = args.benchmark_return

    # --- Run cycle ---
    cycle = ImprovementCycleOrchestrator().run_cycle(
        spec=spec,
        backtest_result=execution_result,
        benchmark_symbol=benchmark_symbol,
        benchmark_return_pct=benchmark_return_pct,
    )

    # --- Print summary ---
    sr = cycle.scoring_result
    plan = cycle.improvement_plan
    mut = cycle.mutation_result

    print(f"Improvement Cycle — {spec.name}")
    print()

    status_label = "PASS" if sr.passed else "FAIL"
    print(f"Score:            {sr.score:.1f} / 100  ({status_label})")
    print(f"Assessment:       {cycle.analysis_report.overall_assessment.upper()}")
    print(f"Expected Impact:  {plan.expected_overall_impact.upper()}")
    print(f"Confidence:       {plan.confidence_score:.2f}")
    print()

    print(f"Changes planned:  {len(plan.changes)}")
    print(f"Changes applied:  {len(mut.applied_changes)}")
    print(f"Changes skipped:  {len(mut.skipped_changes)}")
    print()

    print(f"Mutated spec ID:  {cycle.mutated_spec.id}")
    print(f"Mutated version:  {cycle.mutated_spec.version}")
    print()

    if mut.applied_changes:
        print("Applied changes:")
        for i, change in enumerate(mut.applied_changes, 1):
            old_repr = repr(change.old_value) if change.old_value is not None else "none"
            new_repr = repr(change.proposed_value)
            print(f"  {i}. {change.field_path}: {old_repr} → {new_repr}")
        print()

    if cycle.warnings:
        print(f"Warnings ({len(cycle.warnings)}):")
        for w in cycle.warnings:
            print(f"  • {w}")
        print()

    # --- Save outputs ---
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(cycle.to_dict(), indent=2))
        print(f"Cycle result saved: {out_path}")

    if args.output_spec:
        spec_out = Path(args.output_spec)
        try:
            save_strategy_spec(cycle.mutated_spec, spec_out)
        except OSError as exc:
            print(f"Error: Failed to write mutated spec — {exc}", file=sys.stderr)
            return 1
        print(f"Mutated spec saved: {spec_out}")

    return 0 if sr.passed else 1


# ---------------------------------------------------------------------------
# history-summary / history-lineage
# ---------------------------------------------------------------------------


def cmd_history_summary(args: argparse.Namespace) -> int:
    """Print aggregate statistics from a saved ExperimentHistory JSON file."""
    from src.experiments import ExperimentHistoryStore

    history_path = Path(args.history_path)
    store = ExperimentHistoryStore(history_path)

    try:
        history = store.load()
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    nodes = history.nodes()
    edges = history.edges()

    print(f"History Summary — {history_path}")
    print()

    if not nodes:
        print("No strategies recorded.")
        return 0

    root_count = sum(1 for n in nodes if history.is_root(n.strategy_id))
    print(f"Total strategies:  {len(nodes)}")
    print(f"Total edges:       {len(edges)}")
    print(f"Root strategies:   {root_count}")
    print()

    latest = history.latest_strategy()
    if latest is not None:
        score_str = f"{latest.score:.1f} / 100" if latest.score is not None else "N/A"
        status_str = "PASS" if latest.passed else "FAIL"
        print(f"Latest strategy:  {latest.strategy_name}  (v{latest.strategy_version})")
        print(f"Latest score:     {score_str}  ({status_str})")

    scored_nodes = [n for n in nodes if n.score is not None]
    if scored_nodes:
        best = max(scored_nodes, key=lambda n: n.score)
        best_status = "PASS" if best.passed else "FAIL"
        print(f"Best score:       {best.score:.1f} / 100  ({best.strategy_name}, {best_status})")

    return 0


def cmd_history_lineage(args: argparse.Namespace) -> int:
    """Print the ancestor chain for a strategy in a saved ExperimentHistory."""
    from src.experiments import ExperimentHistoryStore

    history_path = Path(args.history_path)
    store = ExperimentHistoryStore(history_path)

    try:
        history = store.load()
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    try:
        chain = history.lineage(args.strategy_id)
    except KeyError:
        print(
            f"Error: Strategy '{args.strategy_id}' not found in history.",
            file=sys.stderr,
        )
        return 1

    target = chain[-1]
    print(f"Lineage — {target.strategy_name}  (v{target.strategy_version})")
    print()

    for i, node in enumerate(chain):
        prefix = "[root]" if i == 0 else "    → "
        score_str = f"{node.score:.1f}" if node.score is not None else "N/A"
        status_str = "PASS" if node.passed else "FAIL"
        print(
            f"  {prefix}  {node.strategy_name:<30}  v{node.strategy_version:<3}  "
            f"score={score_str:<7}  {status_str}  "
            f"{node.applied_changes_count} applied  {node.skipped_changes_count} skipped"
        )

    return 0


# ---------------------------------------------------------------------------
# run-ai-experiment
# ---------------------------------------------------------------------------


def _build_llm_provider(args: argparse.Namespace):
    """Build an LLMProvider from CLI args.  Monkeypatchable for testing."""
    if args.provider == "mock":
        from src.llm.mock_provider import MockLLMProvider
        return MockLLMProvider()
    if args.provider == "claude":
        from src.llm.claude_provider import ClaudeProvider
        return ClaudeProvider(model=args.model)
    raise ValueError(f"Unknown provider: {args.provider!r}")


def _build_simulated_backtest_runner():
    """Return a BacktestRunner that produces deterministic synthetic metrics."""
    from src.backtesting.results import BacktestExecutionResult, BacktestStatus
    from src.pipeline.interfaces import BacktestRunner

    class _SimulatedBacktestRunner(BacktestRunner):
        def run(self, spec) -> BacktestExecutionResult:
            return BacktestExecutionResult(
                engine_name="simulated",
                strategy_name=spec.name,
                status=BacktestStatus.COMPLETED,
                metrics={
                    "total_trades": 10.0,
                    "cagr_pct": 7.5,
                    "sharpe_ratio": 0.85,
                    "max_drawdown_pct": 18.0,
                    "net_profit_pct": 35.0,
                },
                warnings=[
                    "Simulated backtest: results are synthetic, not from real market data."
                ],
            )

    return _SimulatedBacktestRunner()


def _build_real_backtest_runner(args: argparse.Namespace):
    """Return a LeanBacktestRunner wired from CLI args.  Monkeypatchable for testing."""
    from src.backtesting.lean_engine import lean_cli_available
    from src.backtesting.lean_runner import LeanBacktestRunner

    if not lean_cli_available():
        raise ValueError(
            "lean CLI not found — install with: pip install lean. "
            "Use --backtest-mode simulated for development without LEAN."
        )
    workspace_dir = Path(getattr(args, "workspace_dir", "lean-workspace")).resolve()
    return LeanBacktestRunner(workspace_dir=workspace_dir)


def _build_ai_backtest_runner(mode: str, args: argparse.Namespace):
    """Dispatch to the right BacktestRunner based on *mode*.  Monkeypatchable."""
    if mode == "real":
        return _build_real_backtest_runner(args)
    return _build_simulated_backtest_runner()


def _build_research_pipeline_runner(args: argparse.Namespace):
    """Build a ResearchPipelineRunner from CLI args.  Monkeypatchable for testing."""
    from src.llm.ai_hypothesis_service import AIHypothesisService
    from src.llm.ai_research_candidate_service import AIResearchCandidateGenerationService
    from src.llm.task_service import LLMTaskService
    from src.research_pipeline import (
        ResearchPipelineRunner,
        ResearchPipelineService,
        ResearchPipelineStore,
    )

    provider = _build_llm_provider(args)
    task_service = LLMTaskService(provider=provider)
    hypothesis_service = AIHypothesisService(task_service=task_service)
    candidate_service = AIResearchCandidateGenerationService(task_service=task_service)
    pipeline_service = ResearchPipelineService(
        hypothesis_service=hypothesis_service,
        research_candidate_service=candidate_service,
    )
    store_dir = getattr(args, "store_dir", "data/research_pipeline_runs")
    store = ResearchPipelineStore(root_dir=store_dir)
    return ResearchPipelineRunner(service=pipeline_service, store=store)


def cmd_research_pipeline_run(args: argparse.Namespace) -> int:
    """Run the v2 research pipeline once, persist the result, and print a summary."""
    from src.llm.contracts import StrategyGenerationInput

    # Validate universe
    universe = [s.strip() for s in args.universe if s.strip()]
    if not universe:
        print("Error: --universe must contain at least one symbol.", file=sys.stderr)
        return 1

    # Parse KEY=VALUE metadata pairs
    metadata: dict = {}
    for kv in (args.metadata or []):
        if "=" in kv:
            k, v = kv.split("=", 1)
            metadata[k.strip()] = v.strip()

    # Build runner
    try:
        runner = _build_research_pipeline_runner(args)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    inp = StrategyGenerationInput(
        hypothesis=args.hypothesis,
        universe=universe,
    )

    run = runner.run(inp, metadata=metadata if metadata else None)

    status_label = "SUCCESS" if run.valid else "FAILED"
    store_path = Path(args.store_dir) / f"{run.id}.json"

    print("Research Pipeline Run")
    print()
    print(f"Provider:    {args.provider}")
    print(f"Run ID:      {run.id}")
    print(f"Status:      {status_label}")
    print(f"Store:       {store_path}")

    if run.errors:
        print()
        print(f"Errors ({len(run.errors)}):")
        for err in run.errors:
            print(f"  • {err}")

    if run.warnings:
        print()
        print(f"Warnings ({len(run.warnings)}):")
        for warn in run.warnings:
            print(f"  • {warn}")

    print()

    return 0 if run.valid else 1


# ---------------------------------------------------------------------------
# run-ai-experiment / run-ai-batch helpers
# ---------------------------------------------------------------------------


def _corpus_to_text(corpus) -> str:
    """Serialize ResearchCorpus documents to a flat text string for StrategyGenerationInput."""
    parts = []
    for doc in corpus.documents:
        parts.append(f"[{doc.document_type.value.upper()}] {doc.title}")
        parts.append(doc.content)
    return "\n\n".join(parts)


def _build_research_execution_service(args: argparse.Namespace):
    """Build ResearchExecutionService from CLI args.  Monkeypatchable for testing."""
    from src.analysis.analysis_agent import AnalysisAgent
    from src.orchestration.improvement_cycle import DefaultScoreProvider
    from src.research_pipeline import ResearchExecutionService

    benchmark_symbol = getattr(args, "benchmark_symbol", None)
    benchmark_return = getattr(args, "benchmark_return", None)
    cache_dir = getattr(args, "cache_dir", "data/cache") or "data/cache"

    pipeline_runner = _build_research_pipeline_runner(args)
    backtest_runner = _build_ai_backtest_runner(args.backtest_mode, args)

    campaign_constraints = getattr(args, "_campaign_constraints", None)

    return ResearchExecutionService(
        pipeline_runner=pipeline_runner,
        backtest_runner=backtest_runner,
        score_provider=DefaultScoreProvider(
            benchmark_symbol=benchmark_symbol,
            benchmark_return_pct=benchmark_return,
        ),
        analysis_provider=AnalysisAgent(),
        campaign_constraints=campaign_constraints,
        cache_dir=cache_dir,
        # Default to SPY for cache lookup; override when user explicitly sets a symbol.
        benchmark_symbol=benchmark_symbol or "SPY",
    )


# ---------------------------------------------------------------------------
# run-ai-experiment
# ---------------------------------------------------------------------------


def cmd_run_ai_experiment(args: argparse.Namespace) -> int:
    """Generate a strategy from a ResearchCorpus and run a deterministic experiment."""
    print(
        "WARNING: run-ai-experiment is DEPRECATED. Use 'research-demo' instead.",
        file=sys.stderr,
    )
    from src.llm.contracts import StrategyGenerationInput
    from src.research.document import ResearchCorpus

    # 1. Load corpus
    corpus_path = Path(args.corpus_path)
    if not corpus_path.exists():
        print(f"Error: Corpus file not found — {corpus_path}", file=sys.stderr)
        return 1
    try:
        raw = json.loads(corpus_path.read_text())
        corpus = ResearchCorpus.from_dict(raw)
    except json.JSONDecodeError as exc:
        print(f"Error: Invalid JSON in corpus file — {exc}", file=sys.stderr)
        return 1
    except (KeyError, ValueError) as exc:
        print(f"Error: Failed to parse corpus — {exc}", file=sys.stderr)
        return 1

    # 2. Parse universe
    universe = [s.strip() for s in args.universe if s.strip()]
    if not universe:
        print("Error: --universe must contain at least one symbol.", file=sys.stderr)
        return 1

    # 3. Build execution service
    try:
        service = _build_research_execution_service(args)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    # 4. Run
    inp = StrategyGenerationInput(
        hypothesis=_corpus_to_text(corpus),
        universe=universe,
    )
    result = service.execute(inp)

    # 5. Print summary
    status_label = "VALID" if result.valid else "INVALID"
    hyp_obj = result.pipeline_run.result.hypothesis
    hyp = hyp_obj.hypothesis if hyp_obj is not None else "(no hypothesis generated)"
    hyp_short = hyp[:120] + ("..." if len(hyp) > 120 else "")
    strategy_spec = result.pipeline_run.result.strategy_spec

    print("AI Experiment Run")
    print()
    print(f"Provider:    {args.provider}")
    print(f"Result:      {status_label}")
    print(f"Hypothesis:  {hyp_short}")
    if result.valid and strategy_spec is not None:
        print(f"Strategy:    {strategy_spec.name}  (id={strategy_spec.id})")
    print()

    if result.errors:
        print(f"Errors ({len(result.errors)}):")
        for err in result.errors:
            print(f"  • {err}")
        print()

    if result.warnings:
        print(f"Warnings ({len(result.warnings)}):")
        for warn in result.warnings:
            print(f"  • {warn}")
        print()

    # 6. Save outputs
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result.to_dict(), indent=2))
        print(f"Result saved: {out_path}")

    if args.output_spec and strategy_spec is not None:
        spec_out_path = Path(args.output_spec)
        spec_out_path.parent.mkdir(parents=True, exist_ok=True)
        spec_out_path.write_text(json.dumps(strategy_spec.to_dict(), indent=2))
        print(f"Spec saved: {spec_out_path}")

    return 0 if result.valid else 1


# ---------------------------------------------------------------------------
# run-ai-batch
# ---------------------------------------------------------------------------


def cmd_run_ai_batch(args: argparse.Namespace) -> int:
    """Generate and evaluate N AI strategies from a ResearchCorpus, rank by score."""
    print(
        "WARNING: run-ai-batch is DEPRECATED. Use 'research-campaign' instead.",
        file=sys.stderr,
    )
    from src.llm.contracts import StrategyGenerationInput
    from src.research.document import ResearchCorpus
    from src.research_pipeline import ResearchExecutionBatchRunner

    if args.count < 1:
        print("Error: --count must be at least 1.", file=sys.stderr)
        return 1

    corpus_path = Path(args.corpus_path)
    if not corpus_path.exists():
        print(f"Error: Corpus file not found — {corpus_path}", file=sys.stderr)
        return 1
    try:
        raw = json.loads(corpus_path.read_text())
        corpus = ResearchCorpus.from_dict(raw)
    except json.JSONDecodeError as exc:
        print(f"Error: Invalid JSON in corpus file — {exc}", file=sys.stderr)
        return 1
    except (KeyError, ValueError) as exc:
        print(f"Error: Failed to parse corpus — {exc}", file=sys.stderr)
        return 1

    universe = [s.strip() for s in args.universe if s.strip()]
    if not universe:
        print("Error: --universe must contain at least one symbol.", file=sys.stderr)
        return 1

    try:
        service = _build_research_execution_service(args)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    inp = StrategyGenerationInput(
        hypothesis=_corpus_to_text(corpus),
        universe=universe,
    )
    batch_runner = ResearchExecutionBatchRunner(execution_service=service)
    result = batch_runner.run_batch(inp, count=args.count)

    print("AI Batch Run")
    print()
    print(f"Provider:    {args.provider}")
    print(f"Count:       {args.count}")
    print(f"Valid:       {result.valid_count}")
    print(f"Invalid:     {result.invalid_count}")

    if result.best_item is not None and result.best_item.score is not None:
        print(f"Best Score:  {result.best_item.score:.1f} / 100")
        if (
            result.best_item.result is not None
            and result.best_item.result.pipeline_run.result.strategy_spec is not None
        ):
            spec = result.best_item.result.pipeline_run.result.strategy_spec
            print(f"Best Strategy: {spec.name}  (id={result.best_item.strategy_id})")
    else:
        print("Best Score:  N/A (no valid results)")
    print()

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result.to_dict(), indent=2))
        print(f"Result saved: {out_path}")

    return 0 if result.valid_count > 0 else 1


# ---------------------------------------------------------------------------
# inspect-ai-batch
# ---------------------------------------------------------------------------


def cmd_inspect_ai_batch(args: argparse.Namespace) -> int:
    """Load a batch result JSON and print an inspection report.

    Accepts both v1 (AIBatchRunResult) and v2 (ResearchExecutionBatchResult)
    formats.  v1 produces the full diversity report; v2 prints a concise summary.
    """
    from src.llm.ai_batch_runner import AIBatchRunResult
    from src.llm.batch_inspector import DiversityLevel, inspect_batch

    path = Path(args.batch_result)
    if not path.exists():
        print(f"Error: Batch result file not found — {path}", file=sys.stderr)
        return 1

    try:
        raw = json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        print(f"Error: Invalid JSON in batch result file — {exc}", file=sys.stderr)
        return 1

    # Detect v2 format by the presence of the result_type marker.
    if raw.get("result_type") == "ResearchExecutionBatchResult":
        from src.research_pipeline.research_execution_batch import ResearchExecutionBatchResult

        try:
            v2 = ResearchExecutionBatchResult.from_dict(raw)
        except (KeyError, ValueError) as exc:
            print(f"Error: Failed to parse v2 batch result — {exc}", file=sys.stderr)
            return 1

        print("Research Execution Batch Inspection (v2)")
        print("=" * 50)
        print(f"Total runs:   {v2.valid_count + v2.invalid_count}")
        print(f"Valid:        {v2.valid_count}")
        print(f"Invalid:      {v2.invalid_count}")
        if v2.best_item is not None and v2.best_item.score is not None:
            print(f"Best Score:   {v2.best_item.score:.1f} / 100")
        else:
            print("Best Score:   N/A")
        return 0

    try:
        result = AIBatchRunResult.from_dict(raw)
    except (KeyError, ValueError) as exc:
        print(f"Error: Failed to parse batch result — {exc}", file=sys.stderr)
        return 1

    inspection = inspect_batch(result)
    s = inspection.stats
    a = inspection.assessment

    # --- Summary Table ---
    print("AI Batch Inspection")
    print("=" * 82)
    print()
    header = f"{'Idx':>3}  {'Score':>7}  {'Valid':>5}  {'Name':<25}  {'Universe':<12}  Hypothesis"
    print(header)
    print("-" * 82)
    for row in inspection.rows:
        score_str = f"{row.score:7.1f}" if row.score is not None else "    N/A"
        valid_str = "YES" if row.valid else "NO "
        print(
            f"{row.index:>3}  {score_str}  {valid_str:>5}  "
            f"{row.name:<25.25}  {row.universe:<12.12}  {row.hypothesis_short}"
        )
    print()

    # --- Diversity Analysis ---
    print("Diversity Analysis")
    print("-" * 40)
    print(f"Total runs:              {s.total_count}")
    print(f"Valid:                   {s.valid_count}")
    print(f"Invalid:                 {s.invalid_count}")
    print()
    print(f"Unique strategy names:   {len(s.unique_strategy_names)}")
    if s.duplicate_strategy_names:
        print(f"  Duplicates: {', '.join(s.duplicate_strategy_names)}")
    print(f"Unique hypotheses:       {len(s.unique_hypotheses)}")
    if s.duplicate_hypotheses:
        print(f"  Duplicates detected ({len(s.duplicate_hypotheses)})")
    print(f"Unique entry rules:      {len(s.unique_entry_rules)}")
    if s.duplicate_entry_rules:
        print("  Entry rule duplicated")
    print(f"Unique exit rules:       {len(s.unique_exit_rules)}")
    if s.duplicate_exit_rules:
        print("  Exit rule duplicated")
    print(f"Unique signal configs:   {s.unique_signal_configs}")
    if s.scores:
        print(f"Average score:           {s.average_score:.1f}")
        print(f"Best score:              {s.best_score:.1f}")
        print(f"Worst score:             {s.worst_score:.1f}")
    else:
        print("Average score:           N/A")
        print("Best score:              N/A")
        print("Worst score:             N/A")
    print()

    # --- Diversity Assessment ---
    print("Diversity Assessment")
    print("-" * 40)
    level_display = {
        DiversityLevel.HIGH: "HIGH",
        DiversityLevel.MEDIUM: "MEDIUM",
        DiversityLevel.LOW: "LOW",
    }
    print(level_display[a.level])
    print()
    print("Reasoning:")
    for reason in a.reasons:
        print(f"  - {reason}")
    print()

    return 0


# ---------------------------------------------------------------------------
# env-check
# ---------------------------------------------------------------------------

_STATUS_LABEL = {
    CheckStatus.PASS: "PASS",
    CheckStatus.WARN: "WARN",
    CheckStatus.FAIL: "FAIL",
}

# Column widths for the report table.
_NAME_WIDTH = 26
_STATUS_WIDTH = 4


def cmd_env_check() -> int:
    """Run all environment checks and print a PASS/WARN/FAIL report."""
    project_root = Path(__file__).resolve().parent.parent
    results = run_all_checks(project_root=project_root)

    print("Environment Check — Strategy Foundry")
    print("=" * 38)
    print()

    for r in results:
        label = _STATUS_LABEL[r.status]
        print(f"  {label:<{_STATUS_WIDTH}}  {r.name:<{_NAME_WIDTH}}  {r.message}")
        if r.detail and r.status in (CheckStatus.WARN, CheckStatus.FAIL):
            print(f"          {r.detail}")

    n_pass = sum(1 for r in results if r.status == CheckStatus.PASS)
    n_warn = sum(1 for r in results if r.status == CheckStatus.WARN)
    n_fail = sum(1 for r in results if r.status == CheckStatus.FAIL)

    print()
    print("-" * 38)
    print()
    print(f"{n_pass} passed · {n_warn} warning(s) · {n_fail} failed")
    print()

    if n_fail == 0 and n_warn == 0:
        print("Environment is ready.")
    elif n_fail == 0:
        print("Environment is ready with warnings. Review warnings above.")
    else:
        failed_names = [r.name for r in results if r.status == CheckStatus.FAIL]
        print(
            f"Fix {n_fail} failed check(s) before running backtests: "
            + ", ".join(failed_names)
        )

    return 0 if n_fail == 0 else 1


# ---------------------------------------------------------------------------
# research-demo
# ---------------------------------------------------------------------------


def _build_research_demo_runner(args: argparse.Namespace):
    """Build ResearchDemoRunner from CLI args.  Monkeypatchable for testing."""
    import argparse as _ap

    from src.research_pipeline.research_demo_runner import ResearchDemoRunner
    from src.research_pipeline.research_execution_store import ResearchExecutionStore

    # Build the execution service using the shared helper, but redirect its
    # internal pipeline-run store to the default location so that --store-dir
    # controls only the ResearchExecutionResult persistence path.
    svc_args = _ap.Namespace(**vars(args))
    svc_args.store_dir = "data/research_pipeline_runs"
    service = _build_research_execution_service(svc_args)
    store = ResearchExecutionStore(root_dir=args.store_dir)
    return ResearchDemoRunner(execution_service=service, store=store)


def cmd_research_demo(args: argparse.Namespace) -> int:
    """Run the full research pipeline end-to-end and print a summary."""
    universe = [s.strip() for s in args.universe if s.strip()]
    if not universe:
        print("Error: --universe must contain at least one symbol.", file=sys.stderr)
        return 1

    try:
        runner = _build_research_demo_runner(args)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    metadata: dict = {}
    if getattr(args, "start_date", None):
        metadata["start_date"] = args.start_date
    if getattr(args, "end_date", None):
        metadata["end_date"] = args.end_date

    result = runner.run(
        hypothesis=args.hypothesis,
        universe=universe,
        metadata=metadata if metadata else None,
    )

    store_path = Path(args.store_dir) / f"{result.id}.json"

    print("Research Demo")
    print()
    print(f"Provider:    {args.provider}")
    print(f"Run ID:      {result.id}")

    spec = result.pipeline_run.result.strategy_spec
    candidate = result.pipeline_run.result.research_candidate

    if spec is not None:
        print(f"Strategy:    {spec.name}")

    if candidate is not None and candidate.alpha_model is not None:
        factor_parts = [
            f"{f.factor_type.value} ({f.weight:.2f})"
            for f in candidate.alpha_model.factors
        ]
        print(f"Factors:     {', '.join(factor_parts)}")

    if result.execution_result is not None:
        print(f"Backtest:    {result.execution_result.status.value.upper()}")
        metrics = result.execution_result.metrics or {}
        sharpe = metrics.get("sharpe_ratio")
        drawdown = metrics.get("max_drawdown_pct")
        if sharpe is not None:
            print(f"Sharpe:      {sharpe:.4f}")
        if drawdown is not None:
            print(f"Drawdown:    {drawdown:.2f}%")
    else:
        print("Backtest:    NOT RUN")

    if result.score_result is not None:
        status_label = "PASS" if result.score_result.passed else "FAIL"
        print(f"Score:       {result.score_result.score:.1f} / 100  [{status_label}]")

    if result.analysis_report is not None:
        summary = result.analysis_report.executive_summary
        if summary:
            short = summary[:150] + ("..." if len(summary) > 150 else "")
            print(f"Analysis:    {short}")

    print(f"Saved:       {store_path}")

    if result.errors:
        print()
        print(f"Errors ({len(result.errors)}):")
        for err in result.errors:
            print(f"  • {err}", file=sys.stderr)

    if result.warnings:
        print()
        print(f"Warnings ({len(result.warnings)}):")
        for warn in result.warnings:
            print(f"  • {warn}")

    return 0 if result.valid else 1


# ---------------------------------------------------------------------------
# strategy-from-edge
# ---------------------------------------------------------------------------


def cmd_strategy_from_edge(args: argparse.Namespace) -> int:
    """Translate a user-described trading edge through the full research pipeline."""
    from src.llm.prompt_builder import build_strategy_from_edge_hypothesis

    universe = _resolve_cli_universe(args.universe)
    if not universe:
        print("Error: --universe must contain at least one symbol.", file=sys.stderr)
        return 1

    try:
        runner = _build_research_demo_runner(args)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    wrapped_hypothesis = build_strategy_from_edge_hypothesis(args.edge)

    metadata: dict = {"workflow": "strategy-from-edge", "original_edge": args.edge}
    if getattr(args, "start_date", None):
        metadata["start_date"] = args.start_date
    if getattr(args, "end_date", None):
        metadata["end_date"] = args.end_date

    result = runner.run(
        hypothesis=wrapped_hypothesis,
        universe=universe,
        metadata=metadata,
    )

    store_path = Path(args.store_dir) / f"{result.id}.json"

    # Header
    edge_display = args.edge[:80] + ("..." if len(args.edge) > 80 else "")
    print("Strategy from Edge")
    print()
    print(f"Edge:        {edge_display}")
    print(f"Universe:    {', '.join(universe)}")
    print(f"Provider:    {args.provider}")
    print(f"Run ID:      {result.id}")
    print()

    # Candidate and strategy spec
    spec = result.pipeline_run.result.strategy_spec
    candidate = result.pipeline_run.result.research_candidate

    if candidate is not None:
        print(f"Candidate:   {candidate.name}")
    if spec is not None:
        print(f"Strategy:    {spec.name}")
        print(f"Spec ID:     {spec.hypothesis_id}")

    # Backtest metrics
    if result.execution_result is not None:
        status_label = result.execution_result.status.value.upper()
        print(f"Backtest:    {status_label}")
        metrics = result.execution_result.metrics or {}

        sharpe = metrics.get("sharpe_ratio")
        cagr = metrics.get("cagr_pct")
        drawdown = metrics.get("max_drawdown_pct")
        win_rate = metrics.get("win_rate_pct")

        if sharpe is not None:
            print(f"Sharpe:      {sharpe:.4f}")
        if cagr is not None:
            print(f"CAGR:        {cagr:.2f}%")
        if drawdown is not None:
            print(f"Max DD:      {drawdown:.2f}%")
        if win_rate is not None:
            print(f"Win Rate:    {win_rate:.1f}%")
    else:
        print("Backtest:    NOT RUN")

    # Score
    if result.score_result is not None:
        pass_label = "PASS" if result.score_result.passed else "FAIL"
        print(f"Score:       {result.score_result.score:.1f} / 100  [{pass_label}]")

    # Analysis
    if result.analysis_report is not None:
        print(f"Assessment:  {result.analysis_report.overall_assessment.upper()}")
        summary = result.analysis_report.executive_summary
        if summary:
            short = summary[:150] + ("..." if len(summary) > 150 else "")
            print(f"Analysis:    {short}")

    print()
    print(f"Saved:       {store_path}")

    if result.errors:
        print()
        print(f"Errors ({len(result.errors)}):")
        for err in result.errors:
            print(f"  • {err}", file=sys.stderr)

    if result.warnings:
        print()
        print(f"Warnings ({len(result.warnings)}):")
        for warn in result.warnings:
            print(f"  • {warn}")

    return 0 if result.valid else 1


# ---------------------------------------------------------------------------
# research-campaign
# ---------------------------------------------------------------------------


def _resolve_cli_universe(tokens: list[str]) -> list[str]:
    """Expand a single basket name to its symbols; otherwise pass tokens through.

    If *tokens* contains exactly one string that matches a catalog basket name
    (case-insensitive), return the basket's symbol list.  Otherwise return the
    cleaned token list unchanged.
    """
    clean = [t.strip() for t in tokens if t.strip()]
    if len(clean) == 1:
        from src.universe.catalog import _CATALOG  # noqa: PLC0415

        lower = clean[0].lower()
        if lower in _CATALOG:
            return list(_CATALOG[lower].symbols)
    return [s.upper() for s in clean]


def _build_research_campaign_runner(args: argparse.Namespace):
    """Build ResearchCampaignRunner from CLI args.  Monkeypatchable for testing."""
    import argparse as _ap

    from src.research_pipeline.campaign_constraints import CampaignConstraints
    from src.research_pipeline.research_campaign_runner import ResearchCampaignRunner
    from src.research_knowledge.knowledge_store import ResearchKnowledgeStore

    # Wire demo runner with execution results pointing to execution_store_dir.
    demo_args = _ap.Namespace(**vars(args))
    demo_args.store_dir = getattr(
        args, "execution_store_dir", "data/research_execution_results"
    )
    # Enforce the hard constraints that every campaign iteration prompt already
    # asks Claude to respect.  These prevent wasted LEAN runs on invalid candidates.
    demo_args._campaign_constraints = CampaignConstraints(
        max_position_pct=0.20,
        require_long_only=True,
        require_no_shorting=True,
        require_no_margin=True,
        max_momentum_factors=1,
    )
    demo_runner = _build_research_demo_runner(demo_args)

    # Optional knowledge store.
    knowledge_store_dir = getattr(args, "knowledge_store_dir", None)
    knowledge_store = (
        ResearchKnowledgeStore(root_dir=knowledge_store_dir)
        if knowledge_store_dir is not None
        else None
    )

    universe = _resolve_cli_universe(args.universe)
    top_k = getattr(args, "top_k", 5)

    return ResearchCampaignRunner(
        demo_runner=demo_runner,
        knowledge_store=knowledge_store,
        universe=universe,
        top_k=top_k,
    )


def cmd_research_campaign(args: argparse.Namespace) -> int:
    """Run an autonomous research campaign and persist the campaign summary."""
    from src.research_pipeline.research_campaign_store import ResearchCampaignStore

    universe = _resolve_cli_universe(args.universe)
    if not universe:
        print("Error: --universe must contain at least one symbol.", file=sys.stderr)
        return 1

    iterations = getattr(args, "iterations", 10)
    if iterations < 1:
        print("Error: --iterations must be at least 1.", file=sys.stderr)
        return 1

    try:
        runner = _build_research_campaign_runner(args)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    campaign_result = runner.run_campaign(
        prompt=args.hypothesis,
        iterations=iterations,
    )

    # Persist campaign summary.
    campaign_store = ResearchCampaignStore(root_dir=args.campaign_store_dir)
    campaign_path = campaign_store.save(campaign_result)

    # Print summary.
    print("Research Campaign")
    print()
    print(f"Campaign ID:     {campaign_result.campaign_id}")
    print(f"Provider:        {args.provider}")
    print(f"Backtest Mode:   {args.backtest_mode}")
    print(
        f"Iterations:      {campaign_result.total_iterations} total  /  "
        f"{campaign_result.completed_iterations} completed  /  "
        f"{campaign_result.failed_iterations} failed"
    )

    if campaign_result.average_score is not None:
        print(f"Average Score:   {campaign_result.average_score:.1f} / 100")
    else:
        print("Average Score:   N/A")

    if campaign_result.average_sharpe is not None:
        print(f"Average Sharpe:  {campaign_result.average_sharpe:.4f}")
    else:
        print("Average Sharpe:  N/A")

    if campaign_result.top_results:
        print()
        print("Top Results:")
        for i, r in enumerate(campaign_result.top_results, 1):
            score_str = f"{r.score_result.score:.1f}" if r.score_result else "N/A"
            sharpe_str = (
                f"{r.execution_result.metrics.get('sharpe_ratio', 0):.2f}"
                if r.execution_result is not None
                else "N/A"
            )
            status = "PASS" if (r.score_result is not None and r.score_result.passed) else "FAIL"
            print(f"  {i}. {r.id}  score={score_str}  sharpe={sharpe_str}  {status}")

    if campaign_result.best_result is not None:
        print()
        print(f"Best:            {campaign_result.best_result.id}")

    print()
    print(f"Saved:           {campaign_path}")

    if campaign_result.errors:
        print()
        print(f"Errors ({len(campaign_result.errors)}):")
        for err in campaign_result.errors:
            print(f"  • {err}", file=sys.stderr)

    if campaign_result.warnings:
        print()
        print(f"Warnings ({len(campaign_result.warnings)}):")
        for warn in campaign_result.warnings:
            print(f"  • {warn}")

    return 0 if campaign_result.valid else 1


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if getattr(args, "extended_universe", False):
        from src.universe.catalog import with_watchlist
        try:
            with with_watchlist(_resolve_cli_universe(args.universe)):
                return _dispatch(parser, args)
        except (OSError, ValueError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
    return _dispatch(parser, args)


def _dispatch(parser, args):
    if getattr(args, "backtest_mode", None) == "simulated":
        print("SIMULATED — synthetic metrics only. No market data was backtested.", file=sys.stderr)
    if args.command is None or args.command == "help":
        parser.print_help()
        return 0

    # Spec commands operate on files — no experiment store needed
    if args.command == "validate-spec":
        return cmd_validate_spec(args)
    if args.command == "show-spec":
        return cmd_show_spec(args)
    if args.command == "compile-spec":
        return cmd_compile_spec(args)
    if args.command == "generate-code":
        return cmd_generate_code(args)
    if args.command == "generate-lean-project":
        return cmd_generate_lean_project(args)
    if args.command == "backtest-engines":
        return cmd_backtest_engines()
    if args.command == "run-backtest":
        return cmd_run_backtest(args)
    if hasattr(args, "market_command"):
        return args.market_command(args)
    if args.command == "sync-data":
        import json as _json
        from datetime import date as _date
        from src.data import get_provider
        from src.data.sync import bulk
        try:
            symbols = list(args.symbols)
            if args.symbols_file:
                symbols += args.symbols_file.read_text().splitlines()
            if not any(s.strip() for s in symbols):
                raise ValueError("Specify at least one symbol or --symbols-file")
            failed = False
            for row in bulk(symbols, _date.fromisoformat(args.start), _date.fromisoformat(args.end),
                            args.cache_dir, get_provider("yahoo"), frequency=args.frequency, force=args.force):
                print(_json.dumps(row), flush=True)
                failed |= row["status"] in ("failed", "partial")
            return int(failed)
        except (OSError, ValueError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
    if args.command == "fetch-data":
        return cmd_fetch_data(args)
    if args.command == "convert-data":
        return cmd_convert_data(args)
    if args.command == "data-check":
        return cmd_data_check(args)
    if args.command == "score-backtest":
        return cmd_score_backtest(args)
    if args.command == "analyze-backtest":
        return cmd_analyze_backtest(args)
    if args.command == "plan-improvements":
        return cmd_plan_improvements(args)
    if args.command == "mutate-strategy":
        return cmd_mutate_strategy(args)
    if args.command == "run-improvement-cycle":
        return cmd_run_improvement_cycle(args)
    if args.command == "history-summary":
        return cmd_history_summary(args)
    if args.command == "history-lineage":
        return cmd_history_lineage(args)
    if args.command == "research-pipeline-run":
        return cmd_research_pipeline_run(args)
    if args.command == "run-ai-experiment":
        return cmd_run_ai_experiment(args)
    if args.command == "run-ai-batch":
        return cmd_run_ai_batch(args)
    if args.command == "inspect-ai-batch":
        return cmd_inspect_ai_batch(args)
    if args.command == "research-demo":
        return cmd_research_demo(args)
    if args.command == "strategy-from-edge":
        return cmd_strategy_from_edge(args)
    if args.command == "research-campaign":
        return cmd_research_campaign(args)
    if args.command == "env-check":
        return cmd_env_check()

    # All other commands require the experiment store
    store = ExperimentStore(base_dir=args.experiments_dir)
    manager = ExperimentManager(store=store)

    if args.command == "create":
        return cmd_create(args, manager)
    if args.command == "list":
        return cmd_list(manager)
    if args.command == "show":
        return cmd_show(args, manager)
    if args.command == "demo-experiment":
        return cmd_demo_experiment(args, manager)

    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
