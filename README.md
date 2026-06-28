# Strategy Foundry

An AI-powered quantitative research platform for generating, evaluating, backtesting, scoring, and iteratively improving systematic trading strategies.

---

## Vision

Strategy Foundry is a structured research environment — not a live trading system. The goal is to build a rigorous, reproducible pipeline where trading strategy ideas are generated programmatically, tested against historical data, scored against well-defined criteria, and archived with enough metadata to support iterative improvement over time.

The platform is designed to compound research over months: each experiment feeds the next, bad ideas are documented rather than discarded, and the system learns from its own history.

> **Research software only.** This platform does not execute live trades, manage real capital, or connect to live brokerage order flows. It is a research and simulation environment.

---

## Core Data Models

All pipeline objects are defined as typed Python dataclasses in `src/core/`. Each model maps to a stage in the research pipeline:

| Model | Stage | Purpose |
|---|---|---|
| `ResearchNote` | Research ingestion | A single piece of source material (paper, report, manual note) |
| `Hypothesis` | Hypothesis generation | A formally stated, falsifiable claim about a market edge |
| `StrategySpec` | Strategy specification | Complete machine-readable description of a strategy |
| `GeneratedStrategy` | Code generation | The executable Python code artifact and its provenance |
| `BacktestResult` | Backtesting | Raw simulation output with full data provenance |
| `Scorecard` | Scoring | Pass/fail evaluation against defined thresholds |
| `Experiment` | Experiment storage | Top-level record linking all pipeline artifacts |
| `LearningMemory` | Learning loop | A structured insight extracted from experiment history |

See [docs/system-design.md](docs/system-design.md) for full field definitions and design rationale.

### Experiment Lifecycle Orchestration

`ExperimentManager` (`src/agents/experiment_manager.py`) coordinates the full lifecycle of an experiment — enforcing pipeline order, validating cross-object ID consistency, and persisting state after every transition.

```python
from src.agents import ExperimentManager
from src.database import ExperimentStore

store = ExperimentStore(base_dir="experiments")
manager = ExperimentManager(store=store)

exp = manager.create_experiment(name="sma-v1", hypothesis_id=hyp.id, spec_id=spec.id)
manager.attach_generated_strategy(exp.id, strategy)
manager.attach_backtest_result(exp.id, result)
manager.attach_scorecard(exp.id, scorecard)
manager.finalize_experiment(exp.id, next_steps="Add regime filter.")

# Or, if anything goes wrong at any stage:
manager.fail_experiment(exp.id, stage="backtesting", reason="Data file missing.")
```

Lifecycle states: `RUNNING` → `COMPLETED` or `FAILED`. Terminal states are permanent — retry by creating a new experiment with `parent_experiment_id` set to the failed one.

### Experiment Storage

`ExperimentStore` (`src/database/experiment_store.py`) persists each `Experiment` to disk as JSON:

```
experiments/
    <experiment_id>/
        metadata.json
```

```python
from src.database import ExperimentStore

store = ExperimentStore(base_dir="experiments")
store.save_experiment(experiment)          # -> Path
store.load_experiment(experiment_id)       # -> dict
store.list_experiments()                   # -> list[str]
store.experiment_exists(experiment_id)     # -> bool
```

---

## Pipeline Architecture

Strategy Foundry uses a three-layer pipeline that keeps research artifacts, code artifacts, and execution results cleanly separated.

```
StrategySpec  (human-authored, prose rules)
      │
      │  Layer 1 — Compiler  (src/compiler/)
      ▼
StrategyCompiler.compile()
      │
      ▼
StrategyIR  (machine-readable, structured fields)
      │
      │  Layer 2 — Generator  (src/generators/)
      ▼
BaseGenerator.generate(ir) → GeneratedCode
  ├── PythonTemplateGenerator  → Python strategy skeleton  [implemented]
  ├── LeanProjectGenerator     → LEAN/QuantConnect Python  [implemented — Phase 3B.2]
  ├── BacktraderGenerator      → Backtrader strategy class [planned]
  └── VectorbtGenerator        → vectorbt signal arrays    [planned]
  ├── BacktraderGenerator      → Backtrader strategy class [planned]
  └── VectorbtGenerator        → vectorbt signal arrays    [planned]
      │
      │  Layer 3 — Execution Engine  (src/backtesting/)
      ▼
BacktestEngine.prepare(ir, gc) → run() → collect_results()
  ├── PythonTemplateEngine   [non-executable stub — Phase 3A]
  ├── LeanBacktestEngine     [implemented — Phase 3B.3]
  ├── BacktraderEngine       [planned]
  └── VectorbtEngine         [planned]
      │
      ▼
BacktestExecutionResult  (status, metrics, artifacts, stdout/stderr)

  Layer 3B.4 — Data Detection  (src/data/)
LeanDataManager(workspace_dir)  [implemented — Phase 3B.4]
  ├── requirements_from_ir(ir)       → list[LeanDataRequirement]
  ├── support_requirements_from_ir() → list[LeanSupportRequirement]
  ├── missing_requirements()         → filtered list
  └── summarize_requirements()       → formatted report string
```

**Why three separate layers?**

| Layer | Inputs | Output | Responsibility |
|---|---|---|---|
| **Compiler** | `StrategySpec` | `StrategyIR` | Validate and normalize the spec into a typed, structured form |
| **Generator** | `StrategyIR` | `GeneratedCode` | Emit target-specific code without running it |
| **Engine** | `StrategyIR` + `GeneratedCode` | `BacktestExecutionResult` | Run the code against historical data and collect results |

Keeping these layers separate means:
- The same IR can generate code for multiple targets without re-parsing the spec.
- The same generated code can be fed to different engine implementations.
- Generated code can be inspected, version-controlled, and reviewed before any execution happens.
- Execution results are structured data, not raw log files.

**Compiler** (`src/compiler/`)

1. Validates the spec has all fields required for compilation.
2. Copies typed fields (symbols, dates, signals, risk controls) directly.
3. Splits prose rules (`entry_rules`, `exit_rules`) into discrete condition sentences.
4. Classifies position sizing type from numeric fields (`full_position`, `equal_weight`, `fractional`).
5. Emits a `StrategyIR`.

**Generator** (`src/generators/`)

Turns a `StrategyIR` into a target-specific `GeneratedCode` artifact. The output is a deterministic, syntactically valid file — not an executable until attached to a backtesting engine.

**Execution Engine** (`src/backtesting/`)

Takes a `StrategyIR` and `GeneratedCode` and runs them through a backtesting framework. Each engine follows a four-step lifecycle: `prepare()` → `run()` → `collect_results()` → `cleanup()`. The result is a `BacktestExecutionResult` containing status, metrics, captured output, and any generated artifacts.

List registered engines:

```bash
python -m src.cli backtest-engines
# Available backtest engines (2):
#
#   lean                     [executable]
#   python_template          [non-executable]
#
# To run a backtest: python -m src.cli run-backtest <spec.json>
```

**Generate a strategy skeleton**

```bash
python -m src.cli generate-code examples/specs/spy_momentum_demo.json
# (prints generated Python class to stdout)

python -m src.cli generate-code examples/specs/spy_momentum_demo.json --output generated/spy_momentum.py
# Generated: generated/spy_momentum.py  (5124 chars, target=python_template)
```

The generated file is a syntactically valid Python class with five placeholder methods (`initialize`, `should_enter`, `should_exit`, `size_position`, `apply_risk_management`). Every method raises `NotImplementedError` — the skeleton documents signals, conditions, and risk controls but contains no trading logic. Attach it to a backtesting engine to make it executable.

The `generated/` directory is listed in `.gitignore`. Generated skeletons are build artifacts, not source files.

**Compile a spec**

```bash
python -m src.cli compile-spec examples/specs/spy_momentum_demo.json
# Compiled Strategy IR
#
# Spec:        spy-momentum-demo-v1 (v1)
# Symbols:     SPY
# Frequency:   daily
# Signals:     sma_50 (50), sma_200 (200)
# Sizing:      full_position  (max 100%)
# Stop-loss:   -12.0%
#
# Entry conditions (2):
#   1. Go long SPY when the 50-day SMA crosses above the 200-day SMA (golden cross)
#   2. Evaluate at market close; execute at next open
# ...
# --- IR JSON ---
# { ... }
```

---

## StrategySpec: The Contract Before Code

A `StrategySpec` is a complete, machine-readable description of a strategy — the formal contract that must exist *before* any code is generated or any backtest is run. It encodes the hypothesis being tested, the trading universe, in-sample/out-of-sample date splits, entry and exit rules, position sizing, and signal definitions.

**Why specs come before code**

Defining the strategy completely before generating code prevents post-hoc parameter fitting and makes the research pipeline auditable. The in-sample/out-of-sample split is set in the spec — the backtesting engine cannot adjust it.

**Validation**

`StrategySpecValidator` checks for:
- Required fields: `entry_rules`, `exit_rules`, `position_sizing`, `benchmark`, `description`
- Non-empty `universe`
- Warnings (non-blocking): missing signals, missing stop-loss, short training/validation periods

**Export/import**

`save_strategy_spec` and `load_strategy_spec` in `src/strategies/spec_io.py` provide a stable round-trip JSON format. A round-trip through `to_dict()` and `_dict_to_strategy_spec()` is guaranteed to produce an equal object.

**Sample spec**

See [examples/specs/spy_momentum_demo.json](examples/specs/spy_momentum_demo.json) for a fully authored example.

---

## Planned Modules

| Module | Purpose |
|---|---|
| `agents/` | Orchestration layer — coordinates research, generation, and evaluation tasks |
| `research/` | Ingests and structures external research (papers, reports, signals) |
| `strategies/` | Strategy specification schemas and the strategy registry |
| `backtesting/` | Historical simulation engine with configurable assumptions |
| `scoring/` | Multi-factor scoring: Sharpe, drawdown, regime stability, etc. |
| `database/` | Experiment persistence — stores all runs, results, and metadata |
| `dashboard/` | Reporting and visualization of results across experiments |
| `utils/` | Shared utilities: logging, config loading, data loaders |

---

## Repository Structure

```
strategy-foundry/
├── docs/               # Architecture, roadmap, research notes
├── src/
│   ├── agents/         # Orchestration agents
│   ├── research/       # Research ingestion
│   ├── strategies/     # Strategy schemas and registry
│   ├── backtesting/    # Backtesting engine
│   ├── scoring/        # Scoring and evaluation
│   ├── database/       # Experiment database
│   ├── dashboard/      # Reporting and visualization
│   └── utils/          # Shared utilities
├── tests/              # Unit and integration tests
├── configs/            # YAML/TOML configuration files
├── scripts/            # One-off scripts and utilities
├── data/
│   ├── raw/            # Raw market data (gitignored)
│   └── processed/      # Cleaned/transformed data (gitignored)
└── results/
    ├── passed/         # Strategies that met scoring thresholds (gitignored)
    ├── failed/         # Strategies that did not pass (gitignored)
    └── archive/        # Long-term experiment archive (gitignored)
```

---

## Development Roadmap

| Phase | Focus | Status |
|---|---|---|
| 0 | Repository foundation | Complete |
| 1 | Local backtesting MVP | In progress |
| 2 | Structured strategy specifications | Planned |
| 3 | LLM-generated strategy code | Planned |
| 4 | Research ingestion pipeline | Planned |
| 5 | Iterative learning loop | Planned |
| 6 | Dashboard and reporting | Planned |
| 7 | QuantConnect / API integration (optional) | Planned |

See [docs/roadmap.md](docs/roadmap.md) for full phase descriptions.

---

## Getting Started

### Prerequisites

- Python 3.11+
- Git

### Setup

```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/strategy-foundry.git
cd strategy-foundry

# Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Configure environment
cp .env.example .env
# Edit .env and fill in any required API keys for your phase
```

### Run Tests

```bash
pytest
```

### Lint and Format

```bash
ruff check src tests
black src tests
```

---

## Quick Start

After setup, the CLI is available as `python -m src.cli`.

**Create an experiment**

```bash
python -m src.cli create
# Experiment created successfully
#
# Experiment ID:   a1b2c3d4-...
# Storage Path:    experiments/a1b2c3d4-.../metadata.json

python -m src.cli create --name "sma-crossover-v1"
```

**List all experiments**

```bash
python -m src.cli list
# 2 experiment(s) found:
#
#   a1b2c3d4-...
#   e5f6a7b8-...
```

**Inspect an experiment**

```bash
python -m src.cli show a1b2c3d4-...
# {
#   "id": "a1b2c3d4-...",
#   "name": "sma-crossover-v1",
#   "status": "running",
#   ...
# }
```

**Run a full-lifecycle demo experiment**

```bash
python -m src.cli demo-experiment
# Manual demo experiment created successfully
#
# Experiment ID:   a1b2c3d4-...
# Status:          completed
# Passed:          True
#
# Storage Path:    experiments/a1b2c3d4-.../metadata.json
```

`demo-experiment` exercises every stage of the research pipeline using
placeholder data — no market data, no APIs, no LLMs. It creates a
`ResearchNote`, `Hypothesis`, `StrategySpec`, `GeneratedStrategy`,
`BacktestResult`, and `Scorecard`, runs them through `ExperimentManager`,
and saves all artifacts to disk. This is a development and verification
tool, not a trading strategy.

**Run the demo script**

```bash
bash scripts/demo.sh
```

The script runs `create`, `demo-experiment`, `list`, and `show` in sequence.

**Validate a StrategySpec**

```bash
python -m src.cli validate-spec examples/specs/spy_momentum_demo.json
# Validating: examples/specs/spy_momentum_demo.json
#
# Result:    VALID
#
#   Name:          spy-momentum-demo-v1
#   Hypothesis ID: d4e5f6a7-...
#   Universe:      SPY
#   Signals:       2
#   In-sample:     2015-01-05 → 2022-12-30 (2916 days)
#   Out-of-sample: 2023-01-03 → 2024-12-31 (728 days)
#
# No warnings.
```

**Inspect a StrategySpec as JSON**

```bash
python -m src.cli show-spec examples/specs/spy_momentum_demo.json
```

**Check local environment**

```bash
python -m src.cli env-check
# Environment Check — Strategy Foundry
# ======================================
#
#   PASS  Python version              3.13.7
#   FAIL  Docker installed            Not found
#           Install Docker Desktop: https://www.docker.com/products/docker-desktop
#   FAIL  Docker running              Docker not installed
#   WARN  lean CLI                    Not installed
#           Required for Phase 3B backtesting. Install: pip install lean
#   PASS  git                         git version 2.48.1
#   PASS  Project root writable       /Users/you/foundry-script
#   PASS  generated/ git-ignored      Ignored by .gitignore
#   PASS  experiments/ git-ignored    Ignored by .gitignore
#
# --------------------------------------
#
# 5 passed · 1 warning(s) · 2 failed
```

`env-check` never installs anything and never starts services. Exit code is 0 if no checks fail (warnings are non-blocking), 1 if any check fails.

| Status | Meaning |
|---|---|
| `PASS` | Check succeeded. |
| `WARN` | Non-blocking issue (e.g., lean not yet installed — only needed for Phase 3B). |
| `FAIL` | Blocking issue that must be resolved before that feature can work. |

**Generate a LEAN project**

```bash
python -m src.cli generate-lean-project examples/specs/spy_momentum_demo.json
# LEAN project generated successfully
#
# Project Path:    generated/lean/spy-momentum-demo-v1
# Algorithm File:  generated/lean/spy-momentum-demo-v1/main.py
# Config File:     generated/lean/spy-momentum-demo-v1/config.json
# IR Snapshot:     generated/lean/spy-momentum-demo-v1/strategy_ir.json
#
# Next step: install lean-cli and run 'lean backtest' inside the project directory.
# Note: This project is not executable until connected to a LEAN engine (Phase 3B).

python -m src.cli generate-lean-project examples/specs/spy_momentum_demo.json \
    --output-dir /tmp/my-lean-projects
```

`generate-lean-project` compiles the spec, generates a complete LEAN/QuantConnect Python algorithm, and writes three files to disk:

| File | Purpose |
|---|---|
| `main.py` | `QCAlgorithm` subclass with `Initialize()` and `OnData()` populated from the IR — syntactically valid Python, executable only inside LEAN's Docker environment |
| `config.json` | LEAN project config (algorithm class name, language, location) |
| `strategy_ir.json` | Full `StrategyIR` snapshot for traceability and re-generation |

The command generates but does **not** execute the algorithm. Running `lean backtest` inside the project directory is the next step (Phase 3B — LEAN engine integration). The generated `main.py` can be opened, reviewed, and committed to version control before any backtest is run.

Generation is deterministic: the same spec always produces the same `main.py` and `config.json`. Only the `generated_at` timestamp in `strategy_ir.json` changes between runs.

**Run a LEAN backtest**

```bash
python -m src.cli run-backtest examples/specs/spy_momentum_demo.json
# Preparing LEAN project for: spy-momentum-demo-v1
# Workspace:       /path/to/foundry-script/lean-workspace
# Project:         /path/to/foundry-script/lean-workspace/projects/spy-momentum-demo-v1
# Output:          /path/to/foundry-script/lean-workspace/projects/.../backtests/2026-06-27_12-00-00
#
# Running backtest (this may take several minutes)...
#
# Backtest COMPLETED
#
# Statistics:
#   Total Trades            12
#   Net Profit              45.67%
#   CAGR                    6.78%
#   Sharpe Ratio            0.9200
#   Max Drawdown            -18.00%
#
# Result file: .../backtests/2026-06-27_12-00-00/100000001.json

# Custom workspace and no Docker pull:
python -m src.cli run-backtest examples/specs/spy_momentum_demo.json \
    --workspace-dir ~/lean-ws \
    --no-pull \
    --timeout 900
```

`run-backtest` runs the full pipeline end-to-end:

```
StrategySpec
    ↓  compile
StrategyIR
    ↓  generate
LEAN project (main.py + config.json)
    ↓  lean backtest (Docker)
BacktestExecutionResult (metrics, stdout, stderr, artifacts)
```

**Prerequisites for `run-backtest`**

| Requirement | How to check | How to install |
|---|---|---|
| `lean` CLI | `lean --version` | `pip install lean` |
| Docker Desktop | `docker info` | [docker.com](https://docker.com) |
| LEAN Docker image | auto-pulled on first run (≈5 GB) | `lean backtest` pulls it |
| Market data | in `<workspace>/data/` | `lean init` or manual download |

Run `python -m src.cli env-check` to verify your environment before running backtests.

The `run-backtest` command creates a `lean-workspace/` directory at the project root containing:
- `lean.json` — LEAN workspace config (with `job-organization-id` required by lean CLI v1.0.x+)
- `data/` — market data directory (populate before running backtests)
- `<spec-name>/` — generated LEAN project files (written directly into workspace root)

> **Note:** `lean-workspace/` is gitignored. A backtest with no market data in `data/` will produce 0 trades.

---

### `data-check` — Detect missing LEAN data files (Phase 3B.4)

```bash
python -m src.cli data-check examples/specs/spy_momentum_demo.json
```

```
Data Check — spy-momentum-demo-v1

Workspace: /path/to/foundry/lean-workspace

Required:
  SPY equity usa daily: MISSING data/equity/usa/daily/spy.zip

Support files:
  map_files: MISSING
  factor_files: MISSING
```

`data-check` compiles the spec, inspects the LEAN workspace's `data/` directory, and reports which files are present or absent. It **does not** download anything, call the QuantConnect API, or require credentials.

All paths are shown relative to the workspace root (e.g. `data/equity/usa/daily/spy.zip`). Exits with code `0` if all data is present; code `1` if anything is missing.

**What each item means:**

| Item | Expected path | Notes |
|---|---|---|
| `SPY equity usa daily` | `data/equity/usa/daily/spy.zip` | Daily OHLCV bars for SPY |
| `map_files` | `data/equity/usa/map_files/` | Ticker rename history — required by LEAN |
| `factor_files` | `data/equity/usa/factor_files/` | Split/dividend adjustments — required by LEAN |

**Options**

```bash
python -m src.cli data-check examples/specs/spy_momentum_demo.json \
  --workspace-dir lean-workspace     # default
```

**Supplying market data**

LEAN requires data in its own ZIP format. Options:
1. Run `lean data download` (requires a QuantConnect account and `lean login`)
2. Download from [QuantConnect's data library](https://www.quantconnect.com/data) manually
3. Use the [LEAN CLI data download commands](https://www.lean.io/docs/v2/lean-cli/datasets/download)

Data downloading is outside the scope of Phase 3B.4 — the `data-check` command is designed to tell you what's needed so you can obtain it through whichever path you prefer.

**Available options**

```
python -m src.cli --help
python -m src.cli --experiments-dir /custom/path list
```

**Generated experiments are gitignored**

The `experiments/` directory is listed in `.gitignore`. Experiment data
written by the CLI never enters version control.

---

### `fetch-data` — Download and cache free market data (Phase 4A)

```bash
python -m src.cli fetch-data SPY --start 2015-01-05 --end 2022-12-30
```

```
Fetching SPY daily from yahoo (2015-01-05 → 2022-12-30)...
Saved 2014 rows → data/cache/daily/SPY.parquet
```

`fetch-data` downloads OHLCV market data from a free provider (Yahoo Finance by default) and saves it as a local parquet file. It does **not** require a QuantConnect account, API key, or Docker.

**Why this exists:** LEAN backtesting requires market data in LEAN's proprietary ZIP format (detected by `data-check`). That data is only available via a paid QuantConnect subscription. `fetch-data` provides a free, local alternative — daily OHLCV data from Yahoo Finance — for research, plotting, and manual inspection, without needing any credentials.

**Options**

```bash
python -m src.cli fetch-data SPY \
    --start 2015-01-05 \        # start date (YYYY-MM-DD)
    --end 2022-12-30 \          # end date (YYYY-MM-DD)
    --provider yahoo \          # data provider (default: yahoo)
    --frequency daily \         # daily | weekly | monthly (default: daily)
    --cache-dir data/cache \    # local cache directory (default: data/cache)
    --force                     # re-download even if cache exists
```

**Caching behaviour:** If the parquet file for `SYMBOL/frequency` already exists in `cache-dir`, the download is skipped and the cached file path is printed. Pass `--force` to overwrite.

**Cache layout**

```
data/cache/
  daily/
    SPY.parquet
    QQQ.parquet
  weekly/
    SPY.parquet
```

The `data/cache/` directory is gitignored — downloaded data never enters version control.

**Available providers**

| Provider | Frequencies | Notes |
|---|---|---|
| `yahoo` | daily, weekly, monthly | Free, no credentials. Powered by [yfinance](https://github.com/ranaroussi/yfinance) |

**Programmatic access**

```python
from datetime import date
from src.data import get_provider, DataCache, MarketDataRequest

req = MarketDataRequest("SPY", date(2015, 1, 5), date(2022, 12, 30))
provider = get_provider("yahoo")
df = provider.fetch(req)          # pandas DataFrame: open, high, low, close, adj_close, volume

cache = DataCache("data/cache")
cache.save(df, req)               # writes data/cache/daily/SPY.parquet
df2 = cache.load(req)             # reads it back
```

---

### `convert-data` — Convert cached data to LEAN format (Phase 4B)

```bash
python -m src.cli convert-data SPY --workspace-dir lean-workspace
```

```
Converted SPY daily → LEAN format
Rows:    2014
Output:  lean-workspace/data/equity/usa/daily/spy.zip

Verify with:
  python -m src.cli data-check examples/specs/spy_momentum_demo.json --workspace-dir lean-workspace
```

`convert-data` reads the locally cached parquet file for a symbol (written by `fetch-data`) and writes a LEAN-compatible daily equity ZIP file at the exact path LEAN expects. No network calls, no credentials, no QuantConnect account required.

**What it does:**

| Step | Detail |
|---|---|
| Read | `data/cache/daily/SPY.parquet` (from local cache) |
| Convert | OHLCV → LEAN CSV format (date as "yyyyMMdd HH:mm", prices × 10,000) |
| Write | `lean-workspace/data/equity/usa/daily/spy.zip` |

**LEAN daily equity CSV format** (inside the ZIP, no header):
```
{yyyyMMdd HH:mm},{open×10000},{high×10000},{low×10000},{close×10000},{volume}
20150105 00:00,2040000,2060000,2020000,2050000,60000000
```

Date format is `DateFormat.TwelveCharacter` from LEAN's `Global.cs`, parsed by `TradeBar.Reader()` via `DateTime.ParseExact`.

**Options**

```bash
python -m src.cli convert-data SPY \
    --workspace-dir lean-workspace \   # LEAN workspace root (default: lean-workspace/)
    --cache-dir data/cache \           # parquet cache root (default: data/cache/)
    --frequency daily                  # bar frequency (default: daily)
```

**Full data pipeline** (fetch → convert → verify → backtest):

```bash
# 1. Download SPY daily data from Yahoo Finance (free, no credentials)
python -m src.cli fetch-data SPY --start 2015-01-05 --end 2022-12-30

# 2. Convert to LEAN format
python -m src.cli convert-data SPY --workspace-dir lean-workspace

# 3. Verify LEAN can find it
python -m src.cli data-check examples/specs/spy_momentum_demo.json
#   SPY equity usa daily: OK data/equity/usa/daily/spy.zip

# 4. Run the backtest (requires Docker + lean CLI)
python -m src.cli run-backtest examples/specs/spy_momentum_demo.json
```

**Programmatic access**

```python
from pathlib import Path
import pandas as pd
from src.data.lean_converter import LeanConverter

df = pd.read_parquet("data/cache/daily/SPY.parquet")
converter = LeanConverter()
output = converter.convert_daily_equity(df, "SPY", Path("lean-workspace"))
# → lean-workspace/data/equity/usa/daily/spy.zip
```

---

### `score-backtest` — Score a BacktestExecutionResult (Phase 5A)

```bash
python -m src.cli score-backtest lean-workspace/output/execution_result.json \
    --benchmark-symbol SPY \
    --benchmark-return 46.2
```

```
Scoring Result — MySmaStrategy

Score:   71.3 / 100
Result:  PASS

Benchmark Return:        +46.20%  (SPY)
Strategy Return:         +62.50%
Excess Return:           +16.30%
Outperformed Benchmark:  True

Component Scores:
  CAGR                    19.2
  Sharpe Ratio            17.6
  Max Drawdown            12.0
  Benchmark Excess        20.0
  Trade Count             10.0

Warnings (1):
  • CAGR below 3%: 2.80%
```

`score-backtest` converts the execution result JSON saved by `run-backtest` into a numeric 0–100 score with component breakdown, pass/fail decision, and benchmark comparison.

**Score breakdown (100 pts max with benchmark, 90 pts max without):**

| Component | Max Pts | Penalised when |
|---|---|---|
| CAGR | 25 | Below 0–2% range |
| Sharpe Ratio | 25 | Below 0 (hard fail: < 0.50) |
| Max Drawdown | 20 | Above 5% (hard fail: > 30%) |
| Benchmark Excess | 20 | Strategy underperforms benchmark |
| Trade Count | 10 | Fewer than 20 trades |

**Hard failures** (score ignored, always `FAIL`):
- Zero trades executed
- Sharpe ratio < 0.50
- Max drawdown > 30%
- Required metric missing from result

**Pass condition:** no hard failures AND score ≥ 50.

**Options**

```bash
python -m src.cli score-backtest RESULT_JSON \
    --benchmark-symbol SPY \      # benchmark ticker for labelling (default: SPY)
    --benchmark-return 46.2 \     # benchmark total return % (optional)
    --spec-path strategy.json \   # auto-compute benchmark return from cache
    --cache-dir data/cache        # parquet cache root (default: data/cache/)
```

When `--spec-path` is provided and `--benchmark-return` is omitted, the scorer reads the cached benchmark parquet and computes the benchmark return over the spec's full date range.

**Programmatic access**

```python
from src.backtesting.results import BacktestExecutionResult
from src.scoring import ScoringEngine, compute_benchmark_return

result = BacktestExecutionResult.from_dict(json.loads(result_path.read_text()))

benchmark_return = compute_benchmark_return(
    symbol="SPY",
    cache_dir="data/cache",
    start_date="2015-01-05",
    end_date="2022-12-30",
)

engine = ScoringEngine()
sr = engine.score(result, benchmark_symbol="SPY", benchmark_return_pct=benchmark_return)

print(f"Score:              {sr.score:.1f}")
print(f"Passed:             {sr.passed}")
print(f"Excess return:      {sr.excess_return_pct:+.2f}%")
print(f"Outperformed SPY:   {sr.outperformed_benchmark}")
```

**Full pipeline** (fetch → convert → backtest → score):

```bash
# 1. Download benchmark and strategy data
python -m src.cli fetch-data SPY --start 2015-01-05 --end 2022-12-30

# 2. Convert to LEAN format
python -m src.cli convert-data SPY --workspace-dir lean-workspace

# 3. Run the backtest (requires Docker + lean CLI)
python -m src.cli run-backtest examples/specs/spy_momentum_demo.json
#   → writes lean-workspace/output/<project>/execution_result.json

# 4. Score the result
python -m src.cli score-backtest lean-workspace/output/.../execution_result.json \
    --spec-path examples/specs/spy_momentum_demo.json
```

---

### `analyze-backtest` — Rule-based analysis report (Phase 5B)

```bash
python -m src.cli analyze-backtest lean-workspace/output/execution_result.json \
    --spec-path examples/specs/spy_momentum_demo.json \
    --benchmark-return 46.2 \
    --output analysis_report.json
```

```
Analysis Report — MySmaStrategy

Executive Summary:
  MySmaStrategy is a strong candidate with a score of 71/100.
  The strategy produced a CAGR of 8.0% with a Sharpe ratio of 1.20 and a maximum drawdown of 15.0%.
  It outperformed SPY by 16.3%.

Overall Assessment: STRONG
Confidence Score:   0.90

Strengths (4):
  • Strong overall score: 71/100
  • Acceptable risk-adjusted returns (Sharpe: 1.20)
  • Positive compounding annual return (8.0%)
  • Outperformed SPY by 16.3%

Risk Assessment:
  Risk level: MODERATE. Maximum drawdown of 15.0% is within acceptable bounds but could be improved. Sharpe ratio of 1.20 reflects adequate return-per-unit-risk.

Benchmark Assessment:
  Strategy outperformed SPY by 16.3%, indicating positive alpha over buy-and-hold.

Suggested Improvements (1):
  1. Refine entry timing or add signal filters to reduce false signals and improve the Sharpe ratio.
```

**What the analysis agent does:**

The `AnalysisAgent` converts a `(StrategySpec, BacktestExecutionResult, ScoringResult)` triple into a structured `AnalysisReport` with six human-readable sections:

| Section | Content |
|---|---|
| Executive Summary | 2–3 sentence summary of overall quality, key metrics, and benchmark result |
| Overall Assessment | One of: strong / acceptable / marginal / weak |
| Strengths | Positive attributes that passed rule thresholds |
| Weaknesses | Issues that failed rule thresholds (Sharpe, drawdown, trade count, etc.) |
| Risk Assessment | Narrative covering drawdown severity and Sharpe quality |
| Benchmark Assessment | Whether the strategy added alpha over buy-and-hold |
| Suggested Improvements | Ordered, actionable recommendations keyed to specific failures |

**Why it is deterministic for now:**

The Phase 5B agent applies pure rule thresholds — no randomness, no LLM calls, no online lookups. Calling `analyze()` twice with identical inputs returns identical text (only `id` and `generated_at` change). This makes it easy to test, diff, and audit. An LLM-based analysis layer (Phase 6) will build on top of this: the `AnalysisReport` will serve as a structured brief that a Claude/Gemini call can enrich with domain-specific insights.

**Confidence score logic:**

| Trade count | Confidence |
|---|---|
| 0 | 0.00 |
| 1–4 | 0.20 |
| 5–9 | 0.40 |
| 10–19 | 0.60 |
| 20–29 | 0.75 |
| ≥ 30 | 0.90 |

Missing required metrics reduce confidence to 0.10 regardless of trade count.

**Options**

```bash
python -m src.cli analyze-backtest RESULT_JSON \
    --spec-path PATH \        # StrategySpec JSON (strategy name + benchmark)
    --score-json PATH \        # pre-computed ScoringResult JSON (optional)
    --benchmark-return 46.2 \  # benchmark total return % (optional)
    --benchmark-symbol SPY \   # benchmark ticker (default: SPY)
    --cache-dir data/cache \   # parquet cache root (default: data/cache/)
    --output report.json       # save AnalysisReport JSON (optional)
```

**Full pipeline** (fetch → convert → backtest → score → analyse):

```bash
# 1. Download benchmark and strategy data
python -m src.cli fetch-data SPY --start 2015-01-05 --end 2022-12-30

# 2. Convert to LEAN format
python -m src.cli convert-data SPY --workspace-dir lean-workspace

# 3. Run the backtest (requires Docker + lean CLI)
python -m src.cli run-backtest examples/specs/spy_momentum_demo.json
#   → writes lean-workspace/output/<project>/execution_result.json

# 4. Score the result
python -m src.cli score-backtest lean-workspace/output/.../execution_result.json \
    --spec-path examples/specs/spy_momentum_demo.json

# 5. Analyse the result (rule-based; no LLM required)
python -m src.cli analyze-backtest lean-workspace/output/.../execution_result.json \
    --spec-path examples/specs/spy_momentum_demo.json \
    --output analysis_report.json
```

**Programmatic access**

```python
from src.analysis import AnalysisAgent
from src.backtesting.results import BacktestExecutionResult
from src.scoring import ScoringEngine

execution_result = BacktestExecutionResult.from_dict(json.loads(result_path.read_text()))
scoring_result = ScoringEngine().score(execution_result, benchmark_return_pct=46.2)
report = AnalysisAgent().analyze(spec, execution_result, scoring_result)

print(report.executive_summary)
print(report.overall_assessment)   # "strong" | "acceptable" | "marginal" | "weak"
print(report.confidence_score)     # 0.0–1.0
print(report.suggested_improvements)

# Persist
report_path.write_text(json.dumps(report.to_dict(), indent=2))
```

---

### `plan-improvements` — Rule-based improvement planner (Phase 5C)

```bash
python -m src.cli plan-improvements lean-workspace/output/execution_result.json \
    --spec-path examples/specs/spy_momentum_demo.json \
    --output improvement_plan.json
```

```
Improvement Plan — spy-momentum-demo-v1

Source Score:      27.0 / 100  (FAIL)
Expected Impact:   HIGH
Confidence:        0.40

Rationale:
  Strategy scored 27/100 (failed).
  Primary issues identified: low trade count (4); excessive drawdown (34.0%); low Sharpe ratio (0.26); benchmark underperformance (-43.1%); low CAGR (4.9%).
  6 improvement(s) proposed to address these weaknesses.

Changes (6):
  1. signals[0].lookback: 50 → 35
     Reason: Low trade count (4); reducing lookback from 50 to 35 generates more frequent crossover signals and reduces indicator lag

  2. signals[1].lookback: 200 → 140
     Reason: Low trade count (4); reducing lookback from 200 to 140 generates more frequent crossover signals and reduces indicator lag

  3. stop_loss_pct: -0.12 → -0.08
     Reason: Max drawdown (34.0%) exceeds the 30% threshold; a tighter per-trade stop-loss limits losses before they compound into large portfolio drawdowns

  4. entry_rules: '...' → 'Append a trend-strength or volatility filter...'
     Reason: Sharpe ratio (0.26) is below 0.50; filtering low-quality signal entries should reduce volatility relative to returns

  5. entry_rules: '...' → 'Append a market regime filter...'
     Reason: Strategy underperformed SPY by 43.1%; a regime filter avoids taking positions during adverse market conditions

  6. universe: ['SPY'] → 'Review the current universe...'
     Reason: CAGR of 4.9% is below 3%...

Warnings (1):
  • Very low trade count (4); proposals have limited statistical support.
```

**What the improvement planner does:**

The `ImprovementPlanner` reads a `(StrategySpec, BacktestExecutionResult, ScoringResult, AnalysisReport)` quad and produces an `ImprovementPlan` — a list of structured, named change proposals keyed to specific failing metrics.

Each `ImprovementChange` records:
- `field_path`: the StrategySpec field targeted (e.g. `"stop_loss_pct"`, `"signals[0].lookback"`)
- `old_value`: the current value in the spec (or `None` if absent)
- `proposed_value`: the recommended change or advisory description
- `reason`: the metric-driven explanation for the change
- `expected_impact`: what improvement the change is expected to deliver
- `confidence`: planner's confidence (0.0–1.0) that this change will help

**Rules (all deterministic):**

| Rule | Condition | Proposed Change |
|---|---|---|
| Low trade count | `total_trades < 10` | Reduce SMA-style signal lookbacks by ~30% (min: 5) |
| High drawdown | `max_drawdown_pct > 30%` | Tighten `stop_loss_pct` to `-0.08` |
| Low Sharpe | `sharpe_ratio < 0.50` | Append trend-strength or volatility filter to entry rules |
| Benchmark underperformance | `excess_return_pct < 0` | Append 200-day benchmark regime filter to entry rules |
| Low CAGR | `cagr_pct < 3%` | Expand or review trading universe |

**Why it is deterministic for now:**

Phase 5C applies pure rule thresholds — no randomness, no LLM calls, no online lookups. Calling `plan()` twice with identical inputs produces identical change proposals (only `id` and `generated_at` change). This makes the planner easy to test, version, and audit.

**How this prepares for future AI-based improvement agents:**

The `ImprovementPlan` is designed as a structured brief for a future Claude/Gemini improvement agent (Phase 6+). Each change is a named, typed proposal with explicit reasoning — not free-form text. A language model can read the plan, validate each proposal against domain knowledge, synthesize cross-rule interactions, and produce a refined or expanded set of changes. The deterministic phase runs first to ground the LLM in metric reality; the LLM layer adds domain-informed refinement on top.

> **Important:** The planner proposes changes only. It does **not** mutate the original `StrategySpec`, write any new files, or run any backtests. To apply a proposal, the user must manually update their spec JSON and re-run the pipeline.

**Options**

```bash
python -m src.cli plan-improvements RESULT_JSON \
    --spec-path PATH \          # StrategySpec JSON (signal details, benchmark, stop-loss)
    --analysis-json PATH \      # pre-computed AnalysisReport JSON (optional)
    --score-json PATH \         # pre-computed ScoringResult JSON (optional)
    --benchmark-return 46.2 \   # benchmark total return % (optional)
    --benchmark-symbol SPY \    # benchmark ticker (default: from spec.benchmark, or SPY)
    --cache-dir data/cache \    # parquet cache root (default: data/cache/)
    --output improvement_plan.json   # save ImprovementPlan JSON (optional)
```

When `--analysis-json` and `--score-json` are omitted, the planner scores and analyses the result automatically before generating the plan.

**Full pipeline** (fetch → convert → backtest → score → analyse → plan):

```bash
# 1. Download data
python -m src.cli fetch-data SPY --start 2015-01-05 --end 2024-12-31

# 2. Convert to LEAN format
python -m src.cli convert-data SPY --workspace-dir lean-workspace

# 3. Run the backtest
python -m src.cli run-backtest examples/specs/spy_momentum_demo.json
#   → writes lean-workspace/.../execution_result.json

# 4. Score
python -m src.cli score-backtest lean-workspace/.../execution_result.json \
    --spec-path examples/specs/spy_momentum_demo.json

# 5. Analyse
python -m src.cli analyze-backtest lean-workspace/.../execution_result.json \
    --spec-path examples/specs/spy_momentum_demo.json \
    --output analysis_report.json

# 6. Plan improvements
python -m src.cli plan-improvements lean-workspace/.../execution_result.json \
    --spec-path examples/specs/spy_momentum_demo.json \
    --analysis-json analysis_report.json \
    --output improvement_plan.json
```

**Programmatic access**

```python
from src.analysis import AnalysisAgent
from src.backtesting.results import BacktestExecutionResult
from src.improvement import ImprovementPlanner
from src.scoring import ScoringEngine

execution_result = BacktestExecutionResult.from_dict(json.loads(result_path.read_text()))
scoring_result = ScoringEngine().score(execution_result, benchmark_return_pct=46.2)
analysis_report = AnalysisAgent().analyze(spec, execution_result, scoring_result)

plan = ImprovementPlanner().plan(spec, execution_result, scoring_result, analysis_report)

print(f"Impact:     {plan.expected_overall_impact}")
print(f"Confidence: {plan.confidence_score:.2f}")
for change in plan.changes:
    print(f"  {change.field_path}: {change.old_value!r} → {change.proposed_value!r}")
    print(f"    {change.reason}")

# Persist
plan_path.write_text(json.dumps(plan.to_dict(), indent=2))
```

---

## Documentation

- [System Design](docs/system-design.md) — Core pipeline, data models, and design principles
- [Architecture](docs/architecture.md) — Component diagrams and interface overview
- [Roadmap](docs/roadmap.md) — Development phases and milestones
- [Research Notes](docs/research-notes.md) — Running log of research findings

---

> This is research software. It is not intended for live trading, real capital management, or production deployment.
