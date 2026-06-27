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

**Available options**

```
python -m src.cli --help
python -m src.cli --experiments-dir /custom/path list
```

**Generated experiments are gitignored**

The `experiments/` directory is listed in `.gitignore`. Experiment data
written by the CLI never enters version control.

---

## Documentation

- [System Design](docs/system-design.md) — Core pipeline, data models, and design principles
- [Architecture](docs/architecture.md) — Component diagrams and interface overview
- [Roadmap](docs/roadmap.md) — Development phases and milestones
- [Research Notes](docs/research-notes.md) — Running log of research findings

---

> This is research software. It is not intended for live trading, real capital management, or production deployment.
