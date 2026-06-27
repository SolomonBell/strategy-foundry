# Strategy Foundry

An AI-powered quantitative research platform for generating, evaluating, backtesting, scoring, and iteratively improving systematic trading strategies.

---

## Vision

Strategy Foundry is a structured research environment — not a live trading system. The goal is to build a rigorous, reproducible pipeline where trading strategy ideas are generated programmatically, tested against historical data, scored against well-defined criteria, and archived with enough metadata to support iterative improvement over time.

The platform is designed to compound research over months: each experiment feeds the next, bad ideas are documented rather than discarded, and the system learns from its own history.

> **Research software only.** This platform does not execute live trades, manage real capital, or connect to live brokerage order flows. It is a research and simulation environment.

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
| 0 | Repository foundation | In progress |
| 1 | Local backtesting MVP | Planned |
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

## Documentation

- [Architecture](docs/architecture.md) — System design and component overview
- [Roadmap](docs/roadmap.md) — Development phases and milestones
- [Research Notes](docs/research-notes.md) — Running log of research findings

---

> This is research software. It is not intended for live trading, real capital management, or production deployment.
