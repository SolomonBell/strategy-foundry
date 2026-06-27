# System Architecture

Strategy Foundry is composed of loosely coupled components that can be developed and tested independently. The overall data flow moves from research ingestion → strategy generation → backtesting → scoring → archival → learning loop.

---

## Component Overview

```
┌─────────────────┐     ┌──────────────────┐     ┌──────────────────┐
│  Research Agent  │────▶│ Strategy Generator│────▶│  Code Generator  │
│  (ingestion)    │     │  (specification)  │     │  (LLM-assisted)  │
└─────────────────┘     └──────────────────┘     └──────────┬───────┘
                                                             │
                                                             ▼
┌─────────────────┐     ┌──────────────────┐     ┌──────────────────┐
│  Learning Loop  │◀────│  Scoring Engine  │◀────│Backtesting Engine │
│  (iteration)   │     │  (evaluation)    │     │  (simulation)    │
└────────┬────────┘     └──────────────────┘     └──────────────────┘
         │
         ▼
┌─────────────────┐     ┌──────────────────┐
│Experiment DB    │────▶│   Dashboard      │
│(persistence)   │     │  (reporting)     │
└─────────────────┘     └──────────────────┘
```

---

## Components

### Research Agent

**Purpose:** Ingests external material (academic papers, market microstructure research, macro reports, factor studies) and converts it into structured research summaries that can inform strategy generation.

**Responsibilities:**
- Parse and chunk documents (PDF, web, markdown)
- Extract key hypotheses, signals, and assumptions
- Tag research by asset class, frequency, and regime
- Store structured summaries in the experiment database

---

### Strategy Generator

**Purpose:** Produces structured strategy specifications from research inputs or from prior experiment results.

**Responsibilities:**
- Accepts a hypothesis or research summary as input
- Outputs a `StrategySpec` — a machine-readable description of the strategy's logic, parameters, universe, and risk rules
- Does not produce executable code directly (that is the Code Generator's job)
- Supports both manual (human-authored) and LLM-generated specs

---

### Code Generator

**Purpose:** Translates a `StrategySpec` into executable Python backtesting code.

**Responsibilities:**
- Takes a structured spec as input
- Generates a self-contained backtest script
- Validates generated code for syntax and required interface compliance
- Supports iterative refinement based on scoring feedback

---

### Backtesting Engine

**Purpose:** Runs historical simulations of strategy code against market data.

**Responsibilities:**
- Loads OHLCV or factor data from the data layer
- Executes strategy logic with configurable assumptions (slippage, commissions, position limits)
- Produces a standardized `BacktestResult` object
- Designed to be fast enough for iterative experimentation

**Initial Implementation:** Event-driven simulation over daily bars using local data files. QuantConnect integration is a Phase 7 option.

---

### Scoring Engine

**Purpose:** Evaluates `BacktestResult` objects against a multi-factor rubric.

**Metrics (planned):**
- Sharpe ratio (annualized)
- Sortino ratio
- Maximum drawdown and drawdown duration
- Calmar ratio
- Win rate and profit factor
- Regime stability (does performance hold across different market regimes?)
- Overfitting risk (in-sample vs. out-of-sample degradation)

**Output:** A `ScoreCard` with per-metric scores, an aggregate score, and a pass/fail determination against configurable thresholds.

---

### Experiment Database

**Purpose:** Persists all experiments — strategies, runs, results, scores — with full metadata.

**Responsibilities:**
- Store `StrategySpec`, `BacktestResult`, and `ScoreCard` as linked records
- Track the lineage of strategies (which prior experiment inspired this one)
- Support queries for "top strategies by Sharpe", "all experiments on asset X", etc.
- Enable the Learning Loop to mine past experiments

**Initial Implementation:** SQLite via SQLAlchemy. Can be migrated to PostgreSQL for multi-user scenarios.

---

### Learning Loop

**Purpose:** The core feedback mechanism. Analyzes the experiment history and generates improved strategy candidates.

**Responsibilities:**
- Identify patterns in what has worked and what has failed
- Feed scoring summaries back to the Strategy Generator or Code Generator as context
- Propose parameter variations, regime filters, or structural changes
- Prevents the system from exploring the same dead ends repeatedly

---

### Dashboard

**Purpose:** Provides a human-readable view of the experiment history, current results, and top performers.

**Responsibilities:**
- Render equity curves, drawdown charts, and score summaries
- Show the strategy lineage graph
- Export results to CSV/PDF for external review

**Initial Implementation:** Static HTML reports or a lightweight local web UI (e.g., Streamlit or FastAPI + Jinja2).

---

### External API Abstraction Layer

**Purpose:** Isolates all external data and platform dependencies behind clean interfaces so the core system is not coupled to any single provider.

**Interfaces:**
- `MarketDataProvider` — historical OHLCV, factor data
- `LLMProvider` — model completions for generation tasks
- `ExecutionProvider` (Phase 7 only) — paper trading, order submission

**Initial Implementations:**
- Market data: local CSV/Parquet files, then Alpaca or Polygon
- LLM: Anthropic Claude API
- Execution: not implemented in research phases

---

## Design Principles

1. **Reproducibility first.** Every experiment must be fully reproducible from its stored spec and data snapshot.
2. **Separation of concerns.** Strategy logic, backtesting mechanics, and scoring criteria are kept in separate modules.
3. **Schema-first.** Strategy specs and results are typed dataclasses or Pydantic models, not raw dicts.
4. **Fail loudly.** Broken generated code or invalid specs should raise immediately, not silently produce garbage results.
5. **Human in the loop.** The system surfaces candidates for human review; it does not autonomously promote strategies to live trading.
