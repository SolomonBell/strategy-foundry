# System Design

**Strategy Foundry — Core Research Pipeline and Design Philosophy**

*This document defines how the system thinks, what it stores, and how the pieces fit together. It is the authoritative reference for design decisions before implementation begins. See [architecture.md](architecture.md) for component diagrams and [roadmap.md](roadmap.md) for phased milestones.*

---

## 1. Project Mission

Strategy Foundry is a structured research environment for generating, testing, and iteratively improving systematic trading strategies. It is not a trading system. It is not an execution platform. It is a research compounding machine.

The central problem it solves: informal strategy research is lossy. Ideas are tested once, results are forgotten, the same bad ideas get re-explored, and there is no institutional memory. Strategy Foundry imposes structure on this process so that each experiment leaves a permanent record and each new generation of strategies is informed by everything that came before.

**What success looks like:** After six months of operation, the system has run hundreds of experiments. You can query which hypotheses have ever been tested. You can see the lineage of any strategy. You can identify the parameter ranges that consistently underperform. You can ask "what have we tried in rising-rate regimes?" and get a structured answer. The next strategy candidate is better because the system remembers.

**Scope boundary:** This platform generates research artifacts — strategy specs, backtest results, scored experiments. It does not execute trades, manage positions, or interact with live markets in any phase of the current roadmap.

---

## 2. Design Principles

These principles are not aspirational. They are constraints. Any implementation choice that violates them should be explicitly rejected, not quietly worked around.

### 2.1 Research Before Implementation

No code gets written for a strategy until a written hypothesis exists. No hypothesis gets tested until it has been stated in a falsifiable form. The sequence is:

```
Hypothesis (written) → Spec (structured) → Code (generated) → Result (measured)
```

Skipping the first step produces unmeasurable experiments. If you cannot articulate what edge you are trying to capture and under what conditions you expect it to work, you are not ready to backtest.

### 2.2 Every Strategy Starts With a Testable Hypothesis

A hypothesis is not a vague intuition ("momentum works"). It is a specific, falsifiable claim: "Equities with 12-month trailing returns in the top quintile, rebalanced monthly and held for 1 month, will outperform the equal-weight universe on a risk-adjusted basis over the 2000–2020 period."

A testable hypothesis includes:
- The specific signal or factor being exploited
- The mechanism explaining why the edge should exist
- The universe, frequency, and holding period
- The conditions under which it should fail (the null hypothesis)
- A numeric criterion for pass/fail

### 2.3 Every Experiment Must Be Reproducible

Given only the experiment ID and access to the same data snapshot, any experiment must be fully re-runnable and must produce identical results. This requires:

- **Pinned data:** The exact data range and data source are stored with the result. Data files are versioned or content-hashed.
- **Pinned code:** The exact code version (content hash, path) is stored with the result.
- **Pinned config:** The exact scoring thresholds, slippage assumptions, and commission model are stored.
- **Pinned model:** If the strategy was LLM-generated, the model, version, temperature, and full prompt are stored.

Non-reproducible results are not results. They are noise.

### 2.4 Avoid Overfitting and Fake-Good Backtests

Every backtest that looks exceptional should be treated with suspicion until proven otherwise. The system must structurally resist the most common failure modes:

- **In-sample overfitting:** Strategies are evaluated on a held-out out-of-sample period that is defined in the spec before the backtest runs, not after.
- **Lookahead bias:** The backtesting engine uses point-in-time data only. Signal calculations must use data available at the time of the trade decision, not future data.
- **Survivorship bias:** Universe construction must not select instruments based on information available only in hindsight.
- **Data mining bias:** When multiple parameter combinations are tested, the scoring engine applies a penalty for the number of combinations tried.
- **Regime concentration:** A strategy that only performs during a specific three-year bull market is not a strategy — the scoring engine measures performance across defined market regimes.

The scorecard explicitly records overfitting risk. A high aggregate score paired with a high overfitting risk flag is not a passing result.

### 2.5 Save Everything

The experiment database is append-only from the research perspective. Nothing gets deleted. Failed experiments are as valuable as successful ones — they prevent the learning loop from retreading dead ground.

For every experiment, save:
- The full hypothesis text
- The full strategy spec
- Every version of generated code, including failed validation attempts
- The complete prompt sent to the LLM
- The complete backtest result
- The scorecard and the raw metric values
- The reason for pass or fail
- Any human annotations
- The parent experiment ID (lineage)

A result without metadata is worthless. A failed experiment without a recorded failure reason will be repeated.

### 2.6 Modules Must Be Replaceable

The system is built around stable interfaces, not implementations. Today's backtesting engine is a simple daily-bar simulator; tomorrow's might be QuantConnect Lean. Today's data source is local CSV files; tomorrow's might be a market data API. Today's LLM is Claude; tomorrow's might be a different model or a local fine-tune.

Each integration point is represented by a protocol (abstract interface):
- `MarketDataProvider`
- `LLMProvider`
- `BacktestRunner`
- `ExperimentRepository`
- `ExecutionProvider` (Phase 7 only)

Implementations are swapped by changing a config entry, not by modifying the pipeline.

### 2.7 This Is Research Software

This is stated explicitly because it is the constraint most likely to be quietly eroded over time. The platform:

- Does not execute live trades
- Does not manage real capital
- Does not connect to live brokerage order flows
- Does not make autonomous decisions that affect real-money positions
- Is not designed for production deployment or real-time operation

Every component is designed for correctness and reproducibility, not for latency or throughput. A backtest that takes 30 seconds is fine. A backtest that produces a wrong result is not.

---

## 3. End-to-End Workflow

The pipeline is linear with a feedback loop at the end. The arrows are strict: no stage is skipped.

```
┌───────────────────┐
│  Research         │  Papers, reports, or manual notes ingested as ResearchNotes
│  Ingestion        │
└────────┬──────────┘
         │
         ▼
┌───────────────────┐
│  Hypothesis       │  A ResearchNote (or prior experiment) seeds a written Hypothesis
│  Generation       │  with a stated edge, signal, universe, and null hypothesis
└────────┬──────────┘
         │
         ▼
┌───────────────────┐
│  Strategy         │  A Hypothesis is translated into a structured StrategySpec
│  Specification    │  covering universe, signals, rules, sizing, and risk params
└────────┬──────────┘
         │
         ▼
┌───────────────────┐
│  Code             │  A StrategySpec is translated into a runnable Python strategy
│  Generation       │  (manual for Phase 1, LLM-assisted from Phase 3)
└────────┬──────────┘
         │
         ▼
┌───────────────────┐
│  Backtesting      │  The strategy runs against historical data under stated
│                   │  assumptions; produces a BacktestResult
└────────┬──────────┘
         │
         ▼
┌───────────────────┐
│  Scoring          │  The BacktestResult is evaluated against a multi-factor
│                   │  rubric; produces a Scorecard with pass/fail
└────────┬──────────┘
         │
         ▼
┌───────────────────┐
│  Experiment       │  All objects are linked and persisted as a single
│  Storage          │  Experiment record with full metadata
└────────┬──────────┘
         │
         ▼
┌───────────────────┐
│  Learning         │  The experiment database is mined for patterns; LearningMemory
│  Loop             │  records feed the next Hypothesis generation cycle
└────────┬──────────┘
         │
         ▼
┌───────────────────┐
│  Reporting /      │  Human-readable summaries, equity curves, scorecard tables,
│  Dashboard        │  and lineage graphs
└────────┬──────────┘
         │
         └──────────────────────────────────────┐
                                                 ▼
                                        (back to Hypothesis)
```

Each stage produces a typed, versioned, stored artifact. No stage consumes raw dicts from the prior stage — only defined objects.

---

## 4. Core Objects

These are the data structures that flow through the pipeline. Field names and types here are the canonical reference; implementation will use Pydantic models or Python dataclasses.

---

### 4.1 ResearchNote

The output of the research ingestion stage. Represents a single piece of source material.

```
ResearchNote
├── id                  : str (UUID)
├── created_at          : datetime
├── source_type         : enum {pdf, web, manual, book}
├── source_ref          : str (URL, file path, or citation)
├── title               : str
├── raw_text_path       : str | None (path to stored original text)
├── summary             : str (structured prose summary)
├── key_hypotheses      : list[str] (extracted hypotheses as plain sentences)
├── signals             : list[str] (described quantitative signals or factors)
├── asset_class         : str (e.g., "US equities", "crypto", "macro")
├── frequency           : enum {tick, intraday, daily, weekly, monthly}
├── regime_notes        : str | None (under what conditions does this apply?)
└── tags                : list[str]
```

---

### 4.2 Hypothesis

A formally stated, falsifiable claim derived from one or more ResearchNotes or from prior experiment results.

```
Hypothesis
├── id                  : str (UUID)
├── created_at          : datetime
├── source_note_ids     : list[str] (ResearchNote IDs that informed this)
├── parent_experiment_id: str | None (if derived from a prior run)
├── thesis              : str (one clear, testable claim)
├── expected_edge       : str (the mechanism — why should this work?)
├── null_hypothesis     : str (what would falsify this?)
├── signal_description  : str (what is measured and how)
├── asset_class         : str
├── frequency           : enum {daily, weekly, monthly}
├── regime_conditions   : str | None (e.g., "works in trending markets")
├── confidence_prior    : enum {low, medium, high} (human-assigned before testing)
└── status              : enum {draft, active, tested, retired}
```

---

### 4.3 StrategySpec

A complete, machine-readable description of a strategy. This is the contract between the Strategy Generator and the Code Generator. The spec must be sufficient to generate code without additional context.

```
StrategySpec
├── id                  : str (UUID)
├── version             : int
├── created_at          : datetime
├── hypothesis_id       : str
├── name                : str
├── description         : str
├── universe            : list[str] (tickers, ETFs, or a filter definition)
├── data_frequency      : enum {daily, weekly, monthly}
├── benchmark           : str (e.g., "SPY")
├── in_sample_start     : date
├── in_sample_end       : date
├── out_of_sample_start : date
├── out_of_sample_end   : date
├── signals             : list[SignalDefinition]
│     └── SignalDefinition
│           ├── name       : str
│           ├── description: str
│           └── lookback   : int (bars)
├── entry_rules         : str (plain prose or structured rule)
├── exit_rules          : str
├── position_sizing     : str (e.g., "equal weight", "volatility parity")
├── max_position_pct    : float
├── stop_loss_pct       : float | None
├── max_drawdown_cutoff : float | None (halt trading if exceeded)
├── rebalance_frequency : str (e.g., "monthly", "on signal change")
└── notes               : str | None
```

---

### 4.4 GeneratedStrategy

The executable artifact produced from a StrategySpec — the actual Python code.

```
GeneratedStrategy
├── id                  : str (UUID)
├── created_at          : datetime
├── spec_id             : str
├── generation_method   : enum {manual, llm}
├── model_id            : str | None (e.g., "claude-sonnet-4-6")
├── prompt_id           : str | None (references stored prompt)
├── prompt_hash         : str | None (SHA-256 of full prompt text)
├── code_path           : str (relative path to .py file)
├── code_hash           : str (SHA-256 of code file)
├── version             : int
├── validation_status   : enum {pending, passed, failed}
└── validation_errors   : list[str]
```

---

### 4.5 BacktestResult

The raw output of running a GeneratedStrategy against historical data.

```
BacktestResult
├── id                       : str (UUID)
├── created_at               : datetime
├── strategy_id              : str
├── spec_id                  : str
├── data_source              : str (e.g., "local:data/raw/spx_daily.csv")
├── data_hash                : str (SHA-256 of input data file)
├── date_range_start         : date
├── date_range_end           : date
├── universe_realized        : list[str] (actual tickers used after filtering)
├── benchmark                : str
├── slippage_bps             : float
├── commission_per_trade     : float
│
├── equity_curve_path        : str (path to stored CSV/Parquet)
├── trade_log_path           : str (path to stored trade-level log)
│
├── total_return             : float
├── annualized_return        : float
├── benchmark_return         : float
├── alpha                    : float
├── sharpe_ratio             : float
├── sortino_ratio            : float
├── calmar_ratio             : float
├── max_drawdown             : float
├── max_drawdown_duration_days: int
├── win_rate                 : float
├── profit_factor            : float
├── num_trades               : int
└── error                    : str | None (if the run crashed)
```

---

### 4.6 Scorecard

The evaluation of a BacktestResult against defined thresholds.

```
Scorecard
├── id                       : str (UUID)
├── created_at               : datetime
├── backtest_result_id       : str
├── thresholds_config_path   : str (the exact config file used)
│
├── metric_scores            : dict[str, float] (per-metric normalized 0–1)
├── aggregate_score          : float (weighted combination)
├── passed                   : bool
├── failure_reasons          : list[str]
│
├── in_sample_sharpe         : float
├── out_of_sample_sharpe     : float
├── oos_degradation_pct      : float (IS vs OOS Sharpe drop)
├── overfitting_risk         : enum {low, medium, high}
│
├── regime_results           : dict[str, float] | None
│     (Sharpe by labeled market regime: bull/bear/sideways/crisis)
│
└── notes                    : str | None
```

---

### 4.7 Experiment

The top-level record that links every artifact from a single research run into a single queryable unit.

```
Experiment
├── id                  : str (UUID)
├── created_at          : datetime
├── completed_at        : datetime | None
├── name                : str (human-readable, e.g., "momentum-12m-v1")
├── status              : enum {running, completed, failed, archived}
│
├── hypothesis_id       : str
├── spec_id             : str
├── strategy_id         : str | None
├── backtest_result_id  : str | None
├── scorecard_id        : str | None
│
├── parent_experiment_id: str | None (lineage)
├── child_experiment_ids: list[str]
│
├── passed              : bool | None
├── failure_stage       : str | None (where in the pipeline it failed)
├── failure_reason      : str | None
│
├── human_notes         : str | None
├── tags                : list[str]
└── next_steps          : str | None (what to try next, human or LLM-authored)
```

---

### 4.8 LearningMemory

A structured insight extracted from the experiment history by the learning loop. The memory that persists across strategy generations.

```
LearningMemory
├── id                       : str (UUID)
├── created_at               : datetime
├── source_experiment_ids    : list[str]
├── memory_type              : enum {
│       failure_pattern,        # "momentum strategies on small caps fail in Jan"
│       success_pattern,        # "volatility filters improve Sharpe consistently"
│       parameter_insight,      # "lookbacks > 60 days degrade OOS performance"
│       regime_insight,         # "this signal fails in bear markets"
│       data_quality_note       # "XYZ data has issues before 2005"
│   }
├── summary                  : str (plain-language description of the finding)
├── evidence                 : str (which experiments support this)
├── actionable_suggestion    : str (what to do differently next time)
├── confidence               : enum {low, medium, high}
├── applied_in_experiment_ids: list[str] (experiments that acted on this)
└── retired                  : bool (marked stale if later contradicted)
```

---

## 5. Experiment Metadata

Every completed experiment is serialized to a JSON file in `results/` (or the experiment database) containing the following canonical metadata record. This is the atomic unit of institutional memory.

```json
{
  "experiment_id": "uuid",
  "name": "momentum-12m-monthly-spx-v1",
  "created_at": "2026-01-15T10:30:00Z",
  "completed_at": "2026-01-15T10:31:42Z",
  "status": "completed",
  "passed": false,

  "hypothesis": {
    "id": "uuid",
    "thesis": "US large-cap equities with top-quintile 12-month trailing return outperform on a risk-adjusted basis over 1-month holding periods.",
    "expected_edge": "Price momentum as documented by Jegadeesh & Titman (1993).",
    "null_hypothesis": "There is no statistically significant Sharpe difference between the top and bottom quintile on an OOS basis."
  },

  "spec": {
    "id": "uuid",
    "name": "momentum-12m-monthly-spx-v1",
    "universe": ["SPX constituents as of start date"],
    "frequency": "monthly",
    "benchmark": "SPY",
    "in_sample": {"start": "2000-01-01", "end": "2015-12-31"},
    "out_of_sample": {"start": "2016-01-01", "end": "2023-12-31"},
    "signals": ["12-month trailing total return"],
    "entry_rule": "Buy top quintile by 12M return at month end",
    "exit_rule": "Rebalance monthly",
    "position_sizing": "Equal weight within quintile",
    "max_position_pct": 0.05,
    "stop_loss_pct": null
  },

  "generation": {
    "method": "manual",
    "model_id": null,
    "prompt_id": null,
    "code_path": "results/experiments/uuid/strategy.py",
    "code_hash": "sha256:abc123...",
    "validation_status": "passed"
  },

  "backtest": {
    "data_source": "local:data/raw/spx_ohlcv_monthly_2000_2023.parquet",
    "data_hash": "sha256:def456...",
    "slippage_bps": 5.0,
    "commission_per_trade": 0.001,
    "total_return": 0.312,
    "annualized_return": 0.048,
    "benchmark_return": 0.096,
    "alpha": -0.048,
    "sharpe_ratio": 0.61,
    "sortino_ratio": 0.84,
    "max_drawdown": -0.31,
    "max_drawdown_duration_days": 487,
    "win_rate": 0.52,
    "num_trades": 1104
  },

  "scorecard": {
    "thresholds_config": "configs/scoring_thresholds_v1.yaml",
    "aggregate_score": 0.44,
    "passed": false,
    "failure_reasons": [
      "Sharpe ratio 0.61 below threshold 0.80",
      "Alpha negative: strategy underperformed benchmark by 4.8% annualized",
      "OOS degradation 38% exceeds maximum allowed 25%"
    ],
    "in_sample_sharpe": 0.82,
    "out_of_sample_sharpe": 0.51,
    "oos_degradation_pct": 37.8,
    "overfitting_risk": "medium",
    "regime_results": {
      "bull_2013_2019": 0.91,
      "bear_2008": 0.38,
      "sideways_2011": 0.62,
      "covid_crash_2020": 0.29
    }
  },

  "lineage": {
    "parent_experiment_id": null,
    "child_experiment_ids": [],
    "source_research_note_ids": ["uuid-of-jegadeesh-titman-note"]
  },

  "human_notes": "Classic momentum. Underperforms in bear markets as expected. Consider adding a trend filter (200-day MA) to reduce crash exposure.",
  "next_steps": "Re-run with a 200-day moving average regime filter on SPY. Expect to recover bear-market drawdown at cost of some bull-market return."
}
```

This record is the minimal viable artifact. No experiment is considered complete until this JSON is written and validated.

---

## 6. Phase 1 MVP Pipeline

Phase 1 demonstrates the pipeline end-to-end with the simplest possible inputs. No LLM. No complex scoring. No database. Just: write a spec, run a backtest, save the result.

```
┌─────────────────────────────────────────────────┐
│ INPUT: Hand-written StrategySpec (YAML)         │
│ Example: simple moving average crossover        │
└────────────────────────┬────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────┐
│ Spec validation                                 │
│ - Required fields present?                      │
│ - Date ranges valid? OOS is after IS?           │
│ - Universe non-empty?                           │
└────────────────────────┬────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────┐
│ Hand-written strategy code                      │
│ - Single Python file                            │
│ - Implements required interface:                │
│     generate_signals(data) -> signal series     │
│     run_backtest(data, spec) -> BacktestResult  │
└────────────────────────┬────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────┐
│ Backtesting Engine                              │
│ - Load OHLCV from local CSV                     │
│ - Apply signals                                 │
│ - Simulate positions with slippage + commission │
│ - Compute equity curve and trade log            │
└────────────────────────┬────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────┐
│ Metrics calculation                             │
│ - Total return, annualized return               │
│ - Sharpe ratio (annualized, from daily returns) │
│ - Max drawdown                                  │
│ - Win rate, number of trades                    │
└────────────────────────┬────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────┐
│ OUTPUT: Saved experiment record                 │
│ - results/experiments/{id}/metadata.json        │
│ - results/experiments/{id}/equity_curve.csv     │
│ - results/experiments/{id}/trade_log.csv        │
└─────────────────────────────────────────────────┘
```

**MVP is complete when:** running `python scripts/run_backtest.py --spec configs/specs/sma_crossover.yaml` produces a populated `results/experiments/{id}/` directory with a valid JSON metadata file and a printed performance summary.

---

## 7. What We Are Not Building Yet

This is as important as what we are building. The following are explicitly out of scope for Phases 0–6 and require a separate, deliberate decision to add:

| Out of scope | Reason |
|---|---|
| **Live trading** | Backtesting and execution are different engineering domains with different reliability requirements. The research platform must be proven first. |
| **Options trading** | Options require pricing models, greeks management, and expiration logic that would dominate implementation complexity in early phases. |
| **High-frequency trading** | HFT requires tick-level infrastructure, co-location considerations, and microstructure modeling. Daily-bar research is the foundation. |
| **Fully autonomous strategy deployment** | The system surfaces candidates for human review. Autonomous promotion of strategies to live accounts is a qualitatively different product with different risk requirements. |
| **Real-money execution** | Not a research platform function. No integration with real brokerage accounts until a separate safety review has been conducted. |
| **Complex ML models** | Neural networks, reinforcement learning, and online learning add training pipeline complexity before the research infrastructure is solid. The baseline must be classical signal-based strategies. |
| **Multi-user or cloud deployment** | The platform runs locally for research. Production infrastructure is a separate concern and should not drive early design decisions. |
| **Portfolio-level optimization** | Individual strategy evaluation comes before cross-strategy portfolio construction. |

These constraints are revisited at Phase 7 only if a strategy has passed all research-phase scoring criteria.

---

## 8. Phase 1 Implementation Plan

The following files and classes should be created in Phase 1, in this order. Each step depends on the prior step's interfaces being defined first.

### Step 1 — Data Models

**`src/strategies/spec.py`**
- `SignalDefinition` Pydantic model
- `StrategySpec` Pydantic model (fields from Section 4.3)
- `load_spec_from_yaml(path: str) -> StrategySpec`
- `validate_spec(spec: StrategySpec) -> list[str]` (returns list of validation errors; empty means valid)

**`src/backtesting/result.py`**
- `TradeRecord` dataclass (single trade: date, ticker, action, price, shares, pnl)
- `BacktestResult` Pydantic model (fields from Section 4.5)

**`src/scoring/scorecard.py`**
- `ScoringThresholds` Pydantic model (loaded from YAML config)
- `Scorecard` Pydantic model (fields from Section 4.6)

### Step 2 — Data Layer

**`src/backtesting/data.py`**
- `MarketDataProvider` abstract base class: `load_ohlcv(tickers, start, end) -> pd.DataFrame`
- `CSVDataProvider(MarketDataProvider)` — loads from `data/raw/`

**`data/sample/spy_daily_2010_2023.csv`**
- Small sample OHLCV CSV (committed to repo) for use in tests and the first example run

### Step 3 — Backtesting Engine

**`src/backtesting/engine.py`**
- `BacktestEngine` class
- `run(spec: StrategySpec, strategy_fn, data_provider: MarketDataProvider) -> BacktestResult`
- Internal: position tracking, equity curve accumulation, trade log
- Configurable slippage model (flat bps) and commission model (per-trade flat fee)
- All calculations use only data available at the time of the bar (no lookahead)

### Step 4 — Scoring Engine

**`src/scoring/engine.py`**
- `ScoringEngine` class
- `score(result: BacktestResult, thresholds: ScoringThresholds) -> Scorecard`
- Phase 1 metrics: Sharpe ratio, max drawdown, total return vs benchmark, win rate

**`configs/scoring_thresholds_v1.yaml`**
- Default pass/fail thresholds (e.g., Sharpe > 0.80, max drawdown < 30%, alpha > 0)

### Step 5 — Example Strategy

**`src/strategies/examples/sma_crossover.py`**
- A hand-written SMA crossover strategy implementing the required interface
- Used as the smoke test for the full pipeline
- Not a "good" strategy — just a structurally correct one

**`configs/specs/sma_crossover.yaml`**
- The StrategySpec for the SMA crossover strategy, pointing at the sample data

### Step 6 — Results Persistence

**`src/database/writer.py`**
- `ExperimentWriter` class
- `save(spec, result, scorecard, notes) -> str` (returns experiment ID)
- Writes `results/experiments/{id}/metadata.json`
- Writes `results/experiments/{id}/equity_curve.csv`
- Writes `results/experiments/{id}/trade_log.csv`

### Step 7 — CLI Entry Point

**`scripts/run_backtest.py`**
- `python scripts/run_backtest.py --spec configs/specs/sma_crossover.yaml`
- Loads spec → validates → runs backtest → scores → saves → prints summary table

### Step 8 — Tests

**`tests/test_spec.py`** — spec loading and validation (valid spec, missing fields, bad date ranges)
**`tests/test_engine.py`** — backtesting engine with known synthetic price data and deterministic expected outputs
**`tests/test_scoring.py`** — scoring engine with hand-constructed `BacktestResult` fixtures
**`tests/test_writer.py`** — result serialization: writes to temp dir, reads back, asserts schema match

---

*Phase 1 is complete when all tests pass, `ruff` reports no violations, and the CLI entry point produces a valid, saved experiment record for the SMA crossover example.*
