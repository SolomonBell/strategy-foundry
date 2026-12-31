# Strategy Foundry

Test a trading idea on historical prices, inspect which rules won on training data and compare their performance on later dates. The local portfolio lab uses cached daily bars, a rule-based English parser and a bounded search. It runs without a hosted model or trading account.

[Install locally](#installation) · [Research guide](docs/research-lab.md) · [250-stock results](docs/stock-campaign.md) · [Full LEAN replay](docs/research-lab.md#full-engine-replay)

![Four-ETF study with a daily equity curve, SPY benchmark and forward test outcomes](docs/images/portfolio-lab.png)

### Try a study

After [setup](#installation), enter “Test momentum on QQQ, TLT, GLD and IWM, top 2 monthly vs SPY at 5 bps”. Review the parsed settings and choose **Run study**. The chart shows returns on later windows. The research log records the training decisions. Use **Diagnostics** to inspect concentration, drawdowns, trading costs and statistical tests.

<details>
<summary>View the diagnostics screen</summary>

![Diagnostics showing a training-to-test Sharpe decline and one-position warnings](docs/images/diagnostics.png)

</details>

### What the research showed

Across [eight experiments on 250 stocks](docs/stock-campaign.md), none of the adaptive rules showed statistically significant excess returns over SPY. Momentum produced a 20.92% annualized return alongside a 70.02% drawdown. The study uses a survivor-biased stock list. The screenshots show a separate four-ETF example.

### Generated strategies

The optional generation pipeline supports two workflows. Check provider costs before enabling a hosted model.

- **Strategy from Edge** — you describe a trading idea in plain English; the platform implements it, validates it, backtests it, and delivers a scored analysis report.
- **Research Campaign** — the platform autonomously generates, backtests, and ranks a population of strategy candidates, learning from failures to improve each iteration.

Both workflows share the same pipeline: `ResearchCandidate → Repair → Validation → StrategySpec → LEAN Code → Backtest → Scoring → Analysis`.

---

## Features

| Capability | Description |
|---|---|
| **Strategy-from-Edge** | Natural language → implemented, backtested strategy |
| **Autonomous campaigns** | Multi-iteration strategy search with failure learning |
| **ResearchCandidate schema** | Structured representation of every strategy hypothesis |
| **Deterministic repair** | Auto-fixes malformed LLM output before validation |
| **LEAN integration** | Generates C# LEAN project files and executes real backtests |
| **AI-assisted generation** | Claude translates hypotheses into structured strategy specs |
| **Scoring engine** | 0–100 composite score across Sharpe, CAGR, drawdown, trade count |
| **Benchmark comparison** | Computes excess return vs SPY (or any benchmark) from local cache |
| **Analysis reports** | Rule-based assessment with strengths, weaknesses, and suggestions |
| **Campaign learning** | Failure lessons and market-avoidance detection fed back into prompts |
| **Strategy diversification** | 13 research angles rotated across campaign iterations |
| **Walk-forward hooks** | In-sample / out-of-sample date fields on every StrategySpec |
| **Knowledge store** | Extracts and persists learnings from successful iterations |

---

## Architecture

```
┌────────────────────────────────────────────────────────┐
│                      CLI Layer                         │
│  strategy-from-edge   research-campaign   research-demo│
└────────────────────┬───────────────────────────────────┘
                     │
                     ▼
┌───────────────────────────────────────────────────────┐
│              ResearchDemoRunner                       │
│   ResearchExecutionService  +  ResearchExecutionStore │
└────────────┬──────────────────────────────────────────┘
             │
   ┌─────────▼──────────┐
   │  Stage 1: LLM      │  ← LLMPromptBuilder + ClaudeProvider / MockProvider
   │  ResearchCandidate │
   └─────────┬──────────┘
             │
   ┌─────────▼──────────┐
   │  Stage 1b: Repair  │  ← ResearchCandidateRepairService
   │  + Validation      │  ← ResearchCandidateValidator
   └─────────┬──────────┘
             │
   ┌─────────▼──────────┐
   │  Stage 2: Spec     │  ← ResearchCandidateToStrategySpecAdapter
   │  + LEAN Code Gen   │  ← LeanProjectGenerator
   └─────────┬──────────┘
             │
   ┌─────────▼──────────┐
   │  Stage 3: Backtest │  ← LeanBacktestEngine (real) / SimulatedBacktestRunner
   │  BacktestResult    │
   └─────────┬──────────┘
             │
   ┌─────────▼──────────┐
   │  Stage 4: Scoring  │  ← ScoringEngine (0–100 composite)
   │  ScoringResult     │  ← Benchmark return from parquet cache
   └─────────┬──────────┘
             │
   ┌─────────▼──────────┐
   │  Stage 5: Analysis │  ← AnalysisAgent (rule-based)
   │  AnalysisReport    │  ← Executive summary, strengths, weaknesses
   └────────────────────┘
             │
   ┌─────────▼──────────┐
   │  Persistence       │  ← JSON files in data/research_execution_results/
   │  + Campaign Store  │  ← data/research_campaigns/
   └────────────────────┘
```

---

## Pipeline Stages

### Stage 1 — LLM Generation

The pipeline begins with a hypothesis string. Claude translates it into a `ResearchCandidate` JSON object containing a complete alpha model, portfolio model, risk model, and execution model.

For `strategy-from-edge`, the hypothesis is prefixed with an explicit **preservation directive** instructing the LLM to implement the user's stated signals faithfully — not substitute them with different indicators.

### Stage 1b — Repair and Validation

Raw LLM output passes through `ResearchCandidateRepairService` before validation:

- `selection_value ≤ 0` → repaired to a sensible default per selection method
- `portfolio_model.universe` missing → stamped from the input universe
- `min_position_pct = 0` → repaired to 0.01

After repair, `ResearchCandidateValidator` enforces all structural invariants. Hard constraint violations (e.g. `max_position_pct > 0.20`) are **rejected**, not repaired — the distinction is intentional.

### Stage 2 — StrategySpec and LEAN Code Generation

`ResearchCandidateToStrategySpecAdapter` converts the validated candidate into a `StrategySpec`. From the spec, `LeanProjectGenerator` emits a complete C# LEAN algorithm project ready for backtesting.

### Stage 3 — Backtesting

Two modes:
- **Simulated** — fast deterministic metrics, no LEAN required. Used for development and testing.
- **Real** — runs the generated C# project through the LEAN CLI in Docker against locally cached historical data.

### Stage 4 — Scoring

`ScoringEngine` scores each result on a 0–100 scale across Sharpe ratio, CAGR, maximum drawdown, and trade count. When benchmark data is available in the local parquet cache, it also computes `excess_return_pct` and `outperformed_benchmark`.

### Stage 5 — Analysis

`AnalysisAgent` produces a structured `AnalysisReport` with an executive summary, strengths, weaknesses, risk assessment, benchmark assessment, and suggested improvements. When a `StrategySpec` is provided, the report includes in-sample and out-of-sample date fields.

---

## ResearchCandidate

`ResearchCandidate` is the structured representation of a strategy hypothesis before backtesting. It contains:

| Sub-model | Key fields |
|---|---|
| `AlphaModel` | `factors` (1–5), `entry_threshold`, `exit_threshold`, `score_method` |
| `PortfolioModel` | `selection_method`, `selection_value`, `weighting_method`, `constraints` |
| `RiskModel` | `constraints` list, `allow_margin`, `allow_shorting` |
| `ExecutionModel` | `style`, `frequency`, `cost`, `minimum_holding_days` |

**Executable factor types**: `momentum`, `return_lookback`, `sma_distance`, `rsi`, `historical_volatility`, `atr`.

The schema enforces `long_only = true`, `allow_margin = false`, `max_position_pct ≤ 0.20`, and at most one momentum/return factor per candidate.

---

## StrategySpec

`StrategySpec` is the canonical serializable strategy representation produced by the adapter from a validated `ResearchCandidate`. It carries:

- Date fields: `in_sample_start`, `in_sample_end`, `out_of_sample_start`, `out_of_sample_end`
- Entry and exit rules as human-readable strings
- Signal definitions (name, description, lookback)
- Position sizing, benchmark ticker, rebalance frequency

StrategySpecs are saved as JSON and can be loaded directly by `generate-lean-project`, `run-backtest`, `score-backtest`, and `analyze-backtest`.

---

## LEAN Integration

The platform generates complete LEAN algorithm projects from a `StrategySpec`:

1. `LeanProjectGenerator.generate()` emits a C# algorithm implementing the factor logic
2. `write_lean_project()` writes the project into the LEAN workspace directory
3. `LeanBacktestEngine.run()` invokes `lean backtest` inside Docker
4. Results are parsed from LEAN's output JSON into `BacktestExecutionResult`

**Requirements for real mode**: Docker, the LEAN Docker image (`quantconnect/lean`), the `lean` CLI, and locally cached market data in LEAN's daily equity ZIP format. Use `fetch-data` + `convert-data` to prepare data from Yahoo Finance.

---

## Validation & Repair

### Why repair exists

LLMs occasionally produce structurally sound JSON with minor numeric constraint violations — `selection_value = 0`, an empty universe array, `min_position_pct = 0`. These are deterministically correctable. Repair catches them before validation so valid strategies are not silently discarded.

### What repair fixes

| Field | Problem | Repair |
|---|---|---|
| `selection_value` (TOP_N) | ≤ 0 | → 2 (or 1 for single-symbol universe) |
| `selection_value` (THRESHOLD) | ≤ 0 | → 0.5 |
| `selection_value` (TOP_PERCENT) | ≤ 0 | → 20.0 |
| `portfolio_model.universe` | empty / missing | → stamped from input universe |
| `min_position_pct` | = 0 | → 0.01 |

### What repair does not fix

Campaign hard constraints are **rejected**, not repaired:
- `max_position_pct > 0.20` → rejected
- Duplicate momentum/return factors → rejected
- `allow_shorting = true` → rejected

A single wrong number is a fixable LLM artifact. Violating a campaign constraint indicates a fundamentally different strategy than requested — that decision belongs to the user.

---

## Campaign Learning

### Failure lessons

After each iteration, `extract_iteration_lesson()` captures key metrics and failure reasons into an `IterationLesson`. These are formatted by `build_failure_lessons_section()` and injected into the next iteration's prompt:

```
## Prior Iteration Results — Avoid Repeating These Patterns

Iteration 3 [low-drawdown-trend] — assessment: underperformed
  Metrics: Sharpe=-0.130, CAGR=1.1%, Trades=149
  Hard failures: sharpe below minimum
  → Choose a meaningfully different signal, lookback, or factor combination.
```

### Market-avoidance detection

The platform explicitly discourages strategies that avoid the market rather than manage its risk. When a strategy executes fewer than 10 trades, the lesson section includes:

> **"Do not solve drawdown by avoiding the market entirely."**

This lesson was added after observing campaigns where strategies responded to drawdown pressure by making filters so restrictive they simply stopped trading — producing near-zero CAGR while appearing to control drawdown.

### Knowledge store

Successful iterations are summarized into `ResearchKnowledgeEntry` objects and saved to disk. These entries are loaded into subsequent iteration prompts to build on what has worked.

### Strategy diversification

Campaigns rotate through 13 research angles:

`high-sharpe-trend` · `momentum-rsi-reversion` · `momentum-volatility-filter` · `low-drawdown-trend` · `low-turnover-long-lookback` · `shorter-adaptive-lookback` · `atr-regime-filter` · `balanced-multi-factor` · `defensive-trend` · `higher-trade-count` · `rsi-mean-reversion` · `cross-asset-confirmation` · `regime-switching-drawdown`

When an angle produces hard failures, `get_diverse_angle()` skips it for subsequent iterations. The prompt constraints also explicitly warn against:

- `entry_threshold > 0.40` (causes cash parking)
- `HISTORICAL_VOLATILITY direction=negative` as a primary signal (inverse-vol timing underperforms in bull markets)
- `allow_cash=True` without a clear regime rationale

---

## Benchmark Comparison

When adjusted closes cover every in-sample session in the local daily cache, the scoring engine computes the benchmark's total return over the backtest's in-sample period and stores `benchmark_return_pct`, `excess_return_pct`, and `outperformed_benchmark` on the `ScoringResult`. The analysis report includes a benchmark assessment section regardless of data availability.

---

## Walk-Forward Support

Every `StrategySpec` carries four date fields: `in_sample_start`, `in_sample_end`, `out_of_sample_start`, `out_of_sample_end`. The `AnalysisReport` includes these dates in `supporting_metrics` and references the out-of-sample period in the executive summary when a spec is available.

For the offline momentum baseline, set a holdout date before examining results. The command reports separate returns, drawdown, round trips and benchmark comparisons for each period.

```bash
python -m src.cli baseline QQQ --start 2000-01-03 --end 2026-12-29 --holdout-start 2020-01-01 --lookback 20 --cost-bps 5
```

The first trading day on or after the split begins the holdout. Both periods start in cash and liquidate at their final close. The holdout can use earlier prices to compute its first signal. Its first possible fill is at the first holdout close and incurs entry costs. The split runs one fixed rule. Changing parameters after examining the holdout makes it part of the research sample. Generated LEAN strategies still require separate out-of-sample validation.

---

## Installation

### Local dashboard on macOS or Linux

Use Git and Python 3.12. Run these commands in a terminal.

```bash
git clone https://github.com/SolomonBell/strategy-foundry.git
cd strategy-foundry
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
```

On Windows, create the environment with `py -3.12 -m venv .venv` and activate with `.\.venv\Scripts\Activate.ps1` in PowerShell.

With no cache yet, download the five daily histories for the example. Skip the sync if you have the prices already.

```bash
python -m src.cli sync-data QQQ TLT GLD IWM SPY --start 2015-01-01 --end 2026-12-29
python -m src.cli lab --cache-dir data/cache
```

Open [127.0.0.1:8765](http://127.0.0.1:8765/). Stop with Ctrl+C. The lab binds to loopback and saves versions in `~/.strategy-foundry/lab.sqlite3`. No API key or Docker daemon is needed.

- **Existing data** — pass the directory containing `daily/` to `--cache-dir`. Keep your prices and study database private.
- **Incomplete history** — check the benchmark and all asset dates. Retry the sync after provider rate limits expire or choose a shorter shared period.
- **Port already in use** — add `--port 8766` and open [127.0.0.1:8766](http://127.0.0.1:8766/).

### Optional integrations

| Workflow | Additional setup |
| --- | --- |
| [Engine replay](docs/research-lab.md#full-engine-replay) | .NET 10 SDK, NuGet access, LEAN reference files and four cached ETFs. Review the dependency advisory in the guide. |
| Generated LEAN projects | Running Docker daemon, LEAN CLI, initialized workspace and local prices |
| Claude generation | Copy `.env.example` to `.env` in a fresh checkout and set `ANTHROPIC_API_KEY`. Hosted calls may cost money. |

For generated projects only, initialize a workspace from the repository root.

```bash
mkdir -p lean-workspace
(cd lean-workspace && lean init)
```

### Fetch market data

See the [local market data guide](docs/data-upgrade.md) for resumable downloads, intraday bars, independent price checks, historical membership audits and a 262-symbol watchlist. Use the offline baseline to exercise actual prices without Claude or Docker. Mock research commands are synthetic. Selecting Claude may incur API charges and defaults to real LEAN execution.


```bash
python -m src.cli fetch-data SPY --start 2015-01-01 --end 2024-12-31
python -m src.cli baseline SPY --start 2015-01-01 --end 2024-12-31
python -m src.cli convert-data SPY --workspace-dir lean-workspace
```

---

## CLI Examples

### Strategy from Edge

Describe your trading idea in plain English. Inspect the generated specification before relying on its interpretation.

```bash
# Simulated backtest (fast, no Docker required)
python -m src.cli strategy-from-edge \
  "Buy SPY when the 20-day momentum is positive. Exit when the 20-day momentum turns negative." \
  --universe SPY \
  --provider mock --backtest-mode simulated

# Real LEAN backtest
python -m src.cli strategy-from-edge \
  "Buy SPY when the 20-day momentum is positive. Exit when the 20-day momentum turns negative." \
  --universe SPY \
  --provider claude \
  --model claude-haiku-4-5-20251001 \
  --backtest-mode real

# Multi-symbol universe
python -m src.cli strategy-from-edge \
  "Rank SPY, QQQ, TLT, and GLD by 3-month momentum. Hold the top 2." \
  --universe SPY QQQ TLT GLD \
  --provider claude \
  --model claude-haiku-4-5-20251001
```

### Research Campaign

The platform autonomously generates and evaluates strategy candidates across multiple iterations,
learning from failures to improve each subsequent iteration.

```bash
# 5-iteration campaign with knowledge store and real LEAN backtesting
python -m src.cli research-campaign \
  "Find a robust high-Sharpe strategy for the risk_on_off universe. Emphasize robustness, sufficient trade count, low drawdown, benchmark outperformance, and walk-forward performance." \
  --provider claude \
  --model claude-haiku-4-5-20251001 \
  --universe risk_on_off \
  --iterations 5 \
  --backtest-mode real \
  --workspace-dir lean-workspace \
  --execution-store-dir data/research_execution_results \
  --campaign-store-dir data/research_campaigns \
  --knowledge-store-dir data/research_knowledge

# Simulated (no Docker required)
python -m src.cli research-campaign \
  "Find a momentum strategy for large-cap US equities" \
  --universe SPY QQQ IWM \
  --provider mock --backtest-mode simulated \
  --iterations 10
```

### Other commands

```bash
python -m src.cli env-check
python -m src.cli score-backtest results/execution_result.json --spec-path results/strategy_spec.json
python -m src.cli analyze-backtest results/execution_result.json --spec-path results/strategy_spec.json
```

---

## Example Output

```
Strategy from Edge

Edge:        Buy SPY when the 20-day momentum is positive. Exit when the 20-day momentum turns negative.
Universe:    SPY
Provider:    claude
Run ID:      a4c2f891-3b17-4d1e-8c55-7f9e0d2a1b3c

Candidate:   spy-momentum-20d-v1
Strategy:    spy-20d-momentum-trend
Spec ID:     hyp-a4c2f891

Backtest:    COMPLETED
Sharpe:      0.7841
CAGR:        9.62%
Max DD:      16.4%
Win Rate:    54.3%
Score:       63.5 / 100  [PASS]
Assessment:  ADEQUATE

Saved:       data/research_execution_results/a4c2f891-....json
```

> **Note**: Results above are illustrative. Simulated mode produces deterministic synthetic
> metrics; real LEAN mode computes from historical data. Past performance is not indicative
> of future results and nothing here constitutes investment advice.

---

## Repository Structure

```
strategy-foundry/
├── src/
│   ├── cli.py                          # All CLI commands
│   ├── llm/
│   │   ├── prompt_builder.py           # All LLM prompts + strategy-from-edge preamble
│   │   ├── claude_provider.py          # Anthropic API client
│   │   └── mock_provider.py            # Deterministic offline provider
│   ├── research_pipeline/
│   │   ├── research_execution_service.py   # 4-stage pipeline orchestrator
│   │   ├── research_campaign_runner.py     # Multi-iteration campaign
│   │   └── campaign_prompt_angles.py       # 13 angles + failure learning
│   ├── research_candidate/
│   │   ├── model.py                    # ResearchCandidate + validator
│   │   ├── repair.py                   # Deterministic pre-validation repair
│   │   └── adapter.py                  # ResearchCandidate → StrategySpec
│   ├── scoring/
│   │   └── score_engine.py             # 0–100 composite scorer + benchmark
│   ├── analysis/
│   │   └── analysis_agent.py           # Rule-based AnalysisReport generator
│   ├── backtesting/
│   │   └── lean_engine.py              # LEAN CLI + Docker executor
│   ├── generators/
│   │   └── lean.py                     # C# LEAN algorithm code generator
│   └── universe/
│       └── catalog.py                  # Approved symbols and named baskets
├── tests/                              # 5,500+ tests; zero LLM or network calls
└── data/
    ├── cache/                          # Parquet files (market data)
    ├── research_execution_results/     # Per-run JSON records
    ├── research_campaigns/             # Campaign summary JSON files
    └── research_knowledge/             # Knowledge entry JSON files
```

---

## Testing

Run the suite from the project root. The Docker integration test skips when its LEAN CLI or image is unavailable. The [full engine replay](docs/research-lab.md#full-engine-replay) runs separately.

```bash
.venv/bin/pytest                  # full suite
.venv/bin/ruff check src tests    # linting
```

---

## Design Philosophy

**Modularity over monoliths.** Every pipeline stage is an injected dependency. `ResearchExecutionService` doesn't know whether the backtest runner is LEAN or simulated; `ScoringEngine` doesn't know which LLM generated the strategy. Stages can be swapped, tested, or extended independently.

**Repair over silent failure.** The LLM occasionally generates numeric values that are slightly wrong. These are caught and corrected deterministically before validation, so valid strategies are not discarded due to LLM formatting quirks.

**Deterministic behavior.** The same inputs always produce the same outputs. No random seeds in production code; no nondeterministic retries in tests. Prompt builders are pure functions. Research angles cycle deterministically.

**Reproducibility.** Every pipeline run is persisted as a JSON record with its full input, output, errors, and warnings. Nothing is ephemeral.

**Composability.** The CLI exposes individual pipeline stages (`score-backtest`, `analyze-backtest`, `generate-lean-project`) so users can run partial pipelines or build their own workflows around the pieces.

---

## Limitations

The local lab uses end-of-day fractional fills, modelled costs and a user-supplied universe. Its paired strategy has simplified borrowing and no margin or locate checks. Historical performance is sensitive to survivor selection and the dates chosen.

The following constraints apply to the generated StrategySpec pipeline.

- **Factor types are constrained.** Supported: `momentum`, `return_lookback`, `sma_distance`, `rsi`, `historical_volatility`, `atr`. Options, futures, cross-asset signals, and earnings-based factors are not yet implemented.
- **Long-only, daily rebalancing only.** Short selling and intraday rebalancing are not supported.
- **Universe is curated.** Only symbols in the approved catalog are valid. Arbitrary tickers fail validation.
- **Real backtesting requires local setup.** LEAN backtests require Docker, the `lean` CLI, and locally cached market data. Cloud execution is not integrated.
- **No live trading.** There is no broker integration, order management, or paper trading capability.
- **Walk-forward validation is partial.** OOS date fields exist on every StrategySpec, but the OOS period is not automatically backtested.
- **Simulated metrics are synthetic.** In simulated mode, metrics are rule-based approximations, not real equity curve computations.

---

## Future Roadmap

The following are planned enhancements, not existing features.

### Research & Signals

- **Richer factor library** — volume-weighted momentum, price acceleration, earnings surprise, short interest ratio
- **Additional strategy families** — carry trades, pairs trading, statistical arbitrage, volatility targeting
- **Options strategies** — covered calls, protective puts, delta-neutral overlays
- **Futures and crypto support** — extending the LEAN generator to commodity and digital asset universes
- **Macro signals** — yield curve, credit spreads, economic surprise indices as regime filters
- **Alternative data** — sentiment, flow, satellite, and web scraping signals

### Optimization

- **Bayesian optimization** — GP-based search over factor parameter space rather than discrete angle rotation
- **Evolutionary strategy search** — genetic algorithms operating on the ResearchCandidate schema
- **Monte Carlo robustness testing** — assess parameter sensitivity and regime dependency before promotion
- **Parameter sensitivity analysis** — identify which factor parameters the Sharpe ratio is most sensitive to

### Portfolio Construction

- **Multi-strategy portfolios** — combine validated strategies with correlation-aware allocation
- **Risk budgeting** — allocate by marginal contribution to portfolio volatility
- **Hierarchical risk parity** — cluster strategies by behavior, apply HRP allocation
- **Kelly sizing** — fractional Kelly position sizing when trade-level statistics are available

### Validation

- **Full walk-forward backtesting** — run the strategy on the OOS period and report combined metrics
- **Cross-validation** — k-fold time-series cross-validation for more robust performance estimates
- **Stress testing** — evaluate candidates against historical crisis periods (2008, 2020, 2022)
- **Regime analysis** — decompose performance by bull/bear, high/low volatility, and trend/mean-reversion regimes

### Infrastructure

- **Distributed campaigns** — run iterations in parallel across worker processes or machines
- **Cloud execution** — QuantConnect Cloud or AWS Batch integration for scalable LEAN backtesting
- **Dashboard / UI** — web interface for campaign monitoring, result browsing, and strategy comparison
- **Live paper trading** — connect validated strategies to a broker sandbox for live monitoring
- **Scheduling** — periodic re-validation of promoted strategies as new data arrives

### AI Improvements

- **Multiple LLM providers** — OpenAI, Gemini, and local model support alongside Claude
- **Ensemble generation** — run the same hypothesis through multiple providers and take the best result
- **Self-critique** — have the LLM evaluate its own generated candidate before the pipeline runs
- **Persistent research memory** — maintain a long-term knowledge base across campaigns and sessions
- **Explainable AI reasoning** — surface the LLM's reasoning chain alongside the generated strategy

---
