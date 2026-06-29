# Strategy Foundry

**Build an autonomous quantitative research system that repeatedly discovers, evaluates, and improves quantitative trading strategies using real historical evidence.**

---

## Mission

Strategy Foundry is an autonomous quantitative research platform that repeatedly discovers, evaluates, and improves quantitative trading strategies using real historical evidence.

It automates the research workflow:

```
Research Corpus
      ↓
AI Hypothesis Generation
      ↓
StrategySpec Generation
      ↓
Structural Validation
      ↓
Executability Validation
      ↓
LEAN Code Generation
      ↓
Historical Backtesting
      ↓
Scoring + Analysis
      ↓
Improvement Planning
      ↓
Mutation
      ↓
Batch Ranking / Diversity Inspection
      ↓
Experiment History
```

---

## What This Project Is

Strategy Foundry is a systematic research platform, not a live trading bot.

The platform takes research material (papers, reports, notes), uses AI to generate falsifiable strategy hypotheses, compiles those hypotheses into complete executable strategies, runs historical backtests against real data, scores the results against defined criteria, and feeds insights back into the next generation of strategy candidates.

Every stage is deterministic and auditable. Experiments are archived with full provenance. Bad results are documented, not discarded. The system is designed to compound research value over time.

> **Research software only.** This platform does not execute live trades, manage real capital, or connect to live brokerage order flows.

---

## Architecture

```
Research Corpus  (ResearchDocument / ResearchCorpus)
      ↓
AI Research Agent  (LLMProvider: Claude or Mock)
      ↓
Hypothesis  (structured claim with rationale and risks)
      ↓
StrategySpec Candidate  (machine-readable strategy description)
      ↓
Structural Validator  (StrategyCandidateValidator)
      ↓
Executability Validator  (StrategyExecutabilityValidator + ExecutionCapabilities)
      ↓
LEAN Generator  (LeanProjectGenerator → main.py + config.json)
      ↓
Historical Backtest  (LEAN / QuantConnect via Docker, or simulated)
      ↓
Scoring + Analysis  (Scorecard, deterministic metrics)
      ↓
Improvement Plan  (AI-generated, grounded in backtest evidence)
      ↓
Mutation / Next Generation  (StrategyMutator)
      ↓
Experiment History  (full lineage, batch ranking, diversity inspection)
```

---

## Why This Exists

Financial research literature is abundant. Thousands of papers describe edges, factors, and systematic approaches. But converting a research idea into a fully testable, reproducible systematic strategy is slow and manual: read the paper, write the rules, code the backtest, interpret the results, iterate.

Strategy Foundry aims to automate that research-to-test cycle. The AI generates hypotheses and strategies; the deterministic pipeline validates, executes, and scores them; the improvement planner closes the loop.

The goal is not to find a single profitable strategy. The goal is to build a machine that can run hundreds of systematic experiments and surface which ideas have empirical support.

---

## Current Capabilities

- **ResearchDocument / ResearchCorpus** — structured ingestion of research material (papers, reports, manual notes) that grounds AI generation
- **LLMProvider interface** — swappable backend with Claude (real AI) and Mock (deterministic, no API key) implementations; no provider-specific logic in business services
- **LLMPromptBuilder** — deterministic prompt construction including the ExecutionCapabilities contract so the AI only generates strategies the generator can execute
- **AI hypothesis generation** — structured hypothesis with rationale, expected edge, and explicit risks
- **AI strategy generation** — StrategySpec JSON produced by the AI, grounded in the research corpus and execution constraints
- **StrategyCandidateValidator** — structural validation: schema, date ordering, required fields, sensible values
- **StrategyExecutabilityValidator** — static analysis against the LEAN generator's actual capabilities; blocks invalid specs before LEAN/Docker is touched
- **ExecutionCapabilities contract** — single source of truth for what the current generator can execute; injected into every AI prompt; versioned
- **StrategySpec model** — complete machine-readable strategy description: universe, signals, entry/exit rules, position sizing, risk controls, dates
- **StrategyIR / StrategyCompiler** — compiles a StrategySpec into an intermediate representation used by generators
- **LEAN code generation** — deterministic QCAlgorithm Python files from StrategyIR; real LEAN API (snake_case)
- **LEAN project generator** — writes `main.py`, `config.json`, and `strategy_ir.json` to disk
- **Yahoo Finance data pipeline** — fetches OHLCV data, stores locally as CSV, checks data availability before backtesting
- **Real LEAN backtesting** — runs full QuantConnect/LEAN backtests via Docker; collects results JSON
- **Simulated backtesting** — fast synthetic backtest for development and testing without Docker
- **Scoring engine** — evaluates BacktestResult against Sharpe, CAGR, drawdown, win rate, and benchmark comparison thresholds
- **Deterministic analysis** — structured narrative analysis of backtest results and scorecard
- **Improvement planner** — AI-generated improvement plan grounded in specific backtest metrics
- **StrategyMutator** — produces next-generation StrategySpec candidates from an improvement plan
- **ExperimentRunner** — orchestrates the full single-experiment pipeline end-to-end
- **Experiment history / lineage** — archives every experiment with full provenance; supports lineage traversal
- **AI batch runner** — runs N independent AI experiments from one corpus, collects all results
- **Batch diversity inspector** — ranks batch results, surfaces strategy diversity, highlights duplicates
- **Simulated vs real backtest modes** — `--backtest-mode simulated` for fast development; `--backtest-mode real` for Docker-based LEAN runs

---

## Current Executable Strategy Language

The LEAN generator currently supports three executable strategy types. Strategies outside this set compile but execute zero trades.

### Supported

| Strategy type | Signal requirement | Entry logic | Exit logic |
|---|---|---|---|
| SMA crossover | Two `sma_<n>` signals | fast SMA > slow SMA | fast SMA < slow SMA |
| Price-vs-SMA regime filter | One `sma_<n>` signal | price > SMA value | price < SMA value |
| Return/momentum lookback | One `return_<n>` or `momentum_<n>` signal | current close > close N bars ago | current close ≤ close N bars ago |

All three are:
- Single-symbol universe only
- Long-only
- Fixed-fraction position sizing via `max_position_pct`
- Event-driven (fires on every daily bar)

### Signal naming rules

Signal names **must** follow these patterns exactly:
- `sma_<integer>` — e.g. `sma_50`, `sma_200`
- `return_<integer>` — e.g. `return_252`
- `momentum_<integer>` — e.g. `momentum_252`

Non-integer suffixes (`momentum_12m`, `return_12m`) and arbitrary names (`zscore_20d`, `ema_50`) produce TODO stubs — no trades execute.

### Intentionally unsupported

The following are blocked by `StrategyExecutabilityValidator` and excluded from AI prompts:

- Cross-sectional ranking (relative momentum across symbols)
- Multi-asset portfolio logic (correlation, relative momentum between assets)
- Volatility targeting / ATR-based position sizing
- RSI, MACD, Bollinger Bands, EMA, ATR, ADX
- Short selling
- Options, futures, crypto
- Stop-loss enforcement at runtime (stored in spec as metadata only)
- Scheduled rebalancing (monthly, weekly, quarterly)
- Custom Python or external data sources

---

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest
ruff check src tests
```

---

## Example Workflows

### A. Validate a spec

```bash
python -m src.cli validate-spec examples/specs/spy_momentum_demo.json
```

### B. Generate a LEAN project from a spec

```bash
python -m src.cli generate-lean-project examples/specs/spy_momentum_demo.json \
  --output-dir lean-workspace/projects/
```

### C. Run a backtest against real LEAN (requires Docker)

```bash
python -m src.cli run-backtest examples/specs/spy_momentum_demo.json \
  --workspace-dir lean-workspace/
```

### D. Run one AI experiment in simulated mode (no API key needed)

```bash
python -m src.cli run-ai-experiment \
  --corpus-path examples/research/sample_corpus.json \
  --universe SPY \
  --provider mock \
  --backtest-mode simulated
```

### E. Run one AI experiment with Claude and real LEAN backtesting

```bash
export ANTHROPIC_API_KEY="sk-ant-..."

python -m src.cli run-ai-experiment \
  --corpus-path examples/research/sample_corpus.json \
  --universe SPY \
  --provider claude \
  --model claude-sonnet-4-6 \
  --backtest-mode real \
  --workspace-dir lean-workspace \
  --output ai_real_result.json \
  --output-spec ai_generated_strategy.json
```

### F. Run an AI batch (N independent experiments)

```bash
export ANTHROPIC_API_KEY="sk-ant-..."

python -m src.cli run-ai-batch \
  --corpus-path examples/research/sample_corpus.json \
  --universe SPY \
  --provider claude \
  --model claude-sonnet-4-6 \
  --backtest-mode real \
  --workspace-dir lean-workspace \
  --count 3 \
  --output batch_real_result.json
```

### G. Inspect a batch result

```bash
python -m src.cli inspect-ai-batch batch_real_result.json
```

### H. Check environment

```bash
python -m src.cli env-check
```

---

## Environment and API Keys

- `ANTHROPIC_API_KEY` — required only when using `--provider claude`. Not needed for `--provider mock`.
- Never commit API keys to version control.
- The mock provider runs deterministically without any external calls and is sufficient for all development and testing.
- Tests never make live Claude or LEAN calls.

---

## Testing Philosophy

- **Deterministic by default** — all tests use the mock provider and simulated backtest engine; no network calls, no Docker, no API keys required
- **High coverage** — every public interface, every validator path, every generator branch, and every CLI command has test coverage
- **No mocking the generator** — integration tests use real IR → code → parse paths; the LEAN code is validated as syntactically correct Python via `ast.parse`
- **Real Claude / real LEAN runs are manual** — run with `--provider claude --backtest-mode real` by hand; these are not part of the automated test suite
- **Unit tests use fake providers** — `LLMProvider` is an interface; tests inject deterministic fake implementations

---

## Current Limitations

- **Not a live trading system.** Generated code requires the LEAN/QuantConnect Docker environment to run and has no connection to any brokerage.
- **Narrow strategy language.** The current generator supports three strategy types. All other ideas produce TODO stubs.
- **Research artifacts only.** All backtest results are research outputs, not investment advice and not evidence of live tradability.
- **Backtests can overfit.** In-sample results are not predictive. Always validate out-of-sample and account for look-ahead bias.
- **Transaction cost assumptions.** The LEAN default commission and slippage models may not reflect real execution costs.
- **Single-symbol only.** Multi-symbol logic is partially scaffolded but cross-asset strategies are not supported.
- **Stop-loss is metadata only.** Stop-loss values stored in specs appear as comments in generated code; runtime enforcement is not implemented.

---

## Roadmap

Near term:
- Walk-forward validation for all backtest types
- Benchmark comparison integrated into every AI run result
- Strategy lineage tracking across AI batch runs
- Richer indicator support: RSI, ATR, Bollinger Bands, EMA

Medium term:
- Multi-asset and cross-sectional strategies
- Volatility targeting and risk overlays
- Real strategy family evolution across batches (parent-child lineage)
- Result clustering and failure-mode analysis

Longer term:
- Overnight autonomous research loop (scheduled, unattended)
- Dashboard and report generation
- Walk-forward optimization
- Out-of-sample regime detection

---

## Disclaimer

This is research software only. It is not financial advice, not a live trading system, and not a guarantee of future returns. Backtested results have well-known limitations and do not predict live performance. Use at your own risk.
