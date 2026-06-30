# Strategy Foundry

**An autonomous quantitative research platform that repeatedly discovers, validates, and learns from systematic trading strategies using real historical evidence.**

---

## What Problem It Solves

Financial research literature describes hundreds of documented market anomalies, factor premia, and systematic edges. Converting any one of them into a reproducible, testable, evidence-grounded strategy is slow and manual: read the paper, write the rules, code the backtest, interpret the results, iterate.

Strategy Foundry automates that research-to-test cycle. It ingests research material, generates structured strategy hypotheses, compiles those hypotheses into executable strategies, runs historical backtests, scores and analyzes the results, and feeds every finding back into the next generation of ideas — accumulating a searchable knowledge base that makes each subsequent cycle smarter than the last.

---

## Why This Is Not "LLM Writes Trading Code"

Most AI-meets-quant demos have the LLM generate code and run it. Strategy Foundry deliberately does not do that.

| Prompt-to-code approach | Strategy Foundry |
|---|---|
| LLM outputs Python | LLM outputs a structured JSON artifact (hypothesis, ResearchCandidate) |
| Code runs directly | Deterministic validator rejects anything invalid |
| Hard to version or compare | Every artifact is typed, versioned, and persisted |
| One shot, no memory | Every run's outcome is stored as reusable knowledge |
| LLM chooses how to execute | LLM is constrained to what the compiler can actually build |

The LLM is a structured proposal engine. It generates hypotheses and strategy descriptions. Deterministic systems — validators, compilers, a LEAN backtesting engine — decide whether those proposals are coherent, executable, and evidence-supported. Results feed back into future hypotheses via the Research Knowledge Engine.

---

## Architecture

```
Research Corpus (ResearchDocument, ResearchCorpus)
        │
        ▼
AI Hypothesis Generation (AIHypothesisService)
   ← informed by Research Knowledge Engine
        │
        ▼
ResearchCandidate (AlphaModel + PortfolioModel + RiskModel + ExecutionModel)
        │
        ▼
Compiler / Adapters  →  StrategySpec  →  StrategyIR
        │
        ▼
LEAN Code Generator  →  QCAlgorithm Python + config.json
        │
        ▼
Backtest Engine (simulated fast-path or real LEAN/Docker)
        │
        ▼
Scoring Engine  →  Scorecard (Sharpe, CAGR, drawdown, benchmark)
        │
        ▼
Analysis Agent  →  AnalysisReport (strengths, weaknesses, assessment)
        │
        ▼
Mutation Service  →  next-generation ResearchCandidates
        │
        ▼
Optimization Loop (repeated mutation → backtest → score cycles)
        │
        ▼
Knowledge Extractor  →  ResearchKnowledgeEntry (persisted)
        │
        └──────────────────────────────────► informs future Hypothesis Generation
```

---

## Current Capabilities

- **Research Corpus** — structured ingestion of papers, reports, and notes that grounds all AI generation
- **Knowledge-Aware Hypothesis Generation** — AI generates structured hypotheses informed by prior experiment findings
- **ResearchCandidate model** — structured representation with AlphaModel, PortfolioModel, RiskModel, and ExecutionModel
- **Structural and executability validation** — schema checks and static analysis against what the compiler can actually build
- **ExecutionCapabilities contract** — single source of truth for supported strategy types, injected into every AI prompt
- **QuantStrategyDSL compiler** — translates ResearchCandidates through a typed IR into QCAlgorithm Python
- **LEAN code generation** — deterministic Python + config from StrategyIR; real LEAN snake_case API
- **Simulated backtest engine** — fast, reproducible synthetic metrics for development and testing
- **Real LEAN backtesting** — full QuantConnect backtests via Docker when `--backtest-mode real`
- **Scoring engine** — evaluates Sharpe, CAGR, max drawdown, trade count, benchmark outperformance
- **Analysis agent** — structured narrative of results grounded in backtest evidence
- **Mutation service** — generates next-generation ResearchCandidates from analysis reports
- **Optimization loop** — autonomous repeated mutation → backtest → score cycles with persistence
- **Research Knowledge Engine** — deterministic extraction, structured storage, and context-aware retrieval of research findings
- **Pipeline persistence** — every run stored as JSON with full provenance
- **Mock LLM provider** — fully deterministic, no API key needed for all development and testing

---

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest            # ~3,951 tests, no API key or Docker needed
ruff check src tests
```

---

## Example CLI Usage

### Check your environment

```bash
.venv/bin/python -m src.cli env-check
```

### Run the research pipeline (hypothesis → ResearchCandidate → StrategySpec)

```bash
# Mock provider — no API key needed
.venv/bin/python -m src.cli research-pipeline-run \
  --hypothesis "12-month price momentum predicts future outperformance in large-cap US equities" \
  --universe SPY \
  --provider mock

# Claude — requires ANTHROPIC_API_KEY
export ANTHROPIC_API_KEY="sk-ant-..."
.venv/bin/python -m src.cli research-pipeline-run \
  --hypothesis "12-month price momentum predicts future outperformance in large-cap US equities" \
  --universe SPY \
  --provider claude \
  --model claude-sonnet-4-6
```

### Validate a strategy spec

```bash
.venv/bin/python -m src.cli validate-spec examples/specs/spy_momentum_demo.json
```

### Generate a LEAN project from a spec

```bash
.venv/bin/python -m src.cli generate-lean-project examples/specs/spy_momentum_demo.json \
  --output-dir lean-workspace/projects/
```

### Run a full AI experiment (hypothesis → backtest → score → analysis)

```bash
# Simulated backtest, mock AI — no keys or Docker needed
.venv/bin/python -m src.cli run-ai-experiment \
  --corpus-path examples/research/sample_corpus.json \
  --universe SPY \
  --provider mock \
  --backtest-mode simulated \
  --output experiment_result.json

# Real backtest with Claude (requires ANTHROPIC_API_KEY + lean CLI + Docker)
export ANTHROPIC_API_KEY="sk-ant-..."
.venv/bin/python -m src.cli run-ai-experiment \
  --corpus-path examples/research/sample_corpus.json \
  --universe SPY \
  --provider claude \
  --model claude-sonnet-4-6 \
  --backtest-mode real \
  --workspace-dir lean-workspace
```

### Run a batch of AI experiments and inspect diversity

```bash
.venv/bin/python -m src.cli run-ai-batch \
  --corpus-path examples/research/sample_corpus.json \
  --universe SPY \
  --provider mock \
  --backtest-mode simulated \
  --count 3 \
  --output batch_result.json

.venv/bin/python -m src.cli inspect-ai-batch batch_result.json
```

---

## Testing

```
pytest            → 3,951 tests passing (no API key, no Docker, no network)
ruff check src tests  → clean
```

Tests cover every public interface, every validator path, every compiler branch, and every CLI command. The mock provider is deterministic and sufficient for full test coverage. Real Claude and LEAN runs are manual.

---

## Tech Stack

| Layer | Technology |
|---|---|
| AI / LLM | Anthropic Claude API (`claude-sonnet-4-6` default), swappable via `LLMProvider` |
| Backtesting | QuantConnect LEAN (Docker), or fast simulated engine |
| Data | yfinance for OHLCV; local CSV cache |
| Validation | Custom typed validators and `ExecutionCapabilities` contract |
| Persistence | JSON file-per-entity stores (pipeline runs, knowledge entries, optimization state) |
| Language | Python 3.13 |
| Testing | pytest, ruff |

---

## Disclaimer

This is research and educational software. It does not execute live trades, manage real capital, or connect to any brokerage. Backtested results have well-known limitations — they do not predict live performance, can overfit, and do not account for real execution costs and market impact. Nothing produced by this system is financial advice. Use at your own risk.
