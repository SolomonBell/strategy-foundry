# Strategy Foundry — Architecture

## Core Design Philosophy

Strategy Foundry separates three responsibilities that other AI-quant tools conflate:

1. **The LLM proposes.** It generates structured research artifacts (hypotheses, strategy descriptions) grounded in research context. It does not produce executable code.
2. **Deterministic systems validate and compile.** Validators check structural correctness. Compilers translate typed intermediate representations into LEAN Python. No LLM output runs untouched.
3. **Deterministic systems execute and score.** Backtesting, scoring, and analysis are reproducible. The same spec always produces the same code and the same backtest result.
4. **Results become reusable knowledge.** Every experiment's outcome is extracted into a structured `ResearchKnowledgeEntry` and persisted. Future hypothesis generation is informed by this accumulated knowledge.

This architecture means every failure is documented, every success is reproducible, and the system compounds research value over time.

---

## Full Pipeline Diagram

```
┌─────────────────────────────────────────────────────────────┐
│                    RESEARCH INPUT                           │
│                                                             │
│  ResearchDocument  ──┐                                      │
│  ResearchDocument  ──┼──► ResearchCorpus                    │
│  ResearchDocument  ──┘                                      │
└───────────────────────────────────────────────────────────┬─┘
                                                            │
                        ┌───────────────────────────────────▼─┐
                        │         KNOWLEDGE RETRIEVAL         │
                        │  ResearchKnowledgeContext           │
                        │  .build_context(corpus)             │
                        │   → list[ResearchKnowledgeEntry]    │
                        └───────────────────────────────────┬─┘
                                                            │
┌───────────────────────────────────────────────────────────▼─┐
│                  HYPOTHESIS GENERATION                      │
│                                                             │
│  AIHypothesisService.generate_hypothesis(                   │
│      corpus, universe, constraints,                         │
│      prior_failures, knowledge_context                      │
│  )                                                          │
│                                                             │
│  LLMPromptBuilder.build_hypothesis_request(inp)             │
│    system: role + schema + Previous Research Findings       │
│    user:   research_context (corpus + knowledge section)    │
│                                                             │
│  LLMProvider.complete(request)                              │
│    returns structured JSON: hypothesis + rationale          │
└───────────────────────────────────────────────────────────┬─┘
                                                            │
┌───────────────────────────────────────────────────────────▼─┐
│               RESEARCH CANDIDATE GENERATION                 │
│                                                             │
│  AIResearchCandidateGenerationService                       │
│    LLM generates ResearchCandidate JSON                     │
│                                                             │
│  ResearchCandidate:                                         │
│    id, name, description, status, tags, notes              │
│    hypothesis (ResearchHypothesis)                          │
│    alpha_model (AlphaModel)                                 │
│    portfolio_model (PortfolioModel)                         │
│    risk_model (RiskModel)                                   │
│    execution_model (ExecutionModel)                         │
└───────────────────────────────────────────────────────────┬─┘
                                                            │
┌───────────────────────────────────────────────────────────▼─┐
│                    VALIDATION LAYER                         │
│                                                             │
│  StrategyCandidateValidator                                 │
│    schema check, required fields, date ordering             │
│                                                             │
│  StrategyExecutabilityValidator                             │
│    static analysis: does the spec use only supported        │
│    signals, factors, and strategy families?                 │
│    ExecutionCapabilities: single source of truth,           │
│    injected into every AI prompt                            │
└───────────────────────────────────────────────────────────┬─┘
                                                            │
┌───────────────────────────────────────────────────────────▼─┐
│                 COMPILER / ADAPTERS                         │
│                                                             │
│  QuantStrategyDSL adapter                                   │
│    ResearchCandidate → QuantStrategyDSL                     │
│                                                             │
│  StrategyIR compiler                                        │
│    QuantStrategyDSL → StrategyIR (typed IR)                 │
│                                                             │
│  StrategySpec model                                         │
│    complete machine-readable strategy description           │
└───────────────────────────────────────────────────────────┬─┘
                                                            │
┌───────────────────────────────────────────────────────────▼─┐
│                   LEAN CODE GENERATION                      │
│                                                             │
│  LeanProjectGenerator                                       │
│    deterministic QCAlgorithm Python from StrategyIR         │
│    writes main.py + config.json + strategy_ir.json          │
│    real LEAN snake_case API (not training-data-style code)  │
└───────────────────────────────────────────────────────────┬─┘
                                                            │
┌───────────────────────────────────────────────────────────▼─┐
│                     BACKTEST ENGINE                         │
│                                                             │
│  SimulatedBacktestRunner (fast, no Docker)                  │
│    synthetic OHLCV metrics, deterministic                   │
│                                                             │
│  LeanBacktestRunner (real, Docker required)                 │
│    LEAN CLI + QuantConnect Docker container                 │
│    real historical OHLCV data from Yahoo Finance            │
│                                                             │
│  BacktestExecutionResult: metrics dict                      │
│    sharpe_ratio, cagr_pct, max_drawdown_pct,                │
│    total_trades, win_rate, ...                              │
└───────────────────────────────────────────────────────────┬─┘
                                                            │
┌───────────────────────────────────────────────────────────▼─┐
│                     SCORING ENGINE                          │
│                                                             │
│  ScoringEngine.score(backtest_result)                       │
│    evaluates Sharpe, CAGR, drawdown, trade count            │
│    benchmark comparison (optional)                          │
│                                                             │
│  ScoringResult: score (0-100), passed (bool),               │
│    failure_reasons, outperformed_benchmark                  │
└───────────────────────────────────────────────────────────┬─┘
                                                            │
┌───────────────────────────────────────────────────────────▼─┐
│                    ANALYSIS AGENT                           │
│                                                             │
│  AnalysisAgent.analyze(backtest_result, score_result)       │
│    deterministic structured analysis                        │
│                                                             │
│  AnalysisReport: overall_assessment, confidence_score,      │
│    strengths, weaknesses, strategy_name                     │
└───────────────────────────────────────────────────────────┬─┘
                                                            │
┌───────────────────────────────────────────────────────────▼─┐
│               MUTATION / NEXT GENERATION                    │
│                                                             │
│  ResearchCandidateMutationService                           │
│    produces mutated ResearchCandidates from                 │
│    analysis report + scoring result                         │
│    varies: lookback windows, thresholds, signal type        │
└───────────────────────────────────────────────────────────┬─┘
                                                            │
┌───────────────────────────────────────────────────────────▼─┐
│                   OPTIMIZATION LOOP                         │
│                                                             │
│  ResearchOptimizationLoop                                   │
│    runs N generations of mutation → backtest → score        │
│    persists all intermediate results                        │
│    ResearchOptimizationStore: one JSON per loop run         │
└───────────────────────────────────────────────────────────┬─┘
                                                            │
┌───────────────────────────────────────────────────────────▼─┐
│              KNOWLEDGE EXTRACTION AND REUSE                 │
│                                                             │
│  ResearchKnowledgeExtractor.extract(execution_result)       │
│    deterministic — no LLM, no network                       │
│    title: derived from strategy name + assessment           │
│    summary: structured factual sentences from results       │
│    confidence: from analysis.confidence_score or trades     │
│    tags: sorted set from factor_types, Sharpe bucket,       │
│      drawdown level, assessment, passed/failed              │
│                                                             │
│  ResearchKnowledgeStore                                     │
│    one JSON file per entry, sorted by created_at            │
│                                                             │
│  ResearchKnowledgeContext.build_context(corpus)             │
│    selects newest N entries for hypothesis injection        │
│    corpus param reserved for future semantic search         │
│                                                             │
└─────────────────────────────────────────────────────────────┘
                            │
                            └──────► informs next Hypothesis Generation cycle
```

---

## Key Subsystems

### 1. Research Corpus

**Files:** `src/research/document.py`

`ResearchDocument` is a typed container for one piece of research: a paper, report, market commentary, or manual note. Fields: `id`, `title`, `document_type` (enum), `source`, `content`, `published_at`, `symbols`, `authors`, `metadata`.

`ResearchCorpus` is an ordered collection of documents. It is serializable to/from JSON and passed into the hypothesis generation service.

The corpus grounds all AI generation. The LLM never sees raw prompts — it sees structured excerpts from real research material.

### 2. Research Knowledge Engine

**Files:** `src/research_knowledge/`

Four components:

| Class | Role |
|---|---|
| `ResearchKnowledgeEntry` | Typed data model: title, summary, hypothesis, evidence, confidence, tags |
| `ResearchKnowledgeStore` | JSON persistence: one file per entry, sorted retrieval |
| `ResearchKnowledgeExtractor` | Deterministic extraction from `ResearchExecutionResult` — no LLM |
| `ResearchKnowledgeContext` | Selects relevant entries for injection into hypothesis prompts |

Extraction is fully deterministic. The same `ResearchExecutionResult` always produces the same `ResearchKnowledgeEntry`. No LLM is involved in knowledge extraction.

### 3. Hypothesis Generation

**Files:** `src/llm/ai_hypothesis_service.py`, `src/llm/prompt_builder.py`

`AIHypothesisService` takes a `ResearchCorpus`, optionally a `ResearchKnowledgeContext`, and returns a structured `HypothesisPromptOutput` (hypothesis, rationale, expected_edge, risks).

When a `ResearchKnowledgeContext` is provided, prior research findings are formatted as a `## Previous Research Findings` section appended to the research_context. The system prompt instructs the LLM to build on successful strategies and avoid repeating failed ones.

The prompt builder produces deterministic two-message requests (system + user). No vendor SDK logic appears here.

### 4. ResearchCandidate

**Files:** `src/research_candidate/`, `src/llm/ai_research_candidate_service.py`

A `ResearchCandidate` is the LLM's output for a strategy proposal. It contains five sub-models:

- **ResearchHypothesis** — the testable claim
- **AlphaModel** — factor type (`momentum`, `return_lookback`, `sma_distance`), lookback, weight, direction, entry/exit thresholds
- **PortfolioModel** — selection method, weighting, max positions, rebalance frequency
- **RiskModel** — constraints (max drawdown, volatility target), no margin, no shorting
- **ExecutionModel** — execution style, daily frequency, transaction cost model

### 5. Compiler and Adapters

**Files:** `src/compiler/`, `src/strategy/`

The compiler translates a `ResearchCandidate` through two typed intermediate representations before generating any code:

```
ResearchCandidate  →  QuantStrategyDSL  →  StrategyIR  →  QCAlgorithm Python
```

Each step is deterministic and testable independently. The `StrategyIR` layer normalises heterogeneous strategy types into a uniform signal-based representation.

The `ExecutionCapabilities` object defines what the current generator can execute. It is injected into AI prompts (so the LLM doesn't generate unsupported strategies) and used by the `StrategyExecutabilityValidator` (which rejects specs that would produce zero-trade strategies).

### 6. Supported Strategy Types (v1)

| Type | Signal | Entry | Exit |
|---|---|---|---|
| SMA crossover | Two `sma_<n>` signals | fast > slow | fast < slow |
| Price-vs-SMA regime | One `sma_<n>` signal | price > SMA | price < SMA |
| Return / momentum | One `return_<n>` or `momentum_<n>` | close > close N bars ago | close ≤ close N bars ago |

All are: single-symbol, long-only, fixed-fraction position sizing, daily event-driven.

Unsupported and blocked: cross-sectional ranking, multi-asset correlation, volatility targeting, RSI/MACD/Bollinger/EMA, short selling, scheduled rebalancing, custom data.

### 7. LEAN Execution

**Files:** `src/backtesting/`

Two execution modes share a common interface:

- **Simulated** — fast, no Docker, deterministic synthetic metrics. Used in all tests.
- **Real** — full LEAN CLI + QuantConnect Docker container. Requires `lean` CLI on PATH and Docker running.

The `LeanProjectGenerator` writes three files to disk: `main.py` (the QCAlgorithm), `config.json`, and `strategy_ir.json`. These are then passed to the LEAN runner.

### 8. Scoring

**Files:** `src/scoring/`

`ScoringEngine` applies a defined scorecard against `BacktestExecutionResult`. Metrics evaluated: Sharpe ratio, CAGR, max drawdown, total trades, benchmark outperformance. Returns a `ScoringResult` with a 0–100 score, pass/fail flag, and failure reasons.

### 9. Analysis

**Files:** `src/analysis/`

`AnalysisAgent` produces a deterministic `AnalysisReport` from a backtest result and scoring result. The report includes: `overall_assessment` (excellent/acceptable/marginal/unacceptable), `confidence_score`, `strategy_name`, `strengths`, `weaknesses`.

### 10. Mutation

**Files:** `src/research_pipeline/research_candidate_mutation_service.py`

`ResearchCandidateMutationService` generates next-generation `ResearchCandidate` objects from an existing candidate and an `AnalysisReport`. Mutations vary lookback windows, thresholds, and signal types to explore nearby regions of strategy space.

### 11. Optimization Loop

**Files:** `src/research_pipeline/research_optimization_loop.py`, `src/research_pipeline/research_optimization_store.py`

`ResearchOptimizationLoop` runs N generations of the mutation → backtest → score cycle autonomously. Every intermediate result is persisted via `ResearchOptimizationStore` (one JSON file per loop run). The loop tracks the best result across all generations.

### 12. Persistence Model

All stores follow an identical JSON file-per-entity pattern:

```
data/research_pipeline_runs/
  {run-id}.json        ←  ResearchPipelineRun

data/knowledge/
  {entry-id}.json      ←  ResearchKnowledgeEntry

generated/optimization/
  {loop-id}.json       ←  ResearchOptimizationLoopResult
```

Files are written atomically. Stores sort by `created_at`. Corrupt or unrecognised JSON files are skipped silently on load.

---

## LLM Provider Interface

```
LLMProvider  (abstract)
  ├── ClaudeProvider   — real Anthropic API calls
  └── MockLLMProvider  — deterministic canned responses keyed on prompt_type metadata
```

The mock provider returns the same JSON regardless of prompt content, keyed on `request.metadata["prompt_type"]`. This makes all tests reproducible without any API key or network access.

---

## What Each Boundary Enforces

```
Research Corpus
    constraint: documents must have non-empty content

Hypothesis Generation
    constraint: output must parse as valid HypothesisPromptOutput JSON

ResearchCandidate Generation
    constraint: output must parse as valid ResearchCandidate JSON

Structural Validation
    rejects: missing required fields, bad date ordering, out-of-range values

Executability Validation
    rejects: unsupported factor_types, unsupported signal names, unimplemented features

Compiler
    rejects: any spec that cannot produce a non-trivial StrategyIR

LEAN Code Generation
    produces: syntactically valid Python, validated with ast.parse in tests

Backtest
    produces: BacktestExecutionResult with metrics dict

Scoring + Analysis
    produces: ScoringResult + AnalysisReport (both deterministic)

Knowledge Extraction
    produces: ResearchKnowledgeEntry (deterministic, no LLM)
```

---

## Design Decisions and Intentional Constraints

**LLM output is never executed directly.** The LLM produces JSON conforming to documented schemas. Validators reject non-conforming output before any compilation or execution.

**No embeddings or vector search in knowledge retrieval.** The current `ResearchKnowledgeContext` uses recency ordering. The corpus parameter is reserved for future semantic filtering. This keeps the knowledge layer dependency-free and testable without external services.

**Single-symbol universe only (v1).** Cross-asset logic requires portfolio construction beyond what the current LEAN generator supports. The constraint is explicit in `ExecutionCapabilities` and enforced by the executability validator.

**All tests are offline.** No test makes a real network call. The mock provider, simulated backtest engine, and `tmp_path` fixtures make the full test suite runnable without any external dependencies.
