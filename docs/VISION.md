# Strategy Foundry — Vision

## 1. Mission

Build an autonomous quantitative research system that repeatedly discovers, evaluates, and improves quantitative trading strategies using real historical evidence.

---

## 2. North Star

Strategy Foundry is not a prompt-to-strategy tool, an AI trading bot, or a backtesting wrapper.

It is an autonomous quantitative research platform. The distinction matters: one-off strategy generation produces a single artifact and stops. A research platform learns from every experiment, accumulates reusable knowledge, and uses that knowledge to generate better candidates in the next cycle.

The north star is a system that compounds its own research. Each backtest adds evidence. Each failure narrows the hypothesis space. Each success seeds the next mutation. Over many cycles the system builds a structured understanding of what works, why, and under what conditions — the same way a quantitative research team does, but without requiring a human to initiate every step.

---

## 3. What Strategy Foundry Should Do

The full research loop, end to end:

1. **Read research** — ingest academic papers, market commentary, and prior experiment records.
2. **Extract hypotheses** — identify testable claims about market behaviour and alpha sources.
3. **Express hypotheses as structured quant objects** — translate prose hypotheses into machine-readable DSL representations, not free-form text.
4. **Generate factor models** — operationalise hypotheses as quantitative signals with defined lookbacks, directions, and weights.
5. **Construct portfolios** — combine factors into strategies with explicit entry and exit rules.
6. **Apply risk constraints** — enforce position sizing, stop-loss, and drawdown limits before any backtest runs.
7. **Compile to execution engines** — translate validated strategy specs into deterministic executable code.
8. **Run historical backtests** — execute strategies against real historical data and collect results.
9. **Score strategies** — evaluate results against defined performance criteria and benchmarks.
10. **Analyze failures** — identify why a strategy underperformed: bad signal, bad timing, bad sizing, or bad market regime.
11. **Mutate promising candidates** — propose variations on strategies that show partial evidence of edge.
12. **Repeat** — feed results back into the research knowledge base and generate the next round of hypotheses.

---

## 4. Core Principles

**Research before implementation.**
Every strategy must be grounded in a testable hypothesis derived from research. Code is not generated speculatively.

**Evidence over intuition.**
Strategies are evaluated against historical data. Claims about performance are verified, not assumed.

**Structured representations over free-form text.**
Hypotheses, factor models, portfolios, risk models, and execution specs are encoded as versioned, machine-readable objects — not prose. Structured representations enable deterministic validation, mutation, and comparison.

**Deterministic validation and execution.**
Validation, compilation, and backtesting are fully deterministic. The same spec always produces the same code and the same backtest result. Non-determinism is confined to LLM generation, which always feeds into a deterministic verification stage.

**LLMs propose; deterministic systems verify.**
The LLM is a proposal engine. It reads, synthesises, and generates. It does not execute, validate, or decide. Every LLM output passes through a structured validation pipeline before any downstream system acts on it.

**Separate alpha, portfolio construction, risk, and execution.**
Each layer is independently modelled and validated. Mixing concerns produces strategies that are difficult to diagnose and improve. Separation enables targeted mutation: change the signal without changing the risk model; change the portfolio construction without changing the alpha source.

**Continuous experimentation and evolution.**
No single strategy is the goal. The goal is a research process that evolves better strategies over time, informed by accumulated evidence about what has and has not worked.

---

## 5. Target Architecture

```
Research Sources
       ↓
Research Knowledge Base
       ↓
Hypothesis Generator
       ↓
Alpha / Factor Model
       ↓
Portfolio Construction
       ↓
Risk Model
       ↓
Execution Model
       ↓
Backtest Engine
       ↓
Scoring + Analysis
       ↓
Mutation + Selection
       ↓
Research Memory
```

Each layer is a structured contract. Data flows downward through validation gates. Results flow back up through the research memory, informing the next hypothesis generation cycle.

---

## 6. What the LLM Should and Should Not Do

### Should

- Read and synthesize research documents to identify testable hypotheses.
- Propose hypotheses grounded in the research corpus.
- Suggest factor combinations and parameter ranges for structured DSL objects.
- Explain backtest results and identify plausible failure modes.
- Propose mutations on strategies that show partial evidence of edge.

### Should Not

- Bypass structural or executability validation.
- Directly generate trading decisions or manage capital.
- Invent executable features that the current compiler and execution engine do not support.
- Be trusted without independent backtesting on real historical data.

The LLM is a generator and interpreter, not an authority. Backtesting is the authority.

---

## 7. Near-Term Roadmap

The following capabilities are the next concrete steps toward the target architecture, in rough priority order:

- **QuantStrategyDSL expansion** — support multi-factor strategies, cross-asset universes, and non-daily rebalancing frequencies.
- **Factor library** — a curated set of validated, reusable factor definitions that the system can compose rather than rediscover.
- **Portfolio construction model** — explicit mean-variance, equal-weight, and risk-parity allocation methods encoded as structured objects.
- **Risk model** — position-level and portfolio-level risk constraints enforced before compilation, not as comments in generated code.
- **Execution model** — a structured representation of how a strategy should interact with a live or simulated broker, separate from the alpha signal.
- **Capability-aware mutation** — LLM-proposed mutations that are constrained to the current compiler's supported feature set, eliminating the class of failures where generated code compiles but executes zero trades.
- **Batch real backtesting** — running multiple strategy candidates through the full LEAN/Docker pipeline in parallel, not sequentially.
- **Research memory** — a persistent, queryable store of experiment results, failure analyses, and validated hypotheses that informs future generation cycles.
- **Autonomous overnight research loop** — a supervised, rate-limited loop that runs experiments without per-cycle human intervention and surfaces a summary report on completion.

---

## 8. Definition of Success

Strategy Foundry succeeds when:

- The system can run many experiments per cycle with minimal manual intervention.
- The system can compare strategy candidates to benchmarks and to each other using consistent, reproducible metrics.
- The system can identify what worked and what failed in a given experiment, and articulate a plausible reason grounded in the strategy design.
- The system can evolve better candidates over time by building on successful experiments and avoiding repeated failures.
- The system produces durable research evidence — structured results, failure analyses, and validated hypotheses — not just executable code.

Strategy Foundry does not promise alpha. It promises a rigorous, repeatable process for searching for it.
