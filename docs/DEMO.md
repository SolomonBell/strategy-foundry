# Strategy Foundry — Demo Guide

A walkthrough of the system for development, testing, and interview demonstrations.

---

## Prerequisites

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

For real LEAN backtests (not required for the demo): Docker + `lean` CLI on PATH.

For Claude runs: `export ANTHROPIC_API_KEY="sk-ant-..."`.

The full demo below works without any API key or Docker.

---

## 1. Run the Test Suite

```bash
.venv/bin/python -m pytest
```

Expected output:

```
3951 passed, 1 skipped in ~20s
```

All tests use the mock LLM provider and simulated backtest engine. No network calls, no Docker, no API key.

```bash
.venv/bin/python -m ruff check src tests
# → All checks passed!
```

---

## 2. Check Your Environment

```bash
.venv/bin/python -m src.cli env-check
```

Reports which components are available: Python version, LEAN CLI, Docker, ANTHROPIC_API_KEY, data directory state.

---

## 3. Validate a Strategy Spec

Strategy Foundry enforces a typed contract for every strategy. The validator catches structural errors before anything is compiled or run.

```bash
.venv/bin/python -m src.cli validate-spec examples/specs/spy_momentum_demo.json
```

Expected output:

```
Validation Result
-----------------
Status:  VALID
Spec:    examples/specs/spy_momentum_demo.json
Name:    spy-momentum-demo
```

Try modifying the spec to break a constraint (e.g. `"max_position_pct": 1.5`) and re-run — the validator will report the specific error.

---

## 4. Generate a LEAN Project from a Spec

```bash
.venv/bin/python -m src.cli generate-lean-project examples/specs/spy_momentum_demo.json \
  --output-dir lean-workspace/projects/
```

This writes three files:
- `lean-workspace/projects/spy-momentum-demo/main.py` — the QCAlgorithm
- `lean-workspace/projects/spy-momentum-demo/config.json` — LEAN configuration
- `lean-workspace/projects/spy-momentum-demo/strategy_ir.json` — typed intermediate representation

Open `main.py` to see the generated QuantConnect algorithm. It uses the real LEAN snake_case API (`self.add_equity()`, `self.schedule.on()`) — not demo-ware or pseudocode.

---

## 5. Run the Research Pipeline (Hypothesis → ResearchCandidate → StrategySpec)

This is the core AI research loop. Given a hypothesis, it generates a structured `ResearchCandidate` and compiles it into a `StrategySpec`.

```bash
.venv/bin/python -m src.cli research-pipeline-run \
  --hypothesis "12-month price momentum predicts future outperformance in large-cap US equities" \
  --universe SPY \
  --provider mock
```

Expected output:

```
Research Pipeline Run

Provider:    mock
Run ID:      a3b4c5d6-...
Status:      SUCCESS
Store:       data/research_pipeline_runs/a3b4c5d6-....json
```

The run record is persisted to `data/research_pipeline_runs/`. Inspect it:

```bash
cat data/research_pipeline_runs/$(ls -t data/research_pipeline_runs/ | head -1)
```

The JSON contains the full provenance: input hypothesis, generated `ResearchCandidate`, compiled `StrategySpec`, errors, warnings, and timestamps.

**With a real hypothesis and Claude:**

```bash
export ANTHROPIC_API_KEY="sk-ant-..."
.venv/bin/python -m src.cli research-pipeline-run \
  --hypothesis "200-day SMA regime filter improves risk-adjusted returns for momentum strategies" \
  --universe SPY \
  --provider claude \
  --model claude-sonnet-4-6 \
  --metadata experiment=demo version=1
```

---

## 6. Run a Full AI Experiment (Hypothesis → Backtest → Score → Analysis)

`run-ai-experiment` is the end-to-end pipeline. It takes a research corpus, generates a hypothesis and strategy, runs a backtest, scores and analyzes the result.

```bash
.venv/bin/python -m src.cli run-ai-experiment \
  --corpus-path examples/research/sample_corpus.json \
  --universe SPY \
  --provider mock \
  --backtest-mode simulated \
  --output experiment_result.json
```

The corpus (`examples/research/sample_corpus.json`) contains two documents:
- A momentum academic paper (12-month lookback, cross-sectional)
- An internal report on regime filtering with a 200-day SMA

Expected output:

```
AI Experiment Run

Provider:     mock
Backtest:     simulated
Status:       SUCCESS
Score:        72.0 / 100
Passed:       Yes
Assessment:   acceptable
Strategy:     momentum-252-v1
...
```

Inspect the full result:

```bash
cat experiment_result.json | python3 -c "
import json, sys
r = json.load(sys.stdin)
# navigate to scoring result
exec_result = r.get('execution_result', {})
print('Score:', exec_result.get('score_result', {}).get('score'))
print('Passed:', exec_result.get('score_result', {}).get('passed'))
print('Assessment:', exec_result.get('analysis_report', {}).get('overall_assessment'))
"
```

---

## 7. Run a Batch of Experiments

Run N experiments from the same corpus and compare results:

```bash
.venv/bin/python -m src.cli run-ai-batch \
  --corpus-path examples/research/sample_corpus.json \
  --universe SPY \
  --provider mock \
  --backtest-mode simulated \
  --count 3 \
  --output batch_result.json
```

Expected output:

```
AI Batch Run

Provider:    mock
Count:       3
Valid:       3
Invalid:     0
Best Score:  72.0 / 100
Best Strategy: momentum-252-v1  (id=...)
```

---

## 8. Inspect Batch Diversity

```bash
.venv/bin/python -m src.cli inspect-ai-batch batch_result.json
```

Example output:

```
AI Batch Inspection
==================================================================================

 Idx    Score  Valid  Name                       Universe     Hypothesis
----  -------  -----  -------------------------  -----------  ------------------
   0     72.0    YES  momentum-252-v1            SPY          12-month price m...
   1     72.0    YES  momentum-252-v1            SPY          12-month price m...
   2     72.0    YES  momentum-252-v1            SPY          12-month price m...

Diversity Analysis
----------------------------------------
Total runs:              3
Valid:                   3
Invalid:                 0

Unique strategy names:   1
  Duplicates: momentum-252-v1
Unique hypotheses:       1
  Duplicates detected (1)
...

Diversity Assessment
----------------------------------------
LOW

Reasoning:
  - All strategies have the same name
  - All hypotheses are identical
```

The mock provider returns deterministic canned responses, so diversity is low in mock mode. With the Claude provider and a richer corpus, diversity increases significantly.

---

## 9. Persisted Run Storage

All pipeline runs are stored in `data/research_pipeline_runs/` as individual JSON files:

```
data/research_pipeline_runs/
  a3b4c5d6-e7f8-....json
  b4c5d6e7-f8a9-....json
  ...
```

Each file contains the full provenance: input, all intermediate outputs, errors, warnings, timestamps.

The files are tracked in `.gitignore` (`data/research_pipeline_runs/*.json`) — they are local artifacts, not version-controlled.

---

## 10. Compile a Spec Manually

```bash
.venv/bin/python -m src.cli compile-spec examples/specs/spy_momentum_demo.json
```

Prints the `StrategyIR` — the typed intermediate representation used by the code generator.

---

## 11. Score a Backtest Result

```bash
.venv/bin/python -m src.cli score-backtest \
  --spec examples/specs/spy_momentum_demo.json \
  --backtest-mode simulated
```

Runs a simulated backtest then applies the scoring engine. Prints the scorecard.

---

## Explaining the Demo in an Interview

**What the demo shows:**
- An AI generates structured strategy descriptions from research text
- A deterministic compiler validates and translates those descriptions into real backtesting code
- A backtesting engine runs historical simulations
- Every result is scored, analyzed, and stored as reusable research knowledge
- Future hypothesis generation is informed by accumulated findings

**What makes it non-trivial:**
- The LLM is constrained to produce structured JSON conforming to typed schemas — not free-form Python
- Validators enforce structural correctness and executability before any code runs
- The knowledge engine closes the research loop: findings from experiment N inform experiment N+1
- 3,951 tests cover every validator path, every compiler branch, and every service boundary

**Honest limitations:**
- Mock provider is deterministic (same output every run) — real variation requires the Claude provider
- Simulated backtest uses synthetic metrics — real validation requires LEAN + Docker
- The strategy language supports three families in v1 — cross-sectional, multi-asset, and volatility-targeted strategies are planned
- Backtested results are not evidence of live tradability

---

## Planned Demo Improvements

The following workflow improvements would be valuable for demos but are not yet implemented:

- **`knowledge-extract` CLI command** — extract knowledge from a persisted run by ID, without re-running the full pipeline
- **`knowledge-list` CLI command** — list stored knowledge entries with titles, confidence scores, and tags
- **`research-loop` CLI command** — run the full knowledge → hypothesis → backtest → extract cycle N times from a single command
- **Live output streaming** — show each pipeline stage completing in real-time rather than a final summary

These are listed under planned work. The underlying services (`ResearchKnowledgeExtractor`, `ResearchKnowledgeStore`, `ResearchOptimizationLoop`) are fully implemented and tested — they just lack CLI wrappers.

---

## Common Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `ModuleNotFoundError: No module named src` | Running from wrong directory | Run from the repo root: `cd foundry-script && .venv/bin/python -m src.cli ...` |
| `Error: ANTHROPIC_API_KEY not set` | Claude provider selected without key | Use `--provider mock` or set the env var |
| `Error: Docker not available` | Real backtest selected without Docker | Use `--backtest-mode simulated` |
| `Status: FAILED` on pipeline run | Mock candidate failed validation | This is expected occasionally with the mock provider — the real provider produces more varied and valid candidates |
