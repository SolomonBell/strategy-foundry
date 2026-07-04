# Strategy from Edge — Demo

This example walks through the `strategy-from-edge` workflow end to end.

## What it does

You describe a trading edge in plain English. Strategy Foundry:

1. Wraps your edge in a faithful-implementation directive and sends it to Claude.
2. Claude generates a structured `ResearchCandidate` (alpha model, portfolio model, risk model, execution model).
3. The candidate is repaired (minor numeric fixes), validated (hard constraints enforced), and converted to a `StrategySpec`.
4. `LeanProjectGenerator` emits a complete C# LEAN algorithm project.
5. The project is backtested (simulated or real LEAN via Docker).
6. `ScoringEngine` scores the result on a 0–100 scale against benchmark data.
7. `AnalysisAgent` produces an `AnalysisReport` with executive summary, strengths, weaknesses, and suggestions.
8. Everything is saved as a JSON record in `data/research_execution_results/`.

## Example edge

```
Buy SPY when the 20-day momentum is positive. Exit when the 20-day momentum turns negative.
```

## Commands

### Simulated mode (fast, no Docker required)

```bash
python -m src.cli strategy-from-edge \
  "Buy SPY when the 20-day momentum is positive. Exit when the 20-day momentum turns negative." \
  --universe SPY \
  --provider claude \
  --model claude-haiku-4-5-20251001
```

### Real LEAN mode (requires Docker + lean CLI + locally cached data)

```bash
python -m src.cli strategy-from-edge \
  "Buy SPY when the 20-day momentum is positive. Exit when the 20-day momentum turns negative." \
  --universe SPY \
  --provider claude \
  --model claude-haiku-4-5-20251001 \
  --backtest-mode real \
  --start-date 2015-01-01 \
  --end-date 2023-12-31
```

## Sample output shape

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

## Signal fidelity

The system detects which signal families you named and injects an exclusion constraint
so the LLM cannot add uninvited indicators:

- Edge mentions `momentum` → LLM is told: use exactly 1 momentum factor; do NOT add
  `rsi`, `atr`, `sma_distance`, `historical_volatility`, or `return_lookback`.

## Supported signal families

| Factor type | Description |
|---|---|
| `momentum` | N-day price momentum |
| `return_lookback` | N-day total return |
| `sma_distance` | Distance from N-day SMA |
| `rsi` | Relative strength index |
| `historical_volatility` | Realized N-day volatility |
| `atr` | Average true range |

## Disclaimer

Results are illustrative. Simulated mode produces deterministic synthetic metrics; real
LEAN mode computes from local historical data. Past performance is not indicative of
future results. Nothing here constitutes investment advice.
