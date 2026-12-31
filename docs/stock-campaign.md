# Can adaptive rules beat SPY after costs?

In a frozen sample of 250 stocks, no adaptive strategy showed statistically significant excess log returns at the 5% level. Results are exploratory. The universe uses current constituents with complete histories and may overstate historical performance.

## Forward tests

The 18 non-overlapping windows cover July 6, 2017 through July 15, 2026. Each row uses a rule picked on the preceding 504 trading sessions. The benchmark is SPY on the same within-window dates. Annualized return uses 252 sessions. Drawdown is the largest loss from a prior peak. The last column counts windows where the selected rule allowed just one stock.

| Base costs | Annualized return | Sharpe | Drawdown | Raw p | One-stock windows |
| --- | ---: | ---: | ---: | ---: | ---: |
| Momentum | 20.92% | 0.64 | 70.02% | 0.3830 | 12 / 18 |
| Reversal | 23.04% | 0.66 | 80.72% | 0.3475 | 10 / 18 |
| Mean reversion | 13.37% | 0.57 | 57.43% | 0.6005 | 6 / 18 |
| Momentum + low volatility | -4.40% | 0.02 | 83.79% | 0.9200 | 10 / 18 |
| Equal weight | 16.25% | 0.90 | 38.44% | — | — |
| SPY | 15.32% | 0.86 | 33.72% | — | — |

## What changed when trading costs doubled?

The adaptive search trains again at each cost level, so the stock choices can change. The fixed rule uses the same 63-session lookback and up to 20 positions throughout. Compare the two fixed columns to isolate the effect of costs. Figures show annualized returns.

| Family | Adaptive base | Adaptive stress | Fixed base | Fixed stress | Selections changed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Momentum | 20.92% | 19.52% | 15.57% | 14.33% | 0 / 18 |
| Reversal | 23.04% | 25.80% | 25.88% | 24.49% | 2 / 18 |
| Mean reversion | 13.37% | 12.19% | 19.60% | 17.93% | 1 / 18 |
| Momentum + low volatility | -4.40% | -5.63% | 8.52% | 7.32% | 0 / 18 |

## Scope and assumptions

- **Data.** Yahoo Finance daily prices through yfinance, January 2015 through December 29, 2026. A convenience sample from the [current S&P 500 list](https://github.com/datasets/s-and-p-500-companies) produced 254 complete histories with positive volume across 3,015 sessions. We excluded DHR, JCI, KDP and LDOS because their adjusted-to-close ratios changed by more than 10% in one day. This flags corporate actions or data issues and does not establish an error. The [frozen list](stock-universe.txt) contains 250 stocks. It omits delistings and is subject to survivorship and availability bias.
- **Selection.** Each family compares 1 or 20 slots and lookbacks of 10, 21, 32, 42, 63, 84, 105 and 126 sessions. Three rounds of up to six training trials exhaust all 16 choices. This run tests selection, not search efficiency. An unused slot remains in cash. After 127 warmup and 504 initial training sessions, each forward window lasts 126 sessions. The final 116 sessions were insufficient for another window. The windows reset to cash and omit boundary returns for every series.
- **Execution.** Signals through the prior close fill at the next close with fractional positions. The $10,000 run stopped when an order required 1.047% of prior average dollar volume. Each completed run uses $1,000 per window and retains the 1% cap. Base costs charge 5 basis points per side plus half a 4 bp spread plus 30 bp times the square root of participation. Stress doubles all three inputs. The participation estimate uses the previous 20 sessions. Assumed costs are not measured fills. SPY pays no costs.
- **Inference.** A one-sided paired block test of mean daily log excess uses 1,999 draws, 21-session blocks and seed 42. The campaign corrects across all 144 reported comparisons using Bonferroni, including repeated controls. Standalone reports correct only their own 18 rows. The tests do not correct for historical membership, omitted delistings or decisions made outside this experiment.
- **Verification scope.** The full LEAN replay covers two fixed ETF strategies. These stock results come from the Python lab and have separate consistency checks.

## Repeat locally

Start from the [lab setup](research-lab.md). Supply a private cache containing the frozen stock list plus SPY. Running the commands below uses no hosted model or trading account. Historical data revisions may change results.

```bash
python -m scripts.stock_campaign --cache-dir data/cache --output /tmp/foundry-results
python -m scripts.audit_campaign /tmp/foundry-results
```

The first command writes the eight study files, eight HTML reports and a campaign summary. The second checks timing, training choices, daily paths, benchmark alignment, annualization, drawdown and adjusted p-values.
