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

If you need the prices, sync them first. The provider may throttle large downloads. The commands reuse the local cache.

```bash
python -m src.cli sync-data --symbols-file docs/stock-universe.txt --start 2015-01-01 --end 2026-12-29
python -m src.cli sync-data SPY --start 2015-01-01 --end 2026-12-29
```

The campaign command writes the eight study files, eight HTML reports and a campaign summary. The audit checks timing, training choices, daily paths, benchmark alignment, annualization, drawdown and adjusted p-values.

## Audit findings

The consistency audit passed for 18,144 daily portfolio returns across eight runs. All 144 training decisions matched the highest defined training Sharpe in the trial log. Forward returns matched the selected fixed rule within each window. Recomputed annualized returns, peak losses, shared benchmark returns and campaign-level corrections agreed. A separate regression test changes all prices after the training boundary and checks that neither the first training trace nor its selected rule changes.

The repeated windows are not independent research replications. Training periods overlap, test results can influence later training, and several strategies share the same stocks. A 21-session block is one assumption about serial dependence. The minimum possible raw p-value with 1,999 resamples is 0.0005, so the smallest possible adjusted p-value across 144 comparisons is 0.072. The campaign-wide test cannot resolve a 5% rejection at that precision. The smallest observed raw p-value among the eight adaptive rows is above 0.30. A higher-resolution check is reported below.

The five largest risks to interpretation are the current-member screen, corporate-action history, concentrated positions, simulated execution and reusing the same historical period for multiple experiments. In particular, a 20-position maximum still permits a single holding. The dashboard and exports flag this concentration. Use point-in-time membership with delistings and untouched forward data before drawing broader conclusions.

A second pass used 19,999 paired resamples for each of three block lengths. The smallest unadjusted p-values across the eight adaptive rows were 0.29185 for five sessions, 0.29555 for 21 sessions and 0.29360 for 63 sessions. All campaign-adjusted values remained 1.0. This sensitivity check supports the same limited conclusion across the three block lengths.
