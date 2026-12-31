# Local portfolio lab

Use the existing project environment with requirements installed. Unzip your private daily cache and point the command to the directory containing the daily folder.

```bash
python -m src.cli lab --cache-dir ~/Downloads/Strategy-Foundry-Daily-Cache
```

Open http://127.0.0.1:8765/ and choose **Run study**. Stop with Ctrl+C. The dashboard binds to loopback, reads local files and computes results on demand. It has no trading, download or hosted model endpoints. Keep price files out of Git. The browser can export the study JSON.

If you need fresh prices, see [the data guide](data-upgrade.md). For the default example, run the following from the project root and use the standard cache location.

```bash
python -m src.cli sync-data QQQ TLT GLD IWM SPY --start 2015-01-01 --end 2026-12-29
python -m src.cli lab
```

To reproduce the study without a browser, run

```bash
python -m src.cli portfolio-study QQQ TLT GLD IWM --benchmark SPY --start 2015-01-01 --end 2026-12-29 --train 504 --test 126 --holdings 2 --style both --rebalance 21 --cost 5 --trials 6 --paths 1000 --seed 42 > study.json
```

## Reading results

1. **Portfolio.** Every asset and the benchmark need complete adjusted daily closes. Momentum ranks positive trailing returns. Reversal ranks negative returns by magnitude. The best eligible assets each receive one slot of equal size. Unused slots stay in cash. Ties follow input order. Positions drift between rebalances. Signals through the prior close fill at the next close. Costs reduce wealth by one-way basis points times absolute changes in asset weights. Switching fully between assets incurs both sides. The model assumes fractional fills, no interest, no borrowing, no taxes and no liquidity constraints.
2. **Risk.** Returns compound geometrically. CAGR and sample volatility use 252 sessions per year. Sharpe uses arithmetic mean and sample standard deviation. Sortino uses the root mean squared negative part of daily returns. Both use a zero reference rate. Calmar divides CAGR by maximum peak-to-trough loss. Beta uses sample covariance divided by benchmark variance. Undefined ratios appear as dashes.
3. **Walk-forward.** Allow 127 warmup sessions, then train on a trailing window and test on the following disjoint block. Advance by a complete test block. Unused trailing sessions are reported. Each block starts fresh in cash and exits on its last close. The gap from the last close to the next block's first close earns zero for every path, including the benchmark. This differs from uninterrupted buy and hold.
4. **Comparison.** Click a strategy row to change the chart. The walk-forward series stitches together selected test blocks. Fixed alternatives use the same windows. Equal weight rebalances every 21 sessions. Rank is descriptive, based on test Sharpe. Choosing the best row after inspecting the tests introduces selection bias.
5. **Scenarios.** The circular block bootstrap samples matched portfolio and benchmark returns in 21-session blocks. Defaults use 1,000 paths of 252 sessions. Results describe sampled historical outcomes conditional on this rule and period. Rare regimes outside the data are absent.
6. **Research loop.** The local model searches momentum and reversal, lookbacks of 21, 63 and 126 sessions, and either one or the requested maximum number of positions. Linear upper confidence bound search fits a ridge model to training feedback using direction, lookback, inverse holdings and interactions. Each trial's reward is Sharpe clipped to ±3 less drawdown as a fraction. Undefined Sharpe earns −3. The model chooses the next trial using predicted reward plus 0.65 times uncertainty. Final selection uses the best defined training Sharpe among tested rules. Ties and entirely undefined scores use first trial order. Each fold learns from scratch. The log exposes the trials and critiques. This bounded learner does not write or execute generated Python.
7. **Dashboard.** The study settings run the same code as the CLI. The scenario and research tabs always refer to the adaptive walk-forward strategy. Saved HTML studies allow inspection and export. Running a different study requires the local server.

The supplied basket uses current symbols. Corporate changes, missing delisting proceeds, historical membership and research choices can bias results. This workflow is separate from generated LEAN strategies.
