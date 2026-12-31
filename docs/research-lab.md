# Local portfolio lab

Use the existing project environment with requirements installed. Unzip your private daily cache and point the command to the directory containing the daily folder.

```bash
python -m src.cli lab --cache-dir ~/Downloads/Strategy-Foundry-Daily-Cache
```

Open http://127.0.0.1:8765/ and choose **Run study**. Stop with Ctrl+C. The dashboard binds to loopback, reads local files and computes results on demand. It never submits orders, fetches prices or calls a hosted model. Keep price files out of Git. The browser can export the study JSON.

If you need fresh prices, see [the data guide](data-upgrade.md). For the default example, run the following from the project root and use the standard cache location.

```bash
python -m src.cli sync-data QQQ TLT GLD IWM SPY --start 2015-01-01 --end 2026-12-29
python -m src.cli lab
```

To reproduce the study without a browser, run

```bash
python -m src.cli portfolio-study QQQ TLT GLD IWM --benchmark SPY --start 2015-01-01 --end 2026-12-29 --train 504 --test 126 --holdings 2 --style both --rebalance 21 --cost 5 --trials 6 --paths 1000 --seed 42 > study.json
```

## From an idea to a saved study

Enter “Test momentum on QQQ, TLT, GLD and IWM, top 2 monthly vs SPY at 5 bps” and draft the settings. Review every field before running. The offline parser recognizes cached tickers, rule families, holdings, basis points, rebalance periods, lookbacks and paired ISO dates. Unsupported clauses may be missed. Drafting never executes code or starts a study.

- For **mean reversion**, buy assets whose log prices are at least one standard deviation below their trailing means. **Factor** ranks standardized momentum minus standardized volatility, using prices only.
- For **pairs**, use exactly two assets and two holdings. A log price ratio at least one standard deviation from its rolling mean triggers 50% long the relatively cheap leg and 50% short the other. Otherwise rebalance to cash. Borrow costs 3% annualized on short exposure. There are no locate, margin or cointegration checks.
- Set capital to enable liquidity checks. Each block starts with that dollar amount. Participation is order value divided by the prior 20 sessions’ mean dollar volume. An order above the percentage cap stops the study. Each side costs the base fee plus half the quoted spread plus the impact coefficient times the square root of participation as a fraction, all in basis points. These inputs are assumptions.
- Set lookback to zero for multi-round campaigns. Choose up to five rounds. Each training window starts a fresh search and explores neighboring rules around its leader until the budget or grid runs out. Inspect the research log to see each choice. Further rounds can worsen forward performance.
- Reuse a name for another version. History lists the latest 200 runs in the local SQLite file at `~/.strategy-foundry/lab.sqlite3` (override with `--history`). Restoring loads the saved settings and results without rerunning. The snapshot does not archive the price cache. Export JSON or download the standalone HTML report and print to PDF from a browser.

## Evidence and independent checks

Diagnostics compare training and forward Sharpe and flag median deterioration above 0.5. The paired block bootstrap tests mean daily log excess return against zero using 1,999 draws and 21-session blocks. Fewer than 105 sessions provide insufficient evidence. Bonferroni correction covers the rows in one study. Separate experiments and manual choices remain potential sources of overfitting.

With the .NET 10 SDK installed, a fixed-rule comparison can be run separately. The initial restore requires NuGet access. The LEAN dependency graph can warn about DotNetZip 1.16.0. The project excludes its assets from compilation and runtime.

```bash
python -m src.cli verify-lab QQQ TLT GLD IWM --cache-dir ~/Downloads/Strategy-Foundry-Daily-Cache --start 2015-01-01 --end 2026-12-29 --style momentum --lookback 63 --rebalance 21 --holdings 2 --cost 5
```

This compares daily normalized equity against an independent C# implementation using LEAN indicators and portfolio accounting with matching custom fills. Exit codes are 0 for agreement, 1 for divergence and 2 for unavailable verification. Coverage is fixed momentum and reversal rules with flat costs. Adaptive selection, liquidity, other styles and brokerage fills are outside this comparison. A full LEAN engine run remains separate.

## Reading results

1. **Portfolio.** Every asset and the benchmark need complete adjusted daily closes. Momentum ranks positive trailing returns. Reversal ranks negative returns by magnitude. The best eligible assets each receive one slot of equal size. Unused slots stay in cash. Ties follow input order. Positions drift between rebalances. Signals through the prior close fill at the next close. Costs reduce wealth by one-way basis points times absolute changes in asset weights. Switching fully between assets incurs both sides. The default uses fractional fills, no interest or taxes and flat fees only. See below for optional frictions and short borrowing.
2. **Risk.** Returns compound geometrically. CAGR and sample volatility use 252 sessions per year. Sharpe uses arithmetic mean and sample standard deviation. Sortino uses the root mean squared negative part of daily returns. Both use a zero reference rate. Calmar divides CAGR by maximum peak-to-trough loss. Beta uses sample covariance divided by benchmark variance. Undefined ratios appear as dashes.
3. **Walk-forward.** Allow the longest lookback plus one warmup session (127 by default, minimum 20 with liquidity enabled), then train on a trailing window and test on the following disjoint block. Advance by a complete test block. Unused trailing sessions are reported. Each block starts fresh in cash and exits on its last close. The gap from the last close to the next block's first close earns zero for every path, including the benchmark. This differs from uninterrupted buy and hold.
4. **Comparison.** Click a strategy row to change the chart. The walk-forward series stitches together selected test blocks. Fixed alternatives use the same windows. Equal weight rebalances every 21 sessions. Rank is descriptive, based on test Sharpe. Choosing the best row after inspecting the tests introduces selection bias.
5. **Scenarios.** The circular block bootstrap samples matched portfolio and benchmark returns in 21-session blocks. Defaults use 1,000 paths of 252 sessions. Results describe sampled historical outcomes conditional on this rule and period. Rare regimes outside the data are absent.
6. **Research loop.** The default local model searches momentum and reversal, lookbacks of 21, 63 and 126 sessions, and either one or the requested maximum number of positions. Linear upper confidence bound search fits a ridge model to training feedback using direction, lookback, inverse holdings and interactions. Each trial's reward is Sharpe clipped to ±3 less drawdown as a fraction. Undefined Sharpe earns −3. The model chooses the next trial using predicted reward plus 0.65 times uncertainty. Final selection uses the best defined training Sharpe among tested rules. Ties and entirely undefined scores use first trial order. Each fold learns from scratch. The log exposes the trials and critiques. This bounded learner does not write or execute generated Python.
7. **Dashboard.** The study settings run the same code as the CLI. The scenario and research tabs always refer to the adaptive walk-forward strategy. Saved HTML studies allow inspection and export. Running a different study requires the local server.

The supplied basket uses current symbols. Corporate changes, missing delisting proceeds, historical membership and research choices can bias results. This workflow is separate from generated LEAN strategies.

### Full engine replay

Run `python -m src.lab.engine_check --cache-dir data/cache` from the project root with .NET 10 and complete adjusted QQQ, TLT, GLD and IWM histories for 2015-01-01 through 2026-12-29. The verifier builds LEAN 2.5.18356 in temporary storage, downloads three digest-checked reference files from QuantConnect/Lean and creates all daily ZIPs locally. NuGet flags a high-severity advisory for the transitive DotNetZip 1.16.0 required by the engine data reader. Only use the generated archives. Avoid external ZIPs or untrusted builds.

The C# algorithm ranks 63-session returns every 21 sessions, submitting whole-share market-on-close orders for the following session. Each eligible slot targets 45% of prior equity, leaving a cash buffer. The comparison uses zero fees and adjusted bars rounded to LEAN price ticks. Python uses the lab signal and a separate integer ledger. Missing dates, changed fills, incomplete runs and account discrepancies fail the check. This validates two fixed signals and the order schedule. Fractional positions, adaptive selection and estimated trading frictions have separate tests.

On the December 29 cache, both replays matched every daily mark across 3,015 sessions each. Momentum had 327 fills and reversal had 245. Revised market data may change these counts.
