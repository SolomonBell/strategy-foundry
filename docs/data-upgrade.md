# Market data upgrade

## Verification log

1. Corrected coverage and benchmark alignment. The cache checks XNYS sessions including holidays and interior gaps, rejects corrupted bars and clips reads. Scoring requires adjusted closes across the in-sample window. Fresh-process imports are tested independently. The targeted suite passed 212 tests. Prior benchmark fixtures used a handful of observations for an entire year. They now use matching dates and adjusted prices, with separate negative tests for incomplete data.

2. Added resumable daily repairs, overlapping price checks and UTC intraday ingestion. Tested 101 synthetic symbols, cache reuse, revised prices, a failed refresh, DST and an early close. A four-session SPY 5m sample correctly reported two missing bars. The first 20 live daily series passed OHLCV and session checks across 137,425 observations from their available starts through 2026-12-29.

3. Claude-backed research commands now default to real LEAN execution. Mock mode remains an offline demo with a visible warning. Synthetic results skip automatic market benchmarks. Daily ZIP export validates trading sessions and supports explicit adjusted OHLC. Verified SPY conversion locally and exercised the CLI with deterministic data. Docker and LEAN execution remain unverified.

4. Added a local close comparison, a real-price reference backtest and historical membership auditing. The full S&P 500 interval file exercised 1,421 intervals in the test window. Many former tickers lack independently verified prices. The audit reports them instead of silently removing them. Tested Alpha Vantage request handling with fixtures. A separate public demo sample matched all 99 overlapping IBM closes from 2026-08-10 to 2026-12-29 within 5 basis points.

## Local workflow

Run from the repo root after installing requirements. No Claude, broker, RapidAPI, deployment or Docker is involved in these commands. Use completed US sessions. Dates are inclusive unless an interval file specifies otherwise.

```bash
python -m src.cli sync-data SPY QQQ --start 2000-01-03 --end 2026-12-29
python -m src.cli baseline QQQ --benchmark SPY --start 2000-01-03 --end 2026-12-29 --lookback 20 --cost-bps 5
python -m src.cli sync-data --symbols-file examples/us-watchlist.txt --start 2025-01-01 --end 2026-12-29
```

The watchlist contains 262 examples selected on 2026-12-30. It has survivorship bias. It is suitable for data collection and plumbing tests. To permit selected watchlist tickers in the research CLI, pass `--extended-universe --universe AAPL MSFT`. This adds just those symbols to the original approval list for that command. Data availability is separate from approval.

**Cache.** One writer per directory. Keep Yahoo data for personal research. Each completed ticker gets an atomic Parquet replacement. Repeat the same command after interruption. A missing bar, including dates before a listing, gives a partial report and nonzero exit. Narrow the dates explicitly if that is the intended study. No missing price is filled. Daily repairs include a neighboring observation to detect changed closes or adjustments. A changed basis triggers a refresh of the entire stored range. Use `--force` for revisions inside an otherwise complete range. Intraday periods are UTC bar starts from the regular XNYS session with early closes. Use recent windows up to seven days for 1m and up to 60 days for 5m, 15m, 30m or 1h. Yahoo can restrict availability further. Weekly and monthly coverage is by period. Intraday data is for research and inspection only.

**Baseline.** At each close the signal compares the adjusted close with the one a fixed number of sessions earlier. A positive change selects a full long position, otherwise cash. Trades execute at the following close, with one-way costs deducted on entry and exit and forced liquidation on the final close. Cash earns zero. The comparison is frictionless buy and hold over the whole window including warmup. The baseline has no leverage, borrow, taxes or volume model. It runs this one fixed rule independently of the generated LEAN strategies.

**LEAN export.** `convert-data` defaults to vendor OHLC. Yahoo prices can already reflect splits. For a separate price-only workspace, add `--price-basis adjusted` to multiply each OHLC by adjusted close divided by close, keeping volume unchanged. Check map files, normalization and factor files before running LEAN. Never apply dividends or splits again to adjusted prices. Export checks continuity within the file. Check the actual strategy dates separately.

## Verify a second source

```bash
python -m src.cli compare-data SPY --csv reference.csv --tolerance-bps 5
python -m src.cli compare-data SPY --alpha-vantage
```

The first command is offline. Provide at least two daily rows with Date (YYYY-MM-DD), Close and optionally Symbol. Match the vendor's split convention. The second command explicitly requests compact TIME_SERIES_DAILY using your own ALPHAVANTAGE_API_KEY. There is no premium fallback. Both compare unadjusted-for-dividends closes over the reference range, list missing sessions and report deviations beyond tolerance. A split, vendor rounding or a stale price can cause mismatches. Neither command writes prices.

## Historical membership

Download [S&P 500 Ticker Intervals.csv](https://github.com/fja05680/sp500) separately or supply your own CSV with ticker, company, start_date and end_date. Keep the source version and as-of date with your study. The start is inclusive. The end is the first day outside the index, blank for current members.

```bash
python -m src.cli audit-universe intervals.csv --start 2010-01-04 --end 2020-12-31 > coverage.jsonl
```

A one-day window selects that date's members. A range checks each overlapping membership interval against local daily data, including removals. A nonzero exit signals unresolved coverage or an empty universe. Verify reused symbols against an independent identifier. An index removal does not imply a delisting. This tool cannot infer merger proceeds, cash payouts or terminal delisting returns. Obtain those separately before using historical constituents for performance research. No dynamic rebalancing is added to LEAN.

## Rolling tests and cost sensitivity

After downloading both series, run the following command. Choose an unused report filename.

```bash
python -m src.cli rolling-baseline QQQ --benchmark SPY --start 2000-01-03 --end 2026-12-29 --lookback 20 --window 252 --step 63 --costs-bps 0 5 10 --html rolling.html > rolling.json
```

Open the HTML locally. The JSON contains every window for further analysis. The newest window ends at the last requested session. Earlier windows step backward by 63 trading sessions. Each needs a full 252 sessions plus 21 prior closes for the signal and execution delay. Each starts in cash, can fill at its first close and liquidates on the last close. Round trips pay costs twice. Comparing with SPY includes the difference between the two assets. Use QQQ as the benchmark to compare timing against holding the same asset.

The windows overlap, so their outcomes are correlated. Never compound the rows. This fixed-rule sensitivity check does not retrain, select a winner or run generated LEAN code.
