# Market data upgrade

## Verification log

1. Corrected coverage and benchmark alignment. The cache checks XNYS sessions including holidays and interior gaps, rejects corrupted bars and clips reads. Scoring requires adjusted closes across the in-sample window. Fresh-process imports are tested independently. The targeted suite passed 212 tests. Prior benchmark fixtures used a handful of observations for an entire year. They now use matching dates and adjusted prices, with separate negative tests for incomplete data.

2. Added resumable daily repairs, overlapping price checks and UTC intraday ingestion. Tested 101 synthetic symbols, cache reuse, revised prices, a failed refresh, DST and an early close. A four-session SPY 5m sample correctly reported two missing bars. The first 20 live daily series passed OHLCV and session checks across 137,425 observations from their available starts through 2026-12-29.

3. Claude-backed research commands now default to real LEAN execution. Mock mode remains an offline demo with a visible warning. Synthetic results skip automatic market benchmarks. Daily ZIP export validates trading sessions and supports explicit adjusted OHLC. Verified SPY conversion locally and exercised the CLI with deterministic data. Docker and LEAN execution remain unverified.
