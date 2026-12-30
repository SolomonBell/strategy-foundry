# Market data upgrade

## Verification log

1. Corrected coverage and benchmark alignment. The cache checks XNYS sessions including holidays and interior gaps, rejects corrupted bars and clips reads. Scoring requires adjusted closes across the in-sample window. Fresh-process imports are tested independently. The targeted suite passed 212 tests. Prior benchmark fixtures used a handful of observations for an entire year. They now use matching dates and adjusted prices, with separate negative tests for incomplete data.
