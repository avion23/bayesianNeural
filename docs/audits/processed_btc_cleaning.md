# Processed BTC in-place cleaning

On 2026-07-10 the two processed BTC datasets were replaced atomically. Original
files remain byte-for-byte recoverable in
`data/processed/backups/btc_clean_20260710T140920Z/`; its manifest records SHA-256
hashes and the quarantine contains every row from conflicting keys.

Canonical keys are `(exchange, symbol, timeframe, timestamp)`. Timestamps now
encode UTC explicitly and denote bar open. `reward` was removed because its
repository generator uses future returns. It must never be used as a causal
feature. Markets remain separate streams; no cross-exchange timestamp merge was
performed.

The Binance REST kline endpoint was queried for all 39 discontinuities in the
union of the original Binance streams. It returned 645 authoritative BTCUSDT
one-minute bars. Thirty-one intervals (8,088 nominal minutes) returned no
published klines and remain explicit source-unavailable exchange intervals.
They were not interpolated or synthesized. Gap-aware window construction excludes
any lookback/target window crossing them.

The CSV's 93 duplicate Kraken keys were all conflicting rather than exact
copies. All 651 rows belonging to those keys were quarantined rather than choosing
an arbitrary observation. The canonical CSV has no duplicate key; its remaining
exchange streams retain their own chronology and gaps.

See `processed_btc_clean_20260710T140920Z.json` for exact before/after hashes,
row counts, per-market gaps, requested API ranges, and source-unavailable ranges.
