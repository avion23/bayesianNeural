# Processed BTC in-place cleaning

On 2026-07-10 each processed BTC dataset was replaced with an atomic file
rename. The two-file update is not a transactional atomic unit. Original
files remain byte-for-byte recoverable in
`data/processed/backups/btc_clean_20260710T140920Z/`; its manifest records SHA-256
hashes and the quarantine contains every row from conflicting keys.

Canonical keys are `(exchange, symbol, timeframe, timestamp)`. Timestamps now
encode UTC explicitly. Binance API repairs use bar-open timestamps; the
bar-boundary semantics of original source rows remain unverified. `reward` was removed because its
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

## Independent post-clean verification

The final files were read independently after replacement. Both have the same
nine-column schema, explicit UTC timestamps, no nulls, and no duplicate
`(exchange, symbol, timeframe, timestamp)` keys. The 3,953,512 Binance rows in
Parquet and CSV are byte-value identical after key sorting. The Parquet retains
31 explicit gaps totaling 8,088 minutes. Final SHA-256 values are
`7b5cd4a7bcb233184159e2457b390e9bf8e4a54b6621c80a91b1096bf34e2cd0`
and `a862968cbc25fe81aa34f829b394970faac9039f2ba2254f2569701bb47a20af`.

Backup hashes independently match the manifest's original hashes. The
quarantine contains 651 rows from all 93 conflicting keys and has SHA-256
`12b1014ef57ffa8e4521be87da9f529ed993c5f167d3ce49369097b38c08885a`.
The backup files are complete old inodes retained after the atomic renames;
restoration is a file copy/rename operation. Restore both together from the
named backup directory, then verify their hashes against `before_sha256` before
resuming any writer.
