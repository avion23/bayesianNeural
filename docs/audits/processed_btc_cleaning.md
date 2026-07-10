# Canonical processed BTC Parquet

`data/processed/btc_training.parquet` is the only production BTC dataset. The
legacy processed BTC CSV and full dataset backups were deleted after independent
hash and schema verification. Production loaders reject CSV paths.

The canonical key is `(exchange, symbol, timeframe, timestamp)`. The file
contains 3,953,512 Binance `BTC_USDT` one-minute bars with explicit UTC
timestamps, no duplicate keys, and no `reward` column. `reward` was derived from
future returns and is prohibited as a causal input. Existing source gaps remain
explicit and gap-aware window construction excludes windows that cross them.

The compact machine-readable record is
`btc_training_parquet_manifest.json`. Its SHA-256 is
`7b5cd4a7bcb233184159e2457b390e9bf8e4a54b6621c80a91b1096bf34e2cd0`.
The cleaning utility atomically replaces the Parquet file and then writes a
separate compact audit manifest; these two writes are not transactional as a
unit. Conflicting duplicates cause a hard failure because no quarantine or full
backup is retained.
