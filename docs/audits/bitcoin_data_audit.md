# Bitcoin data and leakage audit

The machine-readable result is `bitcoin_data_audit.json`, generated with:

```bash
python3.12 scripts/audit_btc_data.py \
  --primary data/processed/btc_training.parquet \
  --compare data/processed/btc_training.csv \
  --rows 50000 --horizon 15 \
  --output docs/audits/bitcoin_data_audit.json
```

## Findings

- The Parquet is one Binance `BTC_USDT` stream with 3,952,865 unique bars from
  2018-01-01 through 2025-07-14. The CSV is not an alternative encoding: it has
  6,053,626 rows, seven exchange/symbol streams, and 558 duplicate market keys.
  Pooling it by timestamp or selecting the highest-volume exchange is invalid.
- Neither file declares timezone or whether timestamps denote bar open or close.
  Code treats naive timestamps as UTC, but this remains an unverified source
  assumption. Cross-exchange lead/lag features are prohibited until semantics
  are independently established.
- `reward` is constructed from future returns by `scripts/regenerate_btc_parquet.py`.
  It is explicitly prohibited as an input. Training constructs targets from OHLCV.
- Raw bars pass positive-price, non-negative-volume, and OHLC-envelope checks.
  Gaps exist and are not interpolated. Any candidate whose complete lookback and
  forecast horizon crosses a non-one-minute interval is now excluded.
- Splits are made on unique timestamps before feature windows. Purge length is
  `lookback + horizon + embargo`; clipping and both normalization passes fit only
  on the training partition.

## Bounded signal check

The deterministic audit uses the final 50,000 Binance bars, a 60-minute maximum
lookback, a 15-minute target, three expanding folds, and a 75-minute purge.
Ridge logistic log loss is 0.69286, 0.69338, and 0.69304 versus constant-prior
0.69263, 0.69397, and 0.69311. This is no stable incremental directional signal;
it does not justify a full BNN or a high-confidence probability claim. The lag
sign rule is severely overconfident and badly calibrated. These are bounded
diagnostics, not final-test model-selection results.

## Bounded CMA-ES smoke experiment

A one-generation, two-candidate CMA-ES smoke run used the primary Parquet tail,
one expanding validation fold, a separately purged held-out tail, seed 42, and
single-pass NPN propagation. The selected validation configuration had horizon
107, window 25, hidden width 97, and validation directional accuracy 0.4978.
Its threshold was selected on validation and then frozen at 0.0005. On 595
held-out windows it achieved directional accuracy 0.5160, correlation 0.0448,
and post-fee mean return -0.000121. Predictive interval coverage was 0.689 at
one reported sigma and 0.908 at two. A two-candidate smoke run has no tuning or
statistical power; it only verifies the corrected CMA path and provides no BNN
improvement claim.
