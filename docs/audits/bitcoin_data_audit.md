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
- Raw bars pass finite-OHLCV, positive-price, non-negative-volume,
  zero-volume, and OHLC-envelope checks.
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

After integrating the corrected deterministic PFP equations, a one-generation,
two-candidate CMA-ES smoke run used the primary Parquet tail, one expanding
validation fold, seed 42, and single-pass propagation. One candidate produced
finite validation loss 5.1313, directional accuracy 0.5381, and post-fee mean
return 0.000156, but its posterior-width diagnostic was non-finite. The other
candidate produced non-finite validation loss. Both are now rejected, so no
configuration proceeds to held-out evaluation and no BNN improvement claim is
made. This tiny run is a numerical integration check, not a tuning study.
