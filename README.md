# Closed-form probabilistic Bitcoin BNN

This project predicts a forward Bitcoin log-return distribution with a single
deterministic probabilistic forward pass. The unified model produces a
Student-t return distribution, derives direction probability from that same
distribution, and reports aleatoric, epistemic, and total uncertainty.

## Mathematical scope

For a horizon of `T` one-minute bars, the default target is the discounted
sum of future log returns, `sum(gamma**i * r[t+i])`. It is normalized as a
complete aggregate target, so the model head predicts that aggregate directly:

```text
location = aggregate normalized delayed return
aleatoric_scale = aggregate normalized delayed-return scale
P(positive delayed return) = P(delayed_return > 0)
P(down) = 1 - P(up)
```

Linear Gaussian moment propagation is exact under the layer's independence
assumptions. Nonlinear NPN activation moments and the diagonal treatment of
hidden-unit covariance are assumed-density approximations, not exact Bayesian
inference. Gaussian epistemic variance is combined with Student-t aleatoric
variance by moment matching. There are no repeated stochastic prediction
passes and no dropout.

The target is derived from raw, unclipped close prices and never read from an
input `reward` column. Because discounting changes the terminal-price event,
this probability is not automatically `P(S[t+T] > S[t])` or executable P&L.

## Data policy

The canonical BTC production dataset is:

```text
data/processed/btc_training.parquet
```

It contains only market identity, UTC timestamp, and OHLCV. Production BTC
ingestion rejects CSV inputs. The canonical hash, schema, date range, duplicate
count, and source gaps are recorded in
`docs/audits/btc_training_parquet_manifest.json`. Training splits unique market
timestamps chronologically before window construction and uses a purge that
covers both feature lookback and prediction horizon. Normalization is fitted on
training data only.

## Commands

Install the Python 3.12 dependencies, then run:

```bash
python3.12 -m pytest -q
python3.12 cli.py train --assets data/processed/btc_training.parquet --epochs 100
python3.12 scripts/audit_btc_data.py data/processed/btc_training.parquet
python3.12 scripts/diagnose_forward_signal.py \
  data/processed/btc_training.parquet --exchange binance --symbol BTC_USDT
```

The signal diagnostic, methodology, and machine-readable output are in
`docs/audits/forward_signal_diagnostic.md` and
`docs/audits/forward_signal_diagnostic.json`. Current evidence does not show a
statistically secure directional log-loss improvement over the constant prior;
do not treat the PFP BNN as deployable based only on its uncertainty output.

See `docs/audits/unified_bnn_migration_audit.md` for the architecture and
mathematical audit and `docs/audits/bitcoin_data_audit.md` for data-quality and
leakage findings. CMA profiling, deterministic multiprocessing, and bounded
scaling measurements are documented in `docs/audits/cma_performance.md`.
