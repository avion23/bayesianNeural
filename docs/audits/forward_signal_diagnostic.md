# Forward-return signal diagnosis

## Target audit

The input `reward` field is not a model target. The cleaned primary Parquet schema contains only market identity, UTC timestamp, and OHLCV. `BitcoinPreprocessor.compute_delayed_rewards` constructs a discounted sum from future price log returns (`src/preprocessing.py:284-321`); `forward_return` constructs the undiscounted future sum. The old default therefore had an ambiguous name and optimized a different estimand from the documented conditional return. The canonical default is now `forward_return` (`src/training/config.py:21-26`), and the discounted research target fails closed unless `allow_discounted_return_target=True` (`src/training/config.py:276-284`). Both paths remain causal after the purged split (`src/data_preparation.py:107-132`).

## Deterministic experiment

Command (system Python, no virtual environment):

```text
python3.12 scripts/diagnose_forward_signal.py data/processed/btc_training.parquet --exchange binance --symbol BTC_USDT --rows 200000
```

The exact result is in `forward_signal_diagnostic.json`. It uses 200,000 one-minute Binance BTC/USDT rows from 2025-02-25 through 2025-07-14, a 60-minute causal lookback, 10-minute forward log return, chronological 70-row purge at both boundaries, train-only normalization, and a final 29,990-row test period. Examples that cross a timestamp discontinuity are excluded (none occurred in this slice). Logistic and ridge penalties are selected only on the middle validation period, from fixed grids recorded in the script; test data is touched once. No stochastic prediction or dropout is used.

| Test metric | Constant | Logistic signed features | Ridge location + Gaussian CDF |
|---|---:|---:|---:|
| Accuracy | 0.50390 | 0.51037 | 0.50387 |
| Balanced accuracy | 0.50000 | 0.50942 | 0.50111 |
| MCC | 0.00000 | 0.01943 | 0.00313 |
| Log loss | 0.693146 | 0.692793 | 0.693144 |
| Brier | 0.249999 | 0.249821 | 0.249998 |
| ROC AUC | 0.50000 | 0.52012 | 0.50512 |
| ECE (10 bins) | 0.00382 | 0.00439 | 0.00110 |

The observed logistic-minus-constant log-loss difference is -0.000353 with a deterministic fixed-length circular moving-block bootstrap 95% interval [-0.000826, 0.000108]. Each replicate has exactly the test-set length and may start at every test minute. Thus this sample does not support a statistically secure improvement. Feature mutual information is only 0.00007 to 0.00095 nats; absolute point-biserial correlations are at most 0.0313. Signed trend features show weak mean reversion, but insufficient stable location signal.

An earlier 30,000-row BNN smoke run used different folds and data volume. It is deliberately excluded from this comparison: juxtaposing its validation metrics with this 200,000-row final-test result would not be a fair baseline comparison. A BNN claim requires the identical examples, folds, normalization, and metric implementation used here.

## Diagnosis and recommendation

The evidence is consistent with a very low signal-to-noise 10-minute conditional mean; it does not identify a unique causal explanation. The original one-epoch CMA search compounded this with optimization underfit, only 70 held-out observations, and a very wide posterior (`prior_std=0.818`, `rho=-1.65`), producing 100% one- and two-sigma coverage and density NLL far worse than the constant baseline. Discounted rewards also changed the target horizon and units without improving identifiability.

Use regularized logistic regression as the directional reference and a linear Student-t location/scale model as the density reference. Do not deploy the full PFP BNN on current evidence. Only reconsider a Bayesian last layer after signed features show a block-confidence improvement across multiple walk-forward periods. Treat high probabilities as unsupported until their out-of-sample calibration buckets contain adequate counts.
