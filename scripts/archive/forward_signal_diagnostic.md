# Forward-return signal diagnosis

## Target audit

The input `reward` field is not a model target. The cleaned primary Parquet schema contains only market identity, UTC timestamp, and OHLCV. `BitcoinPreprocessor.compute_delayed_rewards` constructs a discounted sum from future price log returns (`src/preprocessing.py:284-321`); `forward_return` constructs the undiscounted future sum. The old default therefore had an ambiguous name and optimized a different estimand from the documented conditional return. The canonical default is now `forward_return` (`src/training/config.py:21-26`), and the discounted research target fails closed unless `allow_discounted_return_target=True` (`src/training/config.py:276-284`). Both paths remain causal after the purged split (`src/data_preparation.py:107-132`).

## Deterministic experiment

Command (system Python, no virtual environment):

```text
python3.12 scripts/diagnose_forward_signal.py data/processed/btc_training.parquet --exchange binance --symbol BTC_USDT --rows 200000
```

The exact result is in `forward_signal_diagnostic.json`. It uses 200,000 one-minute Binance BTC/USDT rows from 2025-02-25 through 2025-07-14, a 60-minute causal lookback, 10-minute forward log return, chronological 70-row purge, train-only normalization, and a final 29,990-row test period. No stochastic prediction or dropout is used.

| Test metric | Constant | Logistic signed features | Ridge location + Gaussian CDF |
|---|---:|---:|---:|
| Accuracy | 0.50390 | 0.50944 | 0.50410 |
| Log loss | 0.693146 | 0.692816 | 0.693130 |
| Brier | 0.249999 | 0.249833 | 0.249991 |
| ROC AUC | 0.50000 | 0.51888 | 0.50498 |

The logistic-minus-constant log-loss difference is -0.000316 with a deterministic 240-minute circular-block bootstrap 95% interval [-0.000735, 0.000121]. Thus this sample does not support a statistically secure improvement. Feature mutual information is only 0.00007 to 0.00095 nats; absolute point-biserial correlations are at most 0.0313. Signed trend features show weak mean reversion, but insufficient stable location signal.

An 8-epoch unified BNN run on the latest 30,000 rows (seed 2304, hidden size 32, prior std 0.05, rho -3, two walk-forward folds) obtained validation correlation -0.0528, directional accuracy 0.4615, and post-fee return -0.000416. Posterior standard deviation remained 0.04875. This rules out the prior one-epoch CMA result being explained solely by one-epoch underfit; it does not establish that eight epochs or this architecture are globally optimal.

## Diagnosis and recommendation

The primary cause is a very low signal-to-noise 10-minute conditional mean. The original one-epoch CMA search compounded this with optimization underfit, only 70 held-out observations, and a very wide posterior (`prior_std=0.818`, `rho=-1.65`), producing 100% one- and two-sigma coverage and density NLL far worse than the constant baseline. Increasing training to eight epochs with a narrower prior did not restore directional performance. Discounted rewards also changed the target horizon and units without improving identifiability.

Use regularized logistic regression as the directional reference and a linear Student-t location/scale model as the density reference. Do not deploy the full PFP BNN on current evidence. Only reconsider a Bayesian last layer after signed features show a block-confidence improvement across multiple walk-forward periods. Treat high probabilities as unsupported until their out-of-sample calibration buckets contain adequate counts.
