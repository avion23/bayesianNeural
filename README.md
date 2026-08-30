# bayesianNeural

A causal, sampling-free analytical Bayesian neural network for the historical
delayed-reward objective.  The supported model has one path:

```text
validated OHLCV Parquet
        -> six causal log-return features
        -> purged chronological windows and delayed targets
        -> train-only normalization
        -> flattened 61 x 6
        -> Bayesian linear 128 -> NPN -> Bayesian linear 64 -> NPN
        -> Bayesian linear 2
        -> Gaussian mean and variance
```

The three linear layers use factorized Gaussian weight and bias posteriors.
Means and diagonal variances are propagated analytically through the network
using assumed-density filtering (ADF).  ADF treats hidden coordinates as
independent after each layer, so it is an approximation rather than an exact
joint posterior calculation.  Prediction uses moments only: there are no
posterior samples, dropout passes, ensembles, or Student-t wrappers.

## Target and features

For an input window ending at bar `t`, the target is derived only from raw
close prices:

```text
r_future[i] = log(close[t + i + 1] / close[t + i])
y_t = sum(gamma**i * r_future[i] for i in range(horizon))
```

The defaults are `gamma=0.9998`, `horizon=549`, and `window_size=61`.  No
reward column is read.  The six feature columns, in model order, are:

1. `open_log_return`
2. `high_log_return`
3. `low_log_return`
4. `close_log_return`
5. `volume_log_return`
6. `lag1_close_log_return`

Feature rows are raw consecutive log returns.  Zero volume is floored at
`1e-12` before its logarithm so volume features remain finite; OHLC prices must
be strictly positive.  The lag column at return row `t` is the close return at
row `t-1`, with a zero first value.

The data layer validates finite OHLCV values, OHLC relationships, timestamp
ordering, identity filters, and timestamp gaps.  Complete feature-to-target
spans crossing a gap are rejected.  Train, validation, and test are
chronological; complete target intervals do not overlap, and all normalization
statistics are fitted on training examples only.

## Analytical predictive contract

The final output is:

```text
mean = E[y | x]
aleatoric_variance > 0
epistemic_variance >= 0
total_variance = aleatoric_variance + epistemic_variance
```

The second final-layer output is a Gaussian latent log variance.  Its
analytically propagated mean and variance give the expected conditional noise
variance as `variance_floor + exp(log_variance_mean + log_variance_variance / 2)`
(with a finite upper clamp for numerical stability).  Epistemic variance is
the propagated variance of the first output, the predictive mean.  Thus both
final rows are used by the likelihood without posterior samples.  Training
minimizes Gaussian NLL on total variance plus a scheduled, dataset-scaled
analytical diagonal-Gaussian KL.  AdamW is the numerical optimizer; there is
no separate filter or hyperparameter search.

The best epoch is selected only by validation Gaussian predictive NLL.  The
frozen best model is evaluated on the test split once.  Reports include
Gaussian NLL and CRPS, PIT and interval calibration, correlation and direction
metrics, plus fee/turnover diagnostics.  Trading diagnostics never select
weights.

## Installation and tests

```bash
python -m pip install -e '.[test]'
python3 -m pytest -q
```

## Training

```bash
bayesian-neural train \
  --data data/BTC_USDT_1m.parquet \
  --config config.example.json \
  --exchange binance \
  --symbol BTC_USDT \
  --output results/btc
```

Training writes an atomic progress manifest, rotating tensor state, and
history.  Resume an interrupted preparation or epoch-based run with the same
input and configuration:

```bash
bayesian-neural train --resume \
  --data data/BTC_USDT_1m.parquet \
  --config config.example.json \
  --exchange binance \
  --symbol BTC_USDT \
  --output results/btc
```

## Prediction and checkpoints

```bash
bayesian-neural predict results/btc/checkpoint.pt \
  --data data/latest_BTC_USDT_1m.parquet \
  --exchange binance \
  --symbol BTC_USDT
```

Public checkpoints use strict schema 7 and model type
`diagonal_pfp_gaussian_bnn`.  Schema-6 artifacts and any other incompatible
artifact fail closed; there is no compatibility fallback.

## Modules

- `data.py` — OHLCV validation, causal features, target formula, splits, and
  normalization.
- `model.py` — the fixed factorized-Gaussian Bayesian linear/NPN network and
  analytical moment/uncertainty decomposition.
- `probability.py` — Gaussian NLL/CRPS, positive variance, and NPN moment
  formulas.
- `training.py` — one epoch-based AdamW path, validation selection, and one
  frozen test evaluation.
- `evaluation.py` — proper scores, calibration, direction, and fee metrics.
- `checkpoint.py` — strict schema-7 save/load and inference.
- `progress.py` — atomic resumable progress state.

The code describes an approximate diagonal Gaussian/ADF Bayesian neural model;
it makes no claim of exact uncertainty for the nonlinear network.
