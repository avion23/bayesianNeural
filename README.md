# bayesianNeural

A sampling-free Bayesian return-forecasting pipeline for time-ordered market data.

The supported pipeline predicts a **conditional distribution of a future return target**, not a point estimate and not a guaranteed trading edge. It uses a deterministic feature extractor, one Gaussian Bayesian last layer for return location, a deterministic conditional-scale head, and a Student-t observation model. Training and inference do not draw network-weight samples.

## What the software does

```text
Parquet OHLCV
    |
    v
canonicalize -> causal features -> purged chronological split
    |                                  |
    |                                  +-> train-only normalization
    v
fixed-length windows
    |
    v
Deterministic MLP feature extractor
    |                         |
    |                         +-> conditional Student-t scale
    v
Gaussian Bayesian location head
    |
    v
analytical location moments + Student-t predictive approximation
    |
    +-> predictive NLL / CRPS / calibration diagnostics
    +-> fixed-threshold, fee-aware strategy diagnostics
```

The implementation separates four concerns:

- `src/preprocessing.py`, `src/market_data.py`, `src/data_preparation.py`: causal data and target construction.
- `src/bayesian_last_layer.py`, `src/probabilistic.py`: probabilistic model and closed-form objective.
- `src/training/`: validated configuration, optimization, and evaluation.
- `src/inference.py`: strict schema-3 checkpoint loading and one-pass inference.

The mathematical and architectural decisions are documented in [`docs/bayesian_pipeline.md`](docs/bayesian_pipeline.md).

## Why a Bayesian last layer

Exact posterior inference for a generic nonlinear neural network is not available in closed form. Repeatedly approximating every hidden layer as an independent Gaussian compounds covariance and non-Gaussianity errors. The supported model instead makes the final location layer Bayesian and keeps the feature extractor deterministic:

- posterior location mean and variance are analytical;
- Gaussian posterior KL is analytical;
- the Student-t expected-NLL term uses a deterministic Jensen bound;
- inference is one forward pass;
- epistemic and aleatoric variance remain separate;
- every Bayesian parameter receives a data gradient as well as a KL gradient.

The old full diagonal-ADF model remains in `src/models.py` only for historical research code. The CLI exposes only canonical training and checkpoint inspection; it does not expose the legacy CMA/full-ADF experiment path. The training loop, package-level `BNN`, and schema-3 checkpoints use `BayesianReturnModel`.

## Data contract

Production input is Parquet OHLCV. Rows are canonicalized and checked for duplicate timestamps, mixed market streams, and gaps. Splits are chronological and purge the complete lookback plus target horizon. Normalization and return-clipping statistics are fitted on training data only.

Two continuous targets are supported:

- `forward_return`: the future aggregate log return over `horizon` bars;
- `delayed_reward`: a discounted sum of future log returns. This is path-dependent and is not the same event as “terminal price is higher.” It requires explicit opt-in in configuration.

Binary direction/reversal labels and volatility magnitudes are rejected by the unified return-distribution model rather than being forced through the same output contract.

## Training objective

For latent location `f ~ N(m, v)` and conditional Student-t observation scale `s`, training minimizes

```text
J = U_student_t(y; m, v, s, nu) + KL[q(w) || p(w)] / N
```

where `U_student_t` is a closed-form upper bound on expected Student-t negative log likelihood. The final KL weight is exactly one. A warm-up may change optimization transients, but the declared model does not use a permanently tempered KL coefficient.

Checkpoint selection minimizes validation predictive NLL. Trading PnL, threshold sweeps, correlation, direction accuracy, Brier score, and CRPS are diagnostics; they do not choose the inner-loop checkpoint.

## Usage

```bash
python cli.py train --assets data/BTC_USDT_1m.parquet --device auto
python cli.py train --preset short_directional --assets data/BTC_USDT_1m.parquet
python cli.py inspect results/training_YYYYMMDD_HHMMSS/checkpoint.pt
```

A training command writes `checkpoint.pt`, configuration, history, and final metrics under `results/`. Legacy full-ADF checkpoints are rejected explicitly; retraining is required because their state and probabilistic semantics differ.

## Tests

```bash
pytest -q
```

The focused probabilistic tests cover the Student-t variational bound, analytical last-layer moments, posterior gradients, deterministic inference, configuration invariants, fixed-threshold evaluation, and an end-to-end synthetic training run.

## Current limits

A Bayesian last layer does not represent feature-extractor uncertainty, and the Gaussian-plus-Student-t predictive convolution is moment-matched for reporting probabilities and intervals. These approximations must be judged prospectively with rolling or walk-forward held-out data. No result in this repository establishes profitability.
