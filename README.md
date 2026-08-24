# bayesianNeural

A deterministic, sampling-free Bayesian return-forecasting pipeline for time-ordered market data.

The supported path estimates a **conditional distribution of a future continuous return**. It does not treat a point forecast, direction hit rate, or validation PnL as a posterior. The model uses a deterministic feature extractor, a dense full-covariance Gaussian Bayesian last layer for return location, a deterministic Student-t scale head, and one analytical forward pass. The production path contains no Monte Carlo integration.

## Architecture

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
Deterministic MLP -> fixed-L2 feature vector
    |                         |
    |                         +-> conditional Student-t scale
    v
Full-covariance Gaussian Bayesian location head
    |
    v
exact location moments + deterministic Student-t bound
    |
    +-> predictive NLL / CRPS / calibration diagnostics
    +-> fixed-threshold, fee-aware strategy diagnostics
```

The supported modules have narrow responsibilities:

- `src/market_data.py`, `src/preprocessing.py`, `src/data_preparation.py`: causal data, targets, purged splits, and train-fitted normalization.
- `src/bayesian_last_layer.py`: deterministic feature map plus dense Gaussian Bayesian linear head.
- `src/probabilistic.py`: Student-t NLL, the closed-form variational bound, and CRPS.
- `src/target_distribution.py`: the only normalized-target-to-raw-return transform used by evaluation and inference.
- `src/training/`: validated configuration, optimization, proper-score checkpoint selection, and calibration.
- `src/inference.py`: strict schema-4 loading and raw-return inference.

The mathematical audit and design rationale are in [`docs/bayesian_pipeline.md`](docs/bayesian_pipeline.md).

## Why this model

Exact Bayesian inference for a generic nonlinear neural network is not closed form. Repeated diagonal Gaussian projection through every hidden layer discards dependence and compounds approximation error. Under the no-Monte-Carlo constraint, the smallest honest model is a deterministic feature extractor with a Bayesian last layer:

- `q(w) = N(mu, L L^T)` has a dense covariance, including correlations between final-layer weights;
- location mean and variance are exact conditional on the learned feature vector;
- Gaussian posterior KL is analytical;
- the Student-t expected-NLL term uses a deterministic Jensen upper bound;
- inference is one forward pass;
- epistemic and aleatoric uncertainty remain separate;
- every posterior parameter receives both data and KL gradients.

The old full diagonal assumed-density model remains only as historical research code. The supported CLI, training loop, package-level `BNN`, and schema-4 checkpoints use `BayesianReturnModel`. Legacy and schema-3 checkpoints are rejected rather than interpreted under different mathematics.

## Data and target contract

Production input is Parquet OHLCV. Rows are canonicalized and checked for duplicate timestamps, mixed market streams, and gaps. Splits are chronological and purge the complete lookback plus target horizon. Feature, clipping, and target-normalization statistics are fitted on training data only.

The default target is `forward_return`: the aggregate future log return over `horizon` bars. `delayed_reward`, a discounted path-dependent sum of future log returns, remains available only through explicit opt-in. Binary direction/reversal labels and volatility magnitudes are rejected by the unified return-distribution model.

The network is trained in normalized target coordinates. `src/target_distribution.py` transforms location, scale, variance, intervals, and `P(return > 0)` back into raw log-return units. This avoids using zero in normalized space as though it were zero economic return.

## Objective and model selection

For latent location `f ~ N(m, v)` and conditional Student-t observation scale `s`, training minimizes

```text
J = U_student_t(y; m, v, s, nu) + KL[q(w) || p(w)] / N
```

`U_student_t` is a closed-form upper bound on expected Student-t negative log likelihood. The final KL coefficient is one; permanently underweighted KL is rejected as tempered rather than ordinary Bayes.

Checkpoint selection minimizes validation predictive NLL. The scheduler and early stopping use the same score. Correlation, direction accuracy, Brier score, CRPS, threshold sweeps, turnover, and fee-adjusted PnL are diagnostics. A threshold sweep cannot rewrite the fixed policy or select an inner-loop checkpoint.

After checkpoint selection, one scalar uncertainty multiplier is fitted on validation CRPS. Final claims still require untouched later data or prospective operation.

## Installation and use

```bash
python -m pip install -e '.[test]'
pytest -q

python cli.py train --assets data/BTC_USDT_1m.parquet --device auto
python cli.py train --preset short_directional --assets data/BTC_USDT_1m.parquet --seed 7
python cli.py inspect results/training_YYYYMMDD_HHMMSS/checkpoint.pt
```

Training writes a schema-4 checkpoint, configuration, history, and final metrics below `results/`. The optimizer itself returns in-memory artifacts; filesystem persistence belongs to the CLI.

## Tests

The focused probabilistic suite checks:

- the Student-t bound against deterministic Gauss-Hermite quadrature;
- dense-covariance location moments and analytical KL gradients;
- deterministic repeated training and inference;
- normalized-to-raw distribution transforms and sign probabilities;
- configuration and checkpoint-schema invariants;
- fixed-threshold evaluation and diagnostic-only sweeps;
- an end-to-end synthetic training run without optimizer filesystem side effects.

## Limits

The feature extractor is still a point estimate, so last-layer uncertainty generally understates uncertainty caused by representation drift. The dense Gaussian posterior is unimodal. The reported predictive Student-t is a moment match to the Gaussian-location/Student-t convolution, not the exact convolution. Static Bayesian uncertainty also does not solve financial non-stationarity. These are model limits and must be measured with rolling or walk-forward held-out periods; nothing in this repository establishes profitability.
