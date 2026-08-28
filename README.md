# bayesianNeural

An exact-evidence, sampling-free Bayesian neural-linear model for forward market returns.

The finite neural feature extractor is deterministic. The complete final linear
layer, including its bias, is Bayesian. Its weight vector and the global
observation variance use a conjugate Normal-Inverse-Gamma model, so training
integrates them analytically and inference returns an exact Student-t posterior
predictive conditional on the learned feature and relative-noise functions.
There is no Monte Carlo, dropout, ensemble, sampled ELBO, variational posterior,
or repeated prediction pass.

## Architecture

```text
one validated Parquet market stream
                |
                v
causal OHLCV features and forward-return targets
                |
                v
purged chronological train / validation / test split
                |
                v
training-only robust normalization
                |
                v
 deterministic temporal MLP + last-bar residual path
                |                         |
                |                         +-> relative-noise head r(x)
                v
        fixed-RMS feature vector phi(x)
                |
                v
 Normal-Inverse-Gamma Bayesian linear head
                |
                +-> exact collapsed log evidence
                +-> exact full-covariance weight posterior
                +-> exact Student-t posterior predictive
```

The implementation is deliberately small:

- `bayesian_neural/data.py` owns the market-data contract, causal features,
  gap rejection, windows, purged splits, and train-fitted normalization.
- `bayesian_neural/model.py` owns the deterministic feature/noise functions and
  the conditioned Bayesian-head state.
- `bayesian_neural/probability.py` contains the conjugate evidence, posterior,
  predictive Student-t, CDF, quantiles, NLL, and CRPS.
- `bayesian_neural/training.py` accumulates sufficient statistics, differentiates
  exact evidence, replays its exact vector-Jacobian product in bounded memory,
  conditions the posterior, and performs proper-score checkpoint selection.
- `bayesian_neural/evaluation.py` reports proper scores, calibration, and a
  fixed fee-aware policy without allowing PnL to select the checkpoint.
- `bayesian_neural/checkpoint.py` owns the strict schema and one-pass inference.

See [`docs/architecture.md`](docs/architecture.md) and
[`docs/mathematics.md`](docs/mathematics.md).

## What is closed form

For design vector `phi(x)`, relative observation scale `r(x)`, diagonal prior
precision `alpha`, global variance `sigma^2`, and target `y`:

```text
sigma^2 ~ InverseGamma(a0, b0)
w | sigma^2 ~ Normal(0, sigma^2 diag(alpha)^-1)
y | w, sigma^2, x ~ Normal(phi(x)^T w, sigma^2 r(x)^2)
```

Given the deterministic feature and relative-noise functions, the repository
computes exactly:

- the full-covariance posterior over every final-layer weight and bias;
- the posterior over global observation variance;
- the collapsed log marginal likelihood used to train the backbone;
- the posterior predictive Student-t location, scale, degrees of freedom,
  epistemic variance, aleatoric variance, CDF, and intervals;
- gradients of the exact marginal likelihood through all sufficient statistics.

The training set is processed in chunks, but chunking is only an associative
sum of sufficient statistics. It is not minibatch variational inference. A
regression test compares the bounded-memory two-pass gradient with the full
in-memory evidence graph parameter by parameter.

## Exactness boundary

This is a Bayesian neural network in the neural-linear or Bayesian-last-layer
sense. The final layer and global variance are fully Bayesian; the nonlinear
backbone and relative-noise function are empirical-Bayes point estimates found
by maximizing exact marginal likelihood.

A generic finite nonlinear network with all weights Bayesian does not have an
exact closed-form posterior. Calling deep moment propagation, variational
linearization, or Laplace inference “fully exact” would be false. Exact
whole-network alternatives require a restricted model such as an infinite-width
NNGP/NTK Gaussian process and generally scale poorly with the number of
observations. This repository chooses the largest tractable exact conjugate
core that remains practical for long market histories.

## Training objective

Let `R = diag(r_i^2)`, `Phi` be the design matrix, and
`Lambda0 = diag(alpha)`. Define

```text
LambdaN = Lambda0 + Phi^T R^-1 Phi
mN       = LambdaN^-1 Phi^T R^-1 y
aN       = a0 + N/2
bN       = b0 + 1/2 (y^T R^-1 y - mN^T LambdaN mN)
```

The exact negative log evidence is

```text
N/2 log(2 pi)
+ 1/2 log|R|
- 1/2 log|Lambda0|
+ 1/2 log|LambdaN|
- a0 log b0 + aN log bN
- lgamma(aN) + lgamma(a0).
```

No posterior samples or Jensen/ELBO approximation are used. Cholesky solves are
used throughout; covariance matrices are never explicitly inverted in the
training path.

For a new point, the exact posterior predictive is

```text
StudentT(
    df       = 2 aN,
    location = phi_*^T mN,
    scale^2  = (bN/aN) [r_*^2 + phi_*^T LambdaN^-1 phi_*]
).
```

## Data contract

The production input is one Parquet OHLCV stream. Optional `exchange` and
`symbol` filters must reduce it to one identity. The data layer rejects:

- unordered or duplicate timestamps;
- invalid OHLC relationships or non-positive prices;
- non-finite values;
- feature windows or targets that cross timestamp gaps;
- empty train, validation, or test periods.

The target is exactly

```text
log(close[t + horizon] / close[t]).
```

It is normalized by a training-fitted positive scale only. Zero normalized
return therefore remains zero economic return, so `P(return > 0)` is the event
actually reported by inference.

## Evaluation protocol

```text
training period   -> exact-evidence parameter updates
validation period -> predictive Student-t NLL checkpoint selection
validation period -> diagnostic threshold sweep only
held-out test     -> one untouched final report
```

Reports include predictive NLL, CRPS, directional log loss, Brier score,
80%/95% coverage, interval width, epistemic/aleatoric decomposition, and one
fixed fee-aware policy. Every report is compared with a train-fitted exact
unconditional Student-t baseline.

No result in this repository establishes a trading edge. “Best in the world” is
an empirical benchmark claim, not an architectural label. The required benchmark
ladder is documented in [`docs/state_of_the_art.md`](docs/state_of_the_art.md).

## Install and run

```bash
python -m pip install -e '.[test]'
pytest

bayesian-neural train \
  --asset data/BTC_USDT_1m.parquet \
  --checkpoint checkpoints/btc.pt \
  --config config.example.json

bayesian-neural inspect checkpoints/btc.pt

bayesian-neural predict \
  --checkpoint checkpoints/btc.pt \
  --asset data/BTC_USDT_1m.parquet
```

Schema-1 and schema-2 checkpoints are intentionally incompatible. Their
posterior and likelihood semantics differ, so retraining is required.

## Tests

The focused suite verifies:

- collapsed evidence against SciPy's multivariate Student-t density;
- conjugate posterior and predictive moments against direct matrix algebra;
- Student-t CDF and CRPS against SciPy;
- bounded-memory evidence gradients against one full autograd graph;
- causal gap and split invariants;
- deterministic repeated training;
- strict checkpoint round trips;
- absence of posterior-sampling inference paths.

## Current research limit

A standard Bayesian last layer ignores uncertainty in the learned feature
extractor. The most relevant next extension is a deterministic projected-NTK
feature correction, which can enrich epistemic covariance while retaining an
`O(N r^2 + r^3)` conjugate posterior in an `r`-dimensional feature space. It
should be integrated only after it beats this exact baseline on untouched
rolling periods, proper scores, calibration, and runtime.
