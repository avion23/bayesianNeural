# bayesianNeural

A causal, sampling-free Bayesian neural return model with:

- a deterministic causal temporal convolutional encoder;
- exact static and dynamic Normal–Inverse-Gamma Bayesian linear inference;
- exact beta–gamma stochastic-volatility evolution;
- exact Student-t posterior predictive distributions;
- direct differentiable collapsed-evidence and prequential training;
- a deterministic Rich-BLL projected empirical-NTK correction;
- closed-form online coefficient and volatility updates;
- no Monte Carlo, dropout sampling, ensembles, particles, or posterior draws.

The code follows an explicit functional-core/imperative-shell split. The
probabilistic core is linear algebra and deterministic special functions; the
shell owns data loading, optimization, checkpoints, and reporting.

## Exactness boundary

Conditional on the learned deterministic feature map, these operations are
analytical:

- integration of every final-layer coefficient, including the bias;
- integration of the global observation variance;
- static marginal likelihood and posterior conditioning;
- dynamic random-walk coefficient filtering;
- beta–gamma precision/volatility evolution;
- one-step Student-t predictive density;
- epistemic/aleatoric variance decomposition;
- deterministic online posterior updates.

The neural encoder is a point estimate. Rich-BLL projects empirical Neural
Tangent Kernel features into the Bayesian-head space to recover part of the
uncertainty omitted by an ordinary last-layer model. That projection is a
controlled deterministic approximation, not exact integration over every
nonlinear network weight.

## Architecture

```text
one validated Parquet OHLCV stream
                |
                v
causal features + gap rejection
                |
                v
purged chronological train / validation / test
                |
                v
non-overlapping targets + train-only normalization
                |
                v
causal depthwise-dilated TCN
                |
       +--------+------------------+
       |                           |
       v                           v
learned last/mean/slope       relative-noise ratios
+ extrapolation coordinates
       |
       v
exact static NIG evidence warm start
       |
       v
exact dynamic beta-gamma prequential training
       |
       v
freeze encoder -> deterministic Rich-BLL eNTK projection
       |
       v
exact posterior reconditioning and online filtering
       |
       v
Student-t location, scale, probability, intervals,
epistemic variance, aleatoric variance, leverage
```

The TCN receptive field must cover the complete input window. Learned summaries
are bounded for numerical control, while `log(1+RMS(input))` and
`log(1+max(abs(input)))` remain slowly unbounded so Bayesian leverage can grow
under gross extrapolation.

## Model

The static Bayesian head is:

```text
sigma^2 ~ InverseGamma(a0, b0)
w | sigma^2 ~ Normal(0, sigma^2 Lambda0^-1)
y_i | w, sigma^2 ~ Normal(h_i^T w, sigma^2 r_i^2)
```

Both `w` and `sigma^2` are integrated exactly. The result is an exact Student-t
predictive law, not a Student-t likelihood approximation or moment match.

The dynamic coefficient state is:

```text
w_t | w_(t-1), sigma_t^2
    ~ Normal(w_(t-1), sigma_t^2 q Delta_t I)
```

`Delta_t` is measured from timestamps in target-horizon units. Missing elapsed
time increases process uncertainty instead of being treated as one ordinary
step.

Global precision follows a conjugate beta–gamma discount evolution. With
`0 < delta < 1`, the forecast parameters are:

```text
a_t^- = delta a_(t-1)
b_t^- = delta b_(t-1)
```

This preserves exact Student-t forecasting while preventing degrees of freedom
from growing without bound and allowing volatility shocks to affect subsequent
predictive scales.

## Training objective

Static warm start minimizes exact collapsed negative log marginal likelihood.
Dynamic training minimizes exact chronological predictive density:

```text
loss(theta) = -sum_t log p(y_t | y_<t, phi_theta(x_t))
```

The dynamic filter is differentiable and checkpointed in chronological chunks.
Training pins PyTorch CPU algebra to the configured thread count (one by default)
to avoid oversubscription on the small trusted matrices and restores the caller
setting afterward.
Tests verify that changing chunk size does not change the objective or final
Bayesian state beyond floating-point summation tolerance. Process scale and
variance discount are subsequently coordinate-optimized on training data only
using the same exact prequential likelihood.

“Closed form” refers to the Bayesian integrals and posterior updates. The
nonlinear encoder parameters are still optimized numerically; there is no
closed-form global optimizer for a finite nonlinear neural network.

## Rich-BLL correction

Ordinary BLLs omit uncertainty induced by the encoder. The final trained mean
map is differentiated at deterministic chronological and k-center anchors. Its
empirical NTK features are ridge-projected into the last-layer space:

```text
J ~= H A
M  = I + gamma A A^T
M  = L L^T
h_rich = h L
```

`M-I` is positive semidefinite, so the corrected feature kernel is no smaller
than the ordinary BLL kernel. The metric condition number is capped explicitly.
The transform is fitted only after encoder training ends, so it cannot become
stale.

## Data contract

Input is one Parquet OHLCV stream with strictly increasing unique timestamps,
finite values, valid OHLC relationships, and one market identity after optional
filters.

The sole target is:

```text
y_t = log(close[t + horizon] / close[t])
```

Feature/target intervals crossing gaps are removed. Training, validation, and
test targets may not overlap. Split boundaries purge complete windows and
horizons. All scales are fitted on training data only. Target normalization is
scale-only, preserving the economic zero-return event exactly.

## Evaluation

Checkpoint selection uses validation predictive NLL. The chronological test
period is evaluated once. Threshold sweeps are diagnostic only and cannot
select neural parameters, a checkpoint, or the configured trading policy.

Every report includes:

- NLL, CRPS, PIT, quantile calibration, and interval coverage;
- positive-return log loss, Brier score, and calibration error;
- epistemic, aleatoric, total uncertainty, and leverage;
- fixed-threshold fee-aware policy diagnostics;
- static unconditional Student-t baseline;
- exact dynamic beta–gamma intercept-only baseline;
- ordinary static BLL, ordinary dynamic BLL, and Rich static BLL ablations;
- final Rich dynamic beta–gamma BLL result.

## Installation and test

```bash
python -m pip install -e '.[test]'
pytest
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

Training writes atomic `progress.json`, rotating `progress_state.pt` and
`progress_state.1.pt`, and partial `history.json` files in the output directory.
Resume an interrupted run with
the same data and configuration:

```bash
bayesian-neural train --resume \
  --data data/BTC_USDT_1m.parquet --config config.example.json \
  --exchange binance --symbol BTC_USDT --output results/btc
```

Exact process/variance tuning is a validation-only diagnostic and leaves the
public checkpoint untouched:

```bash
bayesian-neural tune-dynamic results/btc/checkpoint.pt \
  --data data/BTC_USDT_1m.parquet --output results/btc/dynamic_tuning.json
```

## Prediction

```bash
bayesian-neural predict results/btc/checkpoint.pt \
  --data data/latest_BTC_USDT_1m.parquet \
  --exchange binance \
  --symbol BTC_USDT
```

The checkpoint stores the timestamp of the conditioned dynamic state. Online
prediction scales coefficient-process uncertainty by elapsed time; observation
updates modify only explicit Bayesian state.

## Documentation

- [`docs/criteria.md`](docs/criteria.md): criteria, candidate matrix, decision,
  and acceptance gates.
- [`docs/architecture.md`](docs/architecture.md): module boundaries, state, and
  complexity.
- [`docs/mathematics.md`](docs/mathematics.md): exact evidence, filter, and
  beta–gamma equations.
- [`docs/research.md`](docs/research.md): relation to current sampling-free
  Bayesian research.

## Status

This is a frontier-oriented architecture, not an empirical claim that it is
already the world’s best forecasting model. Such a claim requires prospective,
multi-market comparison against official VBLL, Rich-BLL, deterministic
linearized Laplace, Variance Backpropagation, GP-neuron models, and strong
non-neural dynamic baselines. The repository supplies the exact model,
ablations, invariants, and evaluation contract needed to make that comparison
without hiding approximations or selection leakage.
