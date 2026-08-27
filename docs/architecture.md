# Architecture and invariants

## Design goal

Estimate a conditional forward-return distribution with no random integration and with one reviewable production path.

```text
p(r[t,t+H] | x[t-W+1:t], D_train)
```

The implementation follows a functional-core / imperative-shell split.

```text
pure core                         imperative shell
-------------------------------   ---------------------------
feature equations                 Parquet loading
window/target alignment           DataLoader iteration
Student-t functions               optimizer steps
Gaussian posterior moments        atomic checkpoint writes
KL and loss bound                 CLI parsing
metrics
```

## Module boundaries

### `baseline.py`

Fits one unconditional Student-t location/scale distribution on training targets. Validation and test reports must show whether the conditional model improves proper scores over this reference.

### `config.py`

Owns every supported knob and rejects unknown JSON keys. There are no hidden defaults in training code.

### `data.py`

Owns timestamp ordering, OHLCV validation, feature construction, target alignment, gap exclusion, chronological boundaries, and train-fitted normalization.

It emits plain contiguous arrays. It does not know about optimizers or checkpoints.

### `probability.py`

Owns pure numerical functions:

```text
positive Student-t scale
Student-t NLL
sampling-free expected-NLL bound
Student-t CDF and quantiles
CRPS
KL warm-up
```

It owns no model state.

### `model.py`

Owns the deterministic feature map and the one Bayesian head. It returns a typed `ModelOutput`; it does not compute trading metrics or write files.

### `evaluation.py`

Owns proper predictive scores, calibration, intervals, sign-event probabilities, and one fixed position rule. Threshold sweeps are labeled diagnostic and cannot alter fixed-policy metrics.

### `training.py`

Owns optimizer sequencing, early stopping, and scheduler state. Checkpoint selection uses validation predictive NLL only. The function returns in-memory artifacts.

### `checkpoint.py`

Owns schema validation, atomic persistence, reconstruction, and raw-market one-pass inference. It does not contain a compatibility branch for old mathematics.

### `cli.py`

Owns user-facing I/O only.

## Invariants

### D1 — Causality

Every feature in a window ending at bar `t` is computable at or before `t`. The target begins after the final feature bar.

### D2 — No split crossing

A training target ends before the training boundary. A validation feature window starts at or after that boundary. The same rule separates validation and test.

### D3 — No gap crossing

A valid example contains no broken timestamp delta between its first feature bar and target-end bar.

### D4 — Train-only statistics

Feature center/scale and target scale are fitted on training examples only.

### D5 — Zero-event preservation

Target normalization divides by a positive scale and never subtracts a location. Hence:

```text
normalized_target > 0  <=>  raw_forward_return > 0
```

### M1 — One Bayesian state

Only `FullCovarianceGaussianHead` owns posterior parameters.

### M2 — Positive covariance

Posterior covariance is always `L L^T`, with a positive softplus diagonal.

### M3 — Fixed prior

The prior does not move during optimization.

### M4 — Ordinary final KL weight

The KL warm-up reaches one. A permanently reduced coefficient is not supported.

### M5 — No stochastic inference

Prediction calls the model exactly once. There is no dropout, posterior draw, sample count, or averaging loop.

### E0 — Baseline accountability

Every validation and test report includes proper-score improvement versus an unconditional Student-t distribution fitted only on training targets.

### E1 — Proper checkpoint selection

Validation predictive NLL selects the checkpoint. PnL, accuracy, correlation, and threshold sweeps do not.

### E2 — Untouched test policy

Calibration is fitted on validation. Test uses the configured threshold once and never runs a threshold sweep.

### C1 — Strict checkpoint schema

A checkpoint has one exact key set, schema version, and feature-name contract. Incompatible checkpoints fail closed.

## Data flow

```text
MarketSeries
  timestamp_ns[N]
  open/high/low/close/volume[N]
          |
          v
features[N-1, 5]
          |
          v
windows[M, W, 5] + raw targets[M]
          |
          v
purged train / validation / test
          |
          v
Normalizer fitted on train
          |
          v
TensorDataset -> BayesianReturnModel -> ModelOutput
```

## Complexity

For final feature width `F`, the Bayesian posterior contains:

```text
mean:        F + 1
Cholesky:   (F + 1)(F + 2) / 2
```

Location moments cost `O(B F^2)` for batch size `B`. Keeping `F` modest makes a dense final covariance practical and avoids the information loss of a diagonal posterior.
