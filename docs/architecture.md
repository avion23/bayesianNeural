# Architecture

## Data flow

```text
Parquet OHLCV stream
        |
        v
strict ordering / identity / OHLCV validation
        |
        v
five causal bar features
        |
        v
forward-return examples; remove every gap-crossing interval
        |
        v
purged chronological train / validation / test
        |
        v
non-overlapping targets + train-only robust scaling
        |
        v
causal depthwise-dilated TCN
        |
        +-----------------------------+
        |                             |
        v                             v
last/mean/slope representation     bounded relative-noise ratios
+ extrapolation coordinates
        |
        v
exact static NIG evidence warm start
        |
        v
exact dynamic beta-gamma prequential training
        |
        v
freeze final encoder
        |
        v
deterministic chronological + k-center Rich-BLL eNTK projection
        |
        v
exact posterior reconditioning
        |
        v
training-only process/discount evidence optimization
        |
        v
chronological baselines, ablations, validation, one test report
```

## Modules

### `data.py`

Owns one market-stream contract, causal features, forward targets, gap removal,
purged splits, scale-only target normalization, and timestamp-derived state
transitions. It has no model, optimizer, checkpoint, or filesystem cache.

### `model.py`

Owns the causal TCN, extrapolation coordinates, bounded relative-noise map,
Rich feature transform, two bounded dynamic hyperparameters, and explicit
static/dynamic posterior buffers. It does not load data or persist artifacts.

### `probability.py`

The trusted mathematical core:

- exact static Normal–Inverse-Gamma evidence and posterior;
- exact static Student-t prediction;
- exact dynamic state prediction and Joseph update;
- exact beta–gamma variance discount;
- Student-t density, CDF, quantile, and CRPS;
- bounded scalar transforms;
- structural and positive-semidefinite state validation.

### `rich.py`

Fits the deterministic projected empirical-NTK correction. It selects a
chronological backbone and fills the remaining bounded anchor budget by
farthest-point coverage in ordinary BLL feature space. The correction is
symmetrized, projected onto the PSD cone, condition-capped, and Cholesky
factorized.

### `training.py`

Imperative shell:

1. streamed exact static evidence and replayed VJP;
2. checkpointed exact chronological filter training;
3. training-only coordinate optimization of process scale and variance
   discount;
4. final Rich projection after encoder freeze;
5. exact posterior reconditioning and ablation collection.

Validation selects neural parameters by predictive NLL. Test data is never used
for optimization, Rich anchors, calibration, or threshold selection.

### `evaluation.py`

Reports proper scores, PIT and interval calibration, event probabilities,
uncertainty diagnostics, fixed-policy metrics, and deltas against:

- static unconditional Student-t;
- exact dynamic beta-gamma intercept-only model;
- ordinary static BLL;
- ordinary dynamic BLL;
- Rich static BLL;
- final Rich dynamic model.

### `checkpoint.py`

Strict tensor-only schema, safe `weights_only` loading, posterior validation,
elapsed-time transition calculation, deterministic prediction, and exact online
updates. Incompatible schemas fail rather than receiving wrappers.

### `progress.py` and `tuning.py`

`progress.py` owns the separate tensor-only atomic resume state and identity
manifest; it never changes the public schema-6 checkpoint. `tuning.py` runs a
deterministic process-scale/variance-discount grid on calibration followed by
validation, using the existing exact Bayesian/Rich state and reporting a
diagnostic rather than a final test claim.

## State ownership

Neural and dynamic hyperparameters are ordinary `nn.Parameter` objects. The
conditioned Bayesian state is explicit buffer data:

```text
static_mean
static_precision_cholesky
static_variance_shape
static_variance_scale

dynamic_mean
dynamic_covariance_scale
dynamic_variance_shape
dynamic_variance_scale

rich_transform
```

There are no globals, service locators, hidden inference modes, or model-owned
filesystem side effects.

## Numerical policy

- Bayesian matrices and sufficient statistics use float64.
- Cholesky solves replace explicit inversion.
- Static Schur complements fail closed when materially negative.
- Dynamic covariance uses Joseph form and boundary PSD checks.
- Rich metrics have an explicit maximum condition number.
- Process standard deviation and variance discount live in open bounded
  intervals.
- Student-t CDF tests cover heavy-tail and Gaussian-limit regimes against
  SciPy.

## Complexity

Let `N` be examples, `d` Bayesian-head dimension, `P` encoder parameters, and
`K` Rich anchors.

```text
static sufficient statistics:  O(N d^2), memory O(d^2)
dynamic filtering:             O(N d^2), memory O(d^2)
Rich Jacobian work:             O(K P), streamed memory O(d P + K d)
Rich projection:                O(K d P + K d^2 + d^3)
one prediction:                 O(d^2)
one online update:              O(d^2)
```

`K` is explicit and bounded. Production inference never computes Jacobians.

- Explicit CPU thread pinning during training; caller state is restored.
