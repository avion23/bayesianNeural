# Architecture

## Design target

The system estimates a conditional distribution for a forward log return from
one causal market window. It must satisfy four hard constraints:

1. Bayesian posterior uncertainty must be represented explicitly.
2. Training and inference must not use Monte Carlo.
3. The probabilistic core must have a closed-form posterior and evidence.
4. Data leakage and validation reuse must fail closed.

The resulting model is a collapsed Bayesian neural-linear model: a deterministic
neural representation followed by an exact conjugate Bayesian layer.

## Components

```text
+-------------------------+
| data.py                 |
| market contract         |
| causal features         |
| gaps / windows / splits |
| train-only normalizer   |
+------------+------------+
             |
             v
+-------------------------+
| model.py                |
| deterministic features  |
| relative noise r(x)     |
| posterior buffers       |
+------------+------------+
             |
             v
+-------------------------+
| probability.py          |
| exact evidence          |
| exact NIG posterior     |
| exact Student-t predict |
+------------+------------+
             |
             v
+-------------------------+
| training.py             |
| sufficient statistics   |
| exact evidence VJP      |
| validation NLL select   |
+------------+------------+
             |
       +-----+-----+
       |           |
       v           v
 evaluation.py   checkpoint.py
 proper scores   strict persistence
 fixed policy    one-pass inference
```

## Data flow

No module reaches backwards across this graph. `probability.py` knows nothing
about market data or files. `model.py` knows nothing about split boundaries.
`training.py` owns mutation of optimizer and posterior state. `checkpoint.py`
owns persistence. This is the functional-core / imperative-shell split in a
small procedural form.

## Training pass

Each epoch is deterministic:

```text
pass 1, no graph:
    for each contiguous chunk
        phi, r = network(x)
        G += phi^T R^-1 phi
        q += phi^T R^-1 y
        c += y^T R^-1 y
        d += log|R|

small dense operation:
    differentiate exact evidence with respect to G, q, c, d and alpha

pass 2, graph enabled:
    replay each chunk
    contract local statistics with those exact derivatives
    accumulate the exact vector-Jacobian product into network parameters

update deterministic parameters
recompute sufficient statistics
condition exact posterior by Cholesky solve
score validation posterior predictive
```

The second pass is algebraically equivalent to differentiating one full graph.
It exists only to cap activation memory. The test suite checks this equivalence.

## Posterior state

The model stores:

```text
posterior_mean                 [r]
posterior_precision_cholesky   [r, r]
posterior_variance_shape       scalar
posterior_variance_scale       scalar
posterior_fitted               boolean
```

The posterior covariance is not a trainable parameter. It is derived from all
training observations. ARD prior precisions are positive empirical-Bayes
hyperparameters and cover every weight plus the bias.

## Numerical rules

- Cholesky factorization is the only matrix factorization in the posterior path.
- Training never calls a general matrix inverse.
- Sufficient statistics use float64 on CPU and CUDA.
- MPS uses float32 because its float64 support is incomplete; jitter remains
  part of the effective prior precision.
- Features are RMS-normalized before the Bayesian prior to remove scale
  non-identifiability.
- The relative-noise head is regularized around geometric scale one; the
  integrated global variance owns the overall observation scale.
- Checkpoints fail closed on schema or feature-contract mismatch.

## Complexity

Let `N` be the number of training examples and `r` the Bayesian design width.

```text
feature evaluation: O(N * backbone_cost)
sufficient stats:   O(N r^2)
posterior solve:     O(r^3)
posterior memory:    O(r^2)
inference:           one backbone pass + O(r^2)
```

There is no dependence on a number of posterior draws.

## Intentionally absent

- full-network mean-field Gaussian weights;
- diagonal assumed-density propagation;
- Monte-Carlo dropout;
- posterior ensembles;
- sampled variational objectives;
- CMA or threshold-based checkpoint selection;
- compatibility adapters for mathematically incompatible checkpoints;
- filesystem writes from the optimizer core.
