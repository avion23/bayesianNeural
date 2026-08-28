# Mathematics

## Model

For a deterministic neural feature vector `phi_i` augmented with a bias and a
deterministic positive relative noise `r_i`, define

```text
sigma^2 ~ InverseGamma(a0, b0)
w | sigma^2 ~ Normal(0, sigma^2 Lambda0^-1)
y_i | w, sigma^2 ~ Normal(phi_i^T w, sigma^2 r_i^2)
```

`Lambda0 = diag(alpha)` is a positive ARD prior precision. The neural backbone,
relative-noise function, and `alpha` are empirical-Bayes hyperparameters.
Conditional on them, all posterior operations below are exact.

## Sufficient statistics

Let `R = diag(r_i^2)` and stack feature rows into `Phi`:

```text
G = Phi^T R^-1 Phi
q = Phi^T R^-1 y
c = y^T R^-1 y
d = log |R|
```

These are additive over observations. Chunking does not change their values.

## Posterior

```text
LambdaN = Lambda0 + G
mN       = LambdaN^-1 q
aN       = a0 + N/2
bN       = b0 + 1/2 (c - q^T mN)
```

Then

```text
sigma^2 | D ~ InverseGamma(aN, bN)
w | sigma^2, D ~ Normal(mN, sigma^2 LambdaN^-1)
```

The marginal posterior of `w` is multivariate Student-t. The implementation
stores `mN`, the Cholesky factor of `LambdaN`, `aN`, and `bN`.

## Exact marginal likelihood

Integrating both `w` and `sigma^2` gives

```text
-log p(y | Phi, R, alpha, a0, b0)
  = N/2 log(2 pi)
  + 1/2 log |R|
  - 1/2 log |Lambda0|
  + 1/2 log |LambdaN|
  - a0 log b0
  + aN log bN
  - lgamma(aN)
  + lgamma(a0).
```

This is the training score. It is not an ELBO and has no KL coefficient. The
network is updated by exact derivatives of this expression.

## Bounded-memory exact gradient

The evidence is a scalar function

```text
L = F(G, q, c, d, alpha).
```

First compute the small derivatives

```text
dL/dG, dL/dq, dL/dc, dL/dd, dL/dalpha.
```

For each data chunk, recompute its local sufficient statistics and backpropagate

```text
<dL/dG, G_chunk>
+ <dL/dq, q_chunk>
+ (dL/dc) c_chunk
+ (dL/dd) d_chunk.
```

Summing those vector-Jacobian products is exactly the derivative of `L` because
all statistics are sums. The procedure is checkpointing at the sufficient-
statistic boundary, not stochastic optimization.

## Posterior predictive

For a new design vector `phi_*` and relative noise `r_*`, define

```text
h_* = phi_*^T LambdaN^-1 phi_*.
```

The posterior predictive distribution is exactly

```text
StudentT(
    nu       = 2 aN,
    location = phi_*^T mN,
    scale^2  = (bN/aN) (r_*^2 + h_*)
).
```

For `aN > 1`, its variance is

```text
Var[y_* | D] = bN/(aN - 1) (r_*^2 + h_*).
```

The implementation reports the decomposition

```text
aleatoric = bN/(aN - 1) r_*^2
epistemic = bN/(aN - 1) h_*.
```

The Student-t CDF provides `P(y_* > 0)`. Intervals use Student-t quantiles, not
Gaussian multipliers.

## Exactness statement

Exact:

- conjugate posterior over the complete final layer and global variance;
- collapsed evidence;
- posterior predictive Student-t;
- full last-layer covariance;
- gradients of evidence through sufficient statistics;
- CDF, NLL, and CRPS up to ordinary floating-point special-function error.

Not Bayesian-integrated:

- nonlinear backbone parameters;
- relative-noise-network parameters;
- ARD hyperparameters.

Those are point estimates chosen by exact evidence. A generic finite nonlinear
all-layer BNN has no closed-form posterior. Any method claiming otherwise must
be using a restricted architecture or an approximation such as linearization,
Laplace, assumed-density propagation, or variational moment matching.
