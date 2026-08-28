# Mathematics

## 1. Exact static conjugate model

For deterministic neural design vector `h_i` and positive relative noise
standard deviation `r_i`:

```text
sigma^2 ~ InverseGamma(a0, b0)
w | sigma^2 ~ Normal(0, sigma^2 Lambda0^-1)
y_i | w, sigma^2 ~ Normal(h_i^T w, sigma^2 r_i^2)
```

With `R^-1 = diag(r_i^-2)`:

```text
Lambda_n = Lambda_0 + H^T R^-1 H
eta_n    = H^T R^-1 y
m_n      = Lambda_n^-1 eta_n
a_n      = a_0 + N/2
b_n      = b_0 + 1/2 (y^T R^-1 y - eta_n^T m_n)
```

The Schur complement in `b_n` is non-negative in exact arithmetic. The code
rejects a materially negative value and clamps only roundoff-scale negatives;
it never silently manufactures evidence. Cholesky solves are used throughout,
never explicit matrix inversion.

The exact negative log marginal likelihood is:

```text
N/2 log(2 pi)
+ 1/2 log|R|
- 1/2 log|Lambda_0|
+ 1/2 log|Lambda_n|
- a_0 log b_0
+ a_n log b_n
- log Gamma(a_n)
+ log Gamma(a_0)
```

Static training streams the additive sufficient statistics and replays their
exact vector–Jacobian product, giving bounded memory while preserving the same
gradient as the direct full-batch expression up to summation-order roundoff.

## 2. Exact static posterior predictive

For test design `h_*`:

```text
leverage = h_*^T Lambda_n^-1 h_*
nu       = 2 a_n
location = h_*^T m_n
scale^2  = (b_n / a_n) (r_*^2 + leverage)
```

Therefore:

```text
y_* | D ~ StudentT(nu, location, scale)
```

For `a_n > 1`, the exact variance decomposition is:

```text
E[sigma^2 | D] = b_n / (a_n - 1)
aleatoric = E[sigma^2 | D] r_*^2
epistemic = E[sigma^2 | D] leverage
```

There is no Student-t likelihood approximation and no Gaussian/Student-t
moment matching. The Student-t law is the exact posterior predictive obtained
by integrating the Gaussian coefficients and inverse-gamma variance.

## 3. Dynamic coefficient state

The final-layer coefficients follow a variance-scaled random walk:

```text
w_t | w_(t-1), sigma_t^2
    ~ Normal(w_(t-1), sigma_t^2 q Delta_t I)
```

`Delta_t` is elapsed wall-clock time in target-horizon units. If `C_(t-1)` is
the conditional covariance scale, the state prior is:

```text
R_t = C_(t-1) + q Delta_t I
```

For design `h_t` and relative variance `r_t^2`:

```text
Q_t = r_t^2 + h_t^T R_t h_t
f_t = h_t^T m_(t-1)
e_t = y_t - f_t
A_t = R_t h_t / Q_t
```

## 4. Exact beta–gamma stochastic-volatility evolution

Write precision as `phi_t = 1 / sigma_t^2`. If the filtered precision is
`Gamma(a_(t-1), b_(t-1))` in shape/rate form, the multiplicative beta evolution
can be written as:

```text
B_t ~ Beta(delta a_(t-1), (1-delta) a_(t-1))
phi_t = (B_t / delta) phi_(t-1)
```

This gives the exact conjugate forecast prior:

```text
a_t^- = delta a_(t-1)
b_t^- = delta b_(t-1)
```

The one-step forecast is exactly:

```text
y_t | D_(t-1)
  ~ StudentT(2 a_t^-, f_t, sqrt((b_t^- / a_t^-) Q_t))
```

and the observation update is:

```text
m_t = m_(t-1) + A_t e_t
a_t = a_t^- + 1/2
b_t = b_t^- + e_t^2 / (2 Q_t)
```

The covariance-scale update uses Joseph form:

```text
C_t = (I - A_t h_t^T) R_t (I - A_t h_t^T)^T
      + r_t^2 A_t A_t^T
```

Joseph form is algebraically equivalent to the rank-one update but much better
at preserving symmetry and positive semidefiniteness in floating point.

For constant `delta < 1`, the posterior-shape fixed point is
`a = 1 / (2(1-delta))`, and the forecast degrees of freedom approach
`delta / (1-delta)` rather than diverging. This preserves finite tail thickness
and allows volatility shocks to alter subsequent predictive scales. The
configuration enforces `delta > 2/3` and a prior shape that keeps predictive
variance finite.

## 5. Direct training

The neural encoder is warm-started with exact collapsed static evidence and is
then trained on exact chronological predictive density:

```text
L(theta) = -sum_t log p(y_t | y_<t, phi_theta(x_t))
```

The dynamic filter is differentiated directly. Long sequences are split into
checkpointed chunks, but the Bayesian state is passed exactly between chunks;
tests verify chunk-size invariance. Process scale and variance discount are
then coordinate-optimized on the training sequence only using the same exact
prequential density.

“Closed form” here means that all Bayesian integrals, posterior updates, and
predictive densities are analytical. The millions of deterministic neural
encoder parameters are still optimized numerically by gradient descent; no
nonlinear neural network has a closed-form global optimizer.

## 6. Rich-BLL projected eNTK correction

Let `H` be ordinary last-layer features and `J` empirical gradients of the
trained mean map with respect to encoder parameters. Ridge projection gives:

```text
A = (H^T H + lambda I)^-1 H^T J
J ~= H A
```

The corrected feature metric is:

```text
M = I + gamma A A^T
M = L L^T
h_rich = h L
```

Because `M - I` is positive semidefinite, the corrected kernel is no smaller
than the ordinary BLL kernel. Correction eigenvalues are clipped only at an
explicit metric condition-number ceiling before Cholesky factorization.

The transform is fitted only after the encoder is final. No encoder update can
make the stored eNTK projection stale.

## 7. Extrapolation coordinates

The learned TCN summaries use `tanh` for numerical control. Two additional
train-normalized input-distance coordinates are appended:

```text
log(1 + RMS(x))
log(1 + max(abs(x)))
```

They grow slowly but without a hard saturation boundary, giving Bayesian
leverage a deterministic route to increase under gross extrapolation.

## 8. Approximation boundary

Exact:

- static and dynamic Normal–Inverse-Gamma conditioning;
- beta–gamma volatility evolution;
- marginal evidence and prequential Student-t density;
- coefficient/variance integration;
- epistemic and aleatoric decomposition;
- online prediction and update.

Approximate/model-dependent:

- point-estimated TCN weights;
- finite projected eNTK representation of encoder uncertainty;
- random-walk and beta-discount assumptions about markets.

No numerical sampling is used to obscure that boundary.
