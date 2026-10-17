# Mathematics

## 1. Targets

Let `p_t` be the raw close price at bar `t`.  Define the future close log
returns after an input window ending at `t` as

```text
r_i = log(p_(t+i+1) / p_(t+i)),  i = 0, ..., H-1.
```

`RunConfig.target_mode` selects one of two targets, both computed from raw
close prices before any feature normalization or clipping.  No source reward
field participates in either target.

```text
delayed_return:            y_t = sum(i=0..H-1) gamma^i r_i
log_realized_volatility:   y_t = log(max(mean(r_i^2), floor))
```

The `delayed_return` defaults are `H=549` and `gamma=0.9998`.
`log_realized_volatility` uses the same `H` and ignores `gamma` for target
construction; the mean squared return is floored (`1e-24`) before the
logarithm.

## 2. Causal feature moments

For each transition `t -> t+1`, the five base features are the log returns of
open, high, low, close, and floored volume.  The sixth is the previous row's
close log return.  A window ending at `t` contains only transitions through
`t`; its target starts at `t -> t+1`.

For a factorized Gaussian linear layer with independent weight posterior

```text
W_jk ~ N(mu_jk, s_jk^2),   b_j ~ N(mu_bj, s_bj^2)
```

and independent diagonal Gaussian input moments `(m_k, v_k)`,

```text
mean_j = sum_k mu_jk m_k + mu_bj
var_j  = sum_k [s_jk^2 m_k^2 + (mu_jk^2+s_jk^2) v_k] + s_bj^2.
```

The NPN activation applies its scalar Gaussian moment integrals to each
coordinate.  Hidden coordinates are then treated as independent again.  This
diagonal ADF step is an approximation: covariance and non-Gaussian dependence
between coordinates are discarded.

## 3. Predictive Gaussian

The final layer emits two diagonal Gaussian latent moments.  For input `x`,
let `m_mu` be the first output mean, `v_mu` its propagated uncertainty, and let
`m_a` and `v_a` be the mean and variance of the second output, which is a
latent log conditional variance:

```text
mean                  = m_mu
epistemic_variance     = max(v_mu, 0)
aleatoric_variance     = variance_floor + exp(m_a + v_a / 2)
total_variance         = aleatoric_variance + epistemic_variance.
```

The exponential parameterizes conditional noise as `exp(a)`.  Since `a` is
Gaussian under the propagated moments, `exp(m_a + v_a / 2)` is its exact
expected conditional variance; the implementation upper-clamps this log
moment before exponentiation to avoid floating-point overflow.  The
uncertainty of the mean remains the epistemic component, while expected
conditional noise (including uncertainty in its log-variance head) remains
aleatoric.

The predictive density used for training is

```text
p(y | x) = Normal(mean, total_variance)
NLL      = 1/2 [log(2 pi total_variance)
                + (y - mean)^2 / total_variance].
```

The Gaussian CRPS is computed analytically from
`z=(y-mean)/std`, `Phi(z)`, and `phi(z)`:

```text
CRPS = std [ z(2 Phi(z)-1) + 2 phi(z) - 1/sqrt(pi) ].
```

## 4. Factorized posterior regularization

Each layer uses a factorized Gaussian posterior `q` and elementwise Gaussian
prior `p = Normal(prior_mean, prior_std^2)` per weight, with `prior_mean`
defaulting to zero and an optional per-weight map available (exposed as
`concept_priors`; biases always use the zero-mean scalar prior).  Its
analytical KL is

```text
KL(q || p) = 1/2 sum [log(prior_var / post_var)
                      + (post_var + (post_mean - prior_mean)^2)/prior_var - 1].
```

For epoch `e`, the optimization loss is

```text
mean_batch_NLL + beta_e * sum_layers KL / N_train,
beta_e = kl_weight * min(1, e / kl_warmup_epochs).
```

When `kl_warmup_epochs` is zero, `beta_e = kl_weight` from the first epoch.

The likelihood and KL are analytical; AdamW performs the numerical parameter
optimization.  No posterior draw is needed for either training or inference.

## 5. Splits and scaling

Examples are chronological and target intervals are separated by at least
`H` bars.  Train, validation, and test boundaries purge complete input and
future intervals.  Feature centers/scales and the positive target scale are
computed on train examples only.  Target scaling is multiplicative, so the
zero-return direction boundary is unchanged.
