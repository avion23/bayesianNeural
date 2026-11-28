# Mathematics

## 1. Targets

Let `p_t` be the raw close price at bar `t`.  Define the future close log
returns after an input window ending at `t` as

```text
r_i = log(p_(t+i+1) / p_(t+i)),  i = 0, ..., H-1.
```

`RunConfig.target_mode` selects one of two targets derived from raw close prices:

```text
log_realized_volatility:   y_t = log(max(mean(r_i^2), 1e-24))
delayed_return:            y_t = sum(i=0..H-1) gamma^i r_i
```

## 2. Causal features and analytical moment propagation

Alongside the six per-bar OHLCV log-return features, optional causal trailing
horizons supply gap-rate-normalized close realized variance (`rv_horizons`),
Garman–Klass + overnight-jump intrabar variance (`gk_horizons`):

```text
gk_t = (log(O_t / C_(t-1)))^2 + 0.5 * (log(H_t / L_t))^2 - (2 ln 2 - 1) * (log(C_t / O_t))^2,
```

and downside semivariance (`semivariance_horizons`, `r_t^2 * 1_{r_t < 0}`).

For a factorized Gaussian linear layer `W_jk ~ N(mu_jk, s_jk^2)`,
`b_j ~ N(mu_bj, s_bj^2)` with `s = std_floor + softplus(rho)` and diagonal
Gaussian input moments `(m_k, v_k)`:

```text
mean_j = sum_k mu_jk m_k + mu_bj
var_j  = sum_k [s_jk^2 m_k^2 + (mu_jk^2 + s_jk^2) v_k] + s_bj^2.
```

For the NPN activation `v(x) = r - q exp(-tau x^2 / 2)` (`r=1, q=2, tau=1`),
both `E[v(X)]` and `Var[v(X)]` are evaluated analytically in closed form via
completing the square (`d_1 = 1 + tau v`, `d_2 = 1 + 2 tau v`, using the exact
non-negative log-ratio identity `0.5 * log1p(tau^2 v^2 / d_2)` to prevent
float32 cancellation at small `v`).

## 3. Monotone variance head and variational ELBO objective

Let `(m_mu, v_mu)` and `(m_a, v_a)` be the propagated output moments (summing
the deep NPN stack, the ZCA-whitened deterministic-input `summary_skip`, and the
variance-only `vov_head`).  Aleatoric variance uses a monotone bounded sigmoid
mapping `[LOG_VARIANCE_MIN, LOG_VARIANCE_MAX] = [-6, 4]` with the
Spiegelhalter–Lauritzen probit moment:

```text
p_sig              = sigmoid(m_a / sqrt(1 + (pi / 8) * max(v_a, 0)))
aleatoric_variance = variance_floor + exp(-6 + 10 * p_sig)
epistemic_variance = max(v_mu, 0)
total_variance     = aleatoric_variance + epistemic_variance.
```

Training minimizes the analytical variational expected NLL plus warmed KL:

```text
L_ELBO = 1/2 [log(2 pi aleatoric_variance)
              + ((y - mean)^2 + epistemic_variance) / aleatoric_variance]
         + beta_e * KL(q || p) / N_eff,
```

which penalizes epistemic variance on observed training data instead of allowing
epistemic spread to substitute for aleatoric noise, while evaluation scores the
marginal predictive density `Normal(mean, total_variance)` via Gaussian NLL and
CRPS.  After burn-in, each layer's weight prior variance `prior_std^2` updates
once per epoch via damped Inverse-Gamma Empirical Bayes (`eb_update`).

## 4. Gauss–Hermite marginalized up/down probabilities

In `fair_value.py`, for log move `x` and remaining horizon volatility posterior
`log(sigma) ~ Normal(log(sigma_rem), s_log^2)`, `prob_up` integrates
`Phi(x / sigma)` analytically using 16-node Gauss–Hermite quadrature without
Monte Carlo sampling.

## 5. Splits and normalization

Train, validation, and test splits are chronological and purged across complete
feature-and-target spans.  Feature centers, Gaussian-consistent IQR/std scales,
and target center/scale (centering single-sign `log_realized_volatility` targets
on train) are fitted on training examples only.
