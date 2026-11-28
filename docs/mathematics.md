# Mathematical Specification

## 1. Targets

Given raw positive close prices $p_t$, future log returns over horizon $H$ are
$r_i = \log(p_{t+i+1} / p_{t+i})$ for $i = 0, \dots, H-1$:

```text
log_realized_volatility:  y_t = log(max(mean(r_i^2), 1e-24))
delayed_return:           y_t = sum_{i=0..H-1} gamma^i r_i
```

## 2. Analytical Moment Propagation (Weierstrass / NPN-PFP)

For a factorized Gaussian linear layer $W_{jk} \sim \mathcal{N}(\mu_{jk}, s_{jk}^2)$,
$b_j \sim \mathcal{N}(\mu_{bj}, s_{bj}^2)$ with $s = \text{std\_floor} + \operatorname{softplus}(\rho)$
and input moments $(m_k, v_k)$:

```text
mean_j = sum_k mu_jk m_k + mu_bj
var_j  = sum_k [s_jk^2 m_k^2 + (mu_jk^2 + s_jk^2) v_k] + s_bj^2
```

At Layer 0 (and deterministic skip heads), $v_k = 0$, so `var_j` is **100% exact**
even when input features are arbitrarily correlated.

### Scalar NPN Moments
Under $v(z) = r - q \exp(-\frac{\tau}{2} z^2)$ ($r=1, q=2, \tau=1$) for $Z \sim \mathcal{N}(\mu, v)$,
completing the square yields exact closed-form moments ($d_1 = 1 + \tau v$, $d_2 = 1 + 2\tau v$):

```text
E[v(Z)]   = r - q * d_1^(-1/2) * exp(-0.5 * tau * mu^2 / d_1)
Var[v(Z)] = q^2 * d_2^(-1/2) * exp(-tau * mu^2 / d_2) * (-expm1(-log_ratio))
log_ratio = 0.5 * log1p(tau^2 * v^2 / d_2) + tau^2 * mu^2 * v / (d_1 * d_2)
```

### Exact Last-Hidden-Layer Bivariate Weierstrass Covariance
At the final hidden layer ($D \le 128$, default $32$), pre-activations acquire
off-diagonal covariance $C_{ij} = \sum_k \mu_{ik} v_k \mu_{jk}$ ($i \ne j$).
The bivariate Gaussian convolution of $\exp(-\frac{\tau}{2}(z_i^2 + z_j^2))$ has exact
determinant $\det_{ij} = d_i d_j - \tau^2 C_{ij}^2 \ge 1$ and cancellation-free off-diagonal
activation covariance:

```text
Cov(v(Z_i), v(Z_j)) = q^2 * e_i * e_j * expm1(Delta_ij)
Delta_ij = -0.5 * log1p(-tau^2 C_ij^2 / (d_i d_j))
           + (0.5 * tau / det_ij) * [2 tau C_ij mu_i mu_j - tau^2 C_ij^2 (mu_i^2/d_i + mu_j^2/d_j)]
```

which propagates into output coordinate $o \in \{0, 1\}$ via $\sum_{i \ne j} W_{\text{out},oi}\,\operatorname{Cov}(h_i, h_j)\,W_{\text{out},oj}$.

## 3. Closed-Form Log-Normal Variance Head & Variational ELBO

For output variance pre-activation $Z_a \sim \mathcal{N}(m_a, v_a)$ mapped onto
$[L_{\min}, L_{\max}] = [-6, 4]$ via $u = \operatorname{sigmoid}(Z_a)$:

```text
scale     = (1 + (pi / 8) * max(v_a, 0))^(-1/2)
u_bar     = sigmoid(m_a * scale)
Var[u]    = u_bar * (1 - u_bar) * (1 - scale)
mu_logv   = L_min + (L_max - L_min) * u_bar
var_logv  = (L_max - L_min)^2 * Var[u]
aleatoric = variance_floor + exp(mu_logv + 0.5 * var_logv)
epistemic = max(v_mu, 0)
total     = aleatoric + epistemic
```

Training minimizes the exact variational expected Gaussian NLL plus warmed KL:

```text
L_ELBO = 0.5 * [log(2 pi * aleatoric) + ((y - mean)^2 + epistemic) / aleatoric]
         + beta_e * KL(q || p) / N_eff
```

with per-layer Inverse-Gamma Empirical Bayes prior updates (`eb_update`).

## 4. Gauss–Hermite Binary Option Pricing

`fair_value.py` integrates $\Phi(\Delta \log S / \sigma_{\text{rem}})$ over
$\log \sigma \sim \mathcal{N}(\log \sigma_{\text{rem}}, s_{\log\sigma}^2)$ using
16-node deterministic Gauss–Hermite quadrature (an adaptive heavy-tailed scale
mixture of normals with zero Monte Carlo sampling).
