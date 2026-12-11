# Mathematical Specification

## 1. Targets

Given raw positive close prices $p_t$, future log returns over horizon $H$ are
$r_i = \log(p_{t+i+1} / p_{t+i})$ for $i = 0, \dots, H-1$:

```text
log_realized_volatility:  y_t = log(max(mean(r_i^2), 1e-24))
delayed_return:           y_t = sum_{i=0..H-1} gamma^i r_i
```

## 2. Analytical Moment Propagation (Stein–Weierstrass PFP)

For a factorized Gaussian linear layer $W_{jk} \sim \mathcal{N}(\mu_{jk}, s_{jk}^2)$,
$b_j \sim \mathcal{N}(\mu_{bj}, s_{bj}^2)$ with $s = \text{std\_floor} + \operatorname{softplus}(\rho)$
and input moments $(m_k, v_k)$:

```text
mean_j = sum_k mu_jk m_k + mu_bj
var_j  = sum_k [s_jk^2 m_k^2 + (mu_jk^2 + s_jk^2) v_k] + s_bj^2
```

At Layer 0 with deterministic inputs ($v_k = 0$), `var_j` is **100% exact** even when
input features are arbitrarily correlated. Before Layer 0, trunk `_bound_inputs` applies
$10 \tanh(x / 10) + \text{input\_leak} \cdot \operatorname{clamp}(x, -10^4, 10^4)$
(`input_leak=0.05` default, scaling `input_variance` by $(\operatorname{sech}^2(x/10) + \text{input\_leak})^2$).
Optional Layer-0 `input_variance` ($v_k > 0$,
e.g. continuous-time state variance on irregular ticks) propagates analytically through
both the trunk and the centered ZCA Mahalanobis `summary_skip` head.

### Scalar Stein–Weierstrass Moments
Pure radial Weierstrass units $v(z) = r - q \exp(-\frac{\tau}{2} z^2)$ are globally even
($v(-z)=v(z)$) and saturate in the tails ($v'(z) \to 0$ as $|z| \to \infty$). Adding a
linear Stein slope $f_\alpha(z) = \alpha z + v(z)$ ($\alpha = 0.10$ default; $\alpha = 0$
recovers pure NPN) breaks even parity, removes the origin saddle, and guarantees
unbounded OOD epistemic variance growth $\operatorname{Var}[f_\alpha(Z)] \to \alpha^2 v$
via **Stein's Lemma** ($\operatorname{Cov}(Z, v(Z)) = v\,\mathbb{E}[v'(Z)]$, $d_1 = 1 + \tau v$, $d_2 = 1 + 2\tau v$):

```text
e_exp        = q * d_1^(-1/2) * exp(-0.5 * tau * mu^2 / d_1)
E[f_a(Z)]    = alpha * mu + r - e_exp
E[v'(Z)]     = tau * mu * e_exp / d_1
Var[v(Z)]    = q^2 * d_2^(-1/2) * exp(-tau * mu^2 / d_2) * (-expm1(-log_ratio))
Var[f_a(Z)]  = Var[v(Z)] + alpha^2 * v + 2 * alpha * v * E[v'(Z)]
```

### Exact Last-Hidden-Layer Bivariate Weierstrass + Stein Covariance
At the penultimate hidden layer ($D \le 128$, including depth-1 networks when
`input_variance` is supplied), pre-activations carry off-diagonal covariance
$C_{ij} = \sum_k \mu_{ik} v_k \mu_{jk}$ ($i \ne j$). Combining the bivariate Weierstrass
integral ($\det_{ij} = d_i d_j - \tau^2 C_{ij}^2 \ge 1$) with **Bivariate Stein's Lemma**
($\operatorname{Cov}(Z_i, v(Z_j)) = C_{ij}\,\mathbb{E}[v'(Z_j)]$) yields exact off-diagonal
activation covariance:

```text
Cov(v(Z_i), v(Z_j))   = q^2 * e_i * e_j * expm1(Delta_ij)
Cov(f_a(Z_i), f_a(Z_j)) = Cov(v(Z_i), v(Z_j)) + alpha^2 * C_ij + alpha * C_ij * (E[v'(Z_i)] + E[v'(Z_j)])
```

propagated into output coordinate $o \in \{0, 1\}$ via $\sum_{i \ne j} W_{\text{out},oi}\,\operatorname{Cov}(h_i, h_j)\,W_{\text{out},oj}$.

### Unbounded Centered ZCA Mahalanobis Skip
`summary_skip` transforms window statistics through Johnson's globally monotone, odd,
unbounded $\operatorname{arsinh}$ map $c \operatorname{arsinh}(x / c)$, centers by the
training centroid $\bar{s}$, and whitens by $\Sigma_s^{-1/2}$, so skip epistemic variance
scales directly with squared Mahalanobis OOD distance $(s(x) - \bar{s})^\top \Sigma_s^{-1} (s(x) - \bar{s})$.

## 3. Stochastic-Dominance Variance Head & Tail-Robust Variational Objectives

For output variance pre-activation $Z_a \sim \mathcal{N}(m_a, v_a)$ mapped onto
$[L_{\min}, L_{\max}] = [-6, 4]$ via $\ell(z) = L_{\min} + (L_{\max} - L_{\min})\operatorname{sigmoid}(z)$,
`lognormal_aleatoric_moments` evaluates $\mathbb{E}[e^{\ell(Z_a)}]$ via **11-node
Gauss–Hermite quadrature** (`< 1%` MC error, strictly monotone in $m_a$ by first-order
stochastic dominance, and strictly bounded in $[e^{L_{\min}}, e^{L_{\max}}]$).

Three variational objectives are supported (`RunConfig.loss_mode`), paired with warmed
analytical KL scaled by effective sample size $N_{\text{eff}}$ (`effective_sample_size`
or `N * min(1, train_stride / horizon)`):

```text
elbo_gaussian:   0.5 * [log(2 pi * ale) + ((y - mean)^2 + epi) / ale]
elbo_crps:       CRPS(N(mean, ale + epi), y) + (sqrt(ale + epi) - sqrt(ale)) / sqrt(pi)
elbo_student_t:  E_{mu_w ~ N(mean, epi)}[-log t_df(y; mu_w, ((df - 2)/df) * ale)]   (7-node GH)
```

## 4. Gauss–Hermite Binary Option Pricing

`fair_value.py` integrates $\Phi(\Delta \log S / \sigma_{\text{rem}})$ over
$\log \sigma \sim \mathcal{N}(\log \sigma_{\text{rem}}, s_{\log\sigma}^2)$ using
16-node deterministic Gauss–Hermite quadrature (an adaptive heavy-tailed scale
mixture of normals with zero Monte Carlo sampling).
