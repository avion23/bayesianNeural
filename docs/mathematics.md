# Mathematical Specification (`bayesian-neural 6.0.0`)

## 1. Targets (`market/data.py`)

Given strictly positive close prices $p_t$ and 1-step log returns $r_j = \log(p_{j+1} / p_j)$:

```text
log_realized_volatility:  y_t = log(max((1 / H) * sum_{i=0..H-1} r_{t+i}^2, 1e-24))
horizon_return:           y_t = log(p_{t+H} / p_t)
```

For `log_realized_volatility`, targets have a single sign and are centered and scaled by `Normalizer` on the training split (`target_center`, `target_scale`); for `horizon_return`, `center_targets=False` (`target_center = 0.0`).

## 2. Analytical Moment Propagation (`core/model.py`, `core/probability.py`)

For a factorized Gaussian linear layer $W_{jk} \sim \mathcal{N}(\mu_{jk}, s_{jk}^2)$,
$b_j \sim \mathcal{N}(\mu_{bj}, s_{bj}^2)$ with $s = \text{std\_floor} + \operatorname{softplus}(\rho)$
and input moments $(m_k, v_k)$:

```text
mean_j = sum_k mu_jk m_k + mu_bj
var_j  = sum_k [s_jk^2 m_k^2 + (mu_jk^2 + s_jk^2) v_k] + s_bj^2
```

At Layer 0 with deterministic inputs ($v_k = 0$), `var_j` is **100% exact** even when input features are arbitrarily correlated. Layer 0 scales its weight prior standard deviation by `effective_width0 = W * (D + S)` (`min(2 * prior_std, 1 / sqrt(effective_width0))`), where $W$ is `window_size`, $D$ is dynamic features (`6`), and $S$ is decoupled `static_inputs` width (`len(rv_horizons) + len(gk_horizons) + len(semivariance_horizons)`). Optional Layer-0 `input_variance` / `static_variance` propagates analytically through both the MLP trunk and the centered ZCA Mahalanobis `summary_skip` head (via first-order delta-method variance).

### Scalar Stein–Weierstrass Moments
Pure radial Weierstrass units $v(z) = r - q \exp(-\frac{\tau}{2} z^2)$ are globally even ($v(-z)=v(z)$) and saturate in the tails ($v'(z) \to 0$ as $|z| \to \infty$). Adding a linear Stein slope $f_\alpha(z) = \alpha z + v(z)$ ($\alpha = 0.10$ default; $\alpha = 0$ recovers pure NPN) breaks even parity, removes the origin saddle, and guarantees unbounded OOD epistemic variance growth $\operatorname{Var}[f_\alpha(Z)] \to \alpha^2 v$ via **Stein's Lemma** ($\operatorname{Cov}(Z, v(Z)) = v\,\mathbb{E}[v'(Z)]$, $d_1 = 1 + \tau v$, $d_2 = 1 + 2\tau v$):

```text
e_exp        = q * d_1^(-1/2) * exp(-0.5 * tau * mu^2 / d_1)
E[f_a(Z)]    = alpha * mu + r - e_exp
E[v'(Z)]     = tau * mu * e_exp / d_1
Var[v(Z)]    = q^2 * d_2^(-1/2) * exp(-tau * mu^2 / d_2) * (-expm1(-log_ratio))
Var[f_a(Z)]  = Var[v(Z)] + alpha^2 * v + 2 * alpha * v * E[v'(Z)]
```

### Exact Last-Hidden-Layer Bivariate Weierstrass + Stein Covariance
At the penultimate hidden layer ($H_{\text{pen}} \le 128$, including depth-1 networks when `input_variance` is supplied), pre-activations carry off-diagonal covariance $C_{ij} = \sum_k \mu_{ik} v_k \mu_{jk}$ ($i \ne j$). Combining the bivariate Weierstrass integral ($\det_{ij} = d_i d_j - \tau^2 C_{ij}^2 \ge 1$) with **Bivariate Stein's Lemma** ($\operatorname{Cov}(Z_i, v(Z_j)) = C_{ij}\,\mathbb{E}[v'(Z_j)]$) yields exact off-diagonal activation covariance:

```text
Cov(v(Z_i), v(Z_j))     = q^2 * e_i * e_j * expm1(Delta_ij)
Cov(f_a(Z_i), f_a(Z_j)) = Cov(v(Z_i), v(Z_j)) + alpha^2 * C_ij + alpha * C_ij * (E[v'(Z_i)] + E[v'(Z_j)])
```

propagated into output coordinate $o \in \{0, 1\}$ via $\sum_{i \ne j} W_{\text{out},oi}\,\operatorname{Cov}(h_i, h_j)\,W_{\text{out},oj}$.

### Unbounded Centered ZCA Mahalanobis Skip & Heteroscedastic `vov_head`
`summary_skip` transforms window and static features through Johnson's globally monotone, odd, unbounded map $c \operatorname{arsinh}(x / c)$ ($c=10$), extracts `[win_mean, win_log_rms, win_latest, static_val, static_log_rms]` (dimension $3D + 2S$), centers by the training centroid $\bar{s}$, and whitens by $\Sigma_s^{-1/2}$, so skip epistemic variance scales directly with squared Mahalanobis OOD distance $(s(x) - \bar{s})^\top \Sigma_s^{-1} (s(x) - \bar{s})$.

`vov_head` routes causal vol-of-vol, jump, and cross-scale RV dispersion features (dimension $2D + 3$ when $S > 0$, else $2D$) through a `BayesianLinear` layer into both the log-variance mean coordinate $m_a$ and variance coordinate $v_a$ of $Z_a \sim \mathcal{N}(m_a, v_a)$.

## 3. Stochastic-Dominance Variance Head & Tail-Robust Variational Objectives

For output variance pre-activation $Z_a \sim \mathcal{N}(m_a, v_a)$ mapped onto $[L_{\min}, L_{\max}] = [-6, 4]$ via $\ell(z) = L_{\min} + (L_{\max} - L_{\min})\operatorname{sigmoid}(z)$, `lognormal_aleatoric_moments` evaluates $\mathbb{E}[e^{\ell(Z_a)}] + \text{variance\_floor}$ via **11-node Gauss–Hermite quadrature** (strictly monotone in $m_a$ by first-order stochastic dominance, and strictly bounded in $[e^{L_{\min}} + \text{variance\_floor},\; e^{L_{\max}} + \text{variance\_floor}]$).

Seven training objectives are supported (`RunConfig.loss_mode`), paired with warmed analytical KL (optional per-neuron `free_bits_per_neuron`), optional `qlike_weight`, and delayed Empirical Bayes (`eb_burnin_epochs`, `eb_prior_floor`):

```text
elbo_gaussian:          0.5 * [log(2 pi * ale) + ((y - mean)^2 + epi) / ale]
predictive_gaussian:    0.5 * [log(2 pi * (ale + epi)) + (y - mean)^2 / (ale + epi)]
hybrid_gaussian_elbo:   w * elbo_gaussian + (1 - w) * predictive_gaussian
elbo_crps:              CRPS(N(mean, ale + epi), y) + (sqrt(ale + epi) - sqrt(ale)) / sqrt(pi)
hybrid_predictive_crps: (1 - w_c) * predictive_gaussian + w_c * CRPS(N(mean, ale + epi), y)
elbo_student_t:         E_{mu_w ~ N(mean, epi)}[-log t_df(y; mu_w, ((df - 2)/df) * ale)]   (7-node GH)
predictive_student_t:   -log t_df(y; mean, ((df - 2)/df) * (ale + epi))
```

Why the default `elbo_gaussian` + early `eb_burnin_epochs=3` collapsed 60–76/96 hidden neurons: `elbo_gaussian` adds an explicit `+0.5 * epi / ale` penalty without the matching `log(ale + epi)` epistemic capacity term, and early EB shrinks `bnn_layers.0.prior_std` by ~4x (raising prior precision `11–17x`) while `summary_skip` holds `3x` LR and `10x` wider prior. Raising `eb_burnin_epochs`, adding `eb_prior_floor`, and free-bits KL keeps `0/96` dead hidden neurons.

### Optimizers (`engine/optimizers.py`, `RunConfig.optimizer`)

Six deterministic optimizers are dispatched via `RunConfig.optimizer`: `"adamw"`, `"muon"` (`MuonBNN`: Nesterov + 5-step Newton-Schulz orthogonalization on 2-D hidden `weight_mu`), `"ngvi"` (`NaturalGradientVI`: closed-form Fisher precision updates `S = prior_var^{-1} + (1/kl_scale) * s_t` on `*_rho` + Fisher-damped `*_mu`), `"muon_ngvi"` (`MuonNGVI`), `"soap"` (`SOAPBNN`, Kronecker-eigenbasis preconditioning from Vyas et al. 2024), and `"soap_ngvi"`.

## 4. Analytical Paired Return–Volatility Composition (`core/paired.py`)

`PairedReturnVolatilityModel` and `joint_output_from_model_outputs` compose a `horizon_return` model output $(M \sim \mathcal{N}(\mu_R, \sigma_{\text{epi}}^2))$ with a `log_realized_volatility` model output $(V \sim \mathcal{N}(\mu_V, \sigma_V^2))$ in raw log-return units via the Law of Total Variance:

```text
ret_ale_var = H * exp(clamp(vol_log_var_mean + 0.5 * vol_log_var_var, -80, 40))
ret_tot_var = ret_ale_var + ret_epi_var
log_sigma_std = 0.5 * sqrt(vol_log_var_var)
```

## 5. Gauss–Hermite Binary Option Pricing & Position Engine (`pricing/`)

- **`pricing/fair_value.py`**: Integrates $\Phi(\Delta \log S / \sigma_{\text{rem}})$ over $\log \sigma \sim \mathcal{N}(\log \sigma_{\text{rem}}, s_{\log\sigma}^2)$ using 16-node deterministic Gauss–Hermite quadrature (zero Monte Carlo sampling).
- **`pricing/position.py`**: `assess_position` and vectorized SoA `assess_positions_batch` evaluate log-normal volatility mixtures via 16-node Gauss–Hermite quadrature to compute `expected_net_pnl`, `expected_incremental_pnl`, `probability_profitable`, `probability_hold_beats_exit`, epistemic variance share, fractional Kelly sizing, and predictive PnL intervals (`50%`, `80%`, `95%`), emitting `PositionSignal` / `PositionSignalCode` (`TRADE_LONG`, `TRADE_SHORT`, `HOLD`, `EXIT`, `ABSTAIN`).

## 6. Weight-Space Programming (`core/weight_space.py`) & HARQ-BV-J (`market/baseline.py`)

- **`audit_model_weights` (`WSP-Audit`)**: Computes per-weight signal-to-noise ratios $\text{SNR}_{ij} = |\mu_{ij}| / \sigma_{ij}$, sub-unit SNR fraction ($\text{SNR} < 1$), dead neuron counts, effective SVD rank, module KL divergences, and input/summary attributions.
- **`compile_domain_prior_weights` (`WSP-0`)**: Zero-target, zero-SGD analytical circuit compilation wiring HAR-RV, Garman–Klass, downside leverage, and Stein–Weierstrass regime detectors directly into `BayesianLinear` and `summary_skip` weights.
- **`compile_analytical_weights(..., method="wsp1")` (`WSP-1`)**: Closed-form GCV Bayesian Ridge on `summary_skip`, SVD Stein–Weierstrass hidden directions, and heteroscedastic Fisher scoring on $\log(e^2) + \gamma + \log 2$ using the exact $\chi_1^2$ de-biasing offset $+\!1.2703628454614782$.
- **`compile_analytical_weights(..., method="wsp2", use_swim=True)` (`WSP-2`)**: Dual-target supervised PLS + Deterministic-SWIM steepness-pair candidates (`w = s (x_j - x_i) / ||x_j - x_i||^2` with zero RNG/MC) + weighted Block-OMP orthogonal selection (`0` dead hidden neurons), followed by 4 rounds of chronological purged OOF heteroscedastic IRLS / Gauss-Newton jointly solving `(summary_skip, vov_head, hidden_head)` + EB Laplace `rho` calibration (`>34x` KL reduction vs `WSP-1`).
- **`patch_model_weights` (`WSP-Patch`)**: Validation-only surgical pruning of low-SNR hidden neurons, exact residual mean bias correction, and damped Gauss–Newton recalibration of `vov_head` and output variance bias.
- **`harq_bv_jump_features` / `patton_qlike` (`market/baseline.py`)**: Causal $O(N)$ Barndorff-Nielsen–Shephard bipower variation $BV_h = \frac{\pi}{2}\frac{h}{h-1}\sum |r_t||r_{t-1}|$, jump variation $JV_h = \max(RV_h - BV_h, 0)$, realized quarticity $RQ_h$, and Corsi–Bollerslev HARQ attenuation, plus homogeneous Patton (2011) QLIKE loss.

## 7. Causality & Normalization Invariants (`market/data.py`)

- At anchor $t$, dynamic windows span transitions ending at $t-1 \to t$ while targets begin at $t \to t+1$.
- Gap masking enforces `gap_prefix[target_end_bar] - gap_prefix[max(start_bar - 1, 0)] == 0`, protecting both `lag1_close_log_return` and `horizon_return_targets`.
- Trailing multi-scale RV, Garman–Klass, and downside semivariance variance rates normalize each bar contribution by `dt_bars = max(diff(timestamp_ns) / interval_ns, 1.0)` and live in dedicated `static_inputs` scaled independently by `Normalizer`.
