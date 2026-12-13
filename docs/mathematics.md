# Mathematical Specification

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

At Layer 0 with deterministic inputs ($v_k = 0$), `var_j` is **100% exact** even when input features are arbitrarily correlated. Intermediate hidden layers use a **diagonal assumed-density approximation** (off-diagonal intermediate covariances are not carried across depth), followed by Gaussian penultimate covariance closure at the final hidden layer (`H_pen <= 128`). Layer 0 scales its weight prior standard deviation by `effective_width0 = W * (D + S)` (`min(2 * prior_std, 1 / sqrt(effective_width0))`), where $W$ is `window_size`, $D$ is dynamic features (`6`), and $S$ is decoupled `static_inputs` width (`rv_horizons`, `gk_horizons`, `semivariance_horizons`, `3 * len(bv_horizons)`, `2 * len(harq_horizons)`, plus optional exogenous columns). Optional Layer-0 `input_variance` / `static_variance` propagates analytically through the MLP trunk (including composite Jacobian + $\operatorname{tr}(\Sigma_W \Sigma_h)$ interaction terms), centered ZCA Mahalanobis `summary_skip`, `vov_head`, and penultimate `utri` covariance across both PyTorch and MLX.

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
At the penultimate hidden layer ($H_{\text{pen}} \le 128$, including depth-1 networks when `input_variance` is supplied), pre-activations carry off-diagonal covariance $C_{ij} = \sum_k \mu_{ik} v_k \mu_{jk}$ ($i \ne j$). Defining the stabilized determinant $D_{ij} = 1 + \tau(v_i + v_j) + \tau^2 \max(v_i v_j - C_{ij}^2,\, 0) \ge 1$ and $\Delta_{ij} = \frac{1}{2}\operatorname{log1p}(\tau^2 C_{ij}^2 / D_{ij}) + \dots$ (avoiding float32 cancellation near $|C_{ij}| \approx \sqrt{v_i v_j}$), combining the bivariate Weierstrass integral with **Bivariate Stein's Lemma** ($\operatorname{Cov}(Z_i, v(Z_j)) = C_{ij}\,\mathbb{E}[v'(Z_j)]$) yields exact off-diagonal activation covariance:

```text
Cov(v(Z_i), v(Z_j))     = q^2 * e_i * e_j * expm1(Delta_ij)
Cov(f_a(Z_i), f_a(Z_j)) = Cov(v(Z_i), v(Z_j)) + alpha^2 * C_ij + alpha * C_ij * (E[v'(Z_i)] + E[v'(Z_j)])
```

propagated into output coordinate $o \in \{0, 1\}$ via $\sum_{i \ne j} W_{\text{out},oi}\,\operatorname{Cov}(h_i, h_j)\,W_{\text{out},oj}$.

### Unbounded Centered ZCA Mahalanobis Skip & Heteroscedastic `vov_head`
`summary_skip` transforms window and static features through Johnson's globally monotone, odd, unbounded map $b(x) = c \operatorname{arsinh}(x / c) + \ell \cdot \operatorname{clamp}(x, -10^4, 10^4)$ ($c=10$, $\ell = 0.05$, exact piecewise derivative $b'(x) = \operatorname{sech}^2(x/10) + \ell\,\mathbf{1}_{|x| < 10^4}$), extracts `[win_mean, win_log_rms, win_latest, static_val, static_log_rms]` (dimension $3D + 2S$), centers by the training centroid $\bar{s}$, and whitens by $\Sigma_s^{-1/2}$, so skip epistemic variance scales directly with squared Mahalanobis OOD distance $(s(x) - \bar{s})^\top \Sigma_s^{-1} (s(x) - \bar{s})$. Under uncertain inputs, both `summary_skip` and `vov_head` include exact composite Jacobian delta-method + $\operatorname{tr}(\Sigma_W \Sigma_h)$ interaction terms across PyTorch and MLX.

`vov_head` routes causal vol-of-vol, jump, and leading RV-curve dispersion features (`rv_std`, `rv_slope`, `rv_max` computed strictly over the leading $R = \text{num\_rv\_static\_features}$ RV columns, explicit `0` when `rv_horizons=()` ; dimension $2D + 3$ when $R > 0$, else $2D$) through a `BayesianLinear` layer into both the log-variance mean coordinate $m_a$ and variance coordinate $v_a$ of $Z_a \sim \mathcal{N}(m_a, v_a)$.

## 3. Stochastic-Dominance Variance Head & Tail-Robust Variational Objectives

For output variance pre-activation $Z_a \sim \mathcal{N}(m_a, v_a)$ mapped onto $[L_{\min}, L_{\max}] = [-6, 4]$ via $\ell(z) = L_{\min} + (L_{\max} - L_{\min})\operatorname{sigmoid}(z)$, `lognormal_aleatoric_moments` evaluates $\mathbb{E}[e^{\ell(Z_a)}] + \text{variance\_floor}$ via **20-node Gauss–Hermite quadrature (`GH20`)** with a $C^1$ heat-equation Taylor branch for small $v_a \le 10^{-8}$ ($g(m_a) + \frac{1}{2} v_a g''(m_a)$, guaranteeing exact right derivative $\frac{1}{2}g''(m_a)$ and $O(\text{eps})$ parity across PyTorch, MLX Metal, and Native C11).

Three core training objectives are supported (`RunConfig.loss_mode`), paired with warmed analytical KL (`free_bits_per_neuron`) and delayed Empirical Bayes (`eb_burnin_epochs`, `eb_prior_floor`):

```text
elbo_gaussian:          0.5 * [log(2 pi * ale) + ((y - mean)^2 + epi) / ale]   (moment-matched surrogate)
predictive_gaussian:    0.5 * [log(2 pi * (ale + epi)) + (y - mean)^2 / (ale + epi)]
hybrid_predictive_crps: (1 - w_c) * predictive_gaussian + w_c * CRPS(N(mean, ale + epi), y)
```

Why the historical default `elbo_gaussian` + early `eb_burnin_epochs=3` collapsed 60–76/96 hidden neurons: `elbo_gaussian` is a moment-matched surrogate that adds an explicit `+0.5 * epi / ale` penalty without the matching `log(ale + epi)` epistemic capacity term, and early EB shrinks `bnn_layers.0.prior_std` by ~4x (raising prior precision `11–17x`) while `summary_skip` holds `3x` LR and `10x` wider prior. Raising `eb_burnin_epochs`, adding `eb_prior_floor`, and free-bits KL keeps `0/96` dead hidden neurons on `15m`. Both PyTorch and MLX optimize the same true predictive `CRPS(N(mean, sqrt(ale + epi)), y)` in `hybrid_predictive_crps`.

### Optimizers (`engine/optimizers.py`, `RunConfig.optimizer`)

Two deterministic optimizers are dispatched via `RunConfig.optimizer`: `"adamw"` (baseline reference) and **`"muon_ngvi"`** (`MuonNGVI`: Nesterov + 5-step Newton–Schulz orthogonalization on 2-D hidden `weight_mu` using pre-update `mu` in KL/precision calculations, pre-clip uncontaminated `data_grads` separated from analytical Free-Bits-masked `kl_grads`, closed-form or Fisher precision updates selectable via `rho_update_mode` in `{"ngvi_corrected", "direct_adam", "fisher_exact"}`, and Fisher-damped updates on non-hidden `*_mu`).

## 4. Analytical Paired Return–Volatility Composition (`core/paired.py`)

`PairedReturnVolatilityModel` and `joint_output_from_model_outputs` compose a `horizon_return` model output $(M \sim \mathcal{N}(\mu_R, \sigma_{\text{epi}}^2))$ with a `log_realized_volatility` model output $(V \sim \mathcal{N}(\mu_V, \sigma_V^2))$ in raw log-return units via the Law of Total Variance:

```text
ret_ale_var = H * exp(clamp(vol_log_var_mean + 0.5 * vol_log_var_var, -80, 40))
ret_tot_var = ret_ale_var + ret_epi_var
log_sigma_std = 0.5 * sqrt(vol_log_var_var)
```

Scaling the per-bar variance $\exp(V)$ by $H$ assumes conditionally uncorrelated, zero-drift sub-bar returns across the $H$ bars (zero autocovariance and zero sub-bar drift contribution); this identity is exact under zero-mean uncorrelated increments and an approximation when momentum, mean reversion, or non-trivial conditional drift variance is present. Additionally, finite-$H$ log realized variance carries chi-squared measurement noise $\psi_1(H/2)$ (`rv_measurement_log_variance(H)`), with an opt-in `subtract_rv_measurement_noise: bool = False` control on `joint_output_from_model_outputs` and `PairedReturnVolatilityModel`.

## 5. Gauss–Hermite Binary Option Pricing & Position Engine (`pricing/`)

- **`pricing/fair_value.py`**: Integrates $\Phi(\Delta \log S / \sigma_{\text{rem}})$ over $\log \sigma \sim \mathcal{N}(\log \sigma_{\text{rem}}, s_{\log\sigma}^2)$ using 16-node deterministic Gauss–Hermite quadrature (zero Monte Carlo sampling).
- **`pricing/position.py`**: `assess_position` and vectorized SoA `assess_positions_batch` evaluate mean-preserving bounded log-volatility mixtures (`bounded_lognormal_variance_factor` rescales bounded GH16 nodes $\log S_a(Z) = \log \sigma_a + s_{\max} \tanh(s Z / s_{\max})$, $s_{\max}=3.0$, so $\sum_i w_i A_i = \text{aleatoric\_variance}$ holds identically to $< 10^{-14}$ while guaranteeing finite exponential moments $\mathbb{E}[e^{k R}] < \infty$) via 16-node Gauss–Hermite quadrature to compute continuous `expected_net_pnl`, `expected_incremental_pnl`, strict-tie `probability_profitable` (`(0, 0) -> 0.0`), post-sizing `effective_prob_profitable`, `probability_hold_beats_exit`, epistemic variance share, fractional Kelly sizing, and predictive PnL intervals (`50%`, `80%`, `95%`), emitting policy-gated `PositionSignal` / `PositionSignalCode` (`TRADE_LONG`, `TRADE_SHORT`, `HOLD`, `EXIT`, `ABSTAIN`).

## 6. Weight-Space Programming (`core/weight_space.py`) & Linear Baselines (`market/baseline.py`)

- **`audit_model_weights` (`WSP-Audit`)**: Computes per-weight signal-to-noise ratios $\text{SNR}_{ij} = |\mu_{ij}| / \sigma_{ij}$, sub-unit SNR fraction ($\text{SNR} < 1$), dead neuron counts, effective SVD rank, module KL divergences, and input/summary attributions.
- **`compile_analytical_weights(..., method="wsp2", use_swim=True)` (`WSP-2`)**: Dual-target supervised PLS + Deterministic-SWIM steepness-pair candidates (`w = s (x_j - x_i) / ||x_j - x_i||^2` with zero RNG/MC) + weighted Block-OMP orthogonal selection (`0` dead hidden neurons), followed by 4 rounds of chronological purged OOF heteroscedastic IRLS / Gauss-Newton using exact ceiling-division fold purges `(H + s - 1) // s - 1`, strict fail-closed fold feasibility (`allow_small_sample_fallback=False`), zero-leakage per-fold `float64` chunked Gram/RHS solves with condition-checked SVD fallback, consistent Student-$t$ ($\nu=20$) IRLS line search, and EB Laplace `rho` calibration (using exact $\chi_1^2$ de-biasing offset $+\!1.2703628454614782$). Supports `<= 16,384`-row chunked streaming normalization matching eager compilation to `0.00e+00` parameter diff at `n=17,000`.
- **`harq_bv_jump_features` / `patton_qlike` / `HeteroscedasticLinearBaseline` (`market/baseline.py`)**: Causal $O(N)$ Barndorff-Nielsen–Shephard bipower variation over strictly internal window adjacent pairs ($h-1$ products), jump variation $JV_h = \max(RV_h - BV_h, 0)$, realized quarticity $RQ_h$, Corsi–Bollerslev HARQ attenuation, homogeneous Patton (2011) QLIKE loss, and matched-feature linear mean (SVD Ridge) + L-BFGS-B log-linear conditional variance control (`select_heteroscedastic_linear`, `build_matched_control_features`) used in canonical benchmarking.

## 7. Causality & Normalization Invariants (`market/data.py`, `engine/checkpoint.py`)

- At anchor $t$, dynamic windows span transitions ending at $t-1 \to t$ while targets begin at $t \to t+1$; checkpoint horizons resolve explicitly via `BayesianPredictor.horizon_minutes` (with `config.canonical_vol.json` corresponding to `549m` = 9h 9m).
- Gap masking enforces `gap_prefix[target_end_bar] - gap_prefix[max(start_bar - 1, 0)] == 0`, protecting both `lag1_close_log_return` and `horizon_return_targets`, while `_BlockPrefixSum` (`_PREFIX_BLOCK_SIZE = 4096`) prevents global prefix precision loss after jump-to-quiet transitions.
- Trailing multi-scale RV, Garman–Klass, and downside semivariance variance rates normalize each bar contribution by `dt_bars = max(diff(timestamp_ns) / interval_ns, 1.0)` and live in `static_inputs` tracked by ordered `PreparedData.static_feature_names`. Optional `ExogenousSeries` joins strictly backward via `align_exogenous_asof` (`t_exog <= t_market`, optional `max_staleness_ns`) and validates exact ordered `exogenous_feature_names` on load; `build_market_exogenous_series` and `build_cross_asset_exogenous` require explicit causal `expected_interval_ns` or `calibration_end_ns` (zero future-timestamp median lookahead).

## 8. Plain-English & Mathematical Guide: KL Divergence as Weight Information Budget & Variance-Decay Guards

### What Is KL Divergence Here (No Jargon)?

Every weight $w_{ij}$ in this BNN is a Gaussian bell curve $\mathcal{N}(\mu_{ij}, \sigma_{ij}^2)$ instead of a single fixed number. Before seeing market data, each weight starts from a broad prior $\mathcal{N}(\mu_{0,ij}, s_{\text{prior}}^2)$ centered near zero (or at `WSP-2`'s structural prior). The **analytical KL divergence** sums across all parameters:

$$D_{\mathrm{KL}}\!\left(q(w) \,\|\, p(w)\right) = \frac{1}{2} \sum_{i,j} \left[\frac{(\mu_{ij} - \mu_{0,ij})^2 + \sigma_{ij}^2}{s_{\text{prior}}^2} - 1 + \log\frac{s_{\text{prior}}^2}{\sigma_{ij}^2}\right] \quad (\text{nats}).$$

Think of **KL as the network's parameter divergence budget** normalized per Gaussian weight ($\mathrm{KL} / (\text{parameter\_count} / 2)$, since each Gaussian weight stores $(\mu, \rho)$) relative to the prior $p(w)$:
1. **Low KL ($\mathrm{KL} \to 0$, e.g. `< 0.13 nats / Gaussian weight`)**: Strictly speaking, $\mathrm{KL} = 0$ simply means $q(w) = p(w)$ (the posterior matches the prior: $\mu_{ij} = \mu_{0,ij}$ and $\sigma_{ij} = s_{\text{prior}}$). It is **not** automatically deterministic collapse. Collapse happens when weight means remain near zero ($\mu_{ij} \approx 0$) while EB or a tight prior shrinks $s_{\text{prior}}$ aggressively, or when $\sigma_{ij}$ collapses toward `std_floor` (`1e-4`), turning off `58–75 / 96` hidden neurons and draining epistemic variance (`mean_epi = 0.00165`).
2. **High KL (`> 10 nats / Gaussian weight`)**: Large KL can come from **displaced weight means** $(\mu_{ij} - \mu_{0,ij})^2 / s_{\text{prior}}^2$ (weights moving far from $\mu_{0,ij}$ relative to $s_{\text{prior}}$) as well as **shrunken posterior scales** $\log(s_{\text{prior}}^2 / \sigma_{ij}^2)$ when $\sigma_{ij}$ is slammed far below $s_{\text{prior}}$ (overconfidence).
3. **Empirical BTC `15m`/`549m` (`9h`) operating range (`v6.7` `seed=0`: `0.4190 nats / Gaussian weight` on `15m` (`0.2095` per param scalar) and `0.2917 nats / Gaussian weight` on `549m` (`0.1459` per param scalar), inside an empirical `~0.15–0.55 nats / Gaussian weight` band)**: Empirical operating range observed on BTC under `WSP-2 -> MuonNGVI` rather than a universal law across priors, architectures, or assets; weights keep signal while maintaining monotone OOD growth (`8.11x` at `10x` on `549m`; `0/96` dead hidden on `15m`, `2/96` on `549m`).

### Four Structural Guards That Lock KL & Prevent Variance Decay

1. **Free-Bits Neuron Floor (`free_bits_per_neuron = 20.0`)**: Each output neuron $j$ contributes $\max\!\left(\sum_k \mathrm{KL}_{jk},\; \text{free\_bits}\right)$ to the gradient loss, eliminating marginal incentive to prune every weight inside a hidden unit down to zero KL.
2. **Delayed EB Burn-In & Prior Floor (`eb_burnin_epochs = 8`, `eb_prior_floor = 0.05`)**: Empirical Bayes does not tighten prior precision during early epochs and never shrinks layer `prior_std` below the floor (capped safely below wide `WSP-2` input layers).
3. **Balanced `summary_skip` Learning Rate (`skip_mu_lr_scale = 1.0`)**: Prevents the residual linear skip from hoarding all capacity before the nonlinear MLP trunk engages.
4. **NGVI / `MuonNGVI` Precision Ceiling (`min_prior_std_ratio = 0.05`)**: Both PyTorch (`MuonNGVI`) and MLX (`_ngvi_update_precision_mx`) bound updated precision BEFORE damping/lerp:
   $$S_{\text{target}} = \min\!\left(s_{\text{prior}}^{-2} + \frac{1}{\eta_{\mathrm{KL}}} \hat{s}_t,\; S_{\max}\right), \qquad S_{\max} = \frac{1}{(\text{min\_prior\_std\_ratio})^2 \, s_{\text{prior}}^2}, \qquad \sigma_{\text{new}} \ge \text{min\_prior\_std\_ratio} \cdot s_{\text{prior}}.$$
   Because precision cannot diverge to $\infty$, `*_rho` never decays toward `std_floor = 1e-4`, preventing deterministic variance collapse permanently (verified by `tests/laws/test_kl_and_variance_health.py`).

## 9. Big-$O$ Memory & Program-Flow Architecture (`v6.2` -> `v6.6`)

For `N` split examples, window length `W`, dynamic features `F`, flattened input width $D = W \cdot F + S$, minibatch size `B` (`<= 512`), gather/stream chunk `C <= 16,384`, and GH16 pricing chunk $K = 4,096$:

| Stage / Allocation | Before (`v6.1`) | After (`v6.6`) | Measured Impact (BTC `W=61` / `W=180`) |
|---|---|---|---|
| **Backend routing & deferred eval (`training.py`, `mlx/train.py`)** | Eager PyTorch `PrecomputedInputs` + simultaneous normalized splits + test copies | Capability check first; full `pre_val`/`pre_test` deferred until `pre_train` + optimizer freed + `mx.clear_cache()` | Avoids peak training + evaluation overlap |
| **Streaming zero-dup normalization (`training.py`, `weight_space.py`, `mlx/train.py`)** | Full `(N, W, F)` normalized copies in `train_model`, `WSP-2`, and `train_mlx` | On-the-fly `<= 16,384`-row normalized chunks into `WSP-2`, ZCA, and MLX precompute; `del` + `gc.collect()` | **Host RSS `6,546 -> 3,877 MiB` (`-40.8%` on `W=61`), `12,727 -> 5,284 MiB` (`-58.5%` on `W=180`)** |
| **Squared caches (`model.py`, `mlx/model.py`)** | Stored full `(N, D)` `flat_bounded_sq`, `summary_x_sq`, `vov_x_sq` ($2 \cdot O(ND)$) | `*_sq = None` default; squared on-the-fly on `(B, D)` slices in Metal registers | Halves precomputed GPU/CPU buffers (`mlx_peak` `5,591.5 -> 1,736.6 MiB` `-68.9%` on `W=180`) |
| **ZCA whitening & precompute chunking** | Full $O(N W F + N D)$ float64 temporaries | $16,384$-row streaming `sum_s`, `sum_ss` -> $O(C W F + D^2)$ | Cuts `W=180` Python `tracemalloc` peak `3,962.7 -> 1,892.9 MiB` (`-52.2%`) |
| **Per-epoch shuffle (`train_epoch`, `train_mlx`)** | Full $O(N D)$ per-epoch copy via `permute` / whole-epoch Metal gather | PyTorch indexes `O(N)` `permutation[s:e]` (`O(BD)`); MLX gathers `<= 16,384`-row chunks (`O(CD)`) + `mx.clear_cache()` | Zero whole-epoch allocation spikes |
| **GH16 Batch Pricing (`pricing/position.py`)** | Global `O(16 N)` float64 quadrature arrays | `_GH16_CHUNK = 4096` loop into preallocated `O(N)` outputs (`O(1)` GH16 scratch) | Python peak `91.91 -> 17.37 MiB` (`-81.1%` at `39,531` bars) |
| **CLI, Schema-8 Exog, & Native Live Inference** | CLI locked to Torch + `ProgressStore`; eager `torch` imports; `B=1` PyTorch overhead | `--backend auto` (`mlx`/`torch`), PEP 562 lazy exports, `core/mlx/`, C11 `NativePfpEngine` (`<= 16k` batched + `B=1` live) | Paired `B=1` C11 median **`0.0438 ms`** (**`11.96x`** vs PyTorch CPU `0.5234 ms`); `-7,898` pkg LOC |
