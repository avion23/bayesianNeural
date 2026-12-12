# Research Position (`bayesian-neural 6.0.0`)

This project implements sampling-free analytical diagonal-Gaussian Bayesian neural networks (zero `nn.Dropout`, zero Monte Carlo sampling) for crypto return-volatility modeling, marginalized binary contract pricing, and uncertainty-aware position assessment.

## Core Modeling Contract

- **Analytical Moment Propagation**: Factorized Gaussian weights provide deterministic predictive means, aleatoric variances, and epistemic variances in a single pass via Stein–Weierstrass moments and exact last-layer covariance.
- **Diagonal Assumed-Density Filtering Approximation**: Hidden off-diagonal covariance is exact only at the final hidden layer (`H_pen <= 128`) and discarded between intermediate layers ([derivations](mathematics.md)); proper scoring rules and calibration metrics (see [Reporting Standard](#reporting-standard)) guard accuracy.
- **Chronological & Causal Discipline**: Feature/whitening normalization and conformal quantiles fit strictly on training or validation splits; target intervals in evaluation are purged and non-overlapping, and windows crossing timestamp gaps are dropped.

## Empirical Findings & Claims Bounded by Controls

The experimental record — including negative results that strictly bound all claims — is documented in [docs/research_log.md](research_log.md) (Phases 0–28) and [docs/archive/leaderboard.md](archive/leaderboard.md) (frozen Phases 15–21 9h bootstrap record):

1. **Return predictability is economically null across horizons (`H ∈ {5, 15, 60, 240, 1440}` min)**:
   - On the canonical `549`-minute `delayed_return` target (Phase 0), matched ridge gets test correlation `-0.0078` (bootstrap CI `[-0.0834, +0.0711]`).
   - On the v6 pre-registered 5-horizon BTC `horizon_return` probe (`scripts/btc_return_signal_probe.py`, `open[t+1]` execution delay, joint 5-horizon Holm–Bonferroni, 4 bps and 10 bps fees), `BNN_Return_Vol` yields strictly negative $R^2_{\text{OOS}} < 0$ at every horizon, Pearson `r` in `[-0.0081, +0.0054]` (`p_holm >= 0.309`), uniformly negative `unit_always` net Sharpe under both fee tiers, and no Holm-significant positive `kelly_gated` Sharpe anywhere (`p_holm >= 0.445`). Trading profitability is a downstream diagnostic, never a selection objective.
2. **Volatility forecasting splits sharply between `9h` and `15m` against matched-feature linear controls**:
   - On **`9h` (`H=549`)**, matched-feature OLS/Ridge (`39` features matching the BNN's `21` static + `18` window summary inputs) beats the BNN on test NLL and Pearson `r` across all 4 assets (BTC, ETH, BNB, DOGE).
   - On **`15m` (`H=15`)**, the BNN beats matched-feature OLS/Ridge (`32` features) across all 4 assets (BTC, ETH, BNB, DOGE), delivering lower NLL, higher correlation, and substantial heteroskedastic NLL gains on regime-shifting assets like DOGE.
3. **Heteroskedastic uncertainty & conformal intervals are well-calibrated**:
   - Across `H ∈ {5, 15, 60, 240, 1440}` min in the BTC return–volatility probe, `BNN_Return_Vol` achieves Mincer–Zarnowitz slopes `0.65–1.18`, ENCE `0.031–0.134`, and split-conformal 95% empirical coverage `0.944–0.953`.
4. **Weight-Space Programming (`core/weight_space.py`), Objective Fix, & v6.1 10-Round Hillclimb**:
   - **Weight-collapse root cause & fix**: Baseline `elbo_gaussian` + `eb_burnin_epochs=3` + `skip_mu_lr_scale=3.0` crushed `60/96` (`15m`) and `64–76/96` (`9h`) hidden neurons (`11–17x` prior precision jump). Switching `15m` to `hybrid_predictive_crps` with `skip_mu_lr_scale=1.0`, `eb_burnin_epochs=8`, `eb_prior_floor=0.05`, and `free_bits_per_neuron=20.0` reaches `0/96` dead hidden neurons and best BTC `15m` NLL (`0.7013` vs `0.7074`), CRPS (`0.3830`), and ENCE (`0.0874`).
   - **Optimizer showdown (`engine/optimizers.py`)**: `MuonNGVI` beats `AdamW`, `Muon`, `NGVI`, `SOAP`, and `SOAP_NGVI` on both horizons (`9h` NLL `0.9039` vs `0.9079`, `0/96` dead vs `64/96`; `15m` NLL `0.7072` vs `0.7074`, `17.65%` active weights).
   - **Direct `WSP-2` (+ Deterministic-SWIM) & polish**: `WSP-2` compiles in `0.94 s` (`15m`) / `0.15 s` (`9h`) with `0/96` dead hidden neurons and >34x lower KL than `WSP-1`. On `9h` BTC, `WSP-2` alone (`0.149 s`) beats R0 Learned (`0.9043` vs `0.9079` NLL) and `WSP-2` + 3-ep `MuonNGVI` polish wins overall (`0.776 s`, `0.9034` NLL, `0.0784` ENCE). On `15m` BTC, `WSP-2` + 3-ep `MuonNGVI` reaches `0.7021` NLL and best RMSE (`0.7000`) in `14.2 s` (vs `96 s` full 10-ep PyTorch), though the polish step re-prunes `68/96` hidden units when `eb_prior_floor=0`.
   - **HARQ-BV-J SOTA Econometrics**: Adding Bipower Variation, Jump Variation, Realized Quarticity, and HARQ improves 4-asset `15m` pooled OOS NLL across every model family (`BNN 1.8877 -> 1.8215`), but hurts `9h` (`Ridge 3.2809 -> 3.3127`, `BNN 3.3145 -> 3.4263`).
   - **10-Round DoD Speedup (uncontested M4 Max)**: `compute_features` `6.05x` (`0.0215 s`), `prepare_data` `4.14x–4.45x`, MLX `mx.fast.metal_kernel` `15m` training **`6.76 s`** (`2.79x`, faster than Native-C `7.31 s`), Native-C R9 `9h` training **`0.552 s`** & `B=1` inference **`0.0179 ms`**, and `assess_positions_batch` **`0.00570 s`** (`216.5x` on 39,531 bars).
5. **v6.2 Winning Stack (`WSP-2` -> Guarded `MuonNGVI` + `HARQ-BV-J`) & Scaling Audit**:
   - **Variance-decay & KL lock**: Adding `min_prior_std_ratio=0.05` precision guards (`NaturalGradientVI`, `MuonNGVI`, `SOAPBNN`, and MLX `_ngvi_update_precision_mx` matching within `<= 2e-5`) and upgrading `WSP-2` to full 2-layer supervised nonlinear circuits keeps `0/96` dead hidden neurons, `6.8x` higher epistemic variance (`0.01122` vs `0.00165`), `KL/wt ~ 0.28`, and strictly monotone OOD escalation (`39.21x` at `10x`, `95.21x` at `20x`).
   - **Both horizons improved in uncontested verification (`config.canonical_vol_15m.json` / `config.canonical_vol.json`)**: BTC `15m` (`epochs=10`, `WSP-2 -> MLX MuonNGVI`) hits **`0.68951` NLL** in **`6.85 s`** (`0/96` dead, `ENCE 0.0739`); BTC `9h` (`WSP-2 -> MLX MuonNGVI`, `hybrid_predictive_crps`) hits **`0.89449` NLL** in **`0.97 s`**, beating Matched OLS (`0.9003`), `baseline_adamw` (`0.90788`), and `hybrid_gaussian_elbo` (`0.90497`).
   - **4-asset `15m + HARQ-BV-J` OOS gains**: BTC `0.7074 -> 0.6895`, ETH `0.7067 -> 0.7000`, BNB `0.7351 -> 0.7245` (`WSP-2`) / `0.7329` (stack), DOGE `-0.2777 -> -0.3213` — all **`0/96` dead hidden neurons** vs `1–75/96` dead in baseline `AdamW`.
   - **Width, Depth, & Window Scaling**: Scaling from `(64, 32), W=61` (`56,952` params, **`0.68951` NLL**) to `(128, 64)` (`0.69511`), `(256, 128)` (`0.69817`), `(128, 64, 32)` (`0.69127`), `W=180` (`0.69214` pure `WSP-2` / `0.69585` stack), or `W=360` (`0.69256`) increases memory/compute without beating `(64, 32), W=61`. MLX GPU overtakes Native-C compute-bound at `(256, 128)` (`97.86 s` vs `118.43 s`, `1.21x`).
   - **Big-$O$ Memory Hillclimb**: Eliminating eager PyTorch allocations, full-dataset `*_sq` buffers, full-epoch gather copies, and unchunked GH16 arrays cuts `mlx_peak` by `68%–69%`, host RSS by `18.5%–29.3%`, and GH16 tracemalloc peak by `81.1%` without accuracy loss.

## Reporting Standard

All evaluations compare prospectively on untouched chronological test splits and report proper scoring rules (Gaussian NLL, CRPS), variance calibration (MZ slope, ENCE, QLIKE proxy, dispersion ratio), marginal split-conformal coverage (`50%`, `80%`, `95%`), PIT diagnostics, correlation, and fee-adjusted abstention/turnover diagnostics.
