# Research Position (`bayesian-neural 6.0.0`)

This project implements sampling-free analytical diagonal-Gaussian Bayesian neural networks (zero `nn.Dropout`, zero Monte Carlo sampling) for crypto return-volatility modeling, marginalized binary contract pricing, and uncertainty-aware position assessment.

## Core Modeling Contract

- **Analytical Moment Propagation**: Factorized Gaussian weights provide per-parameter posterior means and scales; closed-form linear, Stein–Weierstrass NPN, and `D×D` bivariate off-diagonal covariance propagation yields deterministic predictive means, aleatoric variances, and epistemic variances in a single pass.
- **Diagonal Assumed-Density Filtering Approximation**: Hidden off-diagonal covariance is exact at the final hidden layer (`D <= 128`) and discarded between intermediate hidden layers; Gaussian NLL, CRPS, Mincer–Zarnowitz variance regressions, ENCE, PIT calibration, and split-conformal coverage remain the primary honesty checks.
- **Chronological & Causal Discipline**: Feature normalization (`Normalizer`), `summary_whiten`, and conformal quantiles fit strictly on training or validation partitions; target intervals in evaluation are purged and non-overlapping; windows crossing timestamp gaps are dropped (`gap_start = max(start_bar - 1, 0)`).

## Empirical Findings & Claims Bounded by Controls

The experimental record — including negative results that strictly bound all claims — is documented in [docs/research_log.md](research_log.md) (Phases 0–28) and [docs/leaderboard.md](leaderboard.md) (frozen Phases 15–21 9h bootstrap record):

1. **Return predictability is economically null across horizons (`H ∈ {5, 15, 60, 240, 1440}` min)**:
   - On the canonical `549`-minute `delayed_return` target (Phase 0), matched ridge gets test correlation `-0.0078` (bootstrap CI `[-0.0834, +0.0711]`).
   - On the v6 pre-registered 5-horizon BTC `horizon_return` probe (`scripts/btc_return_signal_probe.py`, `open[t+1]` execution delay, joint 5-horizon Holm–Bonferroni, 4 bps and 10 bps fees), `BNN_Return_Vol` yields strictly negative $R^2_{\text{OOS}} < 0$ at every horizon, Pearson `r` in `[-0.0081, +0.0054]` (`p_holm >= 0.309`), and negative net Sharpe under realistic fees. Trading profitability is a downstream diagnostic, never a selection objective.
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

## Reporting Standard

All evaluations compare prospectively on untouched chronological test splits and report proper scoring rules (Gaussian NLL, CRPS), variance calibration (MZ slope, ENCE, QLIKE proxy, dispersion ratio), marginal split-conformal coverage (`50%`, `80%`, `95%`), PIT diagnostics, correlation, and fee-adjusted abstention/turnover diagnostics.
