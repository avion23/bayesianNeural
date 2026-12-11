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
4. **Weight-Space Programming (`core/weight_space.py`)**:
   - Weight audits expose extreme overparameterization in SGD-trained `Learned` models (`94.25%` sub-unit SNR weights on BTC `15m`; `96.38%` on BTC `9h`).
   - Closed-form `WSP-1` compiles in `4.28 s` (`15m`) / `0.20 s` (`9h`) with zero backprop and achieves the strongest `15m` BTC MZ variance slope (`0.8470`), while surgical `Learned + WSP-Patch` (`2.99 s`) lowers BTC `15m` test NLL from `0.7074` to `0.6992`. All `84/84` Native-C and MLX GPU parity checks pass within `<= 3.62e-5` unit-scale relative error.

## Reporting Standard

All evaluations compare prospectively on untouched chronological test splits and report proper scoring rules (Gaussian NLL, CRPS), variance calibration (MZ slope, ENCE, QLIKE proxy, dispersion ratio), marginal split-conformal coverage (`50%`, `80%`, `95%`), PIT diagnostics, correlation, and fee-adjusted abstention/turnover diagnostics.
