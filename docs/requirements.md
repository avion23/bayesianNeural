# Project requirements

Each requirement lists its verification check and current verified status.

## What this project is

A sampling-free analytical (moment-propagated, diagonal-Gaussian-weight) BNN
for crypto realized-volatility forecasting (`H=549` 9-hour and `H=15` 15-minute
horizons), evaluated head-to-head against closed-form HAR-RV, RV6, and 15-scale
Phase-21 OLS references across BTC, ETH, BNB, and DOGE.

## Requirements table

| # | Requirement | Check | Status |
|---|---|---|---|
| R1 | Causality: no feature or target at/after the anchor enters inputs | `data.py` purged splits & causal prefix-sum builders; `tests/test_data.py`, `tests/test_volatility_mode.py` | PASS |
| R2 | Train-only normalization, ZCA whitening, and baseline OLS fits | `Normalizer.fit` (with `target_center`), `fit_summary_whitening`, and `fit_har_rv` / `fit_rv_ols` fit on train split only | PASS |
| R3 | Deterministic reproducibility | Seeded batch shuffling, cosine LR, and deterministic algorithms; full pytest suite (`python3.13 -m pytest`) | PASS |
| R4 | Validation-only model & hyperparameter selection | `training.py` selects best epoch by validation predictive NLL; hillclimb & calibration fit on validation only | PASS |
| R5 | Variational posterior objective without epistemic inflation | `elbo_gaussian_nll` penalizes epistemic variance on observed data while Empirical Bayes adapts per-layer `prior_std` | PASS |
| R6 | Calibrated, discriminative uncertainty | Monotone bounded sigmoid + Spiegelhalter–Lauritzen variance head + `vov_head` + split-conformal intervals (`calibration.py`) + Gauss–Hermite marginalization (`fair_value.py`) | PASS |
| R7 | Standalone BNN outperforms linear OLS references on points & distribution | `scripts/verify_canonical_config.py`: beats HAR-RV OLS, RV6 OLS, and Phase-21 15-scale OLS on 4-asset validation & test NLL, correlation, and CRPS | PASS |
