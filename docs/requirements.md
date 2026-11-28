# Verification Matrix

| ID | Requirement | Verification | Status |
|---|---|---|---|
| R1 | Strict causality & gap purging | `bayesian_neural/data.py`, `tests/test_data.py` | PASS |
| R2 | Train-only scaling & ZCA whitening | `Normalizer.fit`, `fit_summary_whitening`, `tests/test_volatility_mode.py` | PASS |
| R3 | Deterministic reproducibility | `tests/` (`342` unit & integration tests) | PASS |
| R4 | Exact bivariate Weierstrass last-layer covariance & log-normal head | `bayesian_neural/probability.py`, `tests/test_probability.py` | PASS |
| R5 | Non-collapsed variational posterior (`elbo_gaussian_nll` + Empirical Bayes) | `bayesian_neural/training.py`, `tests/test_training_math.py` | PASS |
| R6 | Calibrated predictive uncertainty & Gauss–Hermite contract pricing | `bayesian_neural/calibration.py`, `bayesian_neural/fair_value.py` | PASS |
| R7 | Out-of-sample superiority across BTC, ETH, BNB, DOGE | `scripts/verify_canonical_config.py` | PASS |
