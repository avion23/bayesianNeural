# Supported-system criteria

The implementation provides one auditable, sampling-free analytical Bayesian
neural network path for volatility forecasting.

## Required behavior

1. Derive the configured target — `log_realized_volatility` (default) or legacy
   `delayed_return` — causally from raw unclipped prices.
2. Use only causal OHLCV log-return features and optional causal trailing
   close-RV, Garman–Klass range-RV, and downside semivariance ladders.
3. Reject invalid market streams and gap-crossing input-to-target spans.
4. Keep chronological, purged splits with non-overlapping validation/test
   evaluation intervals.
5. Fit normalization (`feature_center`, `feature_scale`, `target_center`,
   `target_scale`) and `summary_whiten` ZCA preconditioning on training data only.
6. Propagate factorized Gaussian moments analytically through `BayesianLinear`
   layers, `NPNActivation` (`hidden_sizes`, default `(64, 32)`), `summary_skip`,
   `vov_head`, and the Spiegelhalter–Lauritzen monotone sigmoid variance head
   without Monte Carlo sampling.
7. Report aleatoric, epistemic, and additive total variance.
8. Train with the analytical variational ELBO (`elbo_gaussian_nll`), scheduled
   KL divergence, AdamW (with variational parameters exempted from decoupled
   weight decay), cosine LR decay, and damped Empirical Bayes prior updates.
9. Select checkpoints strictly by validation predictive Gaussian NLL and score
   the frozen best model on test once.
10. Preserve atomic epoch progress and schema-validated checkpoints across
    `"auto"`, `"cpu"`, `"cuda"`, and `"mps"` devices.
11. Support deterministic Gauss–Hermite log-normal volatility marginalization in
    `fair_value.py` and validation-fitted dispersion/center/conformal calibration
    in `calibration.py`.

## Approximation boundary

Factorized weight posteriors, diagonal assumed-density filtering (ADF) across
hidden layers, and the Spiegelhalter–Lauritzen probit moment on the output
variance head are deterministic analytical approximations rather than exact
full-covariance posteriors.
