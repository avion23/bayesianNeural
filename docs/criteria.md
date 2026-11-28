# System Criteria

1. **Causality**: Derive targets (`log_realized_volatility` or `delayed_return`) and
   all multi-scale RV / Garman–Klass / semivariance features strictly causally without
   price clipping on targets.
2. **Integrity**: Reject non-positive prices, unordered timestamps, and gap-crossing windows.
3. **Split Discipline**: Chronological, purged splits; train-only `Normalizer` and ZCA
   `summary_whiten`; validation-only checkpoint selection and calibration; single test pass.
4. **Analytical Moment Propagation**: Propagate `(mean, variance)` through `BayesianLinear`
   and `NPNActivation`, exact `D×D` bivariate Weierstrass covariance at the final hidden
   layer (`D <= 128`), and closed-form log-normal moments on the monotone bounded variance
   head — zero Monte Carlo sampling and zero dropout.
5. **Variational Objective**: Optimize `elbo_gaussian_nll` + warmed analytical KL with
   AdamW (variational parameters exempted from decoupled weight decay), cosine LR decay,
   posterior `std_floor`, and damped Inverse-Gamma Empirical Bayes prior updates.
6. **Portability**: Deterministic execution across `"auto"`, `"cpu"`, `"cuda"`, and `"mps"`.
