# Selection criteria and candidate audit

The architecture is selected against these criteria before implementation. A
candidate that fails criteria 1–5 is not admissible for the supported model.

## Criteria

1. **No Monte Carlo** — no posterior draws, dropout sampling, particle filters,
   sampled ensembles, or repeated stochastic prediction passes.
2. **Exact declared Bayesian integration** — posterior conditioning, marginal
   evidence, and posterior prediction must be analytical for the declared
   Bayesian state; approximations must be outside that state and named.
3. **Direct analytical training** — neural parameters must receive gradients
   from exact collapsed marginal evidence or exact chronological predictive
   density, not from a sampled estimator.
4. **Legitimate Bayesian neural-network identity** — a learned neural
   representation must feed uncertain Bayesian coefficients whose posterior
   changes the predictive distribution.
5. **Exact heavy-tailed prediction** — Student-t tails must arise by conjugate
   marginalization, not by fitting a Student-t likelihood and moment-matching a
   different convolution.
6. **Persistent stochastic volatility** — predictive tail thickness and global
   variance must adapt after shocks instead of converging permanently to a
   fixed Gaussian-noise estimate.
7. **Causal time-series semantics** — no future feature leakage, random split,
   overlapping return targets, or validation-selected trading policy.
8. **Regime adaptation** — coefficient uncertainty and mean dynamics must
   evolve online, with process uncertainty scaled by elapsed market time.
9. **Early-layer uncertainty correction** — ordinary Bayesian-last-layer
   underconfidence must be corrected without full-network sampling.
10. **Extrapolation awareness** — feature construction must retain a mechanism
    for Bayesian leverage to grow away from the training scale.
11. **Numerical integrity** — float64 Bayesian algebra, Cholesky solves,
    positive-definite parameterization, Joseph updates, condition-number caps,
    and fail-closed Schur-complement checks.
12. **Bounded memory and deployment cost** — training streams sufficient
    statistics or checkpoints a chronological filter; live prediction and
    updates remain `O(d^2)` in Bayesian-head width.
13. **Proper evaluation** — NLL, CRPS, PIT, event log loss, Brier score,
    calibration, runtime, memory, baseline deltas, and one untouched future
    test period.
14. **Operational simplicity** — one target, one supported model family,
    explicit state, strict checkpoint schema, and no compatibility wrappers
    around incompatible mathematics.
15. **Behavioral verification** — tests target algebraic identities,
    determinism, covariance invariants, exact-evidence gradients, chunk
    invariance, volatility adaptation, and remote CI.

## Candidate matrix

| Candidate | No sampling | Exact declared posterior/evidence | Dynamic | Early-layer uncertainty | Persistent heavy tails | Decision |
|---|---:|---:|---:|---:|---:|---|
| Deep diagonal ADF / PBP | yes | no; repeated Gaussian projection | possible | approximate all-layer moments | model-dependent | comparator only |
| Variance Backpropagation BNN | yes | approximate variational ELBO | no | yes | model-dependent | comparator only |
| VBLL | yes | variational last layer | no | no | not inherently | strong baseline |
| Linearized Laplace / VLLA | deterministic variants | Laplace/variational approximation | no | yes | not inherently | strong comparator, larger trusted core |
| Exact deep-kernel GP | yes | exact only for fixed features, `O(N^3)` dense | awkward | kernel-level | likelihood-dependent | infeasible canonical path |
| Gaussian-process neurons | yes | analytical measure propagation; inducing variables use MAP | possible | compositional | likelihood-dependent | separate research branch |
| Static Normal–Inverse-Gamma neural-linear | yes | yes, conditional on neural features | no | no | df grows with data only once | required baseline |
| Dynamic NIG neural-linear, fixed variance | yes | yes | yes | no | df diverges over time | required ablation |
| Rich dynamic NIG, fixed variance | yes | yes for deployed state | yes | deterministic projected eNTK | df diverges | incomplete |
| **Rich dynamic beta–gamma NIG neural-linear** | **yes** | **yes for deployed Bayesian state and evidence** | **yes** | **deterministic Rich-BLL projection** | **yes** | **selected** |

## Decision

The supported model is a **causal neural encoder plus a Rich-BLL projected,
dynamic Normal–Inverse-Gamma Bayesian linear state with exact beta–gamma
precision discounting**.

It is the strongest candidate found that simultaneously provides:

- exact closed-form Bayesian conditioning and Student-t prediction;
- direct differentiable evidence training;
- online coefficient and volatility adaptation;
- deterministic correction for omitted encoder uncertainty;
- no Monte Carlo in training, inference, calibration, or updates;
- a small mathematical core suitable for line-by-line audit.

The boundary is explicit: the temporal encoder is a point estimate, and the
Rich-BLL projected empirical-NTK metric is a deterministic approximation to
full-network uncertainty. Calling the complete nonlinear weight posterior
“exact” would be false. The deployed Bayesian state itself is exact under the
declared dynamic model.

## Acceptance gates

An architecture is not accepted as state of the art because it is elaborate.
On every untouched test period it must report, without cherry-picking:

1. NLL and CRPS improvements over the static unconditional Student-t baseline;
2. improvements over an **exact dynamic intercept-only beta–gamma baseline**;
3. ordinary static BLL, ordinary dynamic BLL, Rich static BLL, and final Rich
   dynamic ablations;
4. PIT, interval coverage, event log loss, Brier score, and uncertainty/error
   rank correlation;
5. runtime, memory, parameter count, Rich projection residual, and metric
   condition number;
6. all attempted configurations and multiple chronological market periods.

Until those gates are passed prospectively, this repository is a
frontier-oriented implementation, not an unsupported “world best” claim.
