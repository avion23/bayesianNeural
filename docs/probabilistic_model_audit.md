# Probabilistic model audit

## Predictive contract and units

The repository models a scalar normalized training target, not an option-price
event and not a Student-t return distribution. `mean` has units of normalized
target. All `*_var` values have squared normalized-target units and all
`*_std` values have normalized-target units. Denormalization by target IQR must
multiply standard deviation by `abs(IQR)` and variance by `IQR ** 2`; location
also receives the target median shift.

For the Gaussian likelihood, the second output is mapped to aleatoric log
variance in `[-10, 2]`. The Bayesian location output has propagated marginal
variance `epistemic_var`. Their sum is a moment-matched predictive variance.
Post-hoc CRPS calibration multiplies the total standard deviation by a single
positive scalar. It does not identify or separately calibrate aleatoric and
epistemic components. `uncalibrated_total_var` preserves the raw moment sum;
`total_var` and `total_std` consistently include calibration.

This model does not currently expose `P(up)` or `P(down)`. Direction/reversal
training treats a 0/1 target as Gaussian regression and thresholding its mean at
0.5; that value must not be described as a calibrated Bernoulli probability.
Likewise, there is no time-to-expiry, strike, log-moneyness, horizon-scaled
conditional Student-t location, Student-t scale, or degrees-of-freedom
parameterization in this repository. Student-t scale-versus-standard-deviation
claims therefore do not apply and must not be inferred from these outputs.

## Closed-form propagation

For one Bayesian linear output with mutually independent input coordinates and
factorized Gaussian weights,

```
E[y] = sum_i E[x_i] E[w_i] + E[b]
Var[y] = sum_i (v_xi v_wi + v_xi m_wi^2 + m_xi^2 v_wi) + v_b.
```

These marginal moments are exact under the stated independence assumptions.
The implementation does not carry covariance between output units, even though
shared random inputs induce it.

For `v(x) = r - q exp(-tau*x^2/2)` and a scalar Gaussian input, the first and
second moments in `npn_moments` are exact Gaussian integrals. Their numerical
implementation uses an `expm1` difference to avoid cancellation as input
variance approaches zero. Tests compare the identities with deterministic
96-point Gauss-Hermite quadrature.

Across a multilayer network the procedure is not exact. Each hidden marginal is
replaced by a Gaussian and all hidden covariance is discarded before the next
layer. This is diagonal assumed-density propagation (ADF). It is deterministic,
smooth almost everywhere, and single-pass, but it is not the exact predictive
distribution of the BNN.

## Objective, KL, and priors

The Gaussian KL for each factorized posterior parameter is

```
0.5 * (log(prior_var) - log(q_var)
       + (q_var + q_mean**2) / prior_var - 1).
```

The test suite compares the summed implementation with
`torch.distributions.kl_divergence`. Training uses batch-mean predictive
Gaussian NLL plus `beta * KL / dataset_size`. Because NLL consumes the
moment-matched total predictive variance rather than an exact expectation of
conditional log likelihood, this is not a mathematically exact ELBO. It is a
proper Gaussian score for the ADF moment approximation plus a KL penalty.

Empirical-Bayes updates optimize a damped type-II MAP layerwise prior variance
using posterior second moments and an inverse-gamma hyperprior. Since priors
change during training, comparisons across epochs are comparisons of a changing
penalized objective, not a fixed-prior ELBO. Validation and inference do not
perform empirical-Bayes updates.

Likelihood gradients remain connected through every hidden variance moment to
every `rho` parameter. A regression test excludes KL and checks finite,
non-zero likelihood gradients for every posterior variance tensor.

## Prohibited methods

Inference is one call to `predict_with_pfp`. No dropout layer, dropout function,
weight draw, repeated stochastic forward pass, or averaging loop is part of the
implemented solution. A repository guard scans `src/` and `scripts/` for the
forbidden dropout forms and common repeated-inference loop structures.
