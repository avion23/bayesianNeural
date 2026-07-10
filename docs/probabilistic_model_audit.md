# Probabilistic model audit

## Predictive contract and units

The repository models a horizon return with a learned Student-t distribution.
The location head is in normalized per-step return units and the scale head is
in normalized per-step standard-deviation units. For an undiscounted horizon,
conditional location is `T * mu`, aleatoric variance is `T * sigma**2`, and
epistemic location variance is `T**2 * Var(mu)`. For discounted rewards the
corresponding factors are `sum(gamma**i)`, `sum(gamma**(2*i))`, and the square
of the location factor. Target normalization fixes the zero-return boundary at
zero for both supported return modes. Variances have squared normalized-target units and standard
deviations and Student-t scales have normalized-target units. Denormalization
multiplies scale/std by `abs(IQR)`, variance by `IQR**2`, and shifts location by
the target median.

The legacy `likelihood="gaussian"` name is retained for checkpoint output-shape
compatibility. Its second head maps smoothly to aleatoric log variance in
`[-10, 2]`; training and evaluation nevertheless use the unified Student-t NLL.
Post-hoc exact Student-t CRPS calibration multiplies total standard deviation by one positive
scalar and does not identify a unique aleatoric/epistemic partition.

`student_t_df = 2.0001 + softplus(nu_raw)` is learned. Gaussian epistemic noise
convolved with Student-t aleatoric noise is not Student-t, so the exposed
`student_t_scale` is explicitly moment matched:
`scale**2 = total_variance * (nu-2)/nu`. `P(up)=P(return>0)` is evaluated by the
same Student-t CDF and `P(down)` is constructed exactly as `1-P(up)`.
Predictive intervals use Student-t quantiles and the reported Student-t scale,
not Gaussian `1.96 * std` shortcuts.

Binary direction/reversal labels and positive volatility targets are not
conditional return distributions and are rejected by unified training. The
current probability is the ATM event `P(return > 0)`; this repository does not
yet implement strike or expiry expansion.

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
Student-t NLL plus `beta * KL / dataset_size`. Because NLL consumes the
moment-matched total predictive variance rather than an exact expectation of
conditional log likelihood, this is not a mathematically exact ELBO. It is a
proper Student-t score for the ADF moment approximation plus a KL penalty.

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
