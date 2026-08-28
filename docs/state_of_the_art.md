# State-of-the-art position and benchmark contract

## Current position

This repository is stronger mathematically than a standard variational Bayesian
last layer when the conjugate regression model is appropriate:

- the final-layer posterior is solved rather than parameterized by free
  variational tensors;
- global variance is integrated rather than point-estimated;
- training uses exact marginal likelihood rather than an ELBO or Jensen bound;
- predictive heavy tails arise from exact conjugacy;
- full final-layer covariance and ARD prior precision are retained;
- long datasets are handled through exact sufficient statistics.

It is not an exact all-layer finite BNN. Earlier-layer uncertainty is omitted.
A claim that it is globally state of the art requires empirical evidence.

## Relevant frontier

The principal comparison classes are:

1. Variational Bayesian Last Layers (ICLR 2024): sampling-free, scalable,
   likelihood-flexible, but variational.
2. Variational Linearized Laplace (ICML 2024): broader network uncertainty via
   a sparse-GP approximation, but no longer a closed-form exact posterior.
3. Sampling-Free Variance Backpropagation (UAI 2020): all-layer analytic
   approximate ELBO, with layerwise approximation error.
4. Rich Bayesian Last Layers with projected/subsampled NTK features (ICML
   2026): an efficient feature-space correction for earlier-layer uncertainty;
   the posterior remains a small Bayesian linear solve while the NTK projection
   is approximate.
5. Exact NNGP/NTK Gaussian-process regression: whole-network Bayesian in an
   infinite-width limit, but normally cubic in the number of observations.

Primary references:

- Harrison, Willes, Snoek, *Variational Bayesian Last Layers*, ICLR 2024.
- Ortega, Rodriguez Santana, Hernández-Lobato, *Variational Linearized Laplace
  Approximation for Bayesian Deep Learning*, ICML 2024.
- Haußmann, Hamprecht, Kandemir, *Sampling-Free Variational Inference of
  Bayesian Neural Networks by Variance Backpropagation*, UAI 2020.
- Calvo-Ordoñez et al., *Richer Bayesian Last Layers with Subsampled NTK
  Features*, ICML 2026.

## Definition of “best”

No architecture wins by declaration. A release can claim leadership only after
one frozen protocol beats all baselines on untouched rolling periods.

Required methods:

```text
unconditional exact Student-t
regularized linear regression
deterministic MLP
this exact conjugate BNN
VBLL
projected-NTK Rich-BLL
linearized Laplace / VLLA
exact NNGP on a tractable subset
```

Required measurements:

```text
predictive NLL
CRPS
directional log loss
Brier score
80% and 95% interval calibration
calibration under volatility shifts
OOD uncertainty under time/regime shifts
fixed-policy return after fees and turnover
training time, peak memory, inference latency
```

Required experimental controls:

- expanding or rolling chronological folds;
- a final untouched future period;
- identical features and target definition across probabilistic methods;
- every attempted configuration recorded;
- no test-period threshold selection;
- confidence intervals by block bootstrap or another dependence-aware method;
- ablation of ARD, relative-noise head, feature width, and evidence training.

## Next extension

The most defensible next feature is a projected empirical-NTK correction. It
would estimate a positive-definite transformation of the existing final-layer
features and feed those transformed features into the same exact conjugate
head. That targets the current model's main weakness—underestimated
feature-extractor uncertainty—without introducing posterior sampling.

It remains an approximation and should remain optional until the benchmark
contract above shows a repeatable proper-score gain large enough to justify its
Jacobian and projection cost.
