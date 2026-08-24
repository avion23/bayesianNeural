# Bayesian return pipeline: architecture and mathematical audit

## 1. Problem from first principles

For a causal market window `x_t`, training history `D_t`, and future continuous return target `y_t`, the software should estimate

```text
p(y_t | x_t, D_t)
```

and expose enough of that distribution to make a later decision under transaction costs. The Bayesian posterior predictive is

```text
p(y* | x*, D) = integral p(y* | x*, w) p(w | D) dw.
```

The hard part is the integral. It is closed form for a few conjugate linear models. It is not closed form for a generic nonlinear neural network. Any practical nonlinear Bayesian neural network therefore chooses an approximation: posterior family, moment projection, local linearization, deterministic bound, numerical quadrature, or random sampling.

This project has an additional hard constraint: random-sampling inference is forbidden. The design must therefore make the approximation visible and deterministic rather than hiding stochastic integration behind an API.

## 2. High-level components

```text
+-----------------------+
| market data contract  |  src/market_data.py
| ordering, gaps, purge |
+-----------+-----------+
            |
+-----------v-----------+
| causal preprocessing  |  src/preprocessing.py
| features and targets  |
+-----------+-----------+
            |
+-----------v-----------+
| dataset construction  |  src/data_preparation.py
| windows and train fit |
+-----------+-----------+
            |
+-----------v-----------+
| Bayesian return model |  src/bayesian_last_layer.py
| feature map + BLL     |
+-----------+-----------+
            |
+-----------v-----------+
| probabilistic math    |  src/probabilistic.py
| NLL bound / CRPS      |
+-----------+-----------+
            |
+-----------v-----------+
| train and evaluate    |  src/training/
| proper selection      |
+-----------+-----------+
            |
+-----------v-----------+
| checkpoint inference  |  src/inference.py
| strict schema, 1 pass |
+-----------------------+
```

The module borders are deliberately data-oriented:

- preprocessing produces tensors and fitted statistics;
- the model maps a tensor batch to a distribution dictionary;
- the objective consumes only that dictionary and targets;
- evaluation consumes predictions and a fixed decision policy;
- persistence belongs to the CLI/caller, not the optimizer loop.

## 3. Canonical model

```text
window [B,T,F]
      |
      v flatten
+-----------------------+
| deterministic MLP     |  h = phi(x; theta)
+-----------+-----------+
            |
      +-----+--------------------+
      |                          |
      v                          v
+-------------+           +--------------+
| q(w)=N(mu,s)|           | scale head   |
| location BLL|           | deterministic|
+------+------+           +------+-------+
       |                         |
       v                         v
m = h mu + b             aleatoric variance
v = h^2 sigma^2 + ...
       |                         |
       +------------+------------+
                    v
          Student-t observation model
                    |
          one-pass predictive report
```

Only the location head is Bayesian. Conditional on the learned feature vector `h`, its moments are exact for the factorized Gaussian posterior:

```text
E[f]   = h^T mu_w + mu_b
Var[f] = (h^2)^T sigma_w^2 + sigma_b^2.
```

The KL from the factorized Gaussian posterior to the fixed zero-mean Gaussian prior is also analytical.

## 4. Closed-form Student-t training bound

Let

```text
f ~ N(m, v)
y | f ~ StudentT(nu, location=f, scale=s),  nu > 2.
```

Ignoring terms independent of `f`, Student-t negative log likelihood contains

```text
A log(1 + (y-f)^2 / (nu s^2)),  A = (nu+1)/2.
```

`log(1+z)` is concave, so Jensen's inequality gives

```text
E log(1 + Z) <= log(1 + E[Z]).
```

Because

```text
E[(y-f)^2] = (y-m)^2 + v,
```

the expected negative log likelihood is bounded above by

```text
U = lgamma(nu/2) - lgamma((nu+1)/2)
  + 0.5 log(nu pi) + log(s)
  + (nu+1)/2 * log(1 + ((y-m)^2 + v)/(nu s^2)).
```

Therefore

```text
-U - KL[q(w)||p(w)]
```

is a deterministic lower bound on the ordinary variational evidence lower bound. The bound equals ordinary Student-t NLL when `v=0`. The implementation tests the inequality against high-order deterministic Gauss-Hermite quadrature; quadrature is a test oracle, not a production inference path.

## 5. What is exact and what is approximate

| Operation | Status |
|---|---|
| Linear last-layer location moments | Exact under the factorized Gaussian posterior |
| Gaussian posterior KL | Exact |
| Scalar NPN activation moments in `canonical_bnn` | Exact for a scalar Gaussian input |
| Student-t expected-NLL objective | Valid deterministic Jensen bound, not equality for `v>0` |
| Deep feature extractor | Point estimate, not Bayesian |
| Factorized last-layer posterior | Variational approximation |
| Predictive Gaussian + Student-t convolution | Moment-matched Student-t for reported CDF/intervals |
| Probability of positive return | CDF of the moment-matched predictive distribution |
| Full old diagonal-ADF network | Layerwise approximation; hidden covariance is discarded |

The earlier implementation was correct about several local formulas but overclaimed the composition. Exact scalar activation moments do not make a deep diagonal moment-propagation network exact. Dependence between hidden units and non-Gaussian hidden distributions are lost after every projection.

## 6. Violations found and corrected

### 6.1 Predictive score plus KL was called variational training

The old full-ADF path optimized Student-t NLL of a moment-matched predictive distribution plus a small KL term. That is not the expected log likelihood of a declared variational model and is not a standard ELBO.

**Correction:** the canonical last-layer path uses the explicit Student-t expected-NLL bound plus analytical KL.

### 6.2 Permanently underweighted KL

A final coefficient such as `0.01` is tempered/generalized Bayes. It may be useful as a heuristic, but it is not the ordinary posterior implied by the stated prior and likelihood.

**Correction:** final `max_beta` is fixed at `1.0`; warm-up affects optimization only.

### 6.3 The prior silently moved during optimization

Empirical-Bayes updates were enabled through a default hidden inside the training loop, even when configuration did not declare them. This changes the objective and makes runs difficult to reproduce.

**Correction:** the canonical validator rejects moving-prior updates.

### 6.4 Model selection used threshold-optimized PnL

The validation threshold sweep selected the best threshold on the same observations and then replaced the fixed-policy metrics. Checkpoint selection also used the resulting noisy strategy score.

**Correction:** checkpoints minimize predictive NLL, a proper probabilistic score. `trade_threshold` is fixed. A sweep is diagnostic data with a `diagnostic_` prefix and cannot overwrite the policy or select the model.

### 6.5 Different objectives controlled optimizer, scheduler, and early stopping

Correlation drove the scheduler while thresholded PnL drove early stopping. The trained density and the selection mechanism therefore optimized different objects.

**Correction:** optimizer likelihood, scheduler, and checkpoint selection all use predictive log score; economic metrics remain separate diagnostics.

### 6.6 Advertised presets could not pass validation

Classification, reversal, volatility, and disabled multiframe presets were mixed into one continuous-return model.

**Correction:** only runnable continuous-return presets are advertised. Invalid target families fail at configuration validation.

### 6.7 Training had filesystem side effects

The optimization function created directories, plots, JSON, model files, and checkpoints. This coupled model tests to the working directory.

**Correction:** `run_training` returns in-memory artifacts. The CLI owns persistence.

### 6.8 Batch means were averaged without batch-size weighting

A smaller final batch had the same weight as every full batch in reported train and validation loss.

**Correction:** losses are accumulated by sample count.

### 6.9 The supported CLI exposed a second, inconsistent optimizer path

The CMA command constructed the historical full-ADF model directly and selected candidates with economic validation metrics. It therefore bypassed the canonical model builder and reintroduced both probabilistic-model drift and search-on-validation bias.

**Correction:** the supported CLI now exposes only canonical training and checkpoint inspection. The old experiment script remains readable for research provenance but is not a production entry point. A future hyperparameter search must call the canonical builder and use nested chronological evaluation with an untouched outer period.

## 7. Why not keep the full network Bayesian?

Under the no-random-sampling constraint, the main alternatives are:

1. layerwise variance propagation / assumed-density filtering;
2. a Bayesian last layer or neural-linear model;
3. a Laplace or linearized-network approximation;
4. deterministic numerical integration for selected low-dimensional latent variables.

Layerwise propagation is fast, but its approximation error compounds with depth and diagonal covariance. Linearized Laplace methods can model more network uncertainty but require curvature machinery and additional approximation choices. A Bayesian last layer is the smallest model that is Bayesian, single-pass, differentiable, testable, and honest about where uncertainty exists.

Relevant work:

- Hernández-Lobato and Adams, *Probabilistic Backpropagation for Scalable Learning of Bayesian Neural Networks* (ICML 2015).
- Haußmann, Hamprecht, and Kandemir, *Sampling-Free Variational Inference of Bayesian Neural Networks by Variance Backpropagation* (UAI 2020).
- Harrison, Willes, and Snoek, *Variational Bayesian Last Layers* (ICLR 2024).
- Ortega, Rodriguez Santana, and Hernández-Lobato, *Variational Linearized Laplace Approximation for Bayesian Deep Learning* (ICML 2024).
- Klein et al., *Accelerated Execution of Bayesian Neural Networks using a Single Probabilistic Forward Pass and Code Generation* (2025 preprint).
- Wieczorek et al., *Calibrated Sampling-Free Uncertainty Estimation in Bayesian Deep Learning* (2026 preprint).

The 2026 NTK-projected last-layer work is a plausible next step because it addresses the principal weakness of a standard last layer: underestimated feature uncertainty. It is not adopted here because the NTK projection and subsampling machinery would materially enlarge the trusted core; a deterministic implementation can be evaluated separately against this smaller baseline.

## 8. Evaluation protocol

The inner model loop follows these rules:

```text
train data       -> gradient updates
validation data  -> predictive NLL checkpoint selection
fixed policy     -> economic diagnostics
threshold sweep  -> diagnostic only
held-out future  -> final claim, outside the inner loop
```

A validation result is not a trading result. Hyperparameter search, threshold search, feature search, and repeated strategy trials all consume statistical degrees of freedom. A final trading claim requires untouched later data or prospective operation, with the number of attempted variants recorded.

Use at least:

- predictive NLL and CRPS;
- Brier/log loss for the sign event;
- empirical interval coverage and calibration slope/scale;
- fixed-policy turnover and net return after realistic costs;
- walk-forward or rolling held-out periods;
- performance by asset and regime rather than only pooled averages.

## 9. Testability

The core tests avoid implementation trivia and test mathematical behavior:

- the Student-t bound equals NLL at zero epistemic variance;
- the bound dominates deterministic quadrature;
- last-layer moments match direct algebra;
- every posterior parameter receives finite nonzero gradient;
- repeated inference is bitwise deterministic;
- probabilities are complementary;
- all advertised presets validate;
- moving priors and tempered final KL are rejected;
- threshold sweeps do not change the fixed policy;
- a complete synthetic training run writes no files.

## 10. Remaining limits

- The feature extractor is a point estimate. Last-layer epistemic variance is usually narrower than full-network uncertainty.
- The factorized posterior cannot represent correlations between final-layer weights.
- The reported Student-t predictive is a moment match, not the exact convolution of Gaussian location uncertainty and Student-t observation noise.
- A global learned degrees-of-freedom parameter and conditional scale can be weakly identified on small samples.
- Financial returns are non-stationary; Bayesian uncertainty under a static training distribution does not by itself solve regime shift.
- The repository still contains historical experiment scripts. They are not exposed by the supported CLI. The production path is `cli.py train` plus `src/training`, `src/bayesian_last_layer.py`, and `src/inference.py`.

These limits are model facts, not implementation bugs. They should be measured prospectively rather than hidden behind more knobs.
