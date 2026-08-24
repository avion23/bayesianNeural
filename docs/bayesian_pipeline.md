# Bayesian return pipeline: architecture and mathematical audit

## 1. Problem from first principles

For a causal market window `x_t`, training history `D_t`, and future continuous return target `y_t`, the software should estimate

```text
p(y_t | x_t, D_t)
```

and expose that distribution to a later decision rule that accounts for fees, turnover, and risk. The Bayesian posterior predictive is

```text
p(y* | x*, D) = integral p(y* | x*, w) p(w | D) dw.
```

The integral is closed form for a small class of conjugate linear models. It is not closed form for a generic nonlinear neural network. A practical Bayesian neural network must therefore declare an approximation: a posterior family, a local linearization, moment projection, deterministic bound, numerical quadrature, or random sampling.

This project has a hard constraint: Monte Carlo is not allowed. The approximation must therefore be deterministic, differentiable, explicit in the model contract, and testable without pretending that a generic deep posterior has become exact.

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

The module borders are intentionally small:

- preprocessing produces tensors and immutable fitted statistics;
- the model maps one tensor batch to a distribution dictionary;
- the objective consumes only that distribution and targets;
- evaluation transforms distributions into raw target units before event probabilities and economic metrics;
- persistence belongs to the CLI, not the optimizer loop.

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
+------------------+      +--------------+
| q(w)=N(mu,L L^T) |      | scale head   |
| Bayesian location|      | deterministic|
+---------+---------+      +------+-------+
          |                       |
          v                       v
m = z^T mu                 aleatoric scale
v = ||z^T L||^2
          |                       |
          +-----------+-----------+
                      v
            Student-t observation model
                      |
            one-pass predictive report
```

`z` is the learned feature vector with an appended constant for the bias. The feature vector is normalized to a fixed L2 norm before the Bayesian head. Without a scale constraint, a point-estimated backbone can inflate `h` while shrinking `w`, reducing the apparent KL without changing the function.

Only the location head is Bayesian. Conditional on `z`, the dense Gaussian posterior gives exact moments:

```text
E[f]   = z^T mu
Var[f] = z^T (L L^T) z = ||z^T L||^2.
```

For an isotropic Gaussian prior `p(w) = N(0, sigma_p^2 I)`, the KL is analytical:

```text
KL[q || p] = 1/2 [
    (tr(L L^T) + mu^T mu) / sigma_p^2
    - d
    + d log(sigma_p^2)
    - log det(L L^T)
].
```

A dense last-layer covariance is affordable because there is one scalar location output. It represents correlations among final-layer weights without introducing sampling or curvature infrastructure.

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

is a deterministic lower bound on the ordinary variational evidence lower bound. The bound equals ordinary Student-t NLL when `v=0`. The implementation tests the inequality against high-order deterministic Gauss-Hermite quadrature. Quadrature is a test oracle, not a production inference path.

The training objective is

```text
J = U + KL[q(w)||p(w)] / N.
```

KL warm-up may change early optimization dynamics, but it reaches one. A permanent coefficient below one is tempered or generalized Bayes and is rejected rather than mislabeled as the declared posterior.

## 5. What is exact and what remains approximate

| Operation | Status |
|---|---|
| Dense Bayesian last-layer location moments | Exact conditional on the learned feature vector |
| Gaussian posterior KL | Exact |
| Student-t expected-NLL term | Valid deterministic Jensen bound; not equality when `v > 0` |
| Deep feature extractor | Point estimate, not Bayesian |
| Dense Gaussian last-layer posterior | Variational, unimodal approximation |
| Gaussian-location plus Student-t convolution | Moment-matched Student-t for reported CDFs and intervals |
| Probability of positive raw return | CDF of the raw-unit moment-matched predictive distribution |
| Historical deep diagonal ADF model | Layerwise projection; dependence and non-Gaussianity are discarded |

The previous work got several local formulas right. Linear Gaussian moment propagation, scalar activation moments, Gaussian KL, and Student-t CDF calculations were individually useful. The error was treating their composition as an exact or coherent deep Bayesian posterior. Exact scalar moments do not make a deep diagonal moment-propagation network exact.

## 6. Violations found and corrected

### 6.1 Predictive score plus KL was called variational training

The historical full-ADF path optimized a Student-t score for a moment-matched predictive distribution plus a separately weighted KL. That expression was not the expected log likelihood of a declared variational model and therefore was not a standard ELBO.

**Correction:** the canonical last-layer path uses the explicit deterministic upper bound on expected Student-t NLL plus analytical Gaussian KL.

### 6.2 Permanently underweighted KL

A final KL coefficient such as `0.01` changes the posterior temperature. It can be a heuristic, but it is not ordinary Bayes under the stated prior and likelihood.

**Correction:** the final coefficient is one. Configuration rejects a permanently tempered objective.

### 6.3 The prior silently moved during optimization

Empirical-Bayes prior updates were enabled by training-loop behavior rather than by an explicit model definition. This changed the objective over time and made runs difficult to reproduce or compare.

**Correction:** the canonical path uses a fixed prior and rejects moving-prior updates.

### 6.4 Full diagonal covariance was used where dense covariance is cheap

A scalar Bayesian output over a modest feature vector does not require a factorized posterior. Ignoring final-layer weight correlations threw away uncertainty structure without buying a meaningful simplification.

**Correction:** the last layer uses a dense Cholesky-parameterized Gaussian posterior, including its bias.

### 6.5 Model selection used threshold-optimized PnL

A validation threshold sweep selected the best threshold on the same observations and then replaced the fixed-policy metrics. Checkpoint selection also used the resulting noisy strategy score. This is model-selection leakage.

**Correction:** checkpoints minimize predictive Student-t NLL, a proper probabilistic score. The scheduler and early stopping use the same score. Economic scores are reported separately.

### 6.6 Zero in normalized target space was treated as zero economic return

A return target is normalized before training. Unless the fitted target median is exactly zero, `P(y_normalized > 0)` is not `P(return > 0)`. The old path could therefore report a direction probability for the wrong event while computing PnL in raw units.

**Correction:** one affine distribution transform converts location, scale, variance, intervals, and direction probability into raw log-return units. Evaluation and checkpoint inference share this module.

### 6.7 Calibration could mutate the training objective

A post-hoc uncertainty multiplier was stored on the model and also flowed through quantities consumed by the training loss. Reusing a calibrated model for continued training could therefore change the objective.

**Correction:** the model exposes uncalibrated epistemic and aleatoric quantities for the variational objective. The calibration multiplier affects reporting only.

### 6.8 Different objectives controlled optimizer, scheduler, and early stopping

Likelihood trained the model, correlation drove the scheduler, and thresholded PnL drove early stopping. These components optimized incompatible targets.

**Correction:** likelihood training, scheduler updates, and checkpoint selection are aligned around predictive log score. PnL remains a downstream diagnostic.

### 6.9 Advertised presets could not pass the canonical validator

Classification, reversal, volatility, disabled multiframe paths, and historically optimized configurations were mixed into one continuous-return interface.

**Correction:** only runnable continuous-return presets are advertised. Other target families fail early rather than being coerced into the same output contract.

### 6.10 Training had filesystem side effects

The optimization function created directories, plots, JSON, and checkpoints. This coupled mathematical tests to the current working directory and could leave empty result directories after failures.

**Correction:** `run_training` returns in-memory artifacts. The CLI creates and writes an output directory only after successful training.

### 6.11 Batch means were averaged without sample weighting

A smaller final batch had the same influence as every full batch in reported train and validation loss.

**Correction:** losses are accumulated by sample count.

### 6.12 The supported CLI exposed a second probabilistic architecture

The CMA command constructed the historical full-ADF model directly and selected candidates using economic validation metrics. It bypassed the canonical builder and reintroduced both model drift and search-on-validation bias.

**Correction:** the supported CLI exposes only canonical training and checkpoint inspection. Historical scripts remain as research provenance, not production entry points. A future hyperparameter search must call the canonical builder and use nested chronological evaluation with an untouched outer period.

### 6.13 Repeated runs were not fully reproducible

Model initialization and shuffled loader order did not share one explicit run seed.

**Correction:** configuration contains one seed used for initialization and the training loader generator. The focused suite compares complete repeated state dictionaries bit for bit on CPU.

## 7. Why this architecture fits the constraint

Under a strict no-random-sampling rule, the main defensible choices are:

1. layerwise variance propagation or assumed-density filtering;
2. a Bayesian last layer or neural-linear model;
3. a Laplace or linearized-network approximation;
4. deterministic numerical integration over a deliberately low-dimensional latent state.

Layerwise propagation is fast, but diagonal projection loses dependence after every layer. Linearized Laplace methods capture a broader form of network uncertainty but introduce curvature, linearization, and approximation choices. Deterministic quadrature becomes expensive with dimension. A dense Bayesian last layer is the smallest architecture that is Bayesian, one-pass, differentiable, reviewable, and honest about where uncertainty exists.

The architecture follows a functional-core/imperative-shell split:

```text
pure tensor math
    target transform
    NLL bound
    KL
    metrics
        |
        v
imperative shell
    data loading
    optimizer steps
    checkpoint persistence
```

It also follows a libcurl/Quake-style preference: explicit data flow, few abstraction layers, one construction point, no service locator, no hidden global state, no compatibility wrapper around incompatible checkpoint mathematics, and narrow modules whose invariants can be tested directly.

## 8. Evaluation protocol

The inner loop follows this separation:

```text
training period   -> gradient updates
validation period -> predictive NLL checkpoint selection
fixed policy      -> economic diagnostics
threshold sweep   -> diagnostic only
untouched future  -> final claim, outside the inner loop
```

A validation result is not a trading result. Hyperparameter search, feature search, threshold search, and repeated strategy trials consume statistical degrees of freedom. Final claims require untouched later data or prospective operation, with the number of attempted variants recorded.

At minimum, report:

- predictive NLL and CRPS;
- Brier score and log loss for the positive-return event;
- 80% and 95% interval coverage after the declared calibration step;
- fixed-policy turnover and net return after realistic costs;
- walk-forward or rolling held-out periods;
- results by asset and regime, not only pooled averages.

The single post-hoc uncertainty multiplier is fitted after checkpoint selection. It corrects global scale only; it cannot repair wrong conditional means, missing regimes, or feature-extractor uncertainty.

## 9. Testability

Tests target mathematical behavior rather than interfaces:

- the Student-t bound equals ordinary NLL at zero epistemic variance;
- the bound dominates deterministic Gauss-Hermite integration;
- dense-covariance head moments match direct matrix algebra;
- every posterior parameter receives finite nonzero gradient;
- calibration does not alter the training objective;
- repeated inference and repeated seeded CPU training are deterministic;
- raw-unit positive-return probabilities are complementary;
- all advertised presets validate;
- moving priors, tempered final KL, and old checkpoint schemas are rejected;
- threshold sweeps do not change the fixed policy;
- a complete synthetic training run creates no files.

The test suite deliberately avoids asserting constructor trivia or mirroring implementation line by line. Module interfaces are kept small enough to exercise through behavior.

## 10. State of the art and next candidates

The design sits in the sampling-free Bayesian neural-network family but deliberately chooses a smaller trusted core than a full deep approximation. Relevant lines of work include:

- probabilistic backpropagation and assumed-density propagation through networks;
- variance backpropagation for sampling-free variational inference;
- variational Bayesian last layers;
- variational linearized Laplace approximations;
- single probabilistic forward-pass execution and code generation;
- calibrated sampling-free uncertainty estimation;
- NTK-projected last-layer methods intended to recover some feature uncertainty.

The most plausible next experiment is an NTK-projected or linearized last-layer method evaluated against this schema-4 baseline. It should be added only if it improves rolling proper scores and calibration enough to justify curvature or Jacobian machinery. It must not replace the baseline merely because it is more sophisticated.

## 11. Remaining limits

- The feature extractor is a point estimate. Last-layer uncertainty normally understates representation and feature uncertainty.
- The dense Gaussian posterior is still unimodal.
- The reported Student-t predictive is a moment match, not the exact convolution of Gaussian location uncertainty and Student-t observation noise.
- Learned global degrees of freedom and conditional scale can be weakly identified on small samples.
- A static posterior does not solve distribution shift or changing market microstructure.
- Historical scripts remain in the repository for provenance and may use retired assumptions; they are not supported production entry points.
- Bayesian uncertainty does not create signal. A well-calibrated model can correctly conclude that the conditional edge is indistinguishable from zero.

These are model facts, not implementation defects. They should be measured prospectively against simpler baselines.
