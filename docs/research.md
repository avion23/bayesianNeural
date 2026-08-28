# Research position

The project combines exact conjugate neural-linear inference, an exact dynamic
variance-discount model, and a recent deterministic correction for ordinary
Bayesian-last-layer underconfidence.

## Candidate research

### Variational Bayesian Last Layers — ICLR 2024

Harrison, Willes, and Snoek introduced a deterministic, sampling-free
variational BLL with quadratic cost in final feature width. It is an important
baseline, but remains variational and omits encoder-induced epistemic
uncertainty.

- https://proceedings.iclr.cc/paper_files/paper/2024/hash/ee56aa4fe26a189782f507d843fd5272-Abstract-Conference.html

### Variational Linearized Laplace — ICML 2024

Ortega, Rodríguez Santana, and Hernández-Lobato approximate linearized Laplace
with a variational sparse Gaussian process. It covers broader network
uncertainty than ordinary BLLs, but is neither conjugate nor exact and requires
a larger trusted inference core.

- https://proceedings.mlr.press/v235/ortega24a.html

### Sampling-Free Variance Backpropagation — UAI 2020

Haußmann, Hamprecht, and Kandemir derive an analytically tractable approximate
ELBO for a specialized ReLU BNN. It is a relevant full-network, sampling-free
comparator; its posterior is still variational and approximate.

- https://proceedings.mlr.press/v115/haussmann20a.html

### Richer Bayesian Last Layers — 2026

Calvo-Ordoñez et al. project Neural Tangent Kernel features into the last-layer
feature space. Their construction addresses BLL epistemic underestimation,
retains BLL-like inference cost, and gives posterior variance no smaller than
ordinary BLL variance. This motivates `rich.py`.

- https://arxiv.org/abs/2602.01279

### Exact uncertainty propagation via GP neurons — UAI 2026

Meng and Zhang introduce Gaussian-process neurons that map factorized Gaussian
measures analytically through deep compositions. This is a promising separate
model class. Its inducing variables are deterministic MAP parameters, and it
does not by itself provide the exact dynamic weight-space posterior and online
financial state used here.

- https://proceedings.mlr.press/v337/meng26a.html

### Dynamic online regression — ICML 2024

Jacobsen and Cutkosky show the value of learned discounting in dynamic online
linear regression. The present implementation uses a Bayesian conjugate state
rather than a regret-only forecaster, but shares the requirement that a static
coefficient vector is inadequate under drift.

- https://proceedings.mlr.press/v235/jacobsen24a.html

### Beta/Wishart variance discounting in Bayesian DLMs

Triantafyllopoulos develops multiplicative stochastic-volatility evolution for
Bayesian dynamic linear models using Wishart and beta distributions and applies
it to financial prices. The scalar beta–gamma specialization implemented here
keeps variance inference and Student-t forecasting exact while adapting after
volatility shocks.

- https://arxiv.org/abs/0802.0214

## Why this implementation is selected

The selected Rich dynamic beta–gamma NIG model is not the most elaborate
candidate. It is the strongest audited design found that keeps all of these
simultaneously:

- exact Bayesian integration for the deployed posterior state;
- exact heavy-tailed Student-t predictions;
- direct neural training through analytical evidence;
- zero Monte Carlo;
- coefficient and volatility adaptation;
- deterministic encoder-uncertainty correction;
- bounded-memory training and `O(d^2)` live updates;
- a small enough trusted core for behavioral mathematical tests.

## What must still be demonstrated

No implementation should be called world-best before preregistered comparison
on identical chronological splits. At minimum compare:

1. static unconditional NIG;
2. exact dynamic beta–gamma intercept-only model;
3. deterministic Student-t TCN;
4. official VBLL;
5. ordinary exact static NIG BLL;
6. ordinary exact dynamic NIG BLL;
7. Rich static NIG BLL;
8. final Rich dynamic beta–gamma NIG BLL;
9. deterministic VLLA or another linearized-Laplace implementation;
10. sampling-free Variance Backpropagation;
11. GP-neuron model where a comparable likelihood is available.

Report every attempted configuration, multiple markets, multiple untouched
future periods, NLL, CRPS, event log loss, Brier score, PIT, coverage, runtime,
and memory. Profitability is a downstream decision-system claim, not evidence
that a posterior approximation is correct.
