# Unified analytical directional BNN

`src.models.BNN` now adapts the audited probabilistic primitives and return-unit
conventions from the `crypto-updown-predictor` sigma BNN with
`predict_mu=True`. The window architecture and scale-head parameterization are
not state-dict equivalent:

- factorized Bayesian linear marginal moments and NPN scalar moments;
- one deterministic diagonal assumed-density forward pass;
- a location head and positive aleatoric variance head;
- learned `nu = 2.0001 + softplus(nu_raw)`;
- undiscounted horizon location `T*mu`, aleatoric variance `T*sigma^2`, and
  epistemic location variance `T^2*Var(mu)`; discounted rewards instead use
  `sum(gamma**i)` and `sum(gamma**(2*i))` accumulation factors;
- an explicitly moment-matched Student-t scale for the non-Student-t
  convolution of Student-t aleatoric and Gaussian epistemic noise;
- `P(up)=P(return>0)` from that distribution and `P(down)=1-P(up)` by
  construction.

The legacy configuration name `likelihood="gaussian"` and two-output checkpoint
shape remain supported, but training/evaluation use Student-t NLL whenever the
unified distribution fields are present. Old checkpoints receive the new
`nu_raw` at their configured initial df. Legacy `n_samples` arguments only emit
a deprecation warning and never cause repeated evaluation.

Only return-like `forward_return` and `delayed_reward` targets are accepted by
unified training. Binary and volatility targets are not relabeled as return
distributions. Probability is currently the ATM event `P(return > 0)`; strike
and expiry expansion remain outside this repository.

Parity tests compare NPN moments, Bayesian linear moments, KL, Student-t CDF
values and gradients, mapped `predict_mu=True` PFP moments, conditional return
probabilities, posterior-variance/df likelihood gradients, and TorchScript
export against the canonical project.

A post-review bounded integration smoke run used 20,000 final Binance BTC/USDT minute bars,
one CMA generation, four candidates, one fold, one epoch, seed 2304, and a 10%
untouched holdout. All four candidates completed or were explicitly rejected;
the best validation fitness was -0.1700. Held-out results used 70 non-overlapping
windows: directional accuracy 0.4714, log loss 0.7016, Brier score 0.2542, and
post-fee mean return -0.000526. The BNN MSE exceeded the train-mean baseline by
`5.135e-4` with block-bootstrap 95% CI `[4.404e-4, 5.848e-4]`; its density NLL
was -0.4157 versus -4.5965 for the constant baseline. One- and two-standard-
deviation coverage were both 1.0 and PIT uniformity was rejected (`p=2.36e-12`),
showing severe over-dispersion. This verifies execution only and is evidence
against predictive improvement at this budget.
