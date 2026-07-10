# Unified analytical directional BNN

`src.models.BNN` now uses the same probabilistic primitives and conventions as
the audited `crypto-updown-predictor` sigma BNN with `predict_mu=True`:

- factorized Bayesian linear marginal moments and NPN scalar moments;
- one deterministic diagonal assumed-density forward pass;
- a location head and positive aleatoric variance head;
- learned `nu = 2.0001 + softplus(nu_raw)`;
- horizon location `T*mu`, aleatoric variance `T*sigma^2`, and epistemic
  location variance `T^2*Var(mu)`;
- an explicitly moment-matched Student-t scale for the non-Student-t
  convolution of Student-t aleatoric and Gaussian epistemic noise;
- `P(up)=P(return>0)` from that distribution and `P(down)=1-P(up)` by
  construction.

The legacy configuration name `likelihood="gaussian"` and two-output checkpoint
shape remain supported, but training/evaluation use Student-t NLL whenever the
unified distribution fields are present. Old checkpoints receive the new
`nu_raw` at their configured initial df. Legacy `n_samples` arguments only emit
a deprecation warning and never cause repeated evaluation.

Parity tests compare NPN moments, Bayesian linear moments, KL, Student-t CDF
values and gradients, mapped `predict_mu=True` PFP moments, conditional return
probabilities, posterior-variance/df likelihood gradients, and TorchScript
export against the canonical project.

A bounded integration smoke run used 20,000 final Binance BTC/USDT minute bars,
one CMA generation, four candidates, one fold, one epoch, seed 2304, and a 10%
untouched holdout. All four candidates completed or were explicitly rejected;
the best validation fitness was -0.1700. Held-out directional accuracy was
0.4714 and post-fee mean return was -0.000603. This verifies execution only and
supports no predictive-improvement claim.
