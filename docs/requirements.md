# Project requirements (first-principles review, 2026-10-17)

Written down after phases 0-16 as the phase-0 deliverable the project never
had. Each requirement lists its verification check and status; a requirement
without a check is UNKNOWN, never a pass. Statuses were re-evaluated after
the phase 12-16 round.

## What this project is

A sampling-free analytical (moment-propagated, diagonal-Gaussian-weight)
BNN for 549-bar log realized-volatility forecasting on crypto, demonstrated
against closed-form linear references. The BNN's case to exist must be
earned: on points against a correctly specified linear model (RV6 OLS), on
the predictive distribution against climatology and conformalized intervals.

## Requirements table

| # | Requirement | Check | Status |
|---|---|---|---|
| R1 | Causality: no feature or target at/after the anchor enters inputs | `data.py` purged split construction; `baseline.py` features end at bar a-1; phase-0 linear control | PASS |
| R2 | Train-only normalization and OLS fits | `data.py` Normalizer.fit(train only); `training.py` HAR fit on train anchors; phase-8 residualizer train-only | PASS |
| R3 | Determinism: bitwise reproducibility of published references | the suite passes (current count: `python3.13 -m pytest --collect-only \| tail -1`) + per-phase bitwise reference reproduction in every script | PASS |
| R4 | Select on validation; test read under the frozen rule | `training.py` selects by validation NLL; `docs/leaderboard.md` frozen rule (phase 15); future phases land one pre-registered row, no grid test reads | PASS (from phase 15 on) |
| R5 | Pre-registered objective and decision rule | primary: test NLL (normalized) per asset; rule: pooled 10-anchor-block bootstrap CI excludes 0 in candidate's favor AND per-asset delta-corr CI lower bound > -0.01; incumbents: RV6 OLS (points), raw f10 (uncertainty) | PASS (frozen phase 15) |
| R6 | Honest uncertainty: calibrated, discriminative, beats climatology | phase-9 audit protocol, re-run per arm; incumbent = raw f10 (CI vs climatology, phase 15); residual arm FAILS this requirement | MIXED (arm-dependent) |
| R7 | The BNN earns its complexity vs OLS | phase-15 bootstrap: residual-RV6 significantly WORSE than RV6 OLS on points; conformal layer (phase 11, in `bayesian_neural/calibration.py`) is the surviving distributional addition | FAIL on points, PARTIAL on distribution |

## Known conflicts (which side wins)

- kl_weight=0.1 serves point accuracy; its mean-field optimum is
  q ∝ p(w)·p(D|w)^(1/0.1) — a 10x-sharpened likelihood, not a 0.1-power
  prior.  Equivalently the same posterior at global temperature 0.1;
  phase-14's comparison is temperature-invariant.  Either way the weight
  distribution is a KL-regularized ensemble, not a Bayesian posterior.
  Point accuracy wins for the incumbent configs; epistemic claims must be
  stated as KL-regularized, not Bayesian (phase 14 quantified the
  sensitivity; coverage/discrimination, not the KL, carry the claims).
- The validation slice sits in a different volatility regime than test.
  Recalibration uses val-tail windows for this reason (phase 11); selection
  stays full-validation because val-tail selection failed its
  pre-registered criteria (phase 12).
- Split-conformal guarantees are marginal and assume exchangeable
  calibration/test z; under regime shift they are empirical observations,
  not guarantees (measured on-nominal anyway, phase 11/15 artifacts).

## Non-goals

Directional/trading metrics on the single-sign log-RV target (gated to None
by design); sampling; heavy-tailed post-hoc likelihood layers (phase 11:
<= 0.03 nats); prior-mean engineering (phases 4, 7).
