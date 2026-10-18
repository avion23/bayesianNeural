# bayesianNeural

A causal, sampling-free analytical Bayesian neural network for financial
time-series targets, used as a showcase of the method: one model path,
analytical moment propagation, no posterior sampling.
The project forecasts Bitcoin volatility; price-direction prediction was tested and honestly rejected (phases 0 and 22, `docs/research_log.md`) and is out of scope.
The canonical pipeline is:

```text
validated OHLCV Parquet
        -> six causal log-return features (optionally more, see input_features)
        -> purged chronological windows and mode-selected targets
        -> train-only normalization
        -> flattened window x features
        -> Bayesian linear 128 -> NPN -> Bayesian linear 64 -> NPN
        -> Bayesian linear 2
        -> Gaussian mean and variance
```

The three linear layers use factorized Gaussian weight and bias posteriors.
Means and diagonal variances are propagated analytically through the network
using assumed-density filtering (ADF).  ADF treats hidden coordinates as
independent after each layer, so it is an approximation rather than an exact
joint posterior calculation.  Prediction uses moments only: there are no
posterior samples, dropout passes, ensembles, or Student-t wrappers.

`RunConfig` selects the target with `target_mode`
(`log_realized_volatility`, used by the CLI default, or the legacy
`delayed_return`, retained in the dataclass defaults for reproduction) and the hidden
widths with `hidden_sizes` (default `(128, 64)`, bit-identical to the
historical hardcoded shape).  `input_features` defaults to 0, which resolves
to the six base features; a nonzero value enables wider input windows such as
the 9-feature HAR-residual recipe used by the research scripts.  Layer weight
priors default to zero-mean `N(0, prior_std^2)`; `BayesianLinear` also accepts
elementwise `prior_mean` and per-weight prior-std maps, exposed as
`concept_priors` in the model constructor (see the phase 4/7 scripts).

## Target modes

For an input window ending at bar `t`, both targets are derived only from raw
close prices:

```text
delayed_return:
  r_future[i] = log(close[t + i + 1] / close[t + i])
  y_t = sum(gamma**i * r_future[i] for i in range(horizon))

log_realized_volatility:
  y_t = log(mean(r_future[i]**2 for i in range(horizon)))   # floored mean
```

`delayed_return` defaults are `gamma=0.9998`, `horizon=549`, and
`window_size=61`; `log_realized_volatility` uses the same `horizon` and
ignores `gamma` for target construction.  No reward column is read.  The six
feature columns, in model order, are:

1. `open_log_return`
2. `high_log_return`
3. `low_log_return`
4. `close_log_return`
5. `volume_log_return`
6. `lag1_close_log_return`

Feature rows are raw consecutive log returns.  Zero volume is floored at
`1e-12` before its logarithm so volume features remain finite; OHLC prices must
be strictly positive.  The lag column at return row `t` is the close return at
row `t-1`, with a zero first value.

The data layer validates finite OHLCV values, OHLC relationships, timestamp
ordering, identity filters, and timestamp gaps.  Complete feature-to-target
spans crossing a gap are rejected.  Train, validation, and test are
chronological; complete target intervals do not overlap, and all normalization
statistics are fitted on training examples only.  The gap filter, purged
splits, stride discipline, and train-only normalization are shared by both
target modes.

## Analytical predictive contract

The final output is:

```text
mean = E[y | x]
aleatoric_variance > 0
epistemic_variance >= 0
total_variance = aleatoric_variance + epistemic_variance
```

The second final-layer output is a Gaussian latent log variance.  Its
analytically propagated mean and variance give the expected conditional noise
variance as `variance_floor + exp(log_variance_mean + log_variance_variance / 2)`
(with a finite upper clamp for numerical stability).  Epistemic variance is
the propagated variance of the first output, the predictive mean.  Thus both
final rows are used by the likelihood without posterior samples.  Training
minimizes Gaussian NLL on total variance plus a scheduled, dataset-scaled
analytical diagonal-Gaussian KL.  AdamW is the numerical optimizer; there is
no separate filter or hyperparameter search.

The best epoch is selected only by validation Gaussian predictive NLL.  The
frozen best model is evaluated on the test split once.  Reports include
Gaussian NLL and CRPS, PIT and interval calibration, correlation and direction
metrics, plus fee/turnover diagnostics.  Trading diagnostics never select
weights.  When a target has a single sign on a split (true for
`log_realized_volatility`), directional accuracy and strategy metrics are
reported as `null` with an explanatory note instead of misleading values.

`baseline.py` provides reference models evaluated on identical splits and
targets: an unconditional Gaussian fitted on the training target, and a
HAR-RV OLS baseline (trailing log realized-variance columns at 1x, 5x, and
22x the horizon, Corsi 2009), plus configurable multi-scale RV OLS (including
RV6), with train-residual Gaussian densities.

## Installation and tests

The development environment uses `python3.13`; the machine's default
`python3` (3.15) has no torch build installed.

```bash
KMP_DUPLICATE_LIB_OK=TRUE python3.13 -m pip install -e '.[test]'
KMP_DUPLICATE_LIB_OK=TRUE python3.13 -m pytest -q
```

`KMP_DUPLICATE_LIB_OK=TRUE` avoids an OpenMP duplicate-library abort between
torch and numpy on macOS.  The suite passes; current count:
`python3.13 -m pytest --collect-only | tail -1` (the extra `-q` from
`pyproject.toml` `addopts` must not be stacked, or the summary line is
suppressed).

## Training

```bash
bayesian-neural train \
  --data data/BTC_USDT_1m.parquet \
  --config config.canonical_vol_15m.json \
  --exchange binance \
  --symbol BTC_USDT \
  --output results/btc
```

Training writes an atomic progress manifest, rotating tensor state, and
history.  Resume an interrupted preparation or epoch-based run with the same
input and configuration:

```bash
bayesian-neural train --resume \
  --data data/BTC_USDT_1m.parquet \
  --config config.canonical_vol_15m.json \
  --exchange binance \
  --symbol BTC_USDT \
  --output results/btc
```

The configuration JSON accepts every `RunConfig` field; unknown keys are
rejected.  Omitting `--config` loads `config.canonical_vol_15m.json`, the
15-minute BTC volatility configuration.

`config.canonical_vol.json` is the published 9-hour BNN configuration: it pins the
canonical volatility protocol that every published BNN number (phases 8-16,
including the phase-15 leaderboard) was measured with.  Published BNN numbers
use this file rather than the 15-minute CLI default.
It is verified to reproduce `results/phase8/final_comparison.json`'s
`raw_f6_winner` BTC per-seed test rows bitwise (0.0 tolerance, seeds 0/1/2):

```bash
KMP_DUPLICATE_LIB_OK=TRUE python3.13 scripts/verify_canonical_config.py
```

## Quickstart: reproduce the incumbents

Run from the repository root with the processed data available (on macOS,
set `KMP_DUPLICATE_LIB_OK=TRUE` as above):

```python
import json
from dataclasses import replace
from pathlib import Path
import numpy as np
from bayesian_neural import RunConfig, prepare_data, read_parquet, train_residual_recipe

market = read_parquet("data/processed/btc_training.parquet")
close = market.close
config = RunConfig.from_dict(json.loads(Path("config.canonical_vol.json").read_text()))
# Published residual-RV6 uses f10 inputs and the clipfix optimization regime.
config = replace(config, input_features=10, learning_rate=0.01, gradient_clip=150.0)
data = prepare_data(market, config)
result = train_residual_recipe(config, close, data=data)
prediction = result.predict(close)
calibration = result.calibration
intervals = {
    level: (calibration.mu - q * calibration.sigma, calibration.mu + q * calibration.sigma)
    for level, q in calibration.multipliers.items()
}
assert np.isfinite(prediction.location).all() and np.isfinite(prediction.total_variance).all()
assert all(np.isfinite(bounds).all() for bounds in intervals.values())
```

This reproduces the published residual-RV6 arm (bitwise certification:
`scripts/verify_recipe.py`); predictions and intervals use normalized target units.
The points incumbent is RV6 OLS (`baseline.fit_rv_ols`), not this BNN.
Uncertainty incumbency and its caveats follow `docs/leaderboard.md`.

## Current results

All numbers below come from artifacts under `results/` (the directory is
gitignored; every artifact is regenerated by a committed script in
`scripts/`).  The research narrative behind them, including the negative
results, is in `docs/research_log.md`.

BTC 1-minute data, `target_mode="log_realized_volatility"`, canonical
config (window 61, horizon 549, strides = horizon, 70/15/15 chronological
splits, train-only robust scaling), test split (1080 examples,
`results/vol_bnn_seed0/summary.json` and `results/phase2/har_seed_comparison.json`;
BNN rows are means over seeds 0/1/2, std in parentheses):

| model | corr | Gaussian NLL | CRPS |
|---|---|---|---|
| Unconditional Gaussian | — | 1.520 | 0.700 |
| HAR-RV OLS | 0.615 | 1.073 | 0.443 |
| RV6 OLS (6 trailing log-RV columns) | 0.690 | 0.973 | 0.405 |
| BNN, raw 6-feature window | 0.436 (0.024) | 1.195 (0.020) | 0.532 (0.008) |
| BNN, HAR-residual recipe (9 features) | 0.632 (0.002) | 1.047 (0.012) | 0.432 (0.001) |
| BNN, residual-RV6 recipe (10 features) | 0.678 (0.011) | 1.000 (0.020) | 0.411 (0.008) |

The residual recipes train the BNN on the residual of a train-only OLS fit
(HAR's 3 trailing log-RV columns, or the 6-column RV6 ladder at
61/183/549/1647/2745/12078 bars) computed on normalized train targets, and
add the OLS prediction back at evaluation.  A frozen pre-registered paired
block-bootstrap (`docs/leaderboard.md`, phase 15) settled the headline
comparisons: the RV6 OLS is significantly better than the residual-RV6 BNN
on points (pooled delta-NLL CI [+0.036, +0.059]), the residual-RV6 BNN
beats HAR3 with CI ([-0.037, -0.009]), and the raw f10 arm's uncertainty
beats climatology with CI ([-0.263, -0.141]).  The distributional additions
that survived measurement: validation-z split-conformal intervals
(`bayesian_neural/calibration.py`; coverage 0.495/0.804/0.953 at nominal
0.50/0.80/0.95, 1.07x Gaussian width) and val-tail variance recalibration.

Cross-asset replication of the residual recipe
(`results/phase5/cross_asset.json`, test-split deltas, residual BNN minus
HAR-RV OLS):

| asset | delta corr | delta NLL | outcome |
|---|---|---|---|
| BTC (reference) | +0.016 | −0.026 | BNN ahead on all scores |
| ETH | −0.004 | +0.050 | tie on corr; NLL calibration lags |
| BNB | +0.002 | −0.002 | small win |
| DOGE | +0.007 | +0.053 | corr win; NLL calibration lags |

The BTC-sized correlation win does not replicate (the deltas on the three
new assets are within roughly 3 seed standard deviations and the sign is not
consistent), but closing the raw-BNN-vs-HAR gap does replicate on all four
assets.  On the delayed-return target the honest result is a null: a matched
ridge control gets test correlation −0.008 with a bootstrap CI spanning zero
(`results/phase0/linear_control.json`).

## Fair-value calculator for 15-minute up/down windows

Known move so far + forecast wobble + time left gives a fair probability of
finishing above the window's starting price. This uses volatility only, not a
direction prediction, assuming driftless log returns and constant per-minute
variance within the window. Phase 23's pooled test Brier is **0.147249** versus
0.194549 for hard-sign and 0.162689 for constant volatility (paired delta
95% CI [-0.016613, -0.014348]). It does not account for Polymarket fees/spreads
or unverified settlement rules; these are idealized probabilities, not a profit claim.

```bash
KMP_DUPLICATE_LIB_OK=TRUE python3.13 -m bayesian_neural.fair_value --strike 100000 --current 100050 --minutes-left 10 --sigma15 0.0027 --market-yes 0.55
```

## Prediction and checkpoints

```bash
bayesian-neural predict results/btc/checkpoint.pt \
  --data data/latest_BTC_USDT_1m.parquet \
  --exchange binance \
  --symbol BTC_USDT
```

Public checkpoints use strict schema 7 and model type
`diagonal_pfp_gaussian_bnn`.  Schema-6 artifacts and any other incompatible
artifact fail closed; there is no compatibility fallback.

## Modules

- `data.py` — OHLCV validation, causal features, both target formulas, splits,
  and normalization.
- `model.py` — the factorized-Gaussian Bayesian linear/NPN network, analytical
  moment/uncertainty decomposition, optional informative priors, and clamp
  counters.
- `probability.py` — Gaussian NLL/CRPS, positive variance, and NPN moment
  formulas.
- `baseline.py` — unconditional Gaussian, HAR-RV and multi-scale RV OLS references.
- `config.py` — validated `RunConfig` (target modes, hidden sizes, strides).
- `training.py` — one epoch-based AdamW path, validation selection, and one
  frozen test evaluation.
- `evaluation.py` — proper scores, calibration, guarded direction/strategy
  metrics, and fee metrics.
- `checkpoint.py` — strict schema-7 save/load and inference.
- `progress.py` — atomic resumable progress state.
- `recipe.py` — train-only RV6 residualization, BNN training, and prediction.
- `calibration.py` — validation-fitted dispersion scaling and conformal intervals.

The research scripts in `scripts/phase0_*` through `scripts/phase19_*`
reproduce every artifact discussed in `docs/research_log.md`; they import the
package read-only and never modify it.

The code describes an approximate diagonal Gaussian/ADF Bayesian neural model;
it makes no claim of exact uncertainty for the nonlinear network.
