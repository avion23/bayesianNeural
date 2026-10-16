# Architecture

## One supported path

```text
Parquet OHLCV
    -> MarketSeries validation and gap mask
    -> raw causal OHLCV returns + lag-1 close return
    -> mode-selected target (discounted close return or log realized variance)
    -> purged chronological train/validation/test
    -> train-only robust scaling
    -> flatten(window, features)
    -> BayesianLinear(128) -> NPN
    -> BayesianLinear(64) -> NPN
    -> BayesianLinear(2)
    -> Gaussian predictive moments
```

There is no alternate model mode.  The default shape is `61 x 6 -> 128 -> 64
-> 2`.  The two hidden widths are configurable through `RunConfig.hidden_sizes`
(default `(128, 64)`, bit-identical to the historical hardcoded shape) and the
input width through `RunConfig.input_features` (default 0, which resolves to
the six base features); `target_mode` selects between the two target formulas
below.  The data layer, splits, and normalization are shared by both modes.

## Data contract

`MarketSeries` requires strictly increasing unique timestamps, finite values,
positive OHLC prices, non-negative volume, and valid high/low relationships.
Parquet input is filtered to one exchange/symbol/timeframe stream and is sorted
chronologically.  Rows whose complete input and future target interval crosses
a timestamp gap are removed.

The six feature names are:

```text
open_log_return
high_log_return
low_log_return
close_log_return
volume_log_return
lag1_close_log_return
```

Volume is floored before taking its logarithm.  Targets use raw, unclipped
close prices and never inspect a reward column:

```text
delayed_return:
  sum(gamma**i * log(close[t+i+1] / close[t+i]) for i in range(horizon))
log_realized_volatility:
  log(mean(log(close[t+i+1] / close[t+i])**2 for i in range(horizon)))
```

with the mean squared return floored before its logarithm.  Split boundaries
purge complete windows and horizons.  Target intervals are
strided by at least the horizon.  Feature centers/scales and target scale are
fit from training examples and reused unchanged for validation, test, and
inference.

## Model and state

`BayesianLinear` stores independent Gaussian means and unconstrained scale
parameters for every weight and bias.  The weight prior defaults to
zero-mean `N(0, prior_std^2)` elementwise; an optional elementwise
`prior_mean` and per-weight prior-std map can be supplied, exposed at the
model level as `concept_priors` (used by the phase 4/7 study scripts).
Forward clamp counts (variance floor, log-variance upper clamp) are tracked
as plain counters and reported in run summaries.  For diagonal Gaussian input
moments
`(m, v)`, output moments are:

```text
E[z]       = W_mu m + b_mu
Var[z]_j   = sum_k (m_k^2 Var[W_jk] + v_k E[W_jk^2]) + Var[b_j]
```

The NPN activation has analytical scalar Gaussian moments.  Replacing the
hidden joint distribution by diagonal moments after each layer is the ADF
approximation and is the only nonlinear uncertainty approximation in the
canonical path.

The first final-layer moment variance is epistemic uncertainty for the mean.
The second final-layer output is a Gaussian latent log variance.  Its moments
are converted to expected conditional noise variance with
`variance_floor + exp(log_variance_mean + log_variance_variance / 2)` (with a
finite upper clamp for numerical stability).  Both final rows therefore
participate in the likelihood, and their aleatoric/epistemic sum is the
Gaussian predictive variance used by training and reporting.

## Training and evaluation

Each chronological mini-batch step uses mean Gaussian NLL plus a linearly
warmed analytical KL divided by the training example count.  AdamW performs
the updates.  Validation Gaussian predictive NLL alone selects the best state;
patience is an optional stopping rule based on that same metric.  After
restoring the best state, validation is reported and the test split is run once.

`progress.py` stores only tensor/primitive state with rotating atomic files.
It preserves optimizer, best-state, history, and RNG state at completed epoch
boundaries.  The public checkpoint is separate and uses strict schema 7.

## Complexity

For batch size `B`, input width `D`, and the default hidden widths 128 and
64, moment
propagation is the cost of three dense linear layers and stores one mean and
one diagonal variance per hidden coordinate.  Inference is a single forward
pass with no sampling loop, Jacobian construction, or data-dependent state.
