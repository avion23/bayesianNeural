# Architecture

## One supported path

```text
Parquet / CSV OHLCV
    -> MarketSeries validation and gap mask
    -> 6 causal OHLCV log-return features (+ optional causal RV / Garman-Klass / semivariance ladders)
    -> mode-selected target (log realized variance or legacy discounted close return)
    -> purged chronological train/validation/test
    -> train-only robust scaling + target centering (for single-sign log-RV targets)
    -> soft-clipped inputs -> flatten(window, features)
    -> BayesianLinear(64) -> NPN -> BayesianLinear(32) -> NPN -> BayesianLinear(2)
       + ZCA-whitened Bayesian summary_skip + Bayesian vov_head (variance coordinate)
    -> Monotone bounded sigmoid + Spiegelhalter-Lauritzen probit variance head
    -> Gaussian predictive moments (mean, aleatoric, epistemic, total)
```

The default hidden architecture is `hidden_sizes=(64, 32)` (any depth `>= 1` of
positive layer widths is configurable through `RunConfig.hidden_sizes`).
`RunConfig.target_mode` defaults to `"log_realized_volatility"` (`"delayed_return"`
remains available for legacy reproduction).  Devices `"auto"`, `"cpu"`, `"cuda"`,
and `"mps"` (Apple Silicon) are supported.

## Data contract

`MarketSeries` requires strictly increasing unique timestamps, finite values,
positive OHLC prices, non-negative volume, and valid high/low relationships.
Parquet input is filtered to one exchange/symbol/timeframe stream and sorted
chronologically.  Rows whose complete input and future target interval crosses
a timestamp gap are removed.

The six base per-bar feature names are:

```text
open_log_return
high_log_return
low_log_return
close_log_return
volume_log_return
lag1_close_log_return
```

When `rv_horizons`, `gk_horizons`, or `semivariance_horizons` are configured on
`RunConfig`, `prepare_data` and `latest_window` append gap-rate-normalized
causal trailing close-to-close realized variance, Garman–Klass + overnight-jump
intrabar range variance, and downside semivariance columns at each anchor.

Split boundaries purge complete windows and horizons.  Validation and test
intervals are always strided by at least `horizon` (non-overlapping);
`train_stride` defaults to `horizon` and permits `1 <= train_stride < horizon`
with effective-sample KL scaling.  Feature centers/scales, target center/scale,
and the `summary_whiten` ZCA matrix are fitted on training examples only.

## Model and state

`BayesianLinear` stores factorized Gaussian `(mu, rho)` posteriors with hard
standard-deviation floor `std_floor` (`1e-4` default) and per-layer damped
Inverse-Gamma Empirical Bayes prior variance updates (`eb_update`, enabled by
`eb_enabled=True`).  Hidden biases initialize across `[-1, 1]` with `O(1)` bias
prior scale so NPN units operate across their maximum-slope inflection points
`z = +-1` as well as the symmetric origin valley.

For diagonal Gaussian input moments `(m, v)`, linear output moments are:

```text
E[z]       = W_mu m + b_mu
Var[z]_j   = sum_k (m_k^2 Var[W_jk] + v_k E[W_jk^2]) + Var[b_j]
```

(with the zero-variance input fast path used at Layer 0, `summary_skip`, and
`vov_head`, where inputs are observed deterministic functions of `x`).

The second final-layer coordinate maps through a bounded monotone sigmoid with
the Spiegelhalter–Lauritzen probit moment:

```text
E[sigmoid(h)] ≈ sigmoid(m_a / sqrt(1 + (pi / 8) * v_a))
log_var       = LOG_VARIANCE_MIN + LOG_VARIANCE_RANGE * E[sigmoid(h)]
aleatoric     = variance_floor + exp(log_var)
```

## Training and evaluation

Each shuffled mini-batch epoch optimizes the analytical variational ELBO
(`elbo_gaussian_nll`: expected Gaussian NLL under `aleatoric` plus the exact
epistemic trace penalty `0.5 * epistemic / aleatoric`) plus linearly warmed
analytical KL scaled by effective independent training horizons, using AdamW
(variational parameters exempted from decoupled weight decay) with deterministic
cosine LR annealing and Empirical Bayes prior updates.  Validation Gaussian
predictive NLL selects the best epoch; the frozen best state is evaluated on
test once.

`fair_value.py` prices 15-minute up/down probabilities and supports 16-node
deterministic Gauss–Hermite quadrature over log-normal volatility uncertainty
(`log_sigma_std`).
