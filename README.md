# bayesianNeural

A single-path, sampling-free Bayesian model for forecasting an aggregate forward log return.

The repository deliberately implements one probabilistic contract:

```text
input:  W causal OHLCV feature rows
output: p(r[t,t+H] | x[t-W+1:t], training data)
```

There are no Monte Carlo weight draws, dropout inference, classification target modes, moving priors, compatibility checkpoint loaders, or validation-PnL checkpoint selection.

## Architecture

```text
one Parquet market stream
        |
        v
validate + sort + gap map
        |
        v
causal five-feature transform
        |
        v
purged train / validation / test split
        |
        +------ train-only normalization
        v
fixed-size windows
        |
        v
+-----------------------------------+
| deterministic MLP feature map     |
| fixed LayerNorm feature scale     |
+----------------+------------------+
                 |
          +------+-------------------+
          |                          |
          v                          v
+-----------------------+   +--------------------+
| dense Gaussian        |   | deterministic      |
| Bayesian location head|   | Student-t scale    |
| q(w)=N(mu,L L^T)      |   | head               |
+-----------+-----------+   +----------+---------+
            |                          |
            +------------+-------------+
                         v
       deterministic Student-t predictive moments
                         |
       +-----------------+------------------+
       |                                    |
       v                                    v
proper probabilistic scores       fixed-policy diagnostics
NLL / CRPS / Brier / coverage     fees / turnover / net return
       |
       +-> train-fitted unconditional Student-t baseline
```

## What is Bayesian

The final scalar location head has a dense Gaussian posterior over its weights and bias. Conditional on the learned feature vector `z`, its moments are exact:

```text
E[f]   = z^T mu
Var[f] = z^T L L^T z
```

The Gaussian KL to an isotropic prior is analytical. The deterministic feature extractor and conditional observation scale are point estimates.

Training uses a closed-form Jensen upper bound on expected Student-t negative log likelihood plus the analytical KL:

```text
objective = expected_nll_upper_bound + beta * KL / N
```

`beta` warms up monotonically and reaches exactly one. The model therefore remains an explicit variational approximation rather than a permanently tempered heuristic.

See [`docs/mathematics.md`](docs/mathematics.md) for the derivation and exact/approximate boundary.

## Data contract

Production input is one Parquet market stream with:

```text
timestamp | open | high | low | close | volume
```

`time` or `open_time` may replace `timestamp`. Optional `exchange`, `symbol`, and `timeframe` columns must identify exactly one stream after filtering.

The five causal features are:

```text
close-to-close log return
open gap versus previous close
open-to-close log return
high-to-low log range
change in log(1 + volume)
```

The target is always:

```text
log(close[t + horizon] / close[t])
```

Targets are scale-normalized but never shifted. Therefore zero normalized return is exactly zero economic return, and `P(return > 0)` is the intended event.

Windows crossing timestamp gaps are discarded. The three chronological splits are constructed so that neither feature bars nor target bars cross a split boundary. Validation and test targets use a non-overlapping stride equal to the forecast horizon by default.

## Evaluation protocol

```text
training split     gradient updates and train-only normalization
validation split   checkpoint selection by predictive NLL
validation split   one post-hoc CRPS scale calibration
validation split   optional threshold sweep, diagnostic only
test split         one final fixed-threshold report
```

The report includes improvement versus an unconditional Student-t baseline fitted on training targets only. Economic metrics never select an inner-loop checkpoint. A threshold sweep is stored under `diagnostic_threshold_sweep` and is never applied to the test period.

`fee_bps` is charged per unit of position change. A transition from `-1` to `+1` therefore pays twice the configured one-way fee.

## Install and test

```bash
python -m pip install -e '.[test]'
pytest
```

## Train

```bash
bayesian-neural train \
  --asset data/btc_1m.parquet \
  --checkpoint results/btc.pt \
  --exchange binance \
  --symbol BTC_USDT
```

A JSON configuration can replace defaults:

```bash
bayesian-neural train \
  --asset data/btc_1m.parquet \
  --checkpoint results/btc.pt \
  --config config.json
```

Useful explicit overrides remain available:

```bash
bayesian-neural train \
  --asset data/btc_1m.parquet \
  --checkpoint results/btc.pt \
  --window-size 64 \
  --horizon 5 \
  --hidden-sizes 128,64 \
  --epochs 100 \
  --seed 7 \
  --device auto
```

## Inspect and predict

```bash
bayesian-neural inspect results/btc.pt

bayesian-neural predict \
  --checkpoint results/btc.pt \
  --asset data/btc_1m.parquet \
  --exchange binance \
  --symbol BTC_USDT
```

Inference performs one deterministic model pass. Schema mismatches, feature-contract mismatches, missing train-fitted statistics, and latest-window gaps fail closed.

## Repository layout

```text
bayesian_neural/baseline.py     train-only unconditional reference
bayesian_neural/config.py       one validated configuration
bayesian_neural/data.py         causal data and split construction
bayesian_neural/probability.py  pure Student-t and variational math
bayesian_neural/model.py        MLP + dense Bayesian last layer
bayesian_neural/evaluation.py   proper scores and fixed policy
bayesian_neural/training.py     optimizer shell and checkpoint selection
bayesian_neural/checkpoint.py   strict persistence and inference
bayesian_neural/cli.py          command-line shell
tests/                          mathematical and end-to-end behavior
docs/                           architecture and derivations
```

## Limits

The feature extractor is not Bayesian, the dense Gaussian posterior is unimodal, and the Gaussian-location/Student-t convolution is represented by a moment-matched Student-t for reported probabilities and intervals. A static posterior does not solve market regime change. Calibration can correct global scale but cannot create predictive signal.

Nothing in this repository establishes profitability. The model must beat simple unconditional and deterministic baselines on untouched rolling periods before deployment.
