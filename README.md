# bayesianNeural

A causal, sampling-free analytical Bayesian neural network for cryptocurrency
realized-volatility forecasting: analytical Gaussian moment propagation through
exponential-quadratic (NPN) activations, Empirical Bayes prior adaptation, and
Gauss–Hermite marginalized probabilities — zero Monte Carlo sampling.

```text
validated OHLCV Parquet / CSV
        -> 6 causal OHLCV log-return features
           + causal trailing RV, Garman-Klass range RV, and downside semivariance ladders
        -> purged chronological train / validation / test splits
        -> train-only robust scaling + target centering + ZCA summary whitening
        -> BayesianLinear(64) -> NPN -> BayesianLinear(32) -> NPN -> BayesianLinear(2)
           + analytical Bayesian summary_skip + heteroskedastic vov_head
        -> Spiegelhalter-Lauritzen monotone bounded sigmoid variance head
        -> Gaussian predictive moments (mean, aleatoric, epistemic, total)
```

## Key capabilities

- **Analytical Probabilistic Forward Pass (PFP)**: Propagates `(mean, variance)`
  pairs in closed form through `BayesianLinear` layers and `NPNActivation`
  (`v(x) = 1 - 2 * exp(-x^2 / 2)`), running ~15x–37x faster than sequential
  Monte Carlo weight sampling at low-latency batch sizes (`benchmarks/speed.py inference`).
- **Proper Variational ELBO + Empirical Bayes**: Trains with `elbo_gaussian_nll`
  (preventing epistemic variance from inflating to absorb residual noise),
  variational-safe `AdamW` parameter groups, deterministic cosine LR decay, hard
  posterior `std_floor` (`1e-4`), and damped Inverse-Gamma Empirical Bayes
  updates of per-layer `prior_std`.
- **Multi-Scale & Intrabar Range Volatility**: Native causal support in
  `RunConfig` / `prepare_data` / `latest_window` for close-to-close
  `rv_horizons`, Garman–Klass + overnight-jump `gk_horizons`, and leverage-effect
  `semivariance_horizons`, normalized for bar-interval gaps.
- **Marginalized Fair-Value Probabilities**: `bayesian_neural.fair_value`
  integrates up/down window probabilities over log-normal volatility uncertainty
  using 16-node deterministic Gauss–Hermite quadrature (`--log-sigma-std`).
- **Hardware Support**: `"auto"`, `"cpu"`, `"cuda"`, and `"mps"` (Apple Silicon).

## Installation and tests

The local environment uses `python3.13` with `KMP_DUPLICATE_LIB_OK=TRUE` on macOS:

```bash
KMP_DUPLICATE_LIB_OK=TRUE python3.13 -m pip install -e '.[test]'
KMP_DUPLICATE_LIB_OK=TRUE python3.13 -m pytest -q
```

## Training and prediction (CLI)

```bash
# 15-minute BTC volatility (default when --config is omitted)
KMP_DUPLICATE_LIB_OK=TRUE python3.13 -m bayesian_neural train \
  --data data/processed/btc_training.parquet \
  --config config.canonical_vol_15m.json \
  --exchange binance \
  --symbol BTC_USDT \
  --output results/btc_15m

# 9-hour (H=549) canonical BTC volatility
KMP_DUPLICATE_LIB_OK=TRUE python3.13 -m bayesian_neural train \
  --data data/processed/btc_training.parquet \
  --config config.canonical_vol.json \
  --exchange binance \
  --symbol BTC_USDT \
  --output results/btc_549

# Live checkpoint inspection, prediction, and Gauss-Hermite fair-value pricing
KMP_DUPLICATE_LIB_OK=TRUE python3.13 -m bayesian_neural inspect results/btc_15m/checkpoint.pt
KMP_DUPLICATE_LIB_OK=TRUE python3.13 -m bayesian_neural predict results/btc_15m/checkpoint.pt \
  --data data/processed/btc_training.parquet --exchange binance --symbol BTC_USDT --device auto
KMP_DUPLICATE_LIB_OK=TRUE python3.13 -m bayesian_neural.fair_value \
  --strike 100000 --current 100050 --minutes-left 10 --sigma15 0.0027 --log-sigma-std 0.35 --market-yes 0.55
```

## Benchmarks and verification

```bash
KMP_DUPLICATE_LIB_OK=TRUE python3.13 scripts/verify_canonical_config.py
KMP_DUPLICATE_LIB_OK=TRUE python3.13 scripts/verify_recipe.py
KMP_DUPLICATE_LIB_OK=TRUE python3.13 benchmarks/speed.py inference
```

### Verified results (`H=549` across BTC, ETH, BNB, DOGE and `H=15` on BTC)

All model choices were selected on validation splits only and evaluated once on
held-out chronological test splits:

| Benchmark | Model | Val NLL | Test Corr | Test NLL | Test CRPS |
|---|---|---|---|---|---|
| **4-Asset (`H=549`)** | RV6 OLS (6 horizons) | `4.0437` (sum) | `0.7157` (mean) | `3.4639` (sum) | `0.3526` |
| **4-Asset (`H=549`)** | Phase-21 Champion OLS (15 horizons) | `3.8528` (sum) | `0.7402` (mean) | `3.3073` (sum) | `0.3382` |
| **4-Asset (`H=549`)** | **Analytical BNN (`config.canonical_vol.json`)** | **`3.7024`** (sum) | **`0.7451`** (mean) | **`3.2863`** (sum) | **`0.3340`** |
| **BTC (`H=549`)** | HAR-RV OLS / RV6 OLS / Phase-21 OLS | — | `0.6154` / `0.6900` / `0.7344` | `1.0727` / `0.9726` / `0.8996` | `0.4427` / `0.4048` / `0.374` |
| **BTC (`H=549`)** | **Analytical BNN (`config.canonical_vol.json`)** | — | **`0.7397`** | **`0.8923`** | **`0.370`** |
| **BTC (`H=15m`)** | HAR-RV OLS (`har3_15m`) | `0.9269` | `0.8187` | `0.7576` | — |
| **BTC (`H=15m`)** | **Analytical BNN (`config.canonical_vol_15m.json`)** | **`0.8405`** | **`0.8323`** | **`0.7227`** | **`0.3889`** |

## Modules

- `config.py` — validated `RunConfig` (target modes, multi-scale RV/GK/semivariance ladders, flexible `hidden_sizes`, strides, devices).
- `data.py` — OHLCV validation, `O(N)` target construction, gap-rate-normalized multi-scale volatility features, purged splits, and train-only centering/scaling.
- `model.py` — `BayesianLinear` (with `eb_update`), `NPNActivation`, `BayesianReturnModel` (`summary_skip`, `summary_whiten`, `vov_head`, Spiegelhalter–Lauritzen sigmoid variance head).
- `probability.py` — `npn_moments`, `spiegelhalter_sigmoid_moment`, `elbo_gaussian_nll`, `gaussian_nll`, and `gaussian_crps`.
- `training.py` — shuffled variational ELBO training loop, cosine LR schedule, Empirical Bayes updates, atomic progress, and single frozen test evaluation.
- `baseline.py` — unconditional Gaussian, HAR-RV OLS, and multi-scale `RvOls` references.
- `recipe.py` — optional train-only OLS residualization wrapper and conformal calibration.
- `calibration.py` — validation-fitted center offset, dispersion scaling, and split-conformal intervals.
- `fair_value.py` — 15-minute up/down calculator with 16-node Gauss–Hermite volatility marginalization.
- `checkpoint.py` — schema-7 save/load and `BayesianPredictor` live market inference.
