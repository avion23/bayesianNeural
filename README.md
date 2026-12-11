# bayesianNeural

Sampling-free analytical Bayesian neural network for financial volatility forecasting and binary contract valuation. Propagates exact closed-form Gaussian moments through Stein–Weierstrass (`NPN`) activations, exact bivariate Weierstrass + Stein off-diagonal covariance at the final hidden layer, centered ZCA Mahalanobis linear skip heads, and an 11-node Gauss–Hermite variance head — **zero Monte Carlo sampling, zero dropout**.

```text
OHLCV or irregular tick windows (+ optional Layer-0 input_variance)
  -> causal return + multi-scale RV / Garman-Klass / downside semivariance ladders
  -> purged chronological splits + train-only robust scaling & centered ZCA Mahalanobis whitening
  -> BayesianLinear(64) -> Stein-Weierstrass -> BayesianLinear(32) -> Exact 32x32 Weierstrass+Stein -> BayesianLinear(2)
     + unbounded Johnson-asinh Bayesian summary_skip + heteroskedastic vov_head
  -> 11-node Gauss-Hermite stochastic-dominance variance head
  -> (mean, aleatoric_variance, epistemic_variance, total_variance)
```

## Core Design

- **Analytical Probabilistic Forward Pass (`PFP`)**:
  - Exact Layer-0 variance propagation under arbitrary input correlations, plus optional `input_variance` propagation for stale/irregular tick state uncertainty.
  - Closed-form Stein–Weierstrass moments through `f(x) = alpha*x + 1 - 2*exp(-x^2 / 2)` (`stein_alpha=0.10`), breaking radial evenness and preventing trunk OOD epistemic collapse.
  - Exact `D×D` bivariate Weierstrass + Stein off-diagonal covariance at the final hidden layer (`npn_offdiag_covariance`), matching converged `MC(600)` aleatoric std within `~0.9%` and epistemic std within `~1.8%` while running **20x–50x faster** on low-latency CPU batches.
  - Unbounded Johnson-`asinh` centered ZCA `summary_skip` so epistemic uncertainty widens monotonically with Mahalanobis shock distance (`1σ -> 50σ+`).
- **Stochastic-Dominance Variance Head & Tail-Robust Variational Objectives**:
  - Evaluates `E[exp(log_var)]` via 11-node Gauss–Hermite quadrature, guaranteeing strict monotonicity and exact upper bounds without Jensen or MGF overshoot.
  - Supports `elbo_gaussian` (near-Gaussian log-RV), exact closed-form `elbo_crps` (linear tail growth), and 7-node GH `elbo_student_t` (heavy-tailed raw returns), with explicit `effective_sample_size` ($N_{\text{eff}}$) KL scaling and damped Empirical Bayes (`eb_update`).
- **Marginalized Binary Contract Pricer (`fair_value.py`)**:
  - Integrates `Phi(log(S / K) / sigma_rem)` over log-normal volatility uncertainty via 16-node Gauss–Hermite quadrature.

## Install & Test

```bash
KMP_DUPLICATE_LIB_OK=TRUE python3.13 -m pip install -e '.[test]'
KMP_DUPLICATE_LIB_OK=TRUE python3.13 -m pytest -q
```

## CLI & Python API

```bash
# Train 15-minute (default) or 9-hour (H=549) BTC volatility model
KMP_DUPLICATE_LIB_OK=TRUE python3.13 -m bayesian_neural train \
  --data data/processed/btc_training.parquet \
  --config config.canonical_vol_15m.json \
  --exchange binance --symbol BTC_USDT --output results/btc_15m

# Inspect, predict, and price a 15m up/down binary contract
KMP_DUPLICATE_LIB_OK=TRUE python3.13 -m bayesian_neural inspect results/btc_15m/checkpoint.pt
KMP_DUPLICATE_LIB_OK=TRUE python3.13 -m bayesian_neural predict results/btc_15m/checkpoint.pt \
  --data data/processed/btc_training.parquet --exchange binance --symbol BTC_USDT --device auto
KMP_DUPLICATE_LIB_OK=TRUE python3.13 -m bayesian_neural.fair_value \
  --strike 100000 --current 100050 --minutes-left 7 --sigma15 0.0022 --log-sigma-std 0.35 --market-yes 0.55
```

```python
import bayesian_neural as bnn

market = bnn.read_parquet(
    "data/processed/btc_training.parquet", exchange="binance", symbol="BTC_USDT"
)
config = bnn.RunConfig(window_size=61, horizon=15, rv_horizons=(5, 15, 60, 240, 1440))
data = bnn.prepare_data(market, config)
result = bnn.train_model(config, data, close=market.close)
quote = bnn.fair_value(
    strike=100_000.0,
    current_price=100_050.0,
    minutes_remaining=7.0,
    sigma_15m=0.0022,
    log_sigma_std=0.30,
)
```

## Verified Benchmarks

Reproduce out-of-sample multi-asset and latency benchmarks:

```bash
KMP_DUPLICATE_LIB_OK=TRUE python3.13 scripts/verify_canonical_config.py
KMP_DUPLICATE_LIB_OK=TRUE BNN_BENCH_INFER_ROWS=16 python3.13 benchmarks/speed.py inference
```

| Dataset / Horizon | Train Rows | Wall Time (CPU) | Val NLL | Test Corr (`r`) | Test NLL | Test CRPS |
|---|---:|---:|---:|---:|---:|---:|
| **BTC `H=15m`** (`config.canonical_vol_15m.json`) | `184,336` | `~45s` | `0.838` | **`0.835`** | **`0.708`** | **`0.385`** |
| **BTC `H=549m`** (`config.canonical_vol.json`) | `5,007` | `~5s` | `1.028` | **`0.740`** | **`0.890`** | **`0.369`** |
| **4-Asset `H=549m`** (`BTC, ETH, BNB, DOGE`) | `4 × ~5k` | `~20s` | **`3.697`** (sum) | **`0.745`** (mean) | **`3.275`** (sum) | **`0.333`** |

## Package Layout

- `config.py` — validated `RunConfig` POD struct.
- `data.py` — `MarketSeries`, `O(N)` targets, causal RV/GK/semivariance ladders, purged splits, `Normalizer`.
- `probability.py` — `npn_moments`, `npn_offdiag_covariance`, `lognormal_aleatoric_moments`, `elbo_gaussian_nll`, `gaussian_crps`.
- `model.py` — `BayesianLinear` (with `eb_update`), `NPNActivation`, `PrecomputedInputs`, `BayesianReturnModel`.
- `training.py` — zero-IO variational ELBO training loop, cosine LR schedule, SoA `predict_split`.
- `evaluation.py` — proper scoring rules (NLL, CRPS), PIT/coverage calibration, directional & fee diagnostics.
- `calibration.py` — validation-tail dispersion scaling, center offset, and split-conformal intervals.
- `fair_value.py` — 16-node Gauss–Hermite marginalized binary up/down contract pricer.
- `checkpoint.py` — schema-7 atomic save/load and `BayesianPredictor`.
- `baseline.py` / `recipe.py` — multi-scale log-RV OLS references and optional residualization wrapper.
