# bayesianNeural

Sampling-free analytical Bayesian neural network for financial volatility forecasting and binary contract valuation. Propagates exact closed-form Gaussian moments through Stein–Weierstrass (`NPN`) activations, exact bivariate Weierstrass + Stein off-diagonal covariance at the final hidden layer, centered ZCA Mahalanobis linear skip heads, and an 11-node Gauss–Hermite variance head — zero Monte Carlo sampling, zero dropout.

```mermaid
flowchart LR
    In["OHLCV / tick stream"] --> Prep["Causal features & robust scaling"]
    Prep --> Trunk["Trunk: leaky-tanh + Stein-Weierstrass PFP"]
    Prep --> Skip["Centered ZCA asinh summary_skip"]
    Trunk --> Out["Last-layer Weierstrass cov + GH11 variance"]
    Skip --> Out
    Out --> Pred["(mean, aleatoric, epistemic, total_variance)"]
```

## Core Design

- **Analytical Probabilistic Forward Pass (`PFP`)**:
  - Exact Layer-0 variance propagation under arbitrary input correlations, plus optional `input_variance` propagation for stale or irregular tick state uncertainty.
  - Trunk `_bound_inputs` applies leaky-tanh bounding `10 * tanh(x / 10) + input_leak * clamp(x, -1e4, 1e4)` (`input_leak=0.05` default, scaling `input_variance` by `(sech^2(x/10) + input_leak)^2`) so large OOD inputs do not hard-saturate before Layer 0.
  - Closed-form Stein–Weierstrass moments through `f(x) = alpha*x + 1 - 2*exp(-x^2 / 2)` (`stein_alpha=0.10`), breaking radial evenness and preserving trunk OOD epistemic variance growth.
  - Exact `D×D` bivariate Weierstrass + Stein off-diagonal covariance at the final hidden layer (`npn_offdiag_covariance`, `D <= 128`). `tests/test_math.py` verifies `npn_moments` against 80,000-sample MC draws and `npn_offdiag_covariance` against 100,000-sample multivariate normal MC draws; `benchmarks/speed.py inference` compares single-pass PFP latency against sequential `MC(20)` and `MC(50)` weight sampling.
  - Unbounded Johnson-`asinh` centered ZCA `summary_skip` so epistemic uncertainty widens monotonically with Mahalanobis shock distance (`tests/test_model.py`).
- **Stochastic-Dominance Variance Head & Tail-Robust Variational Objectives**:
  - Evaluates `E[exp(log_var)]` via 11-node Gauss–Hermite quadrature (`lognormal_aleatoric_moments`), guaranteeing strict monotonicity and strict upper bounds without Jensen or MGF overshoot.
  - Supports `elbo_gaussian` (`elbo_gaussian_nll`), exact closed-form `elbo_crps` (`elbo_gaussian_crps`), and 7-node GH `elbo_student_t` (`elbo_student_t_nll`), with explicit `effective_sample_size` ($N_{\text{eff}}$) KL scaling and damped Empirical Bayes (`eb_update`).
- **Marginalized Binary Contract Pricer (`fair_value.py`)**:
  - Integrates `Phi(log(S / K) / sigma_rem)` over log-normal volatility uncertainty via 16-node Gauss–Hermite quadrature.

See [docs/mathematics.md](docs/mathematics.md) for the full mathematical specification.

## Install & Test

```bash
python -m pip install -e '.[test]'
python -m pytest -q
```

On macOS with duplicate OpenMP runtimes, prefix Python invocations with `KMP_DUPLICATE_LIB_OK=TRUE`.

## Data

OHLCV Parquet files are not bundled; `read_parquet` and `MarketSeries.from_mapping` (`bayesian_neural/data.py`) require a strictly increasing timestamp column (`timestamp_ns`, `timestamp`, `time`, or `open_time`), positive `open`, `high`, `low`, `close`, non-negative `volume`, and optional `exchange` / `symbol` / `timeframe` columns when filtering.
`benchmarks/speed.py` generates synthetic OHLCV series in memory via `synthetic_market()` and runs out of the box without external data files.

## CLI & Python API

```bash
# Train 15-minute (default) or 9-hour (H=549) BTC volatility model
bayesian-neural train \
  --data data/processed/btc_training.parquet \
  --config config.canonical_vol_15m.json \
  --exchange binance --symbol BTC_USDT --output results/btc_15m

# Inspect, predict, and price a 15m up/down binary contract
bayesian-neural inspect results/btc_15m/checkpoint.pt
bayesian-neural predict results/btc_15m/checkpoint.pt \
  --data data/processed/btc_training.parquet --exchange binance --symbol BTC_USDT --device auto
python -m bayesian_neural.fair_value \
  --strike 100000 --current 100050 --minutes-left 7 --sigma15 0.0022 --log-sigma-std 0.35 --market-yes 0.55
```

```python
import bayesian_neural as bnn

market = bnn.read_parquet("data/processed/btc_training.parquet", exchange="binance", symbol="BTC_USDT")
config = bnn.RunConfig(window_size=61, horizon=15, rv_horizons=(5, 15, 60, 240, 1440))
data = bnn.prepare_data(market, config)
result = bnn.train_model(config, data, close=market.close)
quote = bnn.fair_value(strike=100_000.0, current_price=100_050.0, minutes_remaining=7.0, sigma_15m=0.0022, log_sigma_std=0.30)
```

## Benchmarks

Run the standalone synthetic inference benchmark (`epoch`, `full`, or `inference`), or reproduce the `H=549m` multi-asset check against local `data/processed/` files:

```bash
SPEED_BENCH_INFER_ROWS=16 python benchmarks/speed.py inference
python scripts/verify_canonical_config.py
```

`scripts/verify_canonical_config.py` evaluates `config.canonical_vol.json` (`H=549m`) on local BTC (3-seed `corr`, `nll`, `crps`) and 4-asset pooled (`VAL sumNLL`, `TEST sumNLL`, `TEST meanCorr`; it does not print 4-asset `Test CRPS` or run `BTC H=15m`, which is trained via `bayesian-neural train --config config.canonical_vol_15m.json ...`). Recorded reference metrics from local runs:

| Dataset / Horizon | Source | Train Rows | Val NLL | Test Corr (`r`) | Test NLL | Test CRPS |
|---|---|---:|---:|---:|---:|---:|
| **BTC `H=15m`** (`config.canonical_vol_15m.json`) | CLI `train` | `184,336` | `0.838` | `0.835` | `0.708` | `0.385` |
| **BTC `H=549m`** (`config.canonical_vol.json`) | `verify_canonical_config.py` | `5,007` | `1.028` | `0.740` | `0.890` | `0.369` |
| **4-Asset `H=549m`** (`BTC, ETH, BNB, DOGE`) | `verify_canonical_config.py` | `4 × ~5k` | `3.697` (sum) | `0.745` (mean) | `3.275` (sum) | — (not printed) |

## Package Layout

- `__init__.py` — flat public package exports (`read_parquet`, `prepare_data`, `train_model`, `fair_value`, `BayesianPredictor`).
- `__main__.py` — `python -m bayesian_neural` entrypoint forwarding to `cli.main`.
- `cli.py` — `bayesian-neural` CLI (`train`, `inspect`, `predict`) writing checkpoints and JSON summaries.
- `config.py` — validated `RunConfig` POD struct.
- `data.py` — `MarketSeries`, `O(N)` targets, causal RV/GK/semivariance ladders, purged splits, `Normalizer`.
- `probability.py` — `npn_moments`, `npn_offdiag_covariance`, `lognormal_aleatoric_moments`, `elbo_gaussian_nll`, `elbo_gaussian_crps`, `elbo_student_t_nll`, `gaussian_crps`.
- `model.py` — `BayesianLinear` (with `eb_update`), `NPNActivation`, `PrecomputedInputs`, `BayesianReturnModel`.
- `training.py` — zero-IO variational ELBO training loop, cosine LR schedule, SoA `predict_split`.
- `progress.py` — `ProgressStore`, `build_run_identity`, atomic training progress and resume state.
- `evaluation.py` — proper scoring rules (NLL, CRPS), PIT/coverage calibration, directional & fee diagnostics.
- `calibration.py` — validation-tail dispersion scaling, center offset, and split-conformal intervals.
- `fair_value.py` — 16-node Gauss–Hermite marginalized binary up/down contract pricer.
- `checkpoint.py` — schema-7 atomic save/load and `BayesianPredictor`.
- `baseline.py` / `recipe.py` — multi-scale log-RV OLS references and optional residualization wrapper.
