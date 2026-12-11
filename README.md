# bayesianNeural (`v6.0.0`)

Sampling-free analytical diagonal-Gaussian Bayesian neural network (`bayesian-neural 6.0.0`) for financial volatility forecasting, binary contract valuation, and uncertainty-aware position assessment. Propagates exact closed-form Gaussian moments through Stein–Weierstrass (`NPN`) activations, exact bivariate Weierstrass + Stein off-diagonal covariance at the final hidden layer, centered ZCA Johnson-`asinh` `summary_skip`, heteroskedastic `vov_head`, and an 11-node Gauss–Hermite variance head — **zero `nn.Dropout`, zero Monte Carlo sampling**.

```text
OHLCV or irregular tick stream (+ optional Layer-0 input_variance)
  -> market/data.py: causal 6-channel OHLCV log-returns + dt_bars-normalized RV / GK / semivariance static_inputs
  -> purged chronological 70/15/15 splits + gap_start mask + train-only Normalizer
  -> core/model.py: BayesianLinear(64) -> Stein-Weierstrass -> BayesianLinear(32) -> Exact 32x32 Weierstrass+Stein -> BayesianLinear(2)
     + centered ZCA Johnson-asinh summary_skip + heteroskedastic vov_head
  -> 11-node Gauss-Hermite stochastic-dominance variance head
  -> ModelOutput(mean, aleatoric_variance, epistemic_variance, total_variance)
  -> core/paired.py & pricing/: PairedReturnVolatilityModel / fair_value / assess_position
```

## Core Architecture (v6 Inverted L2)

- **Inverted L2 Package Layout**: `core/` (config, backends, analytical PFP model, Stein–Weierstrass math, paired return–volatility composition, weight-space programming), `market/` (causal OHLCV ingestion, multi-scale features, linear/ridge volatility baselines), `engine/` (training, schema-8 atomic checkpoints, calibration, evaluation, PnL evaluation, residual recipe), `pricing/` (Gauss–Hermite binary option fair value and position profitability engine), and `cli/` (`train`, `inspect`, `predict`, `position`, `fair-value`).
- **Analytical Probabilistic Forward Pass (`PFP`)**:
  - Zero `nn.Dropout` and zero Monte Carlo sampling in both training and inference.
  - Exact Layer-0 variance propagation under arbitrary input correlations, with Layer-0 prior std scaled by `effective_width0 = W * (D + S)`.
  - Closed-form Stein–Weierstrass moments (`f(x) = alpha*x + 1 - 2*exp(-x^2 / 2)`, `stein_alpha=0.10`) plus exact `D×D` bivariate Weierstrass + Stein off-diagonal covariance at the penultimate hidden layer.
  - Unbounded centered ZCA Johnson-`asinh` `summary_skip` and heteroskedastic `vov_head` so epistemic uncertainty widens monotonically under OOD shocks.
- **Data Causality & Schema-8 Hardening**:
  - `market/data.py` decouples anchor-level `static_inputs` from tiled 61-bar windows, enforces `assume_ns` timestamp coercion, normalizes trailing RV/Garman–Klass/semivariance variance rates by `dt_bars`, and guards `gap_start = max(start_bar - 1, 0)` to cover `lag1_close_log_return` and `horizon_return_targets`.
  - `engine/checkpoint.py` enforces atomic schema-8 (`diagonal_pfp_gaussian_bnn`) checkpoint validation and `BayesianPredictor`.
- **Multi-Backend Acceleration (`backend="auto"|"torch"|"mlx"|"native"`)**:
  - Native C11 + Apple Accelerate + GCD + vForce + NEON (`_native_pfp.c`) and Apple Silicon MLX `mx.compile` GPU (`mlx_backend.py`) run with `<= 9.2e-6` numerical parity against PyTorch.
- **Weight-Space Programming (`core/weight_space.py`)**:
  - `audit_model_weights` (`WSP-Audit`), `compile_domain_prior_weights` (`WSP-0`), closed-form Bayesian Ridge + Fisher-scoring `compile_analytical_weights` (`WSP-1`), and surgical validation-only `patch_model_weights` (`WSP-Patch`).

## Install & Test

```bash
KMP_DUPLICATE_LIB_OK=TRUE python3.13 -m pip install -e '.[test]'
KMP_DUPLICATE_LIB_OK=TRUE python3.13 -m pytest -q
```

For Apple Silicon GPU acceleration, install the optional MLX extra:

```bash
KMP_DUPLICATE_LIB_OK=TRUE python3.13 -m pip install -e '.[mlx,test]'
```

## CLI & Python API

```bash
# Train 15-minute (default) or 9-hour (H=549) BTC volatility model
KMP_DUPLICATE_LIB_OK=TRUE python3.13 -m bayesian_neural train \
  --data data/processed/btc_training.parquet \
  --config config.canonical_vol_15m.json \
  --exchange binance --symbol BTC_USDT --output results/btc_15m

# Inspect checkpoint summary, run latest-window inference, price 15m binary contracts, or assess a position
KMP_DUPLICATE_LIB_OK=TRUE python3.13 -m bayesian_neural inspect results/btc_15m/checkpoint.pt
KMP_DUPLICATE_LIB_OK=TRUE python3.13 -m bayesian_neural predict results/btc_15m/checkpoint.pt \
  --data data/processed/btc_training.parquet --exchange binance --symbol BTC_USDT --device auto
KMP_DUPLICATE_LIB_OK=TRUE python3.13 -m bayesian_neural fair-value \
  --strike 100000 --current 100050 --minutes-left 7 --sigma15 0.0022 --log-sigma-std 0.35 --market-yes 0.55
KMP_DUPLICATE_LIB_OK=TRUE python3.13 -m bayesian_neural position \
  --vol-checkpoint results/btc_15m/checkpoint.pt --data data/processed/btc_training.parquet \
  --exchange binance --symbol BTC_USDT --side long --size 1.0 --mean 0.0005 --fee-bps 4.0
```

```python
import bayesian_neural as bnn

market = bnn.read_parquet(
    "data/processed/btc_training.parquet", exchange="binance", symbol="BTC_USDT"
)
config = bnn.RunConfig(window_size=61, horizon=15, rv_horizons=(5, 15, 60, 240, 1440))
data = bnn.prepare_data(market, config)

# Train using automatic backend dispatch ("native" -> "mlx" -> "torch")
result = bnn.train_model(config, data, close=market.close, backend="auto")

# Weight-space inspection & surgical post-training patch
audit = bnn.audit_model_weights(result.model)
patched_model, patch_report = bnn.patch_model_weights(
    result.model, data.validation, data.normalizer
)

# Paired return + volatility composition and position assessment
paired = bnn.PairedReturnVolatilityModel(return_model, result.model, horizon=15)
assessment = bnn.assess_position(
    bnn.PositionSpec(
        side=bnn.PositionSide.LONG,
        size=1.0,
        entry_price=100_000.0,
        current_price=100_050.0,
        fee_bps=4.0,
    ),
    bnn.ReturnForecast(
        mean=0.0005,
        aleatoric_variance=0.0022**2,
        epistemic_variance=1e-7,
        horizon=15,
        log_sigma_std=0.30,
    ),
)
quote = bnn.fair_value(
    strike=100_000.0,
    current_price=100_050.0,
    minutes_remaining=7.0,
    sigma_15m=0.0022,
    log_sigma_std=0.30,
)
```

## Verified Benchmarks & Honest Controls

### 1. Matched-Feature Volatility Controls (`scripts/verify_canonical_config.py`)

Linear controls receive the exact same 32 (`15m`) or 39 (`9h`) features seen by the BNN (`static_inputs` plus window summary statistics `[win_mean, win_log_rms, win_latest]`).

| Horizon / Asset | BNN Test NLL | Matched OLS NLL | Matched Ridge NLL | BNN Test `r` | Matched OLS `r` | Winner (NLL & `r`) |
|---|---:|---:|---:|---:|---:|---|
| **BTC `9h`** (3-seed mean / OLS) | `0.9083` (`0.9079` s0) | **`0.9003`** | **`0.9003`** | `0.7282` | **`0.7321`** | **Matched OLS/Ridge** |
| **ETH `9h`** (`multi_asset_controls`) | `0.8767` | **`0.8670`** | `0.8674` | `0.6849` | **`0.6900`** | **Matched OLS/Ridge** |
| **BNB `9h`** (`multi_asset_controls`) | `0.8345` | **`0.8137`** | **`0.8137`** | `0.7926` | **`0.7956`** | **Matched OLS/Ridge** |
| **DOGE `9h`** (`multi_asset_controls`) | `0.6999` | **`0.6816`** | **`0.6816`** | `0.7548` | **`0.7624`** | **Matched OLS/Ridge** |
| **BTC `15m`** (3-seed mean / OLS) | **`0.7068`** (`0.7074` s0) | `0.7574` | `0.7574` | **`0.8344`** | `0.8193` | **BNN** |
| **ETH `15m`** (`stride=15` / `stride=60`) | **`0.7067`** / **`0.7128`** | `0.7404` / `0.7414` | `0.7410` / `0.7411` | **`0.7893`** / **`0.7875`** | `0.7795` / `0.7793` | **BNN** |
| **BNB `15m`** (`stride=15` / `stride=60`) | **`0.7351`** / **`0.7454`** | `0.7741` / `0.7679` | `0.7741` / `0.7677` | **`0.8244`** / **`0.8232`** | `0.8168` / `0.8154` | **BNN** |
| **DOGE `15m`** (`stride=15` / `stride=60`) | **`-0.2777`** / **`-0.2477`** | `0.8570` / `0.8512` | `0.8570` / `0.8512` | **`0.8230`** / **`0.8227`** | `0.8117` / `0.8033` | **BNN** |

**Takeaway**: On `9h` (`H=549`), matched linear OLS/Ridge beats the BNN across all 4 assets; on `15m` (`H=15`), the BNN beats matched OLS/Ridge across all 4 assets (especially in NLL under heteroskedastic regime shifts such as DOGE `15m`).

### 2. Speed Hillclimb on Apple M4 Max (`benchmarks/speed.py`)

| Stage / Backend | `15m` Train (184k rows) | `9h` Train (5k rows) | `B=1` Infer `p50` | `B=16` Infer `p50` | `B=256` Infer `p50` | `B=4096` Infer `p50` | Max Rel Err vs PyTorch |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Before (`7300c00`, PyTorch CPU)** | `85.37 s` | `9.12 s` | `0.3042 ms` | `0.7464 ms` | `4.7861 ms` | `24.5649 ms` | reference |
| **R1 (PyTorch DoD)** | `114.99 s` (`81.39 s` MPS) | `8.05 s` | `0.2711 ms` | `1.0299 ms` | `4.2993 ms` | `19.2559 ms` | — |
| **R2 Native C11** | `53.16 s` | `4.13 s` | `0.0248 ms` | `0.1259 ms` | `1.6780 ms` | `29.5968 ms` | — |
| **R2 MLX GPU** | `24.95 s` (`bs=512`) | `1.79 s` | `0.9380 ms` | `0.9972 ms` | `1.5974 ms` | `3.8788 ms` | `9.18e-6` |
| **R3 Native C11 (GCD+vForce+NEON)** | **`14.70 s`** (`5.81x`) | **`1.11 s`** (`8.20x`) | **`0.0222 ms`** (`13.72x`) | **`0.1073 ms`** (`6.96x`) | **`0.6542 ms`** (`7.32x`) | `5.7220 ms` (`4.29x`) | `<= 1.09e-6` |
| **R3 MLX GPU (`mx.compile`)** | `22.85 s` (`3.74x`) | `1.84 s` (`4.95x`) | `0.7521 ms` | `0.8429 ms` | `1.1117 ms` | **`3.5149 ms`** (`1.17M/s`) | `<= 9.18e-6` |

### 3. Pre-Registered 5-Horizon BTC Return Signal & Position Probe (`scripts/btc_return_signal_probe.py`)

Evaluated across `H ∈ {5, 15, 60, 240, 1440}` min with joint 5-horizon Holm–Bonferroni correction, `1`-bar `open[t+1]` execution delay, and `4 bps` (maker) / `10 bps` (taker) round-trip fees:
- **Return alpha is null**: `BNN_Return_Vol` out-of-sample $R^2_{\text{OOS}} < 0$ at all 5 horizons (`-0.0043` to `-0.0413`), Pearson `r` in `[-0.0081, +0.0054]` (`p_holm >= 0.309`), and net Sharpe is negative under `4 bps` / `10 bps` fees (`unit_always` Sharpe `-85.14` to `-0.20` at `4 bps`; `kelly_gated` abstains `99.4–99.8%` at `5m`/`15m` and shows no Holm-significant positive Sharpe anywhere, `p_holm >= 0.445`).
- **Return-volatility variance calibration holds**: across the 5 horizons under `open[t+1]`, `BNN_Return_Vol` achieves Mincer–Zarnowitz slopes **`0.65–1.18`** (`0.6474–1.1834`), ENCE **`0.031–0.134`** (`0.0314–0.1343`), and split-conformal 95% coverage **`0.944–0.953`** (`0.9441–0.9531`).

### 4. Weight-Space Programming (`scripts/weight_space_benchmark.py`)

Weight-space audit reveals that SGD-trained `Learned` checkpoints carry **`94.25%`** (`25,012 / 26,539`, BTC `15m`) and **`96.38%`** (`26,036 / 27,015`, BTC `9h`) sub-unit SNR weights (`|mu|/sigma < 1`).

| BTC Arm | `15m` Wall | `15m` Test NLL | `15m` `r` | `15m` MZ Slope | `9h` Wall | `9h` Test NLL | `9h` `r` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`Learned`** (SGD) | `130.89 s` | `0.7074` | `0.8334` | `0.3261` | `16.63 s` | **`0.9079`** | `0.7280` |
| **`WSP-0`** (zero-target prior) | `0.35 s` | `1.2444` | `0.8225` | `0.0033` | `0.03 s` | `1.4692` | `0.7034` |
| **`WSP-1`** (closed-form, 0 epochs) | `4.28 s` | `0.7319` | `0.8253` | **`0.8470`** | `0.20 s` | `0.9297` | `0.7283` |
| **`WSP-1 + 5-ep FT`** | `88.45 s` | `0.7087` | **`0.8343`** | `0.3749` | `3.28 s` | `0.9273` | **`0.7315`** |
| **`Learned + WSP-Patch`** | **`2.99 s`** | **`0.6992`** | `0.8337` | `0.5579` | **`0.12 s`** | `0.9093` | `0.7279` |

All **84/84** cross-backend parity checks (PyTorch vs Native-C vs MLX GPU across `WSP-0`, `WSP-1`, and `WSP-Patch` on test splits and extreme `10x`/`20x`/`std=100` OOD inputs) pass within `<= 3.62e-5` unit-scale relative error.

## Package Layout

- `bayesian_neural/core/` — `config.py`, `backend.py`, `probability.py`, `model.py`, `paired.py`, `weight_space.py`, `_native_pfp.c`, `native_backend.py`, `mlx_backend.py`.
- `bayesian_neural/market/` — `data.py` (`MarketSeries`, `O(N)` targets, causal `dt_bars`-normalized RV/GK/semivariance ladders, purged splits, `Normalizer`), `baseline.py` (`HarRvOls`, `RvOls`, `MultiscaleVolLinear`, Ridge/OLS controls).
- `bayesian_neural/engine/` — `training.py`, `checkpoint.py` (schema-8), `calibration.py`, `evaluation.py`, `pnl_evaluation.py`, `paired_training.py`, `progress.py`, `recipe.py`.
- `bayesian_neural/pricing/` — `fair_value.py` (16-node GH binary option pricer), `position.py` (`assess_position`, Kelly sizing, GH16 profitability).
- `bayesian_neural/cli/` — `commands.py` (`train`, `inspect`, `predict`, `position`, `fair-value`).

See [docs/mathematics.md](docs/mathematics.md), [docs/research.md](docs/research.md), and [docs/research_log.md](docs/research_log.md) for full derivations and experimental records.
