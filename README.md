# bayesianNeural (`v6.0.0`)

Sampling-free analytical Gaussian Bayesian neural network for financial volatility forecasting, binary contract valuation, and position assessment. Exact input-to-output moment propagation replaces dropout and Monte Carlo sampling with closed-form forward passes ([derivations](docs/mathematics.md)).

```mermaid
flowchart LR
  D["OHLCV / tick stream"] --> F["Causal features & purged splits"]
  F --> T["Diagonal BNN trunk"]
  F --> S["Whitened linear skip"]
  T --> H["11-node GH variance head"]
  S --> H
  H --> P["Paired return-vol & pricing"]
```

## Core Architecture

- **Analytical Probabilistic Forward Pass**: Propagates closed-form diagonal Gaussian moments and penultimate off-diagonal covariance through Stein–Weierstrass activations, a centered ZCA `asinh` linear skip, and a heteroskedastic variance head (`nn.Dropout`-free and sampling-free).
- **Causal Market Features & Checkpoints**: `market/data.py` builds anchor-level rates normalized by bar spacing (`dt_bars`) alongside purged chronological splits; `engine/checkpoint.py` enforces atomic schema-8 checkpoints.
- **Native C11 & MLX Backends**: `backend="auto"` dispatches between Apple Accelerate + NEON C11 (`_native_pfp.c`), Apple Silicon MLX `mx.compile`, and PyTorch within `<= 9.2e-6` relative error.
- **Weight-Space Programming**: `core/weight_space.py` provides SNR audits (`WSP-Audit`), domain priors (`WSP-0`), closed-form Bayesian Ridge initialization (`WSP-1`), and validation-only post-training patching (`WSP-Patch`).

## Install & Test

Requires Python `>= 3.11` (macOS environments with duplicate OpenMP runtimes may need `KMP_DUPLICATE_LIB_OK=TRUE`).

```bash
python -m pip install -e '.[test]'
python -m pytest -q
```

For Apple Silicon GPU acceleration, install the optional MLX extra:

```bash
python -m pip install -e '.[mlx,test]'
```

**Data**: Market Parquet inputs under `data/processed/` are local and not tracked in git. `benchmarks/speed.py` and the test suite run without proprietary data files.

## CLI & Python API

```bash
# Train 15-minute (default) or 9-hour (H=549) BTC volatility model
python -m bayesian_neural train \
  --data data/processed/btc_training.parquet \
  --config config.canonical_vol_15m.json \
  --exchange binance --symbol BTC_USDT --output results/btc_15m

# Inspect checkpoint summary, run latest-window inference, price 15m binary contracts, or assess a position
python -m bayesian_neural inspect results/btc_15m/checkpoint.pt
python -m bayesian_neural predict results/btc_15m/checkpoint.pt \
  --data data/processed/btc_training.parquet --exchange binance --symbol BTC_USDT --device auto
python -m bayesian_neural fair-value \
  --strike 100000 --current 100050 --minutes-left 7 --sigma15 0.0022 --log-sigma-std 0.35 --market-yes 0.55
python -m bayesian_neural position \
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

## Further Documentation

See [docs/mathematics.md](docs/mathematics.md), [docs/research.md](docs/research.md), and [docs/research_log.md](docs/research_log.md) for derivations and experiment logs.
