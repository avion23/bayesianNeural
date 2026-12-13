# bayesianNeural

Sampling-free analytical Gaussian Bayesian neural networks (`nn.Dropout`-free, zero Monte Carlo sampling) for crypto realized-volatility forecasting, paired return–volatility modeling, binary contract valuation, and position profitability assessment. Derivations and experimental logs live in [docs/mathematics.md](docs/mathematics.md), [docs/research.md](docs/research.md), and [docs/research_log.md](docs/research_log.md).

## Architecture

```mermaid
flowchart LR
    Mkt["OHLCV + Causal Exogenous"] --> Prep["Purged Splits + Normalizer"]
    Prep --> WSP["Streaming WSP-2 Init"]
    WSP --> MLX["MLX MuonNGVI + Hybrid CRPS"]
    MLX --> Ckpt["Schema-8 Checkpoint"]
    Ckpt --> Nat["Native C11 Engine (0.04 ms)"]
    Nat --> Price["Analytical GH16 Pricing"]
```

The network propagates diagonal Gaussian means and variances through Stein–Weierstrass nonlinearities (`NPNActivation`, diagonal assumed-density intermediate layers with exact Layer-0 deterministic-input variance and Gaussian penultimate off-diagonal covariance closure `H_pen <= 128`), composite Jacobian + `tr(Sigma_W Sigma_h)` uncertain-input propagation through a centered ZCA `asinh` linear skip and a volatility-of-volatility head (`vov_head`) scoped strictly to the leading RV curve via `num_rv_static_features`, and a 20-node Gauss–Hermite (`GH20`) log-normal variance head with a $C^1$ small-$v$ heat-equation Taylor branch.

Canonical volatility runs (`config.canonical_vol_15m.json` for `15m` and `config.canonical_vol.json` for `549m` = 9h 9m) compile initial weights via 2-layer supervised `WSP-2` (`compile_analytical_weights`, PLS + Block-OMP + Deterministic-SWIM + 4-round fail-closed purged IRLS) and refine them on Apple Metal via `MuonNGVI` (`min_prior_std_ratio=0.05` precision ceiling, pre-update `mu` in precision/KL, separated pre-clip data vs Free-Bits KL gradients) and `hybrid_predictive_crps` (true predictive CRPS on `sqrt(ale + epi)`, `free_bits_per_neuron=20.0`, `eb_burnin_epochs=8`, `eb_prior_floor=0.05`, `skip_mu_lr_scale=1.0`). Live inference (`BayesianPredictor`, `PairedTrainingResult.predict_split`) dispatches to `NativePfpEngine` (C11 + Apple Accelerate, verified under `clang -fsanitize=address,undefined`), while top-level [bayesian_neural/__init__.py](bayesian_neural/__init__.py) and [bayesian_neural/core/__init__.py](bayesian_neural/core/__init__.py) use PEP 562 lazy exports so `pricing` and `core.config` never import `torch`.

Market preparation ([bayesian_neural/market/data.py](bayesian_neural/market/data.py)) scans Parquet lazily (`pl.scan_parquet`), normalizes multi-scale RV, Garman–Klass, downside semivariance, and `HARQ-BV-J` features by bar spacing (`dt_bars`), and joins strictly backward exogenous features (`ExogenousSeries`, `build_market_exogenous_series`, `build_cross_asset_exogenous`). Normalization streams in `<= 16,384`-row chunks across `WSP-2`, ZCA whitening, MLX precomputation, and `NativePfpEngine` batch scoring without duplicating full normalized splits in host RAM.

## Local Execution & Testing

Requires Python `>= 3.11` (macOS environments with multiple OpenMP runtimes need `KMP_DUPLICATE_LIB_OK=TRUE`). Run from the repository root without installing into system Python:

```bash
KMP_DUPLICATE_LIB_OK=TRUE PYTHONPATH=. python3 -m pytest -q
```

Market Parquet/CSV files under `data/processed/` are local and untracked; the test suite and [benchmarks/speed.py](benchmarks/speed.py) run without proprietary data files.

## CLI & Python API

```bash
# Train 15m (default) or 9h (H=549) volatility model via MLX/Torch auto-dispatch
KMP_DUPLICATE_LIB_OK=TRUE PYTHONPATH=. python3 -m bayesian_neural train \
  --data data/processed/btc_training.parquet \
  --config config.canonical_vol_15m.json \
  --exchange binance --symbol BTC_USDT --backend auto --output results/btc_15m

# Inspect checkpoint, run live prediction (Native C11 auto on CPU), price binaries, or assess a position
KMP_DUPLICATE_LIB_OK=TRUE PYTHONPATH=. python3 -m bayesian_neural inspect results/btc_15m/checkpoint.pt
KMP_DUPLICATE_LIB_OK=TRUE PYTHONPATH=. python3 -m bayesian_neural predict results/btc_15m/checkpoint.pt \
  --data data/processed/btc_training.parquet --exchange binance --symbol BTC_USDT --backend auto
KMP_DUPLICATE_LIB_OK=TRUE PYTHONPATH=. python3 -m bayesian_neural fair-value \
  --strike 100000 --current 100050 --minutes-left 7 --sigma15 0.0022 --log-sigma-std 0.35 --market-yes 0.55
KMP_DUPLICATE_LIB_OK=TRUE PYTHONPATH=. python3 -m bayesian_neural position \
  --vol-checkpoint results/btc_15m/checkpoint.pt --data data/processed/btc_training.parquet \
  --exchange binance --symbol BTC_USDT --side long --size 1.0 --mean 0.0005 --fee-bps 4.0 --backend auto
```

```python
import bayesian_neural as bnn

btc = bnn.read_parquet("data/processed/btc_training.parquet", exchange="binance", symbol="BTC_USDT")
config = bnn.RunConfig(
    window_size=61,
    horizon=15,
    rv_horizons=(5, 15, 60, 240, 1440, 7200, 21600),
    bv_horizons=(5, 15, 60, 240, 1440, 7200, 21600),
    harq_horizons=(5, 15, 60),
)
data = bnn.prepare_data(btc, config)
result = bnn.train_model(config, data, close=btc.close, backend="auto")
audit = bnn.audit_model_weights(result.model)
```

## Verified Results & Honest Bounds (`v6.7` & `v6.6`)

### 1. `v6.7` BTC Controlled Canonical Ablation & MZ Attribution (`seed=0`, `--backend auto`)

Post mathematical-hardening (`GH20`, true predictive CRPS, `MuonNGVI` gradient/timestamp fixes, fail-closed `WSP-2`, and matched `HeteroscedasticLinearBaseline`), controlled BTC ablations yield:

| Horizon / Run | Test NLL | CRPS | QLIKE | MZ Slope | ENCE | KL / Gaussian wt | Dead Hidden | Winner |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **BTC `15m`** `R1_wsp2_ngvi_corrected` (`v6.7`) | **`0.68781`** | `0.37933` | **`0.30592`** | `0.1902` | **`0.05628`** | `0.4190` | `0/96` | **BNN (`R1`)** |
| **BTC `15m`** `R6_heteroscedastic_linear` (`74` var) | `0.72427` | `0.39394` | `0.31859` | **`0.3468`** | `0.12094` | `0.0000` | `—` | — |
| **BTC `15m`** `R6b_matched_ridge` (`59` mean) | `0.74635` | `0.39547` | `0.36262` | `—` | `0.10059` | `0.0000` | `—` | — |
| **BTC `549m` (`9h`)** `R1_wsp2_ngvi_corrected` (`v6.7`) | **`0.89854`** | `0.37286` | `0.24713` | `0.2078` | `0.07437` | `0.2917` | `2/96` | **BNN (`R1`, NLL) / `R6` (ENCE)** |
| **BTC `549m` (`9h`)** `R2_wsp2_direct_adam` | `0.89733` | `0.37242` | `0.24668` | `0.2146` | `0.08638` | `0.3235` | `0/96` | — |
| **BTC `549m` (`9h`)** `R3_wsp2_adamw` | `0.92426` | `0.37844` | `0.25867` | `0.2040` | `0.12931` | `0.1928` | `7/96` | — |
| **BTC `549m` (`9h`)** `R6_heteroscedastic_linear` (`54` var) | `0.89956` | `0.37500` | `0.24793` | **`0.5264`** | **`0.06128`** | `0.0000` | `—` | `0.12 s` vs `3.53 s` |
| **BTC `549m` (`9h`)** `R6b_matched_ridge` (`39` mean) | `0.90595` | `0.37526` | `0.25207` | `—` | `0.09796` | `0.0000` | `—` | — |

Why raw `15m`/`549m` OLS MZ slopes look low (`0.190` / `0.208`): on `15m`, **`88.4%` of predictor variance `Var(V)` comes from the top decile** (`max = 19.16` vs `p99 = 0.602`). Trimming the top `0.1%` / `1.0%` spikes raises MZ slope **`0.1902 -> 0.3546 -> 0.7025`** on `15m` (`MZ_between_bins = 0.5073`, `r² = 0.9836`), and **`0.2078 -> 0.3626 -> 0.5878`** on `549m`. Meanwhile, on large-N `15m` (`184k` rows), `R1` BNN decisively beats `R6_heteroscedastic_linear` across NLL, CRPS, QLIKE, and ENCE; on small-N `549m` (`5,007` rows), `R6_heteroscedastic_linear` fits in `0.12 s`, trails `R1` by only `0.0010` NLL (`0.89956` vs `0.89854`), and beats `R1` on ENCE (`0.06128` vs `0.07437`). See [docs/research.md](docs/research.md) for the full `R1..R6b` table.

### 2. Multi-Asset Matched-Feature Controls (`v6.6` sweep, [scripts/verify_canonical_config.py](scripts/verify_canonical_config.py), `--backend auto`)

Linear baselines receive the exact same static features and `asinh` window summary features as the BNN (`59` features at `15m`, `39` at `549m`):

| Horizon / Asset | BNN Test NLL | Matched OLS NLL | Matched Ridge NLL | BNN `r` | Matched Ridge `r` | Winner |
|---|---:|---:|---:|---:|---:|---|
| **BTC `15m`** (3-seed mean) | **`0.6889`** | `0.7424` | `0.7416` | **`0.8371`** | `0.8252` | **BNN** |
| **ETH `15m`** (`s0`) | **`0.6997`** | `0.7343` | `0.7353` | **`0.7908`** | `0.7815` | **BNN** |
| **BNB `15m`** (`s0`) | **`0.7277`** | `0.7624` | `0.7625` | **`0.8271`** | `0.8181` | **BNN** |
| **DOGE `15m`** (`s0`) | **`-0.3193`** | `0.8432` | `0.8431` | **`0.8299`** | `0.8090` | **BNN** |
| **Pooled `15m` (4 assets)** | **`sumNLL 1.7980`** | `3.0823` | `3.0826` | **`0.8212`** | `0.8084` | **BNN** |
| **BTC `549m` (`9h`)** (3-seed mean) | **`0.8991`** | `0.9060` | `0.9060` | **`0.7324`** | `0.7316` | **BNN** |
| **ETH `549m`** (`s0`) | `0.8753` | `0.8674` | **`0.8671`** | `0.6857` | **`0.6900`** | **Matched Ridge** |
| **BNB `549m`** (`s0`) | `0.8432` | **`0.8131`** | `0.8139` | `0.7925` | **`0.7956`** | **Matched OLS** |
| **DOGE `549m`** (`s0`) | `0.6933` | **`0.6830`** | `0.6856` | `0.7507` | **`0.7600`** | **Matched OLS** |
| **Pooled `549m` (4 assets)** | `sumNLL 3.3106` | **`3.2695`** | `3.2725` | `0.7404` | **`0.7443`** | **Matched OLS** |

Takeaway: with `184k+` training rows (`15m`), the BNN beats matched OLS and Ridge on NLL and `r` across all four assets; with `~5k` training rows (`549m`), the BNN beats matched linear controls on BTC (`-0.0068` NLL) while linear models still lead on ETH, BNB, and DOGE.

### 3. BTC Variance, KL Health, & ETH Causal Spillover (`v6.6`)

| Run | Test NLL | `r` | QLIKE | ENCE | MZ Slope | 95% Cov | Epi Share | `OOD 10x` | `KL / Gaussian wt` | Dead Hidden |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **BTC `15m`** (`41` static) | `0.68991` | `0.83705` | `0.30969` | `0.06490` | `0.1531` | `0.9563` | `5.28%` | `34.70x` | `0.2682` (`7,637 / 28,476`) | `0/96` |
| **BTC `15m` + ETH spillover** (`51` static) | **`0.68477`** | `0.83591` | **`0.30664`** | **`0.06278`** | **`0.1768`** | — | — | — | `0.259*` | `0/96` |
| **BTC `9h`** (`21` static) | `0.89886` | `0.73258` | `0.24729` | `0.08881` | `0.1769` | `0.9463` | `27.33%` | `10.76x` | `0.2782` (`7,545 / 27,116`) | `0/96` |
| **BTC `9h` + ETH spillover** (`31` static) | `0.90304` | `0.73077` | `0.24996` | `0.10529` | `0.1847` | — | — | — | — | `0/96` |

*\*Spillover KL/wt was logged as `0.1296 nats / param_count` (`2 * 0.1296 = 0.2592 nats / Gaussian weight`, matching the per-Gaussian-weight definition in [docs/mathematics.md](docs/mathematics.md) §8).*

Adding strictly backward ETH multi-horizon RV, log returns, taker-buy imbalance, and trade intensity (`build_market_exogenous_series`) cuts `15m` test NLL by `-0.00515`, QLIKE by `-0.00305`, and ENCE from `0.06490` to `0.06278`, but degrades the small-N (`5,007` rows) `9h` split (`+0.00418` NLL).

### 4. Paired BTC `15m` Position Evaluation & Native C11 Serving (`39,531` OOS bars, `v6.6`)

Training the paired `horizon_return` + `log_realized_volatility` models takes `17.07 s` end-to-end (`backend="auto"`). Split inference via `PairedTrainingResult.predict_split("test", backend="native")` matches PyTorch within `1.64e-9` (mean) and `5.98e-7` (total variance); live `B=1` paired `BayesianPredictor` inference takes **`0.0438 ms`** median (`p95 = 0.0508 ms`) on Native C11 vs `0.5234 ms` on PyTorch CPU (`11.96x` speedup, `<= 6.29e-7` diff).

In OOS long-side Kelly evaluation over `39,531` BTC `15m` test bars, `0 bps` fees gives `+1.33` annualized Sharpe (`15,664` trades, `51.26%` hit rate, `1.037` PF), `2 bps` maker fees turn net negative (`-1.31` Sharpe, `1,235` trades, `96.88%` abstention, `44.78%` hit rate), and `10 bps` taker fees trigger `99.99%` abstention (`4` trades). Short-horizon `15m` spot BTC return predictability does not survive transaction fees; the abstention gates behave conservatively as intended.

### 5. Memory & C11 Safety (Apple M4 Max)

| Workload | Before (`v6.1`) Host RSS | After (`main`) Host RSS | `mlx_peak` | `py_tracemalloc` | Notes |
|---|---:|---:|---:|---:|---|
| **`mlx_w61_stack`** (`W=61`) | `6,546 MiB` | **`3,877.2 MiB`** (`-40.8%`) | `748.6 MiB` (`-68.4%`) | `984.5 MiB` (`-43.5%`) | Streaming `WSP-2` + ZCA + MLX |
| **`mlx_w180_stack`** (`W=180`) | `12,727 MiB` | **`5,284.3 MiB`** (`-58.5%`) | `1,736.6 MiB` (`-68.9%`) | `1,892.9 MiB` (`-52.2%`) | 2-ep `test_nll=0.68853` |
| **`assess_positions_batch`** (`39,531` bars) | — | — | — | **`17.37 MiB`** (`-81.1%`) | `0.0057 s` (`216x` vs scalar) |

`tests/test_native_asan.py` compiles [bayesian_neural/core/_native_pfp.c](bayesian_neural/core/_native_pfp.c) under `clang -fsanitize=address,undefined` across 8 architectures (`W=4..180`, `S=0..41`, `R=0..7`, `B=1..300`, GCD dispatch, OOD `1e4`, negative contracts) with zero sanitizer findings.

## Documentation Index

- [docs/mathematics.md](docs/mathematics.md) — analytical moment propagation, bivariate penultimate Stein–Weierstrass covariance, GH16 pricing, KL budget, and memory invariants
- [docs/research.md](docs/research.md) — bounded empirical findings, ablations, and reporting rules
- [docs/research_log.md](docs/research_log.md) — chronological experiment archive (Phases 0–28)
