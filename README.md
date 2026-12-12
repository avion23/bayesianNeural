# bayesianNeural (`v6.0.0`)

Sampling-free analytical Gaussian Bayesian neural network for financial volatility forecasting, binary contract valuation, and position assessment. Exact input-to-output moment propagation replaces dropout and Monte Carlo sampling with closed-form forward passes ([derivations](docs/mathematics.md)).

## Core Architecture

- **Analytical Probabilistic Forward Pass**: Propagates closed-form diagonal Gaussian moments and penultimate off-diagonal covariance through Stein–Weierstrass activations, a centered ZCA `asinh` linear skip, and a heteroskedastic variance head (`nn.Dropout`-free and sampling-free).
- **Causal Market Features & Checkpoints**: `market/data.py` builds anchor-level rates normalized by bar spacing (`dt_bars`) alongside purged chronological splits; `engine/checkpoint.py` enforces atomic schema-8 checkpoints.
- **Inference & Training Dispatch (`v6.3` Streamlined Core)**: Training dispatches via `backend="auto"` (`mlx` GPU -> `torch` CPU/CUDA) cleanly across CLI (`python -m bayesian_neural train --backend auto`) and Python (`train_model` / `train_paired_model`); MLX lives in modular `core/mlx/{kernels,model,train}.py` (`-1,263` LOC pruned), while Native C11 (`_native_pfp.c`) is inference-only (`NativePfpEngine`: `B=1` at **`0.0186 ms`**, `4.17e-7` max rel err vs PyTorch). Top-level `bayesian_neural/__init__.py` and `core/__init__.py` use PEP 562 lazy exports so `pricing` and `core.config` never import `torch`.
- **v6.2 Winning Stack (`WSP-2` -> Guarded `MuonNGVI` + `HARQ-BV-J`) & v6.4 Hardening**: Canonical volatility configs (`config.canonical_vol_15m.json` and `config.canonical_vol.json`) compile initial representations with 2-layer supervised `WSP-2` (`method="wsp2"`, PLS + Block-OMP + Deterministic-SWIM + 4-round purged IRLS with purged CV folds) and fine-tune via MLX `MuonNGVI` + `hybrid_predictive_crps`, anti-collapse controls (`skip_mu_lr_scale=1.0`, `eb_burnin_epochs=8`, `eb_prior_floor=0.05`, `free_bits_per_neuron=20.0`), and `min_prior_std_ratio=0.05` variance-decay guards in `MuonNGVI`. Note that `0/96` dead hidden neurons includes `WSP-2` structural initialization, so OOS test NLL and ablations—not active neuron count alone—are the real proof. Both volatility and future-return / paired models (`target_mode="horizon_return"`, `train_paired_model(..., backend="auto")` with timestamp/anchor alignment checks, and backward-only causal `ExogenousSeries` as-of ingestion) remain first-class.
- **Big-$O$ Memory Efficiency**: Lazy `pl.scan_parquet` pushdown, bounded `Normalizer.fit` / sequential split gathering (`py_tracemalloc -43%`, Host RSS `-31%` to `-38%` vs baseline), lazy PyTorch allocation, on-the-fly `(B, D)` squaring (`*_sq=None`), chunked ZCA whitening (`O(B*W*F + D^2)`), chunked MLX epoch gathers (`O(C*D)` vs `O(N*D)`), and chunked GH16 pricing cut Metal peak memory by **`3.2x` (`-68.8%`)** and host max RSS by **`31–38%`** (`4,519 MiB` `W=61` / `7,863 MiB` `W=180`).
- **Optimizers, Losses, & Econometric Controls**: Keeps the winning core (`AdamW` + `MuonNGVI` in `engine/optimizers.py`; `elbo_gaussian`, `predictive_gaussian`, `hybrid_predictive_crps` in `core/probability.py`; `WSP-2` + `audit_model_weights` in `core/weight_space.py`) alongside causal $O(N)$ `harq_bv_jump_features` ($BV$, $JV$, $RQ$, HARQ) and `patton_qlike` in `market/baseline.py`.
- **Vectorized SoA Pricing (`pricing/position.py`)**: `assess_positions_batch` evaluates `39,531` BTC test bars in `0.0057 s` (`log_sigma_std=0`) or `0.129 s` (full GH16 + safeguarded Newton-bisection at `log_sigma_std=0.25`) — **216x** faster than the scalar loop.

## Local Execution & Testing (No Global Install)

Requires Python `>= 3.11` (macOS environments with duplicate OpenMP runtimes need `KMP_DUPLICATE_LIB_OK=TRUE`). Run directly from the repository root without installing into system Python:

```bash
KMP_DUPLICATE_LIB_OK=TRUE PYTHONPATH=. python3 -m pytest -q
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

# Train using automatic backend dispatch ("mlx" -> "torch")
result = bnn.train_model(config, data, close=market.close, backend="auto")

# Weight-space inspection (zero dead neurons / SNR audit)
audit = bnn.audit_model_weights(result.model)

# Position assessment and binary fair value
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
| **ETH `9h`** | `0.8767` | **`0.8670`** | `0.8674` | `0.6849` | **`0.6900`** | **Matched OLS/Ridge** |
| **BNB `9h`** | `0.8345` | **`0.8137`** | **`0.8137`** | `0.7926` | **`0.7956`** | **Matched OLS/Ridge** |
| **DOGE `9h`** | `0.6999` | **`0.6816`** | **`0.6816`** | `0.7548` | **`0.7624`** | **Matched OLS/Ridge** |
| **BTC `15m`** (3-seed mean / OLS) | **`0.7068`** (`0.7074` s0) | `0.7574` | `0.7574` | **`0.8344`** | `0.8193` | **BNN** |
| **ETH `15m`** (`stride=15` / `stride=60`) | **`0.7067`** / **`0.7128`** | `0.7404` / `0.7414` | `0.7410` / `0.7411` | **`0.7893`** / **`0.7875`** | `0.7795` / `0.7793` | **BNN** |
| **BNB `15m`** (`stride=15` / `stride=60`) | **`0.7351`** / **`0.7454`** | `0.7741` / `0.7679` | `0.7741` / `0.7677` | **`0.8244`** / **`0.8232`** | `0.8168` / `0.8154` | **BNN** |
| **DOGE `15m`** (`stride=15` / `stride=60`) | **`-0.2777`** / **`-0.2477`** | `0.8570` / `0.8512` | `0.8570` / `0.8512` | **`0.8230`** / **`0.8227`** | `0.8117` / `0.8033` | **BNN** |

**Takeaway**: On `9h` (`H=549`), matched linear OLS/Ridge beats the BNN across all 4 assets; on `15m` (`H=15`), the BNN beats matched OLS/Ridge across all 4 assets (especially in NLL under heteroskedastic regime shifts such as DOGE `15m`).

### 2. Speed Hillclimb on Apple M4 Max (`benchmarks/speed.py`)

| Stage / Backend | `15m` Train (184k rows) | `9h` Train (5k rows) | `B=1` Infer `p50` | `B=16` Infer `p50` | `B=256` Infer `p50` | `B=4096` Infer `p50` | Max Rel Err vs PyTorch |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Before (`7300c00`, PyTorch CPU)** | `85.37 s` | `9.12 s` | `0.3042 ms` | `0.7464 ms` | `4.7861 ms` | `24.5649 ms` | reference |
| **R3 Native C11 (GCD+vForce+NEON)** | **`14.70 s`** (`5.81x`) | **`1.11 s`** (`8.20x`) | **`0.0222 ms`** (`13.72x`) | **`0.1073 ms`** (`6.96x`) | **`0.6542 ms`** (`7.32x`) | `5.7220 ms` (`4.29x`) | `<= 1.09e-6` |
| **R3 MLX GPU (`mx.compile`)** | `22.85 s` (`3.74x`) | `1.84 s` (`4.95x`) | `0.7521 ms` | `0.8429 ms` | `1.1117 ms` | **`3.5149 ms`** (`1.17M/s`) | `<= 9.18e-6` |

### 3. Pre-Registered 5-Horizon BTC Return Signal & Position Probe (`scripts/btc_return_signal_probe.py`)

Evaluated across `H ∈ {5, 15, 60, 240, 1440}` min with joint 5-horizon Holm–Bonferroni correction, `1`-bar `open[t+1]` execution delay, and `4 bps` (maker) / `10 bps` (taker) round-trip fees:
- **Return alpha is null**: `BNN_Return_Vol` out-of-sample $R^2_{\text{OOS}} < 0$ at all 5 horizons (`-0.0043` to `-0.0413`), Pearson `r` in `[-0.0081, +0.0054]` (`p_holm >= 0.309`), uniformly negative `unit_always` net Sharpe under `4 bps` / `10 bps` fees (`-85.14` to `-0.20` at `4 bps`), and no Holm-significant positive `kelly_gated` Sharpe anywhere (`99.4–99.8%` abstention at `5m`/`15m`, `p_holm >= 0.445`).
- **Return-volatility variance calibration holds**: across the 5 horizons under `open[t+1]`, `BNN_Return_Vol` achieves Mincer–Zarnowitz slopes **`0.65–1.18`**, ENCE **`0.031–0.134`**, and split-conformal 95% coverage **`0.944–0.953`**.

### 4. Weight-Space Programming (`scripts/weight_space_benchmark.py`)

Weight-space audit reveals that SGD-trained `Learned` checkpoints carry **`94.25%`** (`25,012 / 26,539`, BTC `15m`) and **`96.38%`** (`26,036 / 27,015`, BTC `9h`) sub-unit SNR weights (`|mu|/sigma < 1`).

| BTC Arm | `15m` Wall | `15m` Test NLL | `15m` `r` | `15m` MZ Slope | `9h` Wall | `9h` Test NLL | `9h` `r` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`Learned`** (SGD) | `130.89 s` | `0.7074` | `0.8334` | `0.3261` | `16.63 s` | **`0.9079`** | `0.7280` |
| **`WSP-0`** (zero-target prior) | `0.35 s` | `1.2444` | `0.8225` | `0.0033` | `0.03 s` | `1.4692` | `0.7034` |
| **`WSP-1`** (closed-form, 0 epochs) | `4.28 s` | `0.7319` | `0.8253` | **`0.8470`** | `0.20 s` | `0.9297` | `0.7283` |
| **`WSP-1 + 5-ep FT`** | `88.45 s` | `0.7087` | **`0.8343`** | `0.3749` | `3.28 s` | `0.9273` | **`0.7315`** |
| **`Learned + WSP-Patch`** | **`2.99 s`** | **`0.6992`** | `0.8337` | `0.5579` | **`0.12 s`** | `0.9093` | `0.7279` |

- All **84/84** cross-backend parity checks (PyTorch vs Native-C vs MLX GPU across `WSP-0`, `WSP-1`, and `WSP-Patch`) plus post-R8 MLX parity (`<= 3.37e-6` forward, `<= 1.21e-6` grad) and post-R9 Native-C parity (`<= 1.14e-5`) pass cleanly.

### 5. 10-Round v6.1 Overhaul (Clean Uncontested M4 Max Showdown)

- **10-Round DoD Speedup (`btc_training.parquet`, 3,953,512 bars)**:
  - `compute_features`: `0.1300 s` -> **`0.0215 s`** (`6.05x`, Round 2 O(N) partition + reused arrays)
  - `prepare_data` (`15m` / `9h`): `1.2138 s` -> **`0.2935 s`** (`4.14x`) / `0.3497 s` -> **`0.0785 s`** (`4.45x`)
  - Training (`15m` 20 ep / `9h` 46 ep): **MLX R8 (`mx.fast.metal_kernel` + async)** cuts `15m` `18.89 s` -> **`6.76 s`** (`2.79x`, beating Native-C `7.31 s`); **Native-C R9 (NEON/Accelerate)** leads `9h` at **`0.552 s`** (`1.55x` vs R0 `0.856 s`) and `B=1..256` inference (`0.0179 ms` `B=1`, `0.0776 ms` `B=16`, `0.3486 ms` `B=256`); MLX leads `B=4096` batch inference (`2.398 ms` host wrapper, `0.624 ms` GPU-resident).
  - Vectorized `assess_positions_batch` (`39,531` bars): `1.2339 s` -> **`0.00570 s`** (`216.5x`, `<= 2.91e-11` diff).
- **Root-Cause Weight Health, Optimizers, & Direct `WSP-2`**:
  - On `15m` BTC, **Round 1 Fixed-Objective AdamW** (`hybrid_predictive_crps` + `skip_mu_lr_scale=1.0, eb_burnin_epochs=8, eb_prior_floor=0.05, free_bits_per_neuron=20.0`) achieves `0/96` dead hidden neurons and best NLL (`0.7013` vs baseline `0.7074`), CRPS (`0.3830`), QLIKE (`1.4835`), and ENCE (`0.0874`). **`MuonNGVI`** cuts baseline dead neurons (`58 -> 28` on `15m`, `64 -> 0` on `9h`) and lifts active weights to `17.65%` on `15m`.
  - On `9h` BTC, **Direct `WSP-2` + Deterministic-SWIM** (`0.149 s`, 0 backprop) beats R0 Learned AdamW (`0.9043` vs `0.9079` NLL, `0/96` dead vs `64/96`, `MZ 0.3791`), and **`WSP-2` + 3-ep `MuonNGVI` polish** wins overall (`0.776 s`, `0.9034` NLL, `0.0784` ENCE, `0/96` dead).
- **External SOTA Econometrics (`market/baseline.py`, HARQ-BV-J)**: Adding bipower/jump/quarticity features improves 4-asset OOS pooled `sumNLL` at `15m` across all families (`Ridge` `3.1294 -> 3.0944`, `WSP-1` `2.0830 -> 1.9362`, `BNN` `1.8877 -> 1.8215`), but hurts all families at `9h` (`Ridge` `3.2809 -> 3.3127`) due to jump mean-reversion and 70 collinear features over ~4–5k rows.

### 6. v6.2 Winning Stack, 4-Asset OOS, Scaling, & Big-$O$ Memory Hillclimb

- **Clean Uncontested Canonical Verification (`backend="auto"` -> MLX Metal)**:
  - **BTC `15m`** (`config.canonical_vol_15m.json`, `(64, 32)`, `W=61`, 41 static `HARQ-BV-J` features, `epochs=10`): **`6.85 s`** total (`6.09 s` train, vs `60.8 s` v6.1 baseline / `127.6 s` Torch `MuonNGVI`), test NLL **`0.68951`** (beats `AdamW` baseline `0.70738`, HAR `0.75469`, Matched Ridge `0.7574`), RMSE `0.69499`, CRPS `0.37957`, ENCE **`0.07388`**, PIT KS `0.05877`, **`0/96` dead hidden neurons**, `mean_epi=0.01122` (`6.8x` baseline), OOD `10x` epistemic ratio **`39.21x`**, `KL/wt=0.2846`.
  - **BTC `9h`** (`config.canonical_vol.json`, `(64, 32)`, `W=61`, no HARQ): **`0.97 s`** total (`0.88 s` train), test NLL **`0.89449`** (now beats Matched OLS `0.9003` AND baseline `AdamW` `0.90788`), ENCE `0.09275`, PIT KS `0.03818`, **`0/96` dead hidden neurons**, `KL/wt=0.2785`.

| Asset (`15m + HARQ-BV-J`) | Baseline `AdamW` NLL (`Dead`) | `WSP-2` Pure (0 SGD) NLL (`Dead`) | **`WSP-2 -> MuonNGVI` MLX NLL (`Dead`)** | `KL/wt` | `OOD 10x` Ratio |
|---|---:|---:|---:|---:|---:|
| **BTC** (`10ep` canonical) | `0.7074` (`58/96`) | `0.7012` (`0/96`) | **`0.6895`** (`0/96`) | `0.2846` | `39.21x` |
| **ETH** | `0.7067` (`75/96`) | `0.7105` (`0/96`) | **`0.7000`** (`0/96`) | `0.3154` | `8.32x` |
| **BNB** | `0.7351` (`63/96`) | **`0.7245`** (`0/96`) | `0.7329` (`0/96`) | `0.3142` | `5.43x` |
| **DOGE** | `-0.2777` (`1/96`) | `-0.3001` (`0/96`) | **`-0.3213`** (`0/96`) | `0.4407` | `4.06x` |

- **Width, Depth, & Window Scaling (`BTC 15m + HARQ-BV-J`)**: Larger models (`(128, 64)` `0.6951` NLL, `(256, 128)` `0.6982`, `(128, 64, 32)` `0.6913`, `W=180` `0.6921` pure `WSP-2`, `W=360` `0.6926`) do not beat compact `(64, 32)` + `W=61` (`0.6895` NLL, `56,952` params, `5x` smaller), while MLX GPU overtakes Native-C at `256x128` (`97.86 s` vs `118.43 s`, **`1.21x`**).
- **`WSP-2` Connectivity & Init Ablation (`BTC 15m`, `config.canonical_vol_15m.json`, MLX `backend="auto"`)**: Because `0/96` dead hidden neurons reflects `WSP-2` structural initialization as well as `MuonNGVI` precision guards, we tested disabling `WSP-2`'s forced outgoing-connectivity floors and replacing `WSP-2` with `init_method="random"` on the identical split (`train=184,334`, `val=39,531`, `test=39,531`):

| BTC `15m` Arm | Val NLL | Test NLL | Test `r` | ENCE | MZ Slope | Dead (`out_cols`) | `KL/wt` | Best Ep | Wall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`WSP-2` Baseline** | `0.81795` | **`0.69363`** | **`0.83576`** | **`0.07762`** | **`0.17053`** | `0/96` (`7`) | `0.27504` | `10` | `12.98 s` |
| **`WSP-2` (no forced outgoing)** | `0.81796` | `0.69370` | `0.83574` | `0.07776` | `0.16933` | `0/96` (`9`) | `0.27411` | `10` | `13.62 s` |
| **`random_init` (`MuonNGVI` only)** | **`0.81057`** | `0.69480` | `0.83476` | `0.08650` | `0.13507` | `6/96` (`11`) | `0.13691` | `6` | `11.54 s` |

  Removing `WSP-2`'s forced outgoing-connectivity floors is essentially neutral (`+0.00007` test NLL, `0/96` dead), whereas full `WSP-2` improves OOS test NLL (`-0.00117`), `r`, ENCE, and MZ slope over `random_init` despite higher validation NLL (`0.81795` vs `0.81057`).
- **Big-$O$ Memory Profile (`Before` -> `After`, Apple M4 Max)**:
  - `mlx_w61_stack` (`W=61`): MLX Peak **`2,368.5 -> 760.3 MiB` (`-67.9%`)**, Host Max RSS **`6,546 -> 5,254 MiB` (`-19.7%`)**, Wall `8.18 -> 7.95 s`.
  - `mlx_w180_stack` (`W=180`): MLX Peak **`5,591.5 -> 1,736.6 MiB` (`-68.9%`)**, Host Max RSS **`12,727 -> 8,996 MiB` (`-29.3%`)**, Wall `10.87 -> 9.21 s`.
  - `torch_w61_stack` (`W=61`): Host Max RSS **`6,441 -> 5,252 MiB` (`-18.5%`)**.
  - `pricing_gh16_40k` (`39,531` bars, GH16): Python Tracemalloc Peak **`91.91 -> 17.37 MiB` (`-81.1%`)**, Host RSS delta `+0.00 MiB`.
- **v6.3/v6.4 Core Streamlining & P0/P1 Hardening**:
  - Removed superseded scaffolding (`engine/progress.py`, `engine/recipe.py`, `SOAPBNN`/standalone `MuonBNN`/`NaturalGradientVI`, losing loss modes, `WSP-0`/`WSP-1`/`WSP-Patch`, C11 backward trainer, and legacy MLX paths) and split MLX into `core/mlx/{kernels,model,train}.py` (`-10,873` LOC overall).
  - Hardened finite-moment bounded-volatility GH16 pricing (`_MAX_LOG_SIGMA_DEV=3.0`, continuous zero-mean PnL), strict C11 ctypes buffer/ownership/aliasing guards in `NativePfpEngine`, standard RMV ENCE (`sqrt(mean(v))`), chronological anchor alignment + `backend="auto"` in `train_paired_model`, internal `BV` `(h-1)` window boundary, purged `WSP-2` folds (`BTC 15m` `0.6936` / `BTC 9h` `0.8945`, `0/96` dead), lazy `scan_parquet` + bounded `Normalizer.fit` (`mlx_w61` Host RSS `4,519 MiB` / `mlx_w180` `7,863 MiB`), and causal `ExogenousSeries` as-of ingestion (`ExogenousSeries` -> `WSP-2` -> `MLX`).

- **v6.5/v6.6 Causal Cross-Asset Spillover, RV-Curve VoV Fix, Streaming `WSP-2`, Native Live Serving, & Sanitizer Gate**:
  - **RV-curve VoV fix (`num_rv_static_features`)**: Scoping `_vov_features` strictly to the leading RV curve across PyTorch, MLX Metal, and Native C11 improves `BTC 15m` canonical 3-seed mean test NLL to **`0.6889`** (`r=0.8371`, `R^2=+0.6967`, **`-0.0526` NLL** vs Matched Ridge `0.7416`) and sweeps all 4 assets (`15m` pooled `TEST sumNLL = 1.7980` vs Matched Ridge `3.0826`); on `9h` (`n_train=5,007`), BTC BNN (`0.8991` NLL) beats Matched OLS/Ridge (`0.9060`), while Matched OLS/Ridge (`3.2695`) remains ahead on pooled 4-asset `9h` (`3.3106`).
  - **Causal ETH -> BTC spillover (`build_market_exogenous_series`, `build_cross_asset_exogenous`)**: Strictly backward-causal ETH RV/returns + taker-buy imbalance + trade intensity cuts `BTC 15m` OOS NLL **`0.68991 -> 0.68477` (`-0.00515`)**, `raw_qlike` `0.30969 -> 0.30664`, and RMV ENCE `0.06490 -> 0.06278` (hurts small-N `9h`: `0.89886 -> 0.90304`).
  - **Native C11 live & paired serving + ASan/UBSan**: `BayesianPredictor.load(..., backend="auto")` + `PairedTrainingResult.predict_split(..., backend="native")` accelerate live `B=1` paired inference to **`0.0438 ms`** (**`11.96x`** vs PyTorch CPU `0.5234 ms`, `<= 6.29e-7` diff), support Schema-8 exogenous checkpoints, and `_native_pfp.c` passes `clang -fsanitize=address,undefined` across all 8 configs/batch sizes (`B=1..300`, GCD workers, OOD, negative paths). Full `15m` paired BTC Kelly evaluation (`17.07 s` train, `39,531` test bars) confirms `0 bps` `+1.33` Sharpe turns negative at `2 bps` (`-1.31`) and abstains on `99.99%` of bars at `10 bps`.
  - **Streaming `WSP-2` + MLX Host RSS**: Eliminating full `(N, W, F)` normalized copies via `<= 16,384`-row streaming (`0.00e+00` parity vs eager) lowers fresh-process Host Max RSS to **`3,877 MiB` (`W=61`, `-40.8%` vs v6.1)** and **`5,284 MiB` (`W=180`, `-58.5%` vs v6.1, `-32.8%` vs v6.4)** with `W=180` 2-ep `test_nll=0.68853`.

## Further Documentation

See [docs/mathematics.md](docs/mathematics.md), [docs/research.md](docs/research.md), and [docs/research_log.md](docs/research_log.md) for derivations and experiment logs.
