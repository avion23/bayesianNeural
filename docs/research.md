# Research Record

This document records the current empirical behavior and known limits of `bayesian-neural` on `main`. Chronological Phase 0–28 runs remain in [research_log.md](research_log.md), and frozen 9h bootstrap comparisons live in [archive/leaderboard.md](archive/leaderboard.md). All models are sampling-free analytical diagonal-Gaussian BNNs (zero `nn.Dropout`, zero Monte Carlo sampling).

## Core Modeling Contract

- **Analytical moment propagation**: Factorized Gaussian layers propagate means and variances deterministically in a single forward pass using scalar Stein–Weierstrass activations and exact penultimate off-diagonal covariance (`H_pen <= 128`); intermediate hidden layers use a diagonal assumed-density approximation ([mathematics.md](mathematics.md)).
- **RV-scoped variance head**: Setting `num_rv_static_features` scopes `_vov_features` (`rv_std`, `rv_slope`, `rv_max`) strictly to the leading RV static columns across PyTorch, MLX Metal, and Native C11 instead of mixing trailing HARQ/BV or exogenous columns.
- **Chronological causality**: Scalers, ZCA whitening, conformal multipliers, and OLS/Ridge/heteroscedastic baselines fit strictly on training or validation partitions; evaluation intervals are purged and non-overlapping, and windows crossing timestamp gaps are dropped.

## Empirical Findings & Honest Limits

1. **Directional return predictability does not clear fees**:
   - In the pre-registered 5-horizon BTC `horizon_return` probe ([scripts/btc_return_signal_probe.py](../scripts/btc_return_signal_probe.py), `H in {5, 15, 60, 240, 1440}` min, 1-bar `open[t+1]` execution delay), `BNN_Return_Vol` yields negative $R^2_{\text{OOS}}$ at every horizon, Pearson `r` in `[-0.0081, +0.0054]` (`p_holm >= 0.309`), and no Holm-significant positive Kelly Sharpe (`p_holm >= 0.445`).
   - In end-to-end paired `15m` BTC Kelly evaluation over `39,531` OOS bars (`17.07 s` train time), gross (`0 bps`) long-side returns show `+1.33` annualized Sharpe (`15,664` trades, `51.26%` hit rate, `1.037` PF), turn negative under `2 bps` maker fees (`-1.31` Sharpe, `1,235` trades, `96.88%` abstention, `44.78%` hit rate), and abstain on `99.99%` of bars under `10 bps` taker fees (`4` trades). Profitability metrics are downstream diagnostics, never selection objectives.

2. **Realized-volatility forecasting separates sharply by sample size (`15m` vs `549m`)**:
   - On `15m` (`config.canonical_vol_15m.json`, `184,334` BTC train rows, `41` static features including `HARQ-BV-J`, **`v6.6` 4-asset sweep**), the BNN beats `59`-feature matched OLS and Ridge across all four assets (BTC 3-seed mean NLL **`0.6889`** vs Ridge `0.7416`, `r = 0.8371` vs `0.8252`, `R^2 = +0.6967`; ETH `0.6997` vs `0.7353`; BNB `0.7277` vs `0.7625`; DOGE `-0.3193` vs `0.8431`; 4-asset pooled `TEST sumNLL = 1.7980` vs `3.0826`).
   - On `549m` (`config.canonical_vol.json`, labeled `9h` = 9h 9m, `5,007` BTC train rows, `21` static features, `39` matched controls, **`v6.6` 4-asset sweep**), BTC 3-seed mean NLL (**`0.8991`**, `R^2 = +0.5350`) beats Matched OLS/Ridge (`0.9060`, `R^2 = +0.5300`), though seed 2 missed P21 `r` by `0.0004` (`0.7321` vs `0.7325`). Across all four pooled assets at `549m`, linear Matched OLS (`3.2695`, `mean r = 0.7447`) and Ridge (`3.2725`, `mean r = 0.7443`) lead the BNN (`3.3106`, `0.7404`) because `~5k` samples favor regularized linear models on ETH, BNB, and DOGE.

3. **Posterior variance, calibration, MZ attribution, and KL divergence (`v6.7`, BTC `seed=0`)**:
   - **BTC `15m` (`v6.7` `ngvi_corrected`)**: `test_nll = 0.68781`, CRPS `0.37933`, `r = 0.83552`, QLIKE `0.30592`, RMV ENCE `0.05628`, MZ slope `0.1902` (`CI95 [0.131, 0.279]`), 95% Gaussian coverage `0.9559` (50%: `0.5715`, 80%: `0.8500`), dispersion ratio `0.9068`, `0/96` dead hidden neurons, and KL `0.2095 nats / param scalar` (`0.4190 nats / Gaussian weight`).
   - **BTC `549m` (`9h`, `v6.7` `ngvi_corrected`)**: `test_nll = 0.89854`, CRPS `0.37286`, `r = 0.73239`, `R^2 = +0.5358`, QLIKE `0.24713`, RMV ENCE `0.07437`, MZ slope `0.2078` (`CI95 [0.020, 0.585]`), 95% coverage `0.9333` (50%: `0.4935`, 80%: `0.7898`), dispersion ratio `1.1081`, epistemic variance share `39.76%` (`mean_epi = 0.12392`, `mean_ale = 0.20755`), OOD escalation **`3.75x`** at `5x` and **`8.11x`** at `10x`, `2/96` dead hidden neurons, and KL `0.1459 nats / param scalar` (`0.2917 nats / Gaussian weight`).
   - **Part B8 Mincer–Zarnowitz attribution (`mz_variance_attribution`)**: Why raw un-trimmed OLS MZ slopes (`0.190`–`0.208`) sit far below `1.0` (note: a valid conditional-variance MZ slope equals `1.0` for *unbiased* conditional variance forecasts under mild regularity conditions, regardless of heteroscedasticity vs homoscedasticity — low slopes reflect right-tail variance-predictor outliers or miscalibration, not a homoscedastic ideal): on BTC `15m`, **extreme top-1% variance spikes dominate OLS `Var(V)`** (`var_total = 0.4551`, of which `var_within = 0.4022` or **`88.4%`** sits inside the top decile `bin 9` with `max(ale_norm) = 19.16` vs `p99 = 0.602`). Dropping just top **`0.1%` (39 rows)** cuts `var_v` `4.2x` (`0.4551 -> 0.1076`) and lifts MZ slope `0.1902 -> 0.3546`; dropping top **`1.0%` (395 rows)** cuts `var_v` `22.7x` (`0.0201`) and lifts **`MZ_slope = 0.7025`** (`0.7340` at counterfactual `v_a=0`), while between-decile means satisfy **`MZ_between_bins = 0.5073` (`r^2 = 0.9836`)** (`Jensen share = 3.97%` of aleatoric variance). On `549m`, `MZ_full = 0.2078` -> `Trim0.1% (1 row) = 0.3626` -> **`Trim1% (10 rows) = 0.5878`** -> **`Trim5% = 0.6473`**, `MZ_between_bins = 0.4784` (`r^2 = 0.5379`), `Jensen share = 7.02%`.
   - **Heavy-tailed `15m` PIT & `v6.6` multi-asset provenance**: `15m` residuals remain heavy-tailed (`PIT KS p = 1.38e-86` vs `549m` `p = 0.349`), and an opt-in `LogVarianceCalibrator` (now with exact 1D `logsumexp`/`softmax` analytical intercept profiling) trades slight val-to-test NLL/ENCE shift for steeper raw slope. Earlier 4-asset pooled figures (`15m`: `1.7980` vs `3.0826`; `549m`: `3.3106` vs `3.2695`) and ETH spillover figures below were measured on `v6.6` (not re-swept on `v6.7`).

4. **Controlled `v6.7` Optimizer / Objective / Matched Heteroscedastic Linear Ablation (`seed=0`, BTC `15m` & `549m`)**:

| Horizon | Run | Test NLL | CRPS | QLIKE | `r` | MZ Slope | ENCE | KL / Gaussian wt | Dead Hidden | Wall (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`15m`** | **`R1_wsp2_ngvi_corrected`** | **`0.68781`** | `0.37933` | **`0.30592`** | `0.83552` | `0.1902` | **`0.05628`** | `0.4190*` | `0/96` | `27.04` |
| **`15m`** | `R2_wsp2_direct_adam` | `0.69006` | `0.37983` | `0.31940` | — | `0.0830` | `0.09079` | — | — | `25.69` |
| **`15m`** | `R3_wsp2_adamw` | `0.69286` | `0.38103` | `0.31826` | — | `0.0884` | `0.08419` | — | — | `26.73` |
| **`15m`** | `R4_wsp2_ngvi_nll` | `0.68992` | `0.37992` | `0.30865` | — | `0.1666` | `0.07903` | — | — | `33.58` |
| **`15m`** | `R5_wsp2_direct_adam_nll` | `0.68791` | **`0.37925`** | `0.31888` | — | `0.0777` | `0.09693` | — | — | `29.64` |
| **`15m`** | `R6_heteroscedastic_linear` (`74` var) | `0.72427` | `0.39394` | `0.31859` | `0.82359` | **`0.3468`** | `0.12094` | `0.0000` | `—` | `4.28` |
| **`15m`** | `R6b_matched_ridge` (`59` mean) | `0.74635` | `0.39547` | `0.36262` | `0.82359` | `—` | `0.10059` | `0.0000` | `—` | `0.25` |
| **`549m`** | `R1_wsp2_ngvi_corrected` | `0.89854` | `0.37286` | `0.24713` | `0.73239` | `0.2078` | `0.07437` | `0.2917` | `2/96` | `3.53` |
| **`549m`** | `R2_wsp2_direct_adam` | **`0.89733`** | **`0.37242`** | `0.24668` | `0.73312` | `0.2146` | `0.08638` | `0.3235` | **`0/96`** | `1.98` |
| **`549m`** | `R3_wsp2_adamw` | `0.92426` | `0.37844` | `0.25867` | `0.72453` | `0.2040` | `0.12931` | `0.1928` | `7/96` | `1.89` |
| **`549m`** | `R4_wsp2_ngvi_nll` | `0.90309` | `0.37369` | `0.24710` | `0.73155` | `0.1901` | `0.12610` | `0.3137` | `2/96` | `2.71` |
| **`549m`** | `R5_wsp2_direct_adam_nll` | `0.89867` | `0.37261` | **`0.24618`** | **`0.73323`** | `0.1934` | `0.09952` | `0.3272` | **`0/96`** | `1.95` |
| **`549m`** | `R6_heteroscedastic_linear` (`54` var) | `0.89956` | `0.37500` | `0.24793` | `0.73164` | **`0.5264`** | **`0.06128`** | `0.0000` | `—` | `0.12` |
| **`549m`** | `R6b_matched_ridge` (`39` mean) | `0.90595` | `0.37526` | `0.25207` | `0.73164` | `—` | `0.09796` | `0.0000` | `—` | `0.00` |

*\*`R1` `15m` `r`, `KL`, and `dead` (`0/96`) from the canonical `v6.7` `seed=0` run in `diag_v67_mz_attribution.py` (`test_nll=0.68781`, `wall=30.87s`); `R2..R5` `15m` summary metrics are from stdout of the initial `bench_v67_ablation_r0_r6.py` run before adding linear controls (cells marked `—` were not printed to stdout).*

   - **Honest verdict on `HeteroscedasticLinearBaseline`**: At large sample count (`15m`, `184k` rows), `R1` BNN (`0.68781` NLL, `0.30592` QLIKE, `0.05628` ENCE) **decisively outperforms** `R6_heteroscedastic_linear` (`0.72427` NLL, `0.31859` QLIKE, `0.12094` ENCE), even though `R6` improves strongly over homoscedastic Ridge (`0.74635`). At small sample count (`549m`, `5,007` rows), a simple log-linear heteroscedastic control (`0.89956` NLL, `0.06128` ENCE, `MZ=0.5264`, `0.12 s`) **matches the BNN (`0.89854` NLL) within `0.0010` nats while beating the BNN on ENCE (`0.06128` vs `0.07437`) and MZ slope (`0.5264` vs `0.2078`)**. `R1` (`ngvi_corrected`) remains superior to `R2`/`R3`/`R5` on `15m` NLL, QLIKE, MZ, and ENCE, keeping `ngvi_corrected` as the canonical default.

5. **Causal cross-asset ETH spillover & order flow (`v6.6`, `build_market_exogenous_series`)**:
   - Adding 10 strictly backward-causal ETH features (multi-horizon RV, log returns, rolling `15m`/`60m` taker-buy imbalance, log trade intensity; verified `0.0` future-mutation delta) lowers BTC `15m` test NLL from `0.68991` to **`0.68477` (`-0.00515`)**, `raw_qlike` `0.30969 -> 0.30664`, RMV ENCE `0.06490 -> 0.06278`, and raises `mz_slope` `0.1531 -> 0.1768`.
   - On small-N `549m` (`5,007` rows), the 10 extra static dimensions degrade OOS generalization (`0.89886 -> 0.90304` NLL, `0.24729 -> 0.24996` QLIKE).

6. **`WSP-2` connectivity & initialization ablation (`15m` BTC, `v6.6`, `backend="auto"`)**:
   - Because `0/96` dead hidden neurons reflects `WSP-2` structural initialization as well as `MuonNGVI` precision guards, we ablated `WSP-2`'s forced outgoing-connectivity floors (`missing_cols` / `bad_cols`) and compared against `init_method="random"` on identical splits (`184,334 / 39,531 / 39,531`):
     - `wsp2_baseline`: `val_nll=0.81795`, **`test_nll=0.69363`**, `r=0.83576`, `ENCE=0.07762`, `mz_slope=0.17053`, `dead=0/96`, `12.98 s`.
     - `wsp2_no_forced_connectivity`: `val_nll=0.81796`, `test_nll=0.69370` (`+0.00007`), `r=0.83574`, `ENCE=0.07776`, `mz_slope=0.16933`, `dead=0/96`, `13.62 s`.
     - `random_init` (`MuonNGVI` + `hybrid_predictive_crps`, no `WSP-2`): `val_nll=0.81057`, `test_nll=0.69480` (`+0.00117`), `r=0.83476`, `ENCE=0.08650`, `mz_slope=0.13507`, `dead=6/96`, `11.54 s`.
   - Forced outgoing-connectivity floors are nearly neutral, while full `WSP-2` improves OOS NLL, ENCE, and MZ slope over random initialization despite higher validation NLL.

7. **Scaling, latency, and streaming Host RSS (`v6.6`)**:
   - Larger MLPs (`(128, 64)` `0.6951`, `(256, 128)` `0.6982`, `(128, 64, 32)` `0.6913`) and longer windows (`W=360` `0.6926`) do not beat compact `(64, 32)` with `W=61`; `W=180` reaches `0.68853` at 2 epochs post RV-curve fix (`5,284 MiB` RSS vs `3,877 MiB` for `W=61`).
   - Streaming `<= 16,384`-row normalization (`WSP-2` + ZCA + MLX precompute, `0.00e+00` parameter delta vs eager at `n=17,000`) cuts fresh-process Host RSS by `40.8%` on `W=61` (`6,546 -> 3,877.2 MiB`) and `58.5%` on `W=180` (`12,727 -> 5,284.3 MiB`).
   - Live `B=1` paired inference in `NativePfpEngine` reaches **`0.0438 ms`** median (`p95 = 0.0508 ms`, `11.96x` faster than PyTorch CPU `0.5234 ms`, `<= 6.29e-7` diff) and passes `clang -fsanitize=address,undefined` across all 8 configs.

## Reporting Standard

All evaluations run prospectively on chronological splits and report Gaussian NLL, CRPS, QLIKE, Mincer–Zarnowitz slope, RMV ENCE, dispersion ratio, split-conformal coverage (`50%`, `80%`, `95%`), PIT diagnostics, Pearson/Spearman correlation, and fee-adjusted abstention/turnover metrics.
