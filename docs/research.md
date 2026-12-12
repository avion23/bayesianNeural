# Research Record

This document records the current empirical behavior and known limits of `bayesian-neural` on `main`. Chronological Phase 0–28 runs remain in [research_log.md](research_log.md), and frozen 9h bootstrap comparisons live in [archive/leaderboard.md](archive/leaderboard.md). All models are sampling-free analytical diagonal-Gaussian BNNs (zero `nn.Dropout`, zero Monte Carlo sampling).

## Core Modeling Contract

- **Analytical moment propagation**: Factorized Gaussian layers propagate means and variances deterministically in a single forward pass using scalar Stein–Weierstrass activations and exact penultimate off-diagonal covariance (`H_pen <= 128`); intermediate hidden layers use a diagonal assumed-density approximation ([mathematics.md](mathematics.md)).
- **RV-scoped variance head**: Setting `num_rv_static_features` scopes `_vov_features` (`rv_std`, `rv_slope`, `rv_max`) strictly to the leading RV static columns across PyTorch, MLX Metal, and Native C11 instead of mixing trailing HARQ/BV or exogenous columns.
- **Chronological causality**: Scalers, ZCA whitening, conformal multipliers, and OLS/Ridge baselines fit strictly on training or validation partitions; evaluation intervals are purged and non-overlapping, and windows crossing timestamp gaps are dropped.

## Empirical Findings & Honest Limits

1. **Directional return predictability does not clear fees**:
   - In the pre-registered 5-horizon BTC `horizon_return` probe ([scripts/btc_return_signal_probe.py](../scripts/btc_return_signal_probe.py), `H in {5, 15, 60, 240, 1440}` min, 1-bar `open[t+1]` execution delay), `BNN_Return_Vol` yields negative $R^2_{\text{OOS}}$ at every horizon, Pearson `r` in `[-0.0081, +0.0054]` (`p_holm >= 0.309`), and no Holm-significant positive Kelly Sharpe (`p_holm >= 0.445`).
   - In end-to-end paired `15m` BTC Kelly evaluation over `39,531` OOS bars (`17.07 s` train time), gross (`0 bps`) long-side returns show `+1.33` annualized Sharpe (`15,664` trades, `51.26%` hit rate, `1.037` PF), turn negative under `2 bps` maker fees (`-1.31` Sharpe, `1,235` trades, `96.88%` abstention, `44.78%` hit rate), and abstain on `99.99%` of bars under `10 bps` taker fees (`4` trades). Profitability metrics are downstream diagnostics, never selection objectives.

2. **Realized-volatility forecasting separates sharply by sample size (`15m` vs `9h`)**:
   - On `15m` (`config.canonical_vol_15m.json`, `184,334` BTC train rows, `41` static features including `HARQ-BV-J`), the BNN beats `59`-feature matched OLS and Ridge across all four assets (BTC 3-seed mean NLL **`0.6889`** vs Ridge `0.7416`, `r = 0.8371` vs `0.8252`, `R^2 = +0.6967`; ETH `0.6997` vs `0.7353`; BNB `0.7277` vs `0.7625`; DOGE `-0.3193` vs `0.8431`; 4-asset pooled `TEST sumNLL = 1.7980` vs `3.0826`).
   - On `9h` (`config.canonical_vol.json`, `5,007` BTC train rows, `21` static features, `39` matched controls), BTC 3-seed mean NLL (**`0.8991`**, `R^2 = +0.5350`) beats Matched OLS/Ridge (`0.9060`, `R^2 = +0.5300`), though seed 2 missed P21 `r` by `0.0004` (`0.7321` vs `0.7325`). Across all four pooled assets at `9h`, linear Matched OLS (`3.2695`, `mean r = 0.7447`) and Ridge (`3.2725`, `0.7443`) lead the BNN (`3.3106`, `0.7404`) because `~5k` samples favor regularized linear models on ETH, BNB, and DOGE.

3. **Posterior variance, calibration, and KL divergence are healthy and guard-locked**:
   - **BTC `15m` (`main`)**: `test_nll = 0.68991`, `r = 0.83705`, QLIKE `0.30969`, RMV ENCE `0.06490`, MZ slope `0.1531`, 95% interval coverage `0.9563` (50%: `0.5756`, 80%: `0.8517`), dispersion ratio `0.8968`, epistemic variance share `5.28%` (`mean_epi = 0.01361`, `mean_ale = 0.26916`), OOD escalation **`12.52x`** at `5x` input scale and **`34.70x`** at `10x`, `0/96` dead hidden neurons, posterior `w_std` min `0.001757` / median `0.02582` / p95 `0.04935`, and KL `7,636.6 nats` across `28,476` Gaussian weights (**`0.2682 nats / Gaussian weight`**).
   - **BTC `9h` (`main`)**: `test_nll = 0.89886`, `r = 0.73258`, QLIKE `0.24729`, RMV ENCE `0.08881`, MZ slope `0.1769`, 95% coverage `0.9463` (50%: `0.5065`, 80%: `0.7944`), dispersion ratio `1.0216`, epistemic variance share `27.33%` (`mean_epi = 0.09209`, `mean_ale = 0.27192`), OOD escalation **`4.52x`** at `5x` and **`10.76x`** at `10x`, `0/96` dead hidden neurons, posterior `w_std` min `0.003574` / median `0.02584` / p95 `0.06822`, and KL `7,544.6 nats` across `27,116` Gaussian weights (**`0.2782 nats / Gaussian weight`**).
   - **Calibration nuance**: `vov_head` predicts normalized log-variance well in-distribution (`ENCE 0.0649`–`0.0888`, dispersion `0.90`–`1.02`), though heteroscedastic squared-error MZ slopes (`0.15`–`0.18`) remain conservative relative to homoscedastic ideal `1.0` and heavy-tailed 15m residuals yield low Gaussian PIT KS p-values (`< 1e-50`). An opt-in `LogVarianceCalibrator` raises `15m` MZ slope (`0.171 -> 0.279`) at a slight OOS NLL/ENCE cost (`0.6936 -> 0.6944` NLL, `0.0776 -> 0.0906` ENCE) under val-to-test shift, so it stays opt-in.

4. **Causal cross-asset ETH spillover & order flow (`build_market_exogenous_series`)**:
   - Adding 10 strictly backward-causal ETH features (multi-horizon RV, log returns, rolling `15m`/`60m` taker-buy imbalance, log trade intensity; verified `0.0` future-mutation delta) lowers BTC `15m` test NLL from `0.68991` to **`0.68477` (`-0.00515`)**, `raw_qlike` `0.30969 -> 0.30664`, RMV ENCE `0.06490 -> 0.06278`, and raises `mz_slope` `0.1531 -> 0.1768`.
   - On small-N `9h` (`5,007` rows), the 10 extra static dimensions degrade OOS generalization (`0.89886 -> 0.90304` NLL, `0.24729 -> 0.24996` QLIKE).

5. **`WSP-2` connectivity & initialization ablation (`15m` BTC, `backend="auto"`)**:
   - Because `0/96` dead hidden neurons reflects `WSP-2` structural initialization as well as `MuonNGVI` precision guards, we ablated `WSP-2`'s forced outgoing-connectivity floors (`missing_cols` / `bad_cols`) and compared against `init_method="random"` on identical splits (`184,334 / 39,531 / 39,531`):
     - `wsp2_baseline`: `val_nll=0.81795`, **`test_nll=0.69363`**, `r=0.83576`, `ENCE=0.07762`, `mz_slope=0.17053`, `dead=0/96`, `12.98 s`.
     - `wsp2_no_forced_connectivity`: `val_nll=0.81796`, `test_nll=0.69370` (`+0.00007`), `r=0.83574`, `ENCE=0.07776`, `mz_slope=0.16933`, `dead=0/96`, `13.62 s`.
     - `random_init` (`MuonNGVI` + `hybrid_predictive_crps`, no `WSP-2`): `val_nll=0.81057`, `test_nll=0.69480` (`+0.00117`), `r=0.83476`, `ENCE=0.08650`, `mz_slope=0.13507`, `dead=6/96`, `11.54 s`.
   - Forced outgoing-connectivity floors are nearly neutral, while full `WSP-2` improves OOS NLL, ENCE, and MZ slope over random initialization despite higher validation NLL.

6. **Scaling, latency, and streaming Host RSS**:
   - Larger MLPs (`(128, 64)` `0.6951`, `(256, 128)` `0.6982`, `(128, 64, 32)` `0.6913`) and longer windows (`W=360` `0.6926`) do not beat compact `(64, 32)` with `W=61`; `W=180` reaches `0.68853` at 2 epochs post RV-curve fix (`5,284 MiB` RSS vs `3,877 MiB` for `W=61`).
   - Streaming `<= 16,384`-row normalization (`WSP-2` + ZCA + MLX precompute, `0.00e+00` parameter delta vs eager at `n=17,000`) cuts fresh-process Host RSS by `40.8%` on `W=61` (`6,546 -> 3,877.2 MiB`) and `58.5%` on `W=180` (`12,727 -> 5,284.3 MiB`).
   - Live `B=1` paired inference in `NativePfpEngine` reaches **`0.0438 ms`** median (`p95 = 0.0508 ms`, `11.96x` faster than PyTorch CPU `0.5234 ms`, `<= 6.29e-7` diff) and passes `clang -fsanitize=address,undefined` across all 8 configs.

## Reporting Standard

All evaluations run prospectively on chronological splits and report Gaussian NLL, CRPS, QLIKE, Mincer–Zarnowitz slope, RMV ENCE, dispersion ratio, split-conformal coverage (`50%`, `80%`, `95%`), PIT diagnostics, Pearson/Spearman correlation, and fee-adjusted abstention/turnover metrics.
