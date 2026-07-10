# Unified BNN migration audit

## Blocking findings

1. The two `BNN` names do not implement the same statistical model. The delayedRewards model is horizon-specific normalized-target Gaussian regression (`src/models.py:335-392`). It returns `mean`, normalized-target `epistemic_var`, `aleatoric_var`, and calibrated `total_var`; it has no strike, expiry, conditional-return Student-t distribution, `P(up)`, or `P(down)`. The canonical conditional model uses per-five-minute `mu` and `sigma`, a learned `nu > 2`, `log(S/K)`, and `tte_minutes` (`crypto-updown-predictor/bnn/models/layers.py:445-470,497-581,641-667`). A class rename or state-dict copy cannot make these equivalent.
2. crypto-updown-predictor contains two distinct probability models that must not be conflated:
   - `BNNSigmaBase` derives direction from the Student-t conditional return distribution. This is the coherent target for a unified return/direction model.
   - `BNNDirectPricer` is a separate Bernoulli network. It uses deterministic Gauss-Hermite quadrature over a logistic-normal output and constructs `p_down = 1 - p_up` (`bnn/models/layers.py:1066-1109`). It is a valid direct baseline/export, but its probability is not derived from the Student-t return density.
3. The delayedRewards direction and reversal modes are not probability-equivalent. They regress a binary target with a Gaussian output and threshold the location at 0.5 (`src/training/core.py:103-225`). Their mean must not be relabeled as `P(up)`.
4. Checkpoints and exports are incompatible. delayedRewards checkpoints store `config`, `asset_stats`, and `model_state_dict` for a windowed regression model (`src/training/core.py:635-647`); the CLI also writes a differently located bundled file named `model.pth` (`cli.py:102-112`). Canonical direct V6 stores train mean/std and Bayesian layer moments in a validated binary and expects features plus log-moneyness and log-TTE (`bnn/inference/direct_loader.py:16-99`). Canonical sigma V5 is another wire contract. No current converter exists.
5. CMA state and fitness are not portable. delayedRewards tunes window/horizon/target regression and selects by correlation/post-fee return plus coverage (`scripts/cma_optimize.py:517-715,801-886`). Canonical sigma CMA tunes a Student-t RV/directional objective and canonical direct CMA uses Brier-based market folds (`crypto-updown-predictor/scripts/cma_optimize.py:426-504`, `scripts/cma_direct.py:201-268`). Resume pickle, normalized parameter vector, checkpoint JSON, and best-fitness values are all model-specific.
6. `BNNInference.predict_with_uncertainty(..., n_samples=100)` and `sample_predictions(..., n_samples=...)` retain sampling-shaped APIs even though execution is one PFP call (`src/inference.py:132-148`, `src/utils/general.py:70-83`). There is no MC today, but migration must delete or explicitly deprecate these ignored arguments so a consumer cannot infer repeated sampling semantics.
7. Normalization is not equivalent. delayedRewards uses train-fitted robust median/IQR for six return features and target normalization, with a backward-compatible z-score view in `asset_stats` (`src/data_preparation.py:48-285`). Canonical market features use their own feature vector and train mean/std; log-moneyness and time are separate inputs. Statistics must be regenerated from the canonical train partition, not algebraically reused.
8. The raw-data interfaces are only partially aligned. The primary Parquet is a single Binance `BTC_USDT` 1m stream with string timestamps and an informational future-derived `reward`. Both repositories can now read Parquet, select a single stream, sort timestamps, and ignore `reward`, but their CLI help still calls inputs CSV/kline paths. The 6,053,626-row CSV contains multiple streams and must never be passed without exchange/symbol selection. Timestamp timezone and bar-open/bar-close meaning remain unproven.
9. The canonical mathematical core is more complete than its current sigma CMA orchestration. Every `BNNSigmaBase` construction in `crypto-updown-predictor/scripts/cma_optimize.py:168-174,1070-1076,1280-1286` leaves `predict_mu=False`, including the `--loss bce` path. That path can tune a zero-location, volatility/moneyness probability, but it cannot validate learned conditional location. Treat the canonical layer/pricer/loss equations as the specification; do not treat the current sigma CMA result as an end-to-end location-model golden result until its constructor and market loss mode expose `predict_mu=True`.

## Interface map

| Concern | Canonical conditional model | delayedRewards current model | Migration consequence |
|---|---|---|---|
| Model | `BNNSigmaBase` | `src.models.BNN` | Replace model-level API; retain only verified layer primitives |
| Inputs | normalized market feature vector, `log_moneyness=log(S/K)`, `tte_minutes` | `[B, window_size, 6]` normalized return windows | Add canonical feature/market dataset adapter before model migration |
| Location | `mu`, log return per 5 minutes | normalized target mean for configured horizon | Cannot copy units; retrain and validate horizon scaling |
| Scale | `sigma`, conditional return standard deviation per 5 minutes | Gaussian target aleatoric variance | Replace head and likelihood |
| Tail | learned Student-t `nu > 2` | Gaussian only | Add `nu` state, gradients, limits, checkpoint schema |
| Probability | Student-t CDF of `log(S/K) + (T/5)mu` | absent | Introduce explicit `p_up`; construct `p_down` only as `1-p_up` |
| Epistemic | diagonal PFP moments, with documented ADF approximation | diagonal PFP moments, same broad approximation | Layer equations can be parity-tested, but network outputs differ |
| Aleatoric | Student-t scale in log-RV likelihood; conditional return sigma used by pricer | Gaussian observation variance of normalized target | Do not map names without unit conversion and distribution tests |
| Calibration | PIT/coverage on declared Student-t approximation | scalar post-hoc total-std multiplier | Do not carry delayed calibration scalar into canonical model |
| Objective | density, directional, or coherent weighted joint loss | Gaussian moment NLL plus trading score; binary modes are regression | Port canonical loss dispatch and validation metric together |
| KL/EB | dataset-mean likelihood plus `beta*KL/N`; per-layer type-II MAP EB | same broad scheme | Verify numeric parity after copying layer state; do not assume it |
| Export | sigma V5 and direct V6 validated binary formats | PyTorch state/bundle; TorchScript stub | Choose one versioned canonical schema and round-trip it |

The Bayesian linear marginal formula, NPN scalar moments, Gaussian KL, and EB buffers are structurally similar in both `VariationalLayer` implementations (`crypto-updown-predictor/bnn/models/layers.py:142-398`; `src/models.py:68-268`). This is the only plausible reusable seam. It still requires tensor-by-tensor parity tests because initialization, live KL cache behavior, state loading, dtype/device handling, and numerical floors are part of the contract.

## Consumers requiring migration

### Core training and evaluation

- `src/models.py`: remove the duplicate model contract or turn it into a narrow compatibility adapter around the canonical implementation.
- `src/training/core.py`: `_batch_train_step`, `evaluate_model`, calibration, coverage, `score_metrics`, `run_training`, early stopping, diagnostics, and checkpoint writing all consume delayed output keys and normalized targets.
- `src/training/config.py`: target modes, likelihood, architecture dimensions, loss weights, `nu`, strike/TTE conventions, and checkpoint schema validation.
- `src/data_preparation.py`, `src/preprocessing.py`, `src/market_data.py`, `src/features.py`: canonical features, future-return/RV targets, strike/TTE expansion, grouped chronological split, purge, gap masks, and train-only normalizer.
- `src/batch_loader.py`: batch tuples must carry features, RV/return target, `log_moneyness`, TTE, binary outcome, and raw observation identity.
- `src/utils/general.py`, `src/utils/kl.py`: output metric/denormalization semantics and deprecated sampling-shaped API.

### CMA and command interfaces

- `scripts/cma_optimize.py`: parameter bounds, parameter-vector schema, fold payloads, trainer construction, objective/coverage metrics, held-out baselines, checkpoint JSON, resume-state version, and final export.
- `cli.py`: train/optimize options, exchange/symbol selection for all commands, model family, loss mode, strike/TTE grid, checkpoint path, and output report fields.
- `scripts/viz_cma_convergence.py`: result schema and metric labels.

CMA state must gain an explicit schema/model version and reject delayedRewards pickle/JSON states rather than attempting partial loading.

### Inference, checkpoint, export, and backtest

- `src/inference.py`: replace raw-price/window inference and ignored `n_samples` with one deterministic call accepting canonical features, `log_moneyness`, and TTE; expose probability complement and declared uncertainty units.
- `scripts/viz_tracking.py`: checkpoint reconstruction, preprocessing, output keys, target units, and plots currently assume delayed reward regression.
- `scripts/backtest_pnl.py`: constructs the old BNN directly and trades the sign of a denormalized regression target.
- `scripts/heldout_test.py`: old `sample_predictions` API, old target stats, and old output keys.
- `scripts/eval_pfp_npn_eb.py`, `scripts/eval_comparison.py`, `scripts/eval_microstructure.py`: instantiate old models and consume `mean/total_var`.
- `scripts/cross_asset_validate.py`, `scripts/diagnose_posterior_collapse.py`: instantiate/train old BNN layers and evaluate old metrics.
- `scripts/diagnose_signal.py`: builds an old one-step BNN directly.
- Add a canonical binary exporter/loader round trip; delayedRewards currently has no equivalent to `export_direct_weights`/`validate_direct_binary` or sigma V5 validation.

### Experiment entry points

- `scripts/ablation_study.py`, `scripts/quick_reversal_test.py`, and `scripts/run_mean_reversion_experiments.py` call `run_training` and interpret delayed target modes.
- `src/__init__.py`, `src/training/__init__.py`, and `src/utils/__init__.py` publicly re-export the old names.
- Tests in `tests/test_npn_pfp.py`, `tests/test_data_preparation.py`, and `tests/test_cma_audit.py` lock the current interfaces and need migration plus backward-compatibility cases where intentionally supported.

Pure data/signal scripts that do not import the BNN can remain, but their split and source-selection semantics should be shared rather than independently reimplemented.

## Adversarial equivalence gates

A port is not equivalent until all gates below pass on CPU float64 reference tests and CPU float32 production tests. Accelerator parity is additional, not a substitute.

1. **Source identity:** same exchange, symbol, timeframe, timestamp convention, sorted unique bars, gap mask, and OHLCV values. Assert `reward` is absent from feature tensors.
2. **Sample identity:** same raw observation index for features, spot, strike, expiry, future-return endpoint, and RV endpoint. Strike-expanded siblings stay in one partition.
3. **Feature parity:** golden feature names/order, causal lookbacks, normalization statistics fitted only on the same training timestamps, and exact log-moneyness sign.
4. **Target units:** verify per-five-minute `mu`, per-five-minute return standard deviation `sigma`, realized-return/RV targets, TTE minutes/years conversion, and Student-t scale versus standard deviation.
5. **Layer parity:** copy `weight_mu/rho`, `bias_mu/rho`, prior buffers, EB hyperparameters, and floors; compare deterministic forward, probabilistic mean/variance, KL, likelihood-only gradients, KL gradients, and EB update.
6. **Network PFP parity:** compare every hidden mean/variance and output slot, including large/small variance and extreme rho. Confirm one forward call and no dropout.
7. **Distribution parity:** ATM zero-location probability 0.5; location/scale/horizon monotonicity; `nu -> infinity`; `nu -> 2+`; epistemic `-> 0`; large epistemic variance; finite gradients for `mu`, `sigma`, `nu`, weight means, and rho.
8. **Probability contract:** `p_up` finite and in range; `p_down` is constructed from the exact returned `p_up` as `1-p_up`; reported probability variance/std is nonnegative and uses one declared approximation.
9. **Objective parity:** identical density, directional, joint, KL, warmup, EB timing, loss weights, sample weights, and validation objective on a fixed batch. Directional loss must update location and rho; scale loss must update scale and rho.
10. **Training parity:** identical seed, initial state, batches, epoch count, optimizer/scheduler state, best epoch, restored state, and diagnostics. Compare trajectories with specified tolerances rather than final metric only.
11. **Checkpoint parity:** versioned bundle round trip restores preprocessing, model state, `nu`, priors, calibration, and output units. Old delayed checkpoints fail clearly or pass through an explicit legacy loader.
12. **Export parity:** PyTorch versus exported loader for `p_up`, exact complement, probability std, conditional location/scale/std, and epistemic/aleatoric fields; reject truncation, nonfinite values, invalid dimensions, and zero normalizer scale.
13. **CMA parity:** same decoded candidate, folds, seeds, training budget, threshold selected only inside validation, rejected nonfinite candidate, fitness, checkpoint, resume trajectory, and held-out test untouched until final selection.
14. **Real-data parity:** paired predictions on the same walk-forward samples, block-bootstrap CIs for metric differences, probability reliability buckets with counts/intervals, PIT/coverage, and baseline comparisons. Numerical equivalence does not establish predictive value.

Tolerances should initially be `rtol=1e-10, atol=1e-12` for float64 algebra, `rtol=2e-5, atol=2e-6` for CPU float32 PFP/export, and explicitly measured for MPS/CUDA. Never loosen a tolerance solely to make a failing port pass.

## Validation commands

### Current pre-migration evidence

```bash
cd /Users/avion/Documents.nosync/programming/deepLearning/crypto-updown-predictor
/opt/homebrew/bin/python3.12 -m pytest -q \
  tests/test_closed_form_math.py tests/test_pfp.py \
  tests/test_marginalized_p_up.py tests/test_training_correctness.py \
  tests/test_export_weights.py
# observed: 73 passed

cd /Users/avion/Documents.nosync/programming/deepLearning/delayedRewards/.worktrees/validate-unified
/opt/homebrew/bin/python3.12 -m pytest -q
# observed: 52 passed

/opt/homebrew/bin/python3.12 scripts/audit_btc_data.py \
  --primary /Users/avion/Documents.nosync/programming/deepLearning/delayedRewards/data/processed/btc_training.parquet \
  --compare /Users/avion/Documents.nosync/programming/deepLearning/delayedRewards/data/processed/btc_training.csv \
  --exchange binance --symbol BTC_USDT --rows 50000 --horizon 15 \
  --output /tmp/unified_btc_data_audit.json
```

### Required parity harness after migration

The migration should add `tests/test_canonical_parity.py` and a versioned export CLI. The exact acceptance commands should be:

```bash
cd /Users/avion/Documents.nosync/programming/deepLearning/delayedRewards/.worktrees/validate-unified
/opt/homebrew/bin/python3.12 -m pytest -q \
  tests/test_canonical_parity.py tests/test_npn_pfp.py \
  tests/test_data_preparation.py tests/test_cma_audit.py

/opt/homebrew/bin/python3.12 -m pytest -q

/opt/homebrew/bin/python3.12 scripts/validate_export_parity.py \
  --checkpoint /tmp/unified_bnn/checkpoint.pt \
  --export /tmp/unified_bnn/model.bin --device cpu \
  --seed 2304 --samples 1024
```

The parity test must import the canonical repository by an isolated module name or use subprocess-produced `.npz` golden tensors. It must not duplicate formulas in both sides of the assertion.

### Bounded real-data comparison after parity

First materialize an explicit recent single-market source with no `reward` column:

```bash
/opt/homebrew/bin/python3.12 - <<'PY'
import polars as pl
src = "/Users/avion/Documents.nosync/programming/deepLearning/delayedRewards/data/processed/btc_training.parquet"
out = "/tmp/btc_binance_usdt_recent_50000.parquet"
(pl.read_parquet(src)
 .filter((pl.col("exchange") == "binance") & (pl.col("symbol") == "BTC_USDT"))
 .sort("timestamp").tail(50000)
 .select("timestamp", "open", "high", "low", "close", "volume",
         "exchange", "symbol", "timeframe")
 .write_parquet(out))
print(out)
PY
```

The only currently bounded canonical sigma command is a density-only config
smoke test. It deliberately does **not** validate learned conditional location,
because `evaluate_config` currently constructs `BNNSigmaBase` with
`predict_mu=False`:

```bash
cd /Users/avion/Documents.nosync/programming/deepLearning/crypto-updown-predictor
/opt/homebrew/bin/python3.12 scripts/cma_optimize.py \
  --csv /tmp/btc_binance_usdt_recent_50000.parquet \
  --evaluate-config configs/btc_default.json \
  --eval-epochs 2 --eval-patience 2 \
  --batch-size 512 --device cpu --seed 2304 \
  --output-dir /tmp/canonical_sigma_smoke
```

After the canonical constructor is corrected, run CMA in both repositories with
the same model family, source, folds, candidate budget, seed, and untouched
held-out fraction. The migration must provide these explicit options; do not
silently translate the old target-mode CMA:

```bash
cd /Users/avion/Documents.nosync/programming/deepLearning/crypto-updown-predictor
/opt/homebrew/bin/python3.12 scripts/cma_optimize.py \
  --csv /tmp/btc_binance_usdt_recent_50000.parquet \
  --predict-mu --loss dvi_student_t --loss-mode combined \
  --generations 1 --population 4 --max-evals 4 \
  --n-folds 2 --candidate-epochs 2 --batch-size 512 \
  --held-out-frac 0.10 --seed 2304 --device cpu \
  --output-dir /tmp/canonical_sigma_cma

cd /Users/avion/Documents.nosync/programming/deepLearning/delayedRewards/.worktrees/validate-unified
/opt/homebrew/bin/python3.12 cli.py optimize \
  --assets /tmp/btc_binance_usdt_recent_50000.parquet \
  --model-family conditional-student-t --loss dvi_student_t \
  --generations 1 --population 4 --max-evals 4 \
  --n-folds 2 --candidate-epochs 2 --batch-size 512 \
  --held-out-frac 0.10 --exchange binance --symbol BTC_USDT \
  --seed 2304 --device cpu --output-dir /tmp/migrated_sigma_smoke

/opt/homebrew/bin/python3.12 scripts/compare_canonical_runs.py \
  --reference /tmp/canonical_sigma_cma \
  --candidate /tmp/migrated_sigma_smoke \
  --block-minutes 1440 --seed 2304 \
  --output /tmp/unified_parity_report.json
```

Run the corrected canonical reference with the same values using
`crypto-updown-predictor/scripts/cma_optimize.py` and add a candidate-epoch
option there as well; its current `--eval-epochs` applies only to
`--evaluate-config` and must not be misreported as a CMA budget.

`--model-family`, `--loss`, `--max-evals`, `--batch-size`, `--device`,
`validate_export_parity.py`, and `compare_canonical_runs.py` are required
migration deliverables, not currently available delayedRewards options. A
bounded full conditional-location reference command is genuinely blocked by
the canonical constructor issue above. Until it is fixed and all gates pass,
no cross-repository equivalence or performance claim is valid.

## Recommendation

Use the canonical `BNNSigmaBase` conditional Student-t model as the unified primary model because it can produce return density, analytically derived direction probability, and declared uncertainty from one distribution. Keep `BNNDirectPricer` only as a separately labeled Bernoulli baseline/export. Do not wrap the delayedRewards regression BNN and call it equivalent. Port the data/sample contract and loss/evaluation contract first, reuse layer primitives only after numerical parity, retrain from canonical train-only statistics, and version every checkpoint/CMA/export schema.
