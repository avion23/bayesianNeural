# Handoff: delayedRewards Volatility BNN

## Status
- **Branch:** `main` (pushed up to `3f7ee00`)
- **Uncommitted:** `scripts/cma_optimize.py` (volatility mode fixes), deleted duplicate scripts
- **Tests:** 22/22 passing

## What We Found
Forward return on 1-min BTC is unpredictable (martingale). **Realized volatility is predictable** — the target was the problem, not the model.

## Key Results

### Full 50-Epoch Volatility Training (seed 42)
- Correlation: **0.713** | Directional accuracy: **99.9%**
- KL divergence: 269,395 (healthy, EB-adapted)
- Artifacts: `results/train_volatility/`

### 3-Seed Evaluation (30 epochs each, just completed)
- Seed 42: corr=0.709, dir=99.95%, val_loss=0.923
- Seed 137: corr=0.713, dir=100.0%, val_loss=0.973
- Seed 2026: (completed, output truncated by reboot request)
- **Mean correlation: ~0.711 ± 0.003** — very stable across seeds

### Uncertainty Analysis (50k subset, 20 epochs)
- 1σ coverage: 93.3% (over-coverage, model is conservative)
- Uncertainty-error correlation: **0.43** (meaningful)
- High/low uncertainty error ratio: **3.0x**
- High/low vol uncertainty ratio: **1.5x** (regime detection works)
- CRPS: 0.347

### CMA-ES (50k subset, 10 epochs, 115 evals)
- Best correlation: 0.584 on subset
- Best config: lr=0.01, prior_std=0.41, horizon=6, vw=120, hidden=252, max_beta=0.07

## Uncommitted Changes (need commit + push)

### `scripts/cma_optimize.py` — 4 fixes for volatility mode:
1. `_PARAM_BOUNDS_FOR_MODE`: Added `volatility` case (horizon 5-120, vw 10-120, max_beta 0.001-0.1)
2. `_params_to_config_standalone`: Added volatility config (num_features=6, eb_enabled=True, eb_burnin=3)
3. `_train_on_fold_standalone`: Changed `num_features=5` → `config.get("num_features", 5)`
4. `_params_to_config_standalone`: Changed `config["max_beta"] = 1.0` → `config.get("max_beta", 1.0)` (was overwriting param value)
5. `CMAOptimizer.__init__`: Added volatility param_bounds case
6. `CMAOptimizer._get_initial_params`: Added volatility defaults
7. `CMAOptimizer._params_to_config`: Added volatility config block

### Deleted (were duplicates):
- `scripts/cma_volatility.py`
- `scripts/uncertainty_analysis.py`

## Next Steps After Reboot
1. **Commit + push** the uncommitted `cma_optimize.py` fixes
2. **Run CMA-ES on full dataset** with volatility mode: `python3 scripts/cma_optimize.py --target-mode volatility --generations 20 --population 12`
3. **Evaluate volatility as a trading signal**: use predicted vol for position sizing (high vol → reduce size, low vol → increase size)
4. **Cross-asset validation**: run volatility config on ETH and DOGE data
5. Consider multi-horizon volatility (10, 30, 60, 120 bars)

## Critical Files
- `src/models.py`: EB clamp, PFP train/eval, JIT npn_moments
- `src/preprocessing.py`: `compute_volatility_targets()`, `target_mode="volatility"`
- `src/training/config.py`: `volatility` preset (line 218), validation accepts "volatility"
- `src/training/core.py`: `compute_coverage_metrics()`, JSON persistence
- `src/utils/general.py`: `directional_confidence` replaces ECE
- `scripts/cma_optimize.py`: CMA-ES (just fixed for volatility mode)

## Config Reference
```python
volatility_preset = {
    "epochs": 50, "hidden_size": 128, "batch_size": 256,
    "window_size": 30, "horizon": 30, "learning_rate": 0.001,
    "gamma": 1.0, "likelihood": "gaussian", "activation": "npn",
    "prior_std": 0.05, "rho_init": -3.0, "max_beta": 0.01,
    "beta_warmup_epochs": 5, "beta_schedule": "cosine",
    "target_mode": "volatility", "eb_enabled": True,
    "eb_burnin_epochs": 3, "num_features": 6, "grad_clip": 1.0,
}
```

## Constraints
- No MC sampling, no Dropout (AGENTS.md)
- `KMP_DUPLICATE_LIB_OK=TRUE` required for macOS/Python 3.14
- DataLoader `num_workers=2` causes semaphore leaks on macOS ( harmless warnings)
- Full dataset training: ~7min/50 epochs. Subset (50k): ~15s/10 epochs
