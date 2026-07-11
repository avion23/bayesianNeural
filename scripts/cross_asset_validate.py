#!/usr/bin/env python3
"""
Cross-asset validation: test BTC CMA-optimized BNN hyperparameters on ETH, BNB, DOGE.
Walk-forward CV with the same structure as cma_optimize.py.
"""

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "True")

import sys
import json
import time
import math
import numpy as np
import torch
import polars as pl

torch.set_num_threads(1)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.training import get_default_config, validate_config
from src.training.config import return_horizon_kwargs
from src.training.core import _batch_train_step, evaluate_model, score_metrics
from src.models import BNN
from src.preprocessing import BitcoinPreprocessor
from src.data_preparation import create_windows_from_features, evaluation_stride
from src.batch_loader import TensorBatchLoader
from src.utils import beta_schedule

# ── Config ──────────────────────────────────────────────────────────────
# Resolve paths relative to main repo (worktree may lack data/results)
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
# Main repo is the git common dir
_MAIN_REPO = os.path.abspath("/Users/avion/Documents.nosync/programming/deepLearning/delayedRewards")

N_FOLDS = 2
CHECKPOINT_PATH = os.path.join(
    _MAIN_REPO, "results/cma_optimized/cma_opt_20260625_153748/best_checkpoint.json"
)
ASSETS = {
    "ETH": os.path.join(_MAIN_REPO, "data/processed/ethusdt_training.csv"),
    "BNB": os.path.join(_MAIN_REPO, "data/processed/bnb_training.csv"),
    "DOGE": os.path.join(_MAIN_REPO, "data/processed/doge_training.csv"),
}
OUTPUT_PATH = os.path.join(_REPO_ROOT, "results/cross_asset_validation.json")


def load_checkpoint(path):
    with open(path) as f:
        data = json.load(f)
    for key in ("best_config", "best_parameters"):
        if isinstance(data.get(key), dict):
            return data[key]
    return data


class Reshape3DLoader:
    """Wraps a 2D-flattened TensorBatchLoader, reshaping back to 3D (N, W, F)."""

    def __init__(self, loader, window_size, num_features):
        self._loader = loader
        self._ws = window_size
        self._nf = num_features
        self.dataset = loader.dataset

    def __len__(self):
        return len(self._loader)

    def __iter__(self):
        for tensors in self._loader:
            x, y = tensors[0], tensors[1]
            yield x.reshape(-1, self._ws, self._nf), y


def build_fold(config, preloaded_dfs, train_start, train_end, val_start, val_end):
    """Build one walk-forward fold from temporal slices."""
    all_train_x, all_train_y = [], []
    all_val_x, all_val_y = [], []
    all_val_target_medians, all_val_target_iqrs = [], []
    asset_stats = {}

    for asset_name, df in preloaded_dfs.items():
        n = len(df)
        te = min(train_end, n)
        vs = min(val_start, n)
        ve = min(val_end, n)
        if te <= train_start or ve <= vs:
            continue

        train_df = df.slice(train_start, te - train_start)
        val_df = df.slice(vs, ve - vs)

        if len(train_df) == 0 or len(val_df) == 0:
            continue

        preprocessor = BitcoinPreprocessor(
            gamma=config["gamma"],
            horizon=config["horizon"],
            target_mode=config.get("target_mode", "forward_return"),
            target_price_col=config.get("target_price_col", "close"),
        )
        preprocessor.fit_normalization_stats(train_df, config["window_size"])

        asset_stats[asset_name] = {
            "input_stats": preprocessor.input_stats,
            "target_stats": preprocessor.target_stats,
        }

        train_x, train_y = preprocessor.preprocess_for_training(
            train_df, config["window_size"], fit_stats=False
        )
        val_x, val_y = preprocessor.preprocess_for_training(
            val_df, config["window_size"], fit_stats=False
        )

        if len(train_x) > 0:
            win_x, win_y = create_windows_from_features(
                train_x, train_y, config["window_size"], stride=8
            )
            if len(win_x) > 0:
                all_train_x.append(win_x)
                all_train_y.append(win_y)

        if len(val_x) > 0:
            win_x, win_y = create_windows_from_features(
                val_x, val_y, config["window_size"],
                stride=evaluation_stride(config["window_size"], config["horizon"])
            )
            if len(win_x) > 0:
                all_val_x.append(win_x)
                all_val_y.append(win_y)
                target_median, target_iqr = preprocessor.target_stats
                all_val_target_medians.append(
                    np.full(len(win_y), target_median, dtype=np.float32)
                )
                all_val_target_iqrs.append(
                    np.full(len(win_y), target_iqr, dtype=np.float32)
                )

    if not all_train_x or not all_val_x:
        return None

    train_x = np.concatenate(all_train_x, axis=0)
    train_y = np.concatenate(all_train_y, axis=0)
    val_x = np.concatenate(all_val_x, axis=0)
    val_y = np.concatenate(all_val_y, axis=0)
    val_target_medians = np.concatenate(all_val_target_medians, axis=0)
    val_target_iqrs = np.concatenate(all_val_target_iqrs, axis=0)

    asset_stats["_val_target_medians"] = torch.from_numpy(val_target_medians).float()
    asset_stats["_val_target_iqrs"] = torch.from_numpy(val_target_iqrs).float()

    train_N, train_W, train_F = train_x.shape
    val_N, val_W, val_F = val_x.shape
    asset_stats["_window_shape"] = (train_W, train_F)

    bs = config["batch_size"]
    train_loader = TensorBatchLoader(
        train_x.reshape(train_N, train_W * train_F).astype(np.float32),
        train_y.astype(np.float32),
        batch_size=bs,
        shuffle=True,
    )
    val_loader = TensorBatchLoader(
        val_x.reshape(val_N, val_W * val_F).astype(np.float32),
        val_y.astype(np.float32),
        batch_size=bs,
        shuffle=False,
    )

    return train_loader, val_loader, asset_stats


def build_wf_folds(config, preloaded_dfs, n_folds=N_FOLDS):
    """Build walk-forward CV folds."""
    gap = config["horizon"] + config["window_size"] + 100
    min_len = min(len(df) for df in preloaded_dfs.values())

    n_blocks = n_folds + 2
    block = max(1, min_len // n_blocks)

    folds = []
    for i in range(n_folds):
        train_end = block * (i + 1)
        val_start = train_end + gap
        val_end = min(train_end + block, min_len)
        if val_start >= val_end:
            continue
        fold = build_fold(config, preloaded_dfs, 0, train_end, val_start, val_end)
        if fold is not None:
            folds.append(fold)

    return folds


def train_on_fold(config, train_loader, val_loader, asset_stats, device):
    """Train on one fold and return metrics dict. Mirrors cma_optimize._train_on_fold."""
    model = BNN(
        window_size=config["window_size"],
        bnn_sizes=[
            config["hidden_size"],
            config["hidden_size"] // 2,
            (2 if config["likelihood"] == "gaussian" else 1),
        ],
        prior_std=config["prior_std"],
        likelihood=config["likelihood"],
        num_features=5,
        activation=config.get("activation", "leaky_relu"),
        rho_init=config.get("rho_init", -3.0),
        **return_horizon_kwargs(config),
        student_t_df=config.get("student_t_df", 3.0),
    ).to(device)

    mu_params = [p for n, p in model.named_parameters() if "mu" in n]
    rho_params = [p for n, p in model.named_parameters() if "rho" in n]
    other_params = [
        p for n, p in model.named_parameters()
        if "mu" not in n and "rho" not in n
    ]
    optimizer = torch.optim.AdamW(
        [
            {"params": mu_params, "weight_decay": 0.0},
            {"params": rho_params, "weight_decay": 0.0},
            {"params": other_params, "weight_decay": 1e-5},
        ],
        lr=config["learning_rate"],
    )

    best_fitness = -float("inf")
    best_val_metrics = None
    best_train_loss = None
    plateau_counter = 0
    last_vm = None

    ws = config["window_size"]
    nf = 5
    val_loader_3d = Reshape3DLoader(val_loader, ws, nf)
    eval_interval = config.get("eval_interval", 1)

    for epoch in range(config["epochs"]):
        model.train()

        beta_warmup_epochs = config.get("beta_warmup_epochs", 2)
        warmup_ratio = (
            beta_warmup_epochs / config["epochs"]
            if config["epochs"] > 0
            else 0.0
        )

        beta = beta_schedule(
            epoch,
            config["epochs"],
            len(train_loader.dataset),
            by="epoch",
            schedule_type=config["beta_schedule"],
            warmup_ratio=warmup_ratio,
            max_beta=config.get("max_beta", 1.0),
        )

        epoch_train_losses = []
        for x_price, target in train_loader:
            x_price = x_price.reshape(-1, ws, nf).to(device)
            target = target.to(device)
            loss_tensor = _batch_train_step(
                model,
                optimizer,
                x_price,
                target,
                len(train_loader.dataset),
                beta,
                scaler=None,
                config=config,
            )
            epoch_train_losses.append(loss_tensor)

        is_last = epoch == config["epochs"] - 1
        should_eval = (epoch % eval_interval == 0) or is_last

        if should_eval:
            val_metrics = evaluate_model(
                model, val_loader_3d, device, asset_stats, config
            )
            last_vm = val_metrics
        else:
            val_metrics = last_vm

        if val_metrics is not None:
            current_fitness = score_metrics(val_metrics, config.get("target_mode"))
            if current_fitness > best_fitness:
                best_fitness = current_fitness
                best_val_metrics = val_metrics.copy()
                best_train_loss = (
                    torch.stack(epoch_train_losses).mean().item()
                    if epoch_train_losses
                    else 0.0
                )
                plateau_counter = 0
            else:
                plateau_counter += 1

        patience = config.get("patience", 30)
        if plateau_counter >= patience and epoch >= config.get("min_epochs", 10):
            break

    final_val_metrics = best_val_metrics if best_val_metrics is not None else last_vm
    metrics = {
        "train_loss": (
            best_train_loss
            if best_train_loss is not None
            else (
                torch.stack(epoch_train_losses).mean().item()
                if epoch_train_losses
                else 0.0
            )
        ),
        "val_loss": final_val_metrics["val_loss"],
        "main_correlation": final_val_metrics["main_correlation"],
        "combined_fitness": best_fitness,
        "kl_divergence": model.kl_divergence().item(),
        "directional_accuracy": final_val_metrics.get("directional_accuracy", 0.0),
        "long_short_edge": final_val_metrics.get("long_short_edge", 0.0),
        "strategy_gross_return": final_val_metrics.get("strategy_gross_return", 0.0),
        "strategy_fee_return": final_val_metrics.get("strategy_fee_return", 0.0),
        "strategy_net_return": final_val_metrics.get("strategy_net_return", 0.0),
        "strategy_turnover": final_val_metrics.get("strategy_turnover", 0.0),
        "trade_coverage": final_val_metrics.get("trade_coverage", 0.0),
        "strategy_threshold": final_val_metrics.get("strategy_threshold", 0.0),
        "active_directional_accuracy": final_val_metrics.get(
            "active_directional_accuracy", 0.0
        ),
        "active_trade_count": final_val_metrics.get("active_trade_count", 0),
        "threshold_sweep": final_val_metrics.get("threshold_sweep", []),
        "avg_posterior_std": model.posterior_width_diagnostics(),
    }

    del model, optimizer
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif device.type == "mps" and torch.backends.mps.is_available():
        torch.mps.empty_cache()

    return metrics


def validate_asset(asset_name, asset_file, config, n_folds=N_FOLDS):
    """Run walk-forward CV for a single asset and return aggregated metrics."""
    print(f"\n{'='*60}")
    print(f"  Validating: {asset_name}")
    print(f"{'='*60}")

    # Load data
    df = pl.read_csv(asset_file)
    print(f"  Loaded {len(df)} rows from {asset_file}")
    preloaded = {asset_name: df}

    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    # Build walk-forward folds
    folds = build_wf_folds(config, preloaded, n_folds=n_folds)
    if not folds:
        print(f"  WARNING: No valid folds for {asset_name}")
        return None

    print(f"  Built {len(folds)} walk-forward folds")

    fold_metrics_list = []
    for fold_idx, (train_loader, val_loader, fold_stats) in enumerate(folds):
        print(f"\n  Fold {fold_idx + 1}/{len(folds)}...")
        t0 = time.time()
        metrics = train_on_fold(config, train_loader, val_loader, fold_stats, device)
        elapsed = time.time() - t0
        print(f"    corr={metrics['main_correlation']:.4f}  "
              f"dir_acc={metrics['directional_accuracy']:.4f}  "
              f"net_return={metrics['strategy_net_return']:.8f}  "
              f"coverage={metrics['trade_coverage']:.3f}  "
              f"({elapsed:.1f}s)")
        fold_metrics_list.append(metrics)

    # Aggregate across folds
    agg = {}
    for key in fold_metrics_list[0]:
        vals = [fm[key] for fm in fold_metrics_list]
        if isinstance(vals[0], (int, float)):
            agg[key] = float(np.mean(vals))
        else:
            agg[key] = vals[-1]  # keep last fold's sweep
    agg["fold_std"] = float(np.std([
        score_metrics(fm, config.get("target_mode")) for fm in fold_metrics_list
    ]))
    agg["n_folds"] = len(folds)

    return agg


def main():
    print("Cross-Asset Validation Script")
    print("=" * 60)

    # Load BTC CMA parameters
    btc_config = load_checkpoint(CHECKPOINT_PATH)
    print(f"\nLoaded BTC config from {CHECKPOINT_PATH}")
    print(f"  window_size: {btc_config['window_size']}")
    print(f"  hidden_size: {btc_config['hidden_size']}")
    print(f"  learning_rate: {btc_config['learning_rate']}")
    print(f"  gamma: {btc_config['gamma']}")
    print(f"  horizon: {btc_config['horizon']}")
    print(f"  prior_std: {btc_config['prior_std']}")
    print(f"  rho_init: {btc_config['rho_init']}")
    print(f"  epochs: {btc_config['epochs']}")
    print(f"  batch_size: {btc_config['batch_size']}")

    config = get_default_config()
    config.update(btc_config)
    config["likelihood"] = btc_config.get("likelihood", "gaussian")
    config["activation"] = btc_config.get("activation", "leaky_relu")
    config["target_mode"] = btc_config.get("target_mode", "forward_return")
    config = validate_config(config)

    # Also load BTC reference metrics from the checkpoint
    with open(CHECKPOINT_PATH) as f:
        checkpoint_data = json.load(f)
    btc_metrics = checkpoint_data.get("best_metrics", {})

    results = {
        "btc_reference_metrics": btc_metrics,
        "cross_asset_results": {},
        "summary": {},
    }

    # Validate each asset
    for asset_name, asset_file in ASSETS.items():
        asset_metrics = validate_asset(asset_name, asset_file, config, n_folds=N_FOLDS)
        if asset_metrics is not None:
            results["cross_asset_results"][asset_name] = asset_metrics

    # Summary comparison
    btc_corr = btc_metrics.get("main_correlation", 0.0)
    btc_dir = btc_metrics.get("directional_accuracy", 0.0)
    btc_net = btc_metrics.get("strategy_net_return", 0.0)
    btc_cov = btc_metrics.get("trade_coverage", 0.0)

    print(f"\n{'='*60}")
    print("  COMPARISON SUMMARY")
    print(f"{'='*60}")
    print(f"  {'Asset':<8} {'Corr':>8} {'DirAcc':>8} {'NetRet':>12} {'Coverage':>10}")
    print(f"  {'-'*48}")
    print(f"  {'BTC':<8} {btc_corr:>8.4f} {btc_dir:>8.4f} {btc_net:>12.8f} {btc_cov:>10.3f}")

    for asset_name, asset_metrics in results["cross_asset_results"].items():
        corr = asset_metrics.get("main_correlation", 0.0)
        dir_acc = asset_metrics.get("directional_accuracy", 0.0)
        net_ret = asset_metrics.get("strategy_net_return", 0.0)
        cov = asset_metrics.get("trade_coverage", 0.0)
        print(f"  {asset_name:<8} {corr:>8.4f} {dir_acc:>8.4f} {net_ret:>12.8f} {cov:>10.3f}")

    # Compute cross-asset average
    if results["cross_asset_results"]:
        avg_corr = np.mean([
            m.get("main_correlation", 0.0)
            for m in results["cross_asset_results"].values()
        ])
        avg_dir = np.mean([
            m.get("directional_accuracy", 0.0)
            for m in results["cross_asset_results"].values()
        ])
        avg_net = np.mean([
            m.get("strategy_net_return", 0.0)
            for m in results["cross_asset_results"].values()
        ])
        results["summary"] = {
            "btc_correlation": btc_corr,
            "btc_directional_accuracy": btc_dir,
            "btc_net_return": btc_net,
            "btc_trade_coverage": btc_cov,
            "cross_asset_avg_correlation": float(avg_corr),
            "cross_asset_avg_directional_accuracy": float(avg_dir),
            "cross_asset_avg_net_return": float(avg_net),
            "correlation_generalization_gap": float(btc_corr - avg_corr),
            "directional_generalization_gap": float(btc_dir - avg_dir),
            "return_generalization_gap": float(btc_net - avg_net),
        }
        print(f"  {'-'*48}")
        print(f"  {'AVG':<8} {avg_corr:>8.4f} {avg_dir:>8.4f} {avg_net:>12.8f}")
        print(f"\n  Generalization gap (BTC - cross-asset avg):")
        print(f"    Correlation:     {results['summary']['correlation_generalization_gap']:+.4f}")
        print(f"    Dir. accuracy:   {results['summary']['directional_generalization_gap']:+.4f}")
        print(f"    Net return:      {results['summary']['return_generalization_gap']:+.8f}")

    # Save results
    os.makedirs(os.path.dirname(OUTPUT_PATH) or ".", exist_ok=True)
    with open(OUTPUT_PATH, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
