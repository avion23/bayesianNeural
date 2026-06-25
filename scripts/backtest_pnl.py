#!/usr/bin/env python3
"""Backtest script: train BNN with CMA-optimized hyperparams, run PnL analysis."""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "True"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import sys
import json
import time
import numpy as np
import torch
import polars as pl

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

torch.set_num_threads(1)
torch.set_float32_matmul_precision("high")

from src.models import BNN
from src.preprocessing import BitcoinPreprocessor
from src.data_preparation import create_windows_from_features
from src.training.core import _batch_train_step, evaluate_model
from src.training.config import get_default_config, validate_config
from src.utils import beta_schedule, compute_metrics
from torch.utils.data import DataLoader, TensorDataset


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #

CHECKPOINT_PATH = "results/cma_optimized/cma_opt_20260625_153748/best_checkpoint.json"
DATA_PATH = "data/processed/btc_training.parquet"
RESULTS_DIR = "results"
TEST_FRACTION = 0.20
SEED = 42

# Task thresholds (for forward_return) + practical thresholds for delayed_reward
THRESHOLDS = [0.0, 0.005, 0.01, 0.02, 0.03, 0.05]
# Additional thresholds that match the delayed_reward output scale
THRESHOLDS_PRACTICAL = [0.0, 0.000036, 0.00009, 0.00018, 0.00027, 0.00036]
FEE_BPS_LIST = [1, 2, 4, 10]

# Training overrides (CMA used 5 epochs for fast eval; train properly here)
TRAIN_EPOCHS = 100
TRAIN_PATIENCE = 20
TRAIN_MIN_EPOCHS = 10


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def load_checkpoint(path):
    with open(path) as f:
        ckpt = json.load(f)
    return ckpt["best_config"]


def build_config(ckpt_config):
    """Merge checkpoint hyperparams into a full training config."""
    config = get_default_config()
    # Copy CMA-optimized architecture/optimization params
    for key in [
        "window_size", "hidden_size", "learning_rate", "gamma", "horizon",
        "prior_std", "rho_init", "likelihood", "activation",
    ]:
        if key in ckpt_config:
            config[key] = ckpt_config[key]
    # Override for proper training
    config["epochs"] = TRAIN_EPOCHS
    config["patience"] = TRAIN_PATIENCE
    config["min_epochs"] = TRAIN_MIN_EPOCHS
    config["batch_size"] = ckpt_config.get("batch_size", 512)
    config["beta_warmup_epochs"] = ckpt_config.get("beta_warmup_epochs", 10)
    config["max_beta"] = ckpt_config.get("max_beta", 1.0)
    config["beta_schedule"] = ckpt_config.get("beta_schedule", "cosine")
    config["target_mode"] = ckpt_config.get("target_mode", "delayed_reward")
    config["target_price_col"] = ckpt_config.get("target_price_col", "close")
    config["num_features"] = ckpt_config.get("num_features", 5)
    config["eval_interval"] = 1
    config["n_eval_samples"] = 5
    return validate_config(config)


def prepare_data(config):
    """Load parquet, split train/test, preprocess, return tensors + stats."""
    df = pl.read_parquet(DATA_PATH)
    print(f"Loaded {len(df)} rows from {DATA_PATH}")

    split_point = int(len(df) * (1 - TEST_FRACTION))
    gap = config["horizon"] + config["window_size"] + 100
    train_df = df[: split_point - gap]
    test_df = df[split_point:]
    print(f"Train: {len(train_df)} rows, Test: {len(test_df)} rows")

    preprocessor = BitcoinPreprocessor(
        gamma=config["gamma"],
        horizon=config["horizon"],
        target_mode=config.get("target_mode", "delayed_reward"),
        target_price_col=config.get("target_price_col", "close"),
    )
    preprocessor.fit_normalization_stats(train_df, config["window_size"])

    train_x, train_y = preprocessor.preprocess_for_training(
        train_df, config["window_size"], fit_stats=False
    )
    test_x, test_y = preprocessor.preprocess_for_training(
        test_df, config["window_size"], fit_stats=False
    )

    train_win_x, train_win_y = create_windows_from_features(
        train_x, train_y, config["window_size"], stride=8
    )
    test_win_x, test_win_y = create_windows_from_features(
        test_x, test_y, config["window_size"], stride=config["window_size"]
    )

    print(f"Train windows: {len(train_win_x)}, Test windows: {len(test_win_x)}")

    # Z-score normalization from train stats
    feat_mean = train_win_x.reshape(-1, train_win_x.shape[-1]).mean(axis=0)
    feat_std = train_win_x.reshape(-1, train_win_x.shape[-1]).std(axis=0)
    train_win_x = ((train_win_x - feat_mean) / (feat_std + 1e-8)).astype(np.float32)
    test_win_x = ((test_win_x - feat_mean) / (feat_std + 1e-8)).astype(np.float32)

    target_median, target_iqr = preprocessor.target_stats
    target_medians = np.full(len(test_win_y), target_median, dtype=np.float32)
    target_iqrs = np.full(len(test_win_y), target_iqr, dtype=np.float32)

    asset_stats = {
        "_val_target_medians": torch.from_numpy(target_medians).float(),
        "_val_target_iqrs": torch.from_numpy(target_iqrs).float(),
        "input_stats": preprocessor.input_stats,
        "target_stats": preprocessor.target_stats,
    }

    train_t = (
        torch.from_numpy(train_win_x).float(),
        torch.from_numpy(train_win_y).float(),
    )
    test_t = (
        torch.from_numpy(test_win_x).float(),
        torch.from_numpy(test_win_y).float(),
    )

    return train_t, test_t, asset_stats, preprocessor


def train_model(config, train_t, test_t, asset_stats, device):
    """Train BNN and return trained model + val metrics."""
    train_ds = TensorDataset(*train_t)
    test_ds = TensorDataset(*test_t)
    train_loader = DataLoader(train_ds, batch_size=config["batch_size"], shuffle=True, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=config["batch_size"], shuffle=False, num_workers=0)

    model = BNN(
        window_size=config["window_size"],
        bnn_sizes=[config["hidden_size"], config["hidden_size"] // 2, 2],
        prior_std=config["prior_std"],
        likelihood=config["likelihood"],
        num_features=config["num_features"],
        activation=config.get("activation", "leaky_relu"),
        rho_init=config.get("rho_init", -3.0),
    ).to(device)

    mu_params = [p for n, p in model.named_parameters() if "mu" in n]
    rho_params = [p for n, p in model.named_parameters() if "rho" in n]
    other_params = [p for n, p in model.named_parameters() if "mu" not in n and "rho" not in n]
    optimizer = torch.optim.AdamW([
        {"params": mu_params, "weight_decay": 0.0},
        {"params": rho_params, "weight_decay": 0.0},
        {"params": other_params, "weight_decay": 1e-5},
    ], lr=config["learning_rate"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.8, patience=10)

    best_fitness = -float("inf")
    best_model_state = None
    best_val_metrics = None
    plateau_counter = 0
    start_time = time.time()

    for epoch in range(config["epochs"]):
        model.train()
        beta_warmup = config.get("beta_warmup_epochs", 10)
        warmup_ratio = beta_warmup / config["epochs"] if config["epochs"] > 0 else 0.0
        beta = beta_schedule(
            epoch, config["epochs"], len(train_loader.dataset),
            by="epoch", schedule_type=config["beta_schedule"],
            warmup_ratio=warmup_ratio, max_beta=config.get("max_beta", 1.0),
        )

        epoch_losses = []
        for x_price, target in train_loader:
            x_price, target = x_price.to(device), target.to(device)
            loss_t = _batch_train_step(model, optimizer, x_price, target, len(train_loader.dataset), beta, config=config)
            epoch_losses.append(loss_t)

        val_metrics = evaluate_model(model, test_loader, device, asset_stats, config)
        fitness = val_metrics["strategy_net_return"]

        avg_loss = torch.stack(epoch_losses).mean().item()
        scheduler.step(val_metrics["main_correlation"])

        if fitness > best_fitness:
            best_fitness = fitness
            best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_val_metrics = val_metrics.copy()
            plateau_counter = 0
        else:
            plateau_counter += 1

        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(
                f"  Epoch {epoch+1:3d}/{config['epochs']}: "
                f"loss={avg_loss:.4f} corr={val_metrics['main_correlation']:.4f} "
                f"net_ret={val_metrics['strategy_net_return']:.6f} "
                f"lr={optimizer.param_groups[0]['lr']:.6f}"
            )

        if plateau_counter >= config["patience"] and epoch >= config["min_epochs"]:
            print(f"  Early stopping at epoch {epoch+1}")
            break

    elapsed = time.time() - start_time
    print(f"Training complete in {elapsed:.1f}s")

    if best_model_state is not None:
        model.load_state_dict(best_model_state)
        model.to(device)

    return model, best_val_metrics


@torch.no_grad()
def get_predictions(model, test_t, device, config):
    """Get deterministic predictions on test set."""
    model.eval()
    test_loader = DataLoader(
        TensorDataset(*test_t), batch_size=512, shuffle=False, num_workers=0
    )

    all_preds = []
    all_targets = []
    n_eval = config.get("n_eval_samples", 5)

    for x_price, target in test_loader:
        x_price = x_price.to(device)
        # MC sampling for uncertainty
        mc_means = []
        for _ in range(n_eval):
            out = model(x_price, sample=True)
            mc_means.append(out["mean"])
        mean_pred = torch.stack(mc_means).mean(dim=0)
        all_preds.append(mean_pred.cpu())
        all_targets.append(target)

    preds = torch.cat(all_preds).squeeze(-1)
    tgts = torch.cat(all_targets).squeeze(-1)
    return preds, tgts


def denormalize(raw_values, target_stats):
    """Denormalize predictions/targets."""
    median, iqr = target_stats
    return raw_values * iqr + median


def compute_backtest_metrics(predictions, targets, target_stats, thresholds, fee_bps_list):
    """Compute full backtest results for each threshold and fee level."""
    raw_preds = denormalize(predictions, target_stats)
    raw_targets = denormalize(targets, target_stats)

    raw_preds_np = raw_preds.numpy()
    raw_targets_np = raw_targets.numpy()

    results = {}

    # Buy-and-hold baseline
    bh_returns = raw_targets_np
    bh_equity = np.cumsum(bh_returns)
    bh_total = float(bh_equity[-1]) if len(bh_equity) > 0 else 0.0
    bh_sharpe = _sharpe_ratio(bh_returns)
    bh_max_dd = _max_drawdown(bh_equity)
    bh_win_rate = float(np.mean(bh_returns > 0)) if len(bh_returns) > 0 else 0.0
    results["buy_and_hold"] = {
        "total_return": bh_total,
        "sharpe_ratio": bh_sharpe,
        "max_drawdown": bh_max_dd,
        "win_rate": bh_win_rate,
        "num_periods": len(bh_returns),
    }

    # Threshold sweep
    for threshold in thresholds:
        thresh_results = {}

        for fee_bps in fee_bps_list:
            positions = np.where(
                raw_preds_np > threshold, 1.0,
                np.where(raw_preds_np < -threshold, -1.0, 0.0),
            )

            # Turnover: absolute position change
            prev_pos = np.concatenate([[0.0], positions[:-1]])
            turnover = np.abs(positions - prev_pos)
            fee_rate = fee_bps / 10_000.0
            fee_costs = turnover * fee_rate

            gross_returns = positions * raw_targets_np
            net_returns = gross_returns - fee_costs

            equity = np.cumsum(net_returns)
            total_return = float(equity[-1]) if len(equity) > 0 else 0.0
            sharpe = _sharpe_ratio(net_returns)
            max_dd = _max_drawdown(equity)

            active_mask = positions != 0
            win_rate = (
                float(np.mean(net_returns[active_mask] > 0))
                if active_mask.any() else 0.0
            )
            profit_factor = _profit_factor(net_returns[active_mask]) if active_mask.any() else 0.0
            coverage = float(np.mean(active_mask))

            # Directional accuracy on active trades
            if active_mask.any():
                target_sign = np.sign(raw_targets_np)
                dir_acc = float(np.mean(positions[active_mask] == target_sign[active_mask]))
            else:
                dir_acc = 0.0

            thresh_results[fee_bps] = {
                "total_return": total_return,
                "sharpe_ratio": sharpe,
                "max_drawdown": max_dd,
                "win_rate": win_rate,
                "profit_factor": profit_factor,
                "trade_coverage": coverage,
                "directional_accuracy": dir_acc,
                "turnover": float(np.mean(turnover)),
                "fee_cost": float(np.sum(fee_costs)),
                "num_trades": int(np.sum(turnover > 0)),
                "num_active_periods": int(active_mask.sum()),
            }

        results[f"threshold_{threshold}"] = thresh_results

    return results, raw_preds_np, raw_targets_np


def _sharpe_ratio(returns):
    """Annualized Sharpe ratio (assuming ~3073 non-overlapping windows/year for 1m bars, window_size~171)."""
    if len(returns) < 2 or np.std(returns) < 1e-12:
        return 0.0
    # Annualize: bars_per_year / window_size for non-overlapping windows
    # With 1-minute bars and window_size=171, ~3073 windows/year
    ann_factor = np.sqrt(3073.0)
    return float(np.mean(returns) / np.std(returns) * ann_factor)


def _max_drawdown(equity_curve):
    """Maximum drawdown from equity curve."""
    if len(equity_curve) < 2:
        return 0.0
    peak = np.maximum.accumulate(equity_curve)
    drawdown = equity_curve - peak
    return float(np.min(drawdown))


def _profit_factor(returns):
    """Sum of positive returns / |sum of negative returns|."""
    gains = returns[returns > 0].sum()
    losses = abs(returns[returns < 0].sum())
    if losses < 1e-12:
        return float("inf") if gains > 0 else 0.0
    return float(gains / losses)


def plot_equity_curves(results, raw_preds, raw_targets, target_stats, thresholds, save_path):
    """Plot equity curves for each threshold and buy-and-hold."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 1, figsize=(14, 10), gridspec_kw={"height_ratios": [3, 1]})

    # Top: equity curves
    ax = axes[0]
    bh_equity = np.cumsum(raw_targets)
    ax.plot(bh_equity, label="Buy & Hold", linewidth=1.5, alpha=0.8, color="gray")

    colors = plt.cm.viridis(np.linspace(0.2, 0.9, len(thresholds)))
    for i, threshold in enumerate(thresholds):
        positions = np.where(
            raw_preds > threshold, 1.0,
            np.where(raw_preds < -threshold, -1.0, 0.0),
        )
        gross_returns = positions * raw_targets
        equity = np.cumsum(gross_returns)
        ax.plot(equity, label=f"Threshold={threshold:.3f}", linewidth=1.2, alpha=0.8, color=colors[i])

    ax.set_title("Equity Curves (0 fee)", fontsize=14)
    ax.set_xlabel("Test Window")
    ax.set_ylabel("Cumulative Return (delayed reward)")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # Bottom: fee sensitivity (Sharpe vs fee_bps for best threshold)
    ax2 = axes[1]
    best_thresh_key = None
    best_sharpe = -float("inf")
    for key in results:
        if key.startswith("threshold_") and "0.0" not in key.split("_")[1]:
            # Check 1bps fee
            s = results[key].get(1, {}).get("sharpe_ratio", -float("inf"))
            if s > best_sharpe:
                best_sharpe = s
                best_thresh_key = key

    if best_thresh_key is not None:
        fee_bps_vals = sorted(results[best_thresh_key].keys())
        sharpes = [results[best_thresh_key][fb]["sharpe_ratio"] for fb in fee_bps_vals]
        ax2.plot(fee_bps_vals, sharpes, "o-", linewidth=2, markersize=6)
        ax2.set_title(f"Sharpe vs Fee (Threshold={best_thresh_key.split('_')[1]})", fontsize=12)
    else:
        ax2.set_title("Sharpe vs Fee", fontsize=12)
    ax2.set_xlabel("Fee (bps)")
    ax2.set_ylabel("Sharpe Ratio")
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Equity curves saved to {save_path}")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def main():
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    device = "mps" if torch.backends.mps.is_available() else (
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print(f"Device: {device}")

    # Load config
    ckpt_config = load_checkpoint(CHECKPOINT_PATH)
    config = build_config(ckpt_config)
    print(f"Config: window={config['window_size']} hidden={config['hidden_size']} "
          f"lr={config['learning_rate']:.5f} gamma={config['gamma']:.4f} "
          f"horizon={config['horizon']} prior={config['prior_std']:.3f}")

    # Prepare data
    train_t, test_t, asset_stats, preprocessor = prepare_data(config)

    # Train
    print("\n=== Training ===")
    model, val_metrics = train_model(config, train_t, test_t, asset_stats, device)
    print(f"Val metrics: corr={val_metrics['main_correlation']:.4f} "
          f"net_return={val_metrics['strategy_net_return']:.6f}")

    # Get predictions
    print("\n=== Backtest ===")
    predictions, targets = get_predictions(model, test_t, device, config)
    target_stats = preprocessor.target_stats
    print(f"Predictions: {predictions.shape}, Targets: {targets.shape}")

    # Print prediction distribution for threshold calibration
    raw_preds_all = denormalize(predictions, target_stats).numpy()
    print(f"\nPrediction distribution (denormalized):")
    print(f"  Mean: {np.mean(raw_preds_all):.6f}, Std: {np.std(raw_preds_all):.6f}")
    print(f"  Min: {np.min(raw_preds_all):.6f}, Max: {np.max(raw_preds_all):.6f}")
    print(f"  |pred| percentiles: 50th={np.median(np.abs(raw_preds_all)):.6f}, "
          f"90th={np.percentile(np.abs(raw_preds_all), 90):.6f}, "
          f"95th={np.percentile(np.abs(raw_preds_all), 95):.6f}, "
          f"99th={np.percentile(np.abs(raw_preds_all), 99):.6f}")

    # Use practical thresholds for the main backtest
    active_thresholds = THRESHOLDS_PRACTICAL
    print(f"\nUsing thresholds: {active_thresholds}")

    # Compute backtest
    bt_results, raw_preds, raw_targets = compute_backtest_metrics(
        predictions, targets, target_stats, active_thresholds, FEE_BPS_LIST
    )

    # Also compute task-specified thresholds for reference
    bt_results_task, _, _ = compute_backtest_metrics(
        predictions, targets, target_stats, THRESHOLDS, FEE_BPS_LIST
    )

    # Print summary
    print("\n--- Buy & Hold ---")
    bh = bt_results["buy_and_hold"]
    print(f"  Total Return: {bh['total_return']:.6f}, Sharpe: {bh['sharpe_ratio']:.3f}, "
          f"Max DD: {bh['max_drawdown']:.6f}, Win Rate: {bh['win_rate']:.3f}")

    print("\n--- Threshold Sweep (4 bps fee, practical thresholds) ---")
    for threshold in active_thresholds:
        key = f"threshold_{threshold}"
        m = bt_results[key][4]
        print(
            f"  Threshold={threshold:.6f}: Return={m['total_return']:.6f} "
            f"Sharpe={m['sharpe_ratio']:.3f} MaxDD={m['max_drawdown']:.6f} "
            f"WinRate={m['win_rate']:.3f} PF={m['profit_factor']:.2f} "
            f"Cov={m['trade_coverage']:.3f} DirAcc={m['directional_accuracy']:.3f}"
        )

    # Find best threshold (by Sharpe at 4bps)
    best_thresh = max(active_thresholds, key=lambda t: bt_results[f"threshold_{t}"][4]["sharpe_ratio"])
    best_m = bt_results[f"threshold_{best_thresh}"][4]
    print(f"\nBest threshold: {best_thresh} (Sharpe={best_m['sharpe_ratio']:.3f})")

    # Plot
    plot_path = os.path.join(RESULTS_DIR, "backtest_equity_curves.png")
    os.makedirs(RESULTS_DIR, exist_ok=True)
    plot_equity_curves(bt_results, raw_preds, raw_targets, target_stats, active_thresholds, plot_path)

    # Save results
    output = {
        "config": {k: v for k, v in config.items() if not callable(v)},
        "val_metrics": {k: v for k, v in val_metrics.items() if isinstance(v, (int, float, str, bool))},
        "prediction_distribution": {
            "mean": float(np.mean(raw_preds_all)),
            "std": float(np.std(raw_preds_all)),
            "min": float(np.min(raw_preds_all)),
            "max": float(np.max(raw_preds_all)),
            "median_abs": float(np.median(np.abs(raw_preds_all))),
            "p90_abs": float(np.percentile(np.abs(raw_preds_all), 90)),
            "p95_abs": float(np.percentile(np.abs(raw_preds_all), 95)),
            "p99_abs": float(np.percentile(np.abs(raw_preds_all), 99)),
        },
        "backtest_results": _make_serializable(bt_results),
        "backtest_results_task_thresholds": _make_serializable(bt_results_task),
        "active_thresholds_used": active_thresholds,
        "task_thresholds": THRESHOLDS,
        "best_threshold": best_thresh,
        "best_threshold_metrics_4bps": best_m,
        "data_info": {
            "total_rows": len(pl.read_parquet(DATA_PATH)),
            "test_fraction": TEST_FRACTION,
        },
    }
    results_path = os.path.join(RESULTS_DIR, "backtest_pnl.json")
    with open(results_path, "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\nResults saved to {results_path}")


def _make_serializable(obj):
    """Convert numpy/torch types for JSON."""
    if isinstance(obj, dict):
        return {k: _make_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_make_serializable(v) for v in obj]
    if isinstance(obj, (np.floating, np.float32, np.float64)):
        return float(obj)
    if isinstance(obj, (np.integer, np.int32, np.int64)):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, float) and (np.isinf(obj) or np.isnan(obj)):
        return str(obj)
    return obj


if __name__ == "__main__":
    main()
