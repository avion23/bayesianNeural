#!/usr/bin/env python3
"""Inference tracking visualization for BNN crypto-prediction models.

Loads a trained model (or uses random weights from config), runs inference on a
random slice of real crypto data, and produces a multi-panel figure showing:
  A) Price with prediction overlay
  B) Predicted vs realized discounted reward
  C) Scatter of predicted vs realized (with R² / Pearson)
  D) Direction accuracy breakdown
"""

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import json
import sys

# Ensure project root is on sys.path so `src` imports work when run from any cwd.
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_SCRIPT_DIR)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import numpy as np
import polars as pl
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy import stats as sp_stats

import torch

from src.models import BNN
from src.preprocessing import BitcoinPreprocessor
from src.data_preparation import create_windows_from_features, evaluation_stride
from src.training.config import return_horizon_kwargs, validate_config
from src.utils.general import sample_predictions


# ---------------------------------------------------------------------------
# Checkpoint loading
# ---------------------------------------------------------------------------

def load_checkpoint(path: str):
    """Load checkpoint from .json (CMA results) or .pth (model weights).

    Returns (config_dict, model_state_dict_or_None, asset_stats_or_None,
             final_metrics_or_None).
    """
    if path.endswith(".json"):
        with open(path) as f:
            raw = json.load(f)
        config = raw.get("best_config") or raw.get("best_parameters") or raw
        asset_stats = raw.get("asset_stats")
        final_metrics = raw.get("best_metrics") or raw.get("final_metrics")
        return config, None, asset_stats, final_metrics

    # .pth or .pt — full training checkpoint
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    config = ckpt.get("config")
    state_dict = ckpt.get("model_state_dict")
    asset_stats = ckpt.get("asset_stats")
    final_metrics = ckpt.get("final_metrics")
    if config is None:
        raise ValueError("Checkpoint missing 'config' key")
    return config, state_dict, asset_stats, final_metrics


def build_model(config: dict) -> BNN:
    """Instantiate a BNN from a validated config dict."""
    output_dim = 2 if config["likelihood"] == "gaussian" else 1
    return BNN(
        window_size=config["window_size"],
        bnn_sizes=[
            config["hidden_size"],
            config["hidden_size"] // 2,
            output_dim,
        ],
        prior_std=config.get("prior_std", 0.5),
        likelihood=config["likelihood"],
        num_features=config.get("num_features", 5),
        activation=config.get("activation", "leaky_relu"),
        rho_init=config.get("rho_init", -3.0),
        **return_horizon_kwargs(config),
        student_t_df=config.get("student_t_df", 3.0),
    )


# ---------------------------------------------------------------------------
# Preprocessing (replicates prepare_tensors exactly)
# ---------------------------------------------------------------------------

def preprocess_data(data_path: str, config: dict, seed: int = 42):
    """Run the full training preprocessing pipeline on the data.

    Returns dict with everything needed for inference and plotting.
    """
    if not data_path.lower().endswith(".parquet"):
        raise ValueError(f"Production inference requires Parquet input, got: {data_path}")
    df = pl.read_parquet(data_path)

    window_size = config["window_size"]
    gamma = config["gamma"]
    horizon = config["horizon"]
    target_mode = config.get("target_mode", "forward_return")
    num_features = config.get("num_features", 5)

    # Train/val split (same 80/20 as training, with gap)
    split_point = int(len(df) * 0.8)
    gap = horizon + window_size + 100
    train_df = df[: split_point - gap]
    val_df = df[split_point:]

    # Fit preprocessor on training data
    preprocessor = BitcoinPreprocessor(
        gamma=gamma, horizon=horizon, target_mode=target_mode,
    )
    preprocessor.fit_normalization_stats(train_df, window_size)

    input_stats = preprocessor.input_stats  # (median, iqr)
    target_stats = preprocessor.target_stats  # (t_median, t_iqr)

    # Normalize train and val (first pass)
    train_x, train_y = preprocessor.preprocess_for_training(
        train_df, window_size, fit_stats=False,
    )
    val_x, val_y = preprocessor.preprocess_for_training(
        val_df, window_size, fit_stats=False,
    )

    if len(train_x) == 0 or len(val_x) == 0:
        raise ValueError("No data after preprocessing — check data file and config")

    # Windowing
    train_win_x, train_win_y = create_windows_from_features(
        train_x, train_y, window_size, stride=8,
    )
    val_stride = evaluation_stride(window_size, config["horizon"])
    val_win_x, val_win_y = create_windows_from_features(
        val_x, val_y, window_size, stride=val_stride,
    )

    if len(train_win_x) == 0 or len(val_win_x) == 0:
        raise ValueError("No windows created — data too short for this config")

    # Second scaling pass: per-feature z-score from training windows
    feat_mean = train_win_x.reshape(-1, train_win_x.shape[-1]).mean(axis=0)
    feat_std = train_win_x.reshape(-1, train_win_x.shape[-1]).std(axis=0)
    train_win_x = ((train_win_x - feat_mean) / (feat_std + 1e-8)).astype(np.float32)
    val_win_x = ((val_win_x - feat_mean) / (feat_std + 1e-8)).astype(np.float32)

    # For target denormalization we need the per-window target stats.
    # Training uses a single global (target_median, target_iqr) for all windows.
    target_median = target_stats[0]
    target_iqr = target_stats[1]

    return {
        "train_win_x": train_win_x,
        "train_win_y": train_win_y,
        "val_win_x": val_win_x,
        "val_win_y": val_win_y,
        "input_stats": input_stats,
        "target_stats": target_stats,
        "feat_mean": feat_mean,
        "feat_std": feat_std,
        "target_median": target_median,
        "target_iqr": target_iqr,
        "preprocessor": preprocessor,
        "df": df,
        "val_df": val_df,
        "train_df": train_df,
    }


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

def run_inference(model, val_win_x, val_win_y, target_median, target_iqr,
                   n_samples=50, seed=42):
    """Run deterministic single-pass PFP inference on the full validation set.

    Returns denormalized predictions and targets.
    """
    np.random.seed(seed)
    model.eval()

    x_tensor = torch.from_numpy(val_win_x).float()
    n_windows = len(x_tensor)

    # Collect analytical predictions for each window (batched for speed).
    all_means = []
    all_stds = []
    batch_size = 256
    for i in range(0, n_windows, batch_size):
        batch = x_tensor[i : i + batch_size]
        result = sample_predictions(model, batch, n_samples=n_samples)
        all_means.append(result["mean"].squeeze(-1).numpy())
        all_stds.append(result["total_std"].squeeze(-1).numpy())

    pred_mean_norm = np.concatenate(all_means)
    pred_std_norm = np.concatenate(all_stds)

    # Denormalize: undo target normalization (median / IQR)
    pred_mean = pred_mean_norm * target_iqr + target_median
    pred_std = pred_std_norm * target_iqr  # std scales by iqr, no shift
    realized = val_win_y * target_iqr + target_median

    return pred_mean, pred_std, realized, pred_mean_norm, val_win_y


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------

def make_figure(
    pred_mean, pred_std, realized, pred_mean_norm, realized_norm,
    config, final_metrics, preprocess_data_out, seed,
):
    """Build the 4-panel visualization figure."""
    window_size = config["window_size"]
    gamma = config["gamma"]
    horizon = config["horizon"]
    target_mode = config.get("target_mode", "forward_return")
    hidden_size = config["hidden_size"]
    activation = config.get("activation", "leaky_relu")

    n = len(realized)

    # --- Panel layout ---
    fig = plt.figure(figsize=(18, 14), dpi=100)
    gs = GridSpec(3, 2, figure=fig, height_ratios=[2, 2, 1.2], hspace=0.35, wspace=0.3)

    ax_price = fig.add_subplot(gs[0, :])      # Panel A — full width
    ax_track = fig.add_subplot(gs[1, :])       # Panel B — full width
    ax_scatter = fig.add_subplot(gs[2, 0])     # Panel C
    ax_dir = fig.add_subplot(gs[2, 1])         # Panel D

    # ---- Panel A: Close price over the test window indices ----
    val_df = preprocess_data_out["val_df"]
    close_prices = val_df["close"].to_numpy()
    # Map window indices to approximate bar indices in val_df.
    # Window i starts at i * val_stride in the normalized array, but
    # the actual bar index in val_df is offset by window_size + i*stride.
    val_stride = evaluation_stride(window_size, horizon)
    bar_indices = np.arange(window_size, window_size + n * val_stride, val_stride)[:n]
    bar_indices = np.clip(bar_indices, 0, len(close_prices) - 1)
    price_slice = close_prices[bar_indices]

    ax_price.plot(price_slice, color="#333", linewidth=0.8, label="Close price")
    ax_price.set_ylabel("Close Price")
    ax_price.set_title("Panel A: Price over test window indices")
    ax_price.legend(loc="upper left", fontsize=8)
    ax_price.grid(True, alpha=0.3)

    # ---- Panel B: Predicted vs realized discounted reward ----
    x_axis = np.arange(n)
    ax_track.plot(realized, color="#2196F3", linewidth=0.8, alpha=0.8, label="Realized reward")
    ax_track.plot(pred_mean, color="#F44336", linewidth=0.8, alpha=0.8, label="Predicted mean")
    ax_track.fill_between(
        x_axis,
        pred_mean - pred_std,
        pred_mean + pred_std,
        color="#F44336", alpha=0.15, label=r"$\pm 1\sigma$",
    )
    ax_track.axhline(0, color="gray", linewidth=0.5, linestyle="--")
    ax_track.set_ylabel("Discounted reward")
    ax_track.set_xlabel("Window index")
    ax_track.set_title("Panel B: Predicted vs realized discounted reward")
    ax_track.legend(loc="upper left", fontsize=8)
    ax_track.grid(True, alpha=0.3)

    # ---- Panel C: Scatter predicted vs realized ----
    finite_mask = np.isfinite(realized) & np.isfinite(pred_mean)
    r_real = realized[finite_mask]
    p_real = pred_mean[finite_mask]

    if len(r_real) > 2:
        slope, intercept, r_val, p_val, std_err = sp_stats.linregress(r_real, p_real)
        r_squared = r_val ** 2
    else:
        r_val, r_squared, p_val = 0.0, 0.0, 1.0

    ax_scatter.scatter(r_real, p_real, s=3, alpha=0.3, color="#1976D2", rasterized=True)
    lims = [
        min(r_real.min(), p_real.min()),
        max(r_real.max(), p_real.max()),
    ]
    pad = (lims[1] - lims[0]) * 0.05 + 1e-12
    ax_scatter.plot([lims[0] - pad, lims[1] + pad], [lims[0] - pad, lims[1] + pad],
                    "k--", linewidth=0.8, label="y = x")
    ax_scatter.set_xlim(lims[0] - pad, lims[1] + pad)
    ax_scatter.set_ylim(lims[0] - pad, lims[1] + pad)
    ax_scatter.set_xlabel("Realized reward")
    ax_scatter.set_ylabel("Predicted mean")
    ax_scatter.set_title("Panel C: Predicted vs realized")
    ax_scatter.legend(fontsize=8)
    ax_scatter.grid(True, alpha=0.3)
    ax_scatter.text(
        0.05, 0.92,
        f"Pearson r = {r_val:.4f}\n$R^2$ = {r_squared:.4f}\nn = {len(r_real)}",
        transform=ax_scatter.transAxes, fontsize=9, verticalalignment="top",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8),
    )

    # ---- Panel D: Direction accuracy ----
    pred_sign = np.sign(pred_mean)
    real_sign = np.sign(realized)
    correct_up = int(np.sum((pred_sign > 0) & (real_sign > 0)))
    correct_down = int(np.sum((pred_sign < 0) & (real_sign < 0)))
    false_up = int(np.sum((pred_sign > 0) & (real_sign <= 0)))
    false_down = int(np.sum((pred_sign < 0) & (real_sign >= 0)))
    total = correct_up + correct_down + false_up + false_down
    dir_acc = (correct_up + correct_down) / max(total, 1)

    labels = ["Correct\nUp", "Correct\nDown", "False\nUp", "False\nDown"]
    counts = [correct_up, correct_down, false_up, false_down]
    colors_bar = ["#4CAF50", "#2196F3", "#FF9800", "#F44336"]
    bars = ax_dir.bar(labels, counts, color=colors_bar, edgecolor="white", linewidth=0.5)
    for bar, count in zip(bars, counts):
        ax_dir.text(
            bar.get_x() + bar.get_width() / 2, bar.get_height() + max(counts) * 0.02,
            str(count), ha="center", va="bottom", fontsize=9,
        )
    ax_dir.set_title(f"Panel D: Direction accuracy = {dir_acc:.4f}")
    ax_dir.set_ylabel("Count")
    ax_dir.grid(True, axis="y", alpha=0.3)

    # ---- Title ----
    time_col = "time" if "time" in preprocess_data_out["val_df"].columns else "timestamp"
    test_start = preprocess_data_out["val_df"][time_col].to_list()[0]
    test_end = preprocess_data_out["val_df"][time_col].to_list()[-1]
    title_parts = [
        f"BNN Inference Tracking  —  seed={seed}",
        f"$\\gamma$={gamma}  horizon={horizon}  window={window_size}  "
        f"hidden={hidden_size}  activation={activation}  target={target_mode}",
        f"Test range: {test_start}  →  {test_end}  ({n} windows)",
    ]
    if final_metrics:
        title_parts.append(
            f"Val metrics:  corr={final_metrics.get('main_correlation', 0):.4f}  "
            f"DA={final_metrics.get('directional_accuracy', 0):.4f}  "
            f"MAE={final_metrics.get('mae', 0):.6f}  "
            f"strategy_net={final_metrics.get('strategy_net_return', 0):.6f}"
        )
    else:
        title_parts.append("No training metrics available (random model)")

    fig.suptitle("\n".join(title_parts), fontsize=11, y=0.98)

    return fig


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(
        description="BNN inference tracking visualization for crypto prediction",
    )
    p.add_argument(
        "--checkpoint", required=True,
        help="Path to model checkpoint (.pth/.pt) or CMA config (.json)",
    )
    p.add_argument("--data", required=True, help="Path to CSV or Parquet data file")
    p.add_argument("--output", default="/tmp/tracking_viz.png", help="Output PNG path")
    p.add_argument("--window", type=int, default=500, help="Number of val windows to plot")
    p.add_argument("--no-show", action="store_true", help="Don't call plt.show()")
    p.add_argument("--seed", type=int, default=42, help="Random seed")
    p.add_argument("--n-samples", type=int, default=1, help="Deprecated; PFP always uses one pass")
    return p.parse_args()


def main():
    args = parse_args()

    if args.no_show or not os.environ.get("DISPLAY"):
        matplotlib.use("Agg")

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # 1. Load checkpoint
    print(f"Loading checkpoint: {args.checkpoint}")
    config, state_dict, asset_stats, final_metrics = load_checkpoint(args.checkpoint)
    config = validate_config(config)
    print(f"  Config: window={config['window_size']} gamma={config['gamma']} "
          f"horizon={config['horizon']} hidden={config['hidden_size']} "
          f"likelihood={config['likelihood']} activation={config.get('activation', 'leaky_relu')}")

    # 2. Build model
    model = build_model(config)
    has_weights = False
    if state_dict is not None:
        model.load_state_dict(state_dict)
        has_weights = True
        print("  Loaded trained weights from checkpoint")
    else:
        print("  No model weights in checkpoint — using random weights (visualization only)")

    # 3. Preprocess data (exact training pipeline)
    print(f"Preprocessing data: {args.data}")
    data = preprocess_data(args.data, config, seed=args.seed)
    print(f"  Train windows: {len(data['train_win_x'])}, Val windows: {len(data['val_win_x'])}")

    # 4. Select random test windows
    n_val = len(data["val_win_x"])
    n_plot = min(args.window, n_val)
    np.random.seed(args.seed)
    start_idx = np.random.randint(0, max(1, n_val - n_plot))
    val_win_x_slice = data["val_win_x"][start_idx : start_idx + n_plot]
    val_win_y_slice = data["val_win_y"][start_idx : start_idx + n_plot]

    # 5. Run inference
    print(f"Running single-pass PFP inference on {n_plot} windows")
    pred_mean, pred_std, realized, pred_mean_norm, realized_norm = run_inference(
        model, val_win_x_slice, val_win_y_slice,
        data["target_median"], data["target_iqr"],
        n_samples=args.n_samples, seed=args.seed,
    )

    # 6. Print summary stats
    finite = np.isfinite(realized) & np.isfinite(pred_mean)
    if finite.sum() > 2:
        corr = np.corrcoef(pred_mean[finite], realized[finite])[0, 1]
        mae = np.mean(np.abs(pred_mean[finite] - realized[finite]))
        pred_sign = np.sign(pred_mean[finite])
        real_sign = np.sign(realized[finite])
        dir_acc = float((pred_sign == real_sign).mean())
        print(f"  Correlation: {corr:.4f}")
        print(f"  MAE: {mae:.6f}")
        print(f"  Directional accuracy: {dir_acc:.4f}")
    else:
        print("  Not enough finite values for stats")

    # 7. Build figure
    # We need to pass the full data dict for price plotting; slice val_df accordingly
    data_sliced = dict(data)
    # We already sliced val_win_x/y; for price overlay we pass the full data
    # and let make_figure compute bar_indices from the slice metadata
    # Override with slice info for price panel
    fig = make_figure(
        pred_mean, pred_std, realized, pred_mean_norm, realized_norm,
        config, final_metrics, data, args.seed,
    )

    # 8. Save
    fig.savefig(args.output, dpi=150, bbox_inches="tight")
    print(f"Saved figure to {args.output}")

    if not args.no_show:
        plt.show()
    else:
        plt.close(fig)

    return 0


if __name__ == "__main__":
    sys.exit(main())
