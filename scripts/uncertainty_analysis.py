#!/usr/bin/env python3
"""
Bayesian uncertainty analysis for volatility predictions.

Trains a BNN on BTC volatility, runs PFP to get mean + std predictions,
and analyzes:
1. Coverage: do 1σ/2σ intervals contain the right fraction of targets?
2. Calibration: is uncertainty correlated with actual errors?
3. Uncertainty-quality: does high uncertainty predict low accuracy?
4. Regime detection: does uncertainty spike during regime changes?
"""

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "True")

import sys
import json
import math
import numpy as np
import torch
import polars as pl
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.training import run_training, get_preset_config
from src.preprocessing import BitcoinPreprocessor
from src.data_preparation import create_windows_from_features


def train_model():
    """Train volatility BNN and return model + data."""
    import polars as pl
    import tempfile

    config = get_preset_config("volatility")
    config["epochs"] = 20
    config["batch_size"] = 128
    config["num_threads"] = 1

    # Use subset for faster training
    df = pl.read_parquet("data/processed/btc_training.parquet")
    subset = df.tail(50000)
    tmp_path = tempfile.mktemp(suffix="_subset.parquet")
    subset.write_parquet(tmp_path)

    print("Training volatility BNN (50k subset, 20 epochs)...")
    results = run_training(config, asset_files=[tmp_path])
    model = results["model"]
    model.eval()
    print(f"  Correlation: {results['final_metrics']['main_correlation']:.4f}")
    print(f"  Directional accuracy: {results['final_metrics']['directional_accuracy']:.4f}")

    os.unlink(tmp_path)
    return model, config


def get_pfp_predictions(model, config):
    """Run PFP on validation data to get mean + std predictions."""
    import polars as pl
    from src.batch_loader import TensorBatchLoader

    df = pl.read_parquet("data/processed/btc_training.parquet")
    n = len(df)
    split_point = int(n * 0.8)
    gap = config["horizon"] + config["window_size"] + 100
    val_df = df.slice(split_point + gap, n - split_point - gap)

    preprocessor = BitcoinPreprocessor(
        gamma=config["gamma"],
        horizon=config["horizon"],
        target_mode="volatility",
        target_price_col="close",
    )
    # Fit on train data
    train_df = df.slice(0, split_point)
    preprocessor.fit_normalization_stats(train_df, config["window_size"])

    val_x, val_y = preprocessor.preprocess_for_training(
        val_df, config["window_size"], fit_stats=False
    )

    if len(val_x) == 0:
        raise ValueError("No validation data")

    win_x, win_y = create_windows_from_features(
        val_x, val_y, config["window_size"], stride=config["window_size"]
    )

    asset_stats = {
        "asset_0": {
            "input_stats": preprocessor.input_stats,
            "target_stats": preprocessor.target_stats,
        },
        "_val_target_medians": torch.full(
            (len(win_y),), preprocessor.target_stats[0], dtype=torch.float32
        ),
        "_val_target_iqrs": torch.full(
            (len(win_y),), preprocessor.target_stats[1], dtype=torch.float32
        ),
    }

    ws = config["window_size"]
    nf = config["num_features"]
    loader = TensorBatchLoader(
        win_x.reshape(len(win_x), ws * nf).astype(np.float32),
        win_y.astype(np.float32),
        batch_size=256,
        shuffle=False,
    )

    device = next(model.parameters()).device
    all_mean, all_std, all_target = [], [], []

    with torch.no_grad():
        for x_batch, y_batch in loader:
            x_batch = x_batch.to(device, dtype=torch.float32)
            x_batch = x_batch.reshape(-1, ws, nf)
            pfp = model.predict_with_pfp(x_batch)
            all_mean.append(pfp["mean"].cpu().numpy())
            all_std.append(pfp["total_std"].cpu().numpy())
            all_target.append(y_batch.numpy())

    mean_np = np.concatenate(all_mean).ravel()
    std_np = np.concatenate(all_std).ravel()
    target_np = np.concatenate(all_target).ravel()

    # Denormalize
    target_median, target_iqr = preprocessor.target_stats
    mean_denorm = mean_np * target_iqr + target_median
    std_denorm = std_np * target_iqr
    target_denorm = target_np * target_iqr + target_median

    return {
        "mean": mean_np,
        "std": std_np,
        "target": target_np,
        "mean_denorm": mean_denorm,
        "std_denorm": std_denorm,
        "target_denorm": target_denorm,
        "errors": target_np - mean_np,
        "abs_errors": np.abs(target_np - mean_np),
        "z_scores": (target_np - mean_np) / np.maximum(std_np, 1e-10),
    }


def analyze_coverage(preds):
    """Analyze uncertainty coverage."""
    z = preds["z_scores"]
    n = len(z)

    # Coverage at different sigma levels
    cov_1sigma = np.mean(np.abs(z) <= 1.0)
    cov_2sigma = np.mean(np.abs(z) <= 2.0)
    cov_3sigma = np.mean(np.abs(z) <= 3.0)

    # Expected from Gaussian
    expected_1sigma = 0.6827
    expected_2sigma = 0.9545
    expected_3sigma = 0.9973

    print("\n=== Coverage Analysis ===")
    print(f"  1σ: {cov_1sigma:.4f} (expected {expected_1sigma:.4f}, error {abs(cov_1sigma - expected_1sigma):.4f})")
    print(f"  2σ: {cov_2sigma:.4f} (expected {expected_2sigma:.4f}, error {abs(cov_2sigma - expected_2sigma):.4f})")
    print(f"  3σ: {cov_3sigma:.4f} (expected {expected_3sigma:.4f}, error {abs(cov_3sigma - expected_3sigma):.4f})")

    return {
        "cov_1sigma": float(cov_1sigma),
        "cov_2sigma": float(cov_2sigma),
        "cov_3sigma": float(cov_3sigma),
    }


def analyze_calibration(preds):
    """Analyze uncertainty calibration."""
    std = preds["std"]
    abs_errors = preds["abs_errors"]

    # Correlation between uncertainty and actual errors
    corr = np.corrcoef(std, abs_errors)[0, 1]

    # Split into uncertainty quartiles
    quartiles = np.percentile(std, [25, 50, 75])
    q1_mask = std <= quartiles[0]
    q4_mask = std > quartiles[2]

    mean_error_q1 = np.mean(abs_errors[q1_mask])
    mean_error_q4 = np.mean(abs_errors[q4_mask])

    print("\n=== Calibration Analysis ===")
    print(f"  Uncertainty-error correlation: {corr:.4f}")
    print(f"  Mean abs error (low uncertainty): {mean_error_q1:.6f}")
    print(f"  Mean abs error (high uncertainty): {mean_error_q4:.6f}")
    print(f"  Error ratio (high/low): {mean_error_q4 / max(mean_error_q1, 1e-10):.2f}x")

    return {
        "uncertainty_error_corr": float(corr),
        "mean_error_low_uncertainty": float(mean_error_q1),
        "mean_error_high_uncertainty": float(mean_error_q4),
        "error_ratio": float(mean_error_q4 / max(mean_error_q1, 1e-10)),
    }


def analyze_regime_detection(preds):
    """Analyze uncertainty during different volatility regimes."""
    target = preds["target"]
    std = preds["std"]

    # Define regimes by target volatility
    p33 = np.percentile(target, 33)
    p67 = np.percentile(target, 67)
    low_vol = target <= p33
    high_vol = target >= p67

    mean_std_low = np.mean(std[low_vol])
    mean_std_high = np.mean(std[high_vol])

    print("\n=== Regime Detection ===")
    print(f"  Mean uncertainty (low vol regime): {mean_std_low:.6f}")
    print(f"  Mean uncertainty (high vol regime): {mean_std_high:.6f}")
    print(f"  Uncertainty ratio (high/low vol): {mean_std_high / max(mean_std_low, 1e-10):.2f}x")

    return {
        "mean_std_low_vol": float(mean_std_low),
        "mean_std_high_vol": float(mean_std_high),
        "uncertainty_regime_ratio": float(mean_std_high / max(mean_std_low, 1e-10)),
    }


def compute_crps(preds):
    """Compute CRPS (Continuous Ranked Probability Score)."""
    from scipy.special import ndtr

    mean = preds["mean"]
    std = preds["std"]
    target = preds["target"]

    valid = np.isfinite(mean) & np.isfinite(std) & np.isfinite(target) & (std > 1e-10)
    if valid.sum() < 10:
        return float("nan")

    mean, std, target = mean[valid], std[valid], target[valid]
    z = (target - mean) / std
    cdf = ndtr(z)
    pdf = np.exp(-0.5 * z * z) * 0.3989422804014327
    crps = np.mean(std * (z * (2 * cdf - 1) + 2 * pdf - 1 / math.sqrt(math.pi)))

    print(f"\n=== CRPS ===")
    print(f"  CRPS: {crps:.6f}")
    return float(crps)


def plot_uncertainty_analysis(preds, output_dir):
    """Generate uncertainty analysis plots."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    # 1. Predicted vs Actual
    ax = axes[0, 0]
    ax.scatter(preds["target"], preds["mean"], alpha=0.1, s=1)
    lims = [min(preds["target"].min(), preds["mean"].min()),
            max(preds["target"].max(), preds["mean"].max())]
    ax.plot(lims, lims, "r--", alpha=0.5)
    ax.set_xlabel("Actual Volatility")
    ax.set_ylabel("Predicted Volatility")
    ax.set_title("Predicted vs Actual")

    # 2. Z-score distribution
    ax = axes[0, 1]
    z = preds["z_scores"]
    z_valid = z[np.isfinite(z) & (np.abs(z) < 10)]
    ax.hist(z_valid, bins=50, density=True, alpha=0.7)
    x = np.linspace(-4, 4, 100)
    ax.plot(x, np.exp(-0.5 * x * x) / np.sqrt(2 * np.pi), "r-", label="Gaussian")
    ax.set_xlabel("Z-score")
    ax.set_ylabel("Density")
    ax.set_title("Z-score Distribution")
    ax.legend()

    # 3. Uncertainty vs Absolute Error
    ax = axes[0, 2]
    ax.scatter(preds["std"], preds["abs_errors"], alpha=0.1, s=1)
    ax.set_xlabel("Predicted Uncertainty (std)")
    ax.set_ylabel("Absolute Error")
    ax.set_title("Uncertainty vs Error")

    # 4. Coverage by uncertainty bin
    ax = axes[1, 0]
    std = preds["std"]
    abs_errors = preds["abs_errors"]
    n_bins = 10
    bin_edges = np.percentile(std, np.linspace(0, 100, n_bins + 1))
    bin_centers = []
    bin_coverages = []
    for i in range(n_bins):
        mask = (std >= bin_edges[i]) & (std < bin_edges[i + 1])
        if mask.sum() > 0:
            bin_centers.append(np.mean(std[mask]))
            bin_coverages.append(np.mean(abs_errors[mask] <= std[mask]))
    ax.plot(bin_centers, bin_coverages, "o-")
    ax.axhline(0.6827, color="r", linestyle="--", alpha=0.5, label="1σ expected")
    ax.set_xlabel("Mean Uncertainty in Bin")
    ax.set_ylabel("Fraction within 1σ")
    ax.set_title("Calibration Curve")
    ax.legend()

    # 5. Uncertainty over time
    ax = axes[1, 1]
    ax.plot(preds["std"], alpha=0.3, linewidth=0.5)
    ax.set_xlabel("Sample Index")
    ax.set_ylabel("Uncertainty (std)")
    ax.set_title("Uncertainty Over Time")

    # 6. High vs Low uncertainty predictions
    ax = axes[1, 2]
    q25, q75 = np.percentile(preds["std"], [25, 75])
    low_mask = preds["std"] <= q25
    high_mask = preds["std"] >= q75
    ax.scatter(preds["target"][low_mask], preds["mean"][low_mask], alpha=0.1, s=1, label=f"Low uncertainty (n={low_mask.sum()})")
    ax.scatter(preds["target"][high_mask], preds["mean"][high_mask], alpha=0.1, s=1, label=f"High uncertainty (n={high_mask.sum()})")
    lims = [min(preds["target"].min(), preds["mean"].min()),
            max(preds["target"].max(), preds["mean"].max())]
    ax.plot(lims, lims, "r--", alpha=0.5)
    ax.set_xlabel("Actual Volatility")
    ax.set_ylabel("Predicted Volatility")
    ax.set_title("Predictions by Uncertainty Level")
    ax.legend()

    plt.tight_layout()
    plt.savefig(output_dir / "uncertainty_analysis.png", dpi=150)
    plt.close()
    print(f"\nPlots saved to {output_dir / 'uncertainty_analysis.png'}")


def main():
    output_dir = "results/uncertainty_analysis"
    os.makedirs(output_dir, exist_ok=True)

    # Train model
    model, config = train_model()

    # Get PFP predictions
    print("\nRunning PFP predictions...")
    preds = get_pfp_predictions(model, config)

    # Analyze
    coverage = analyze_coverage(preds)
    calibration = analyze_calibration(preds)
    regime = analyze_regime_detection(preds)
    crps = compute_crps(preds)

    # Plot
    plot_uncertainty_analysis(preds, output_dir)

    # Save results
    results = {
        "coverage": coverage,
        "calibration": calibration,
        "regime_detection": regime,
        "crps": crps,
        "n_samples": len(preds["mean"]),
    }
    with open(os.path.join(output_dir, "uncertainty_metrics.json"), "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nResults saved to {output_dir}/uncertainty_metrics.json")

    # Save model
    torch.save(model.state_dict(), os.path.join(output_dir, "model.pth"))
    print(f"Model saved to {output_dir}/model.pth")


if __name__ == "__main__":
    main()
