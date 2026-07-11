"""Held-out test evaluation for the CMA-optimized BNN config.

Splits btc_training.parquet into train (first 80%) and held-out test (last 20%),
trains the BNN on the train portion only, and evaluates on the held-out test.
Compares against a linear regression baseline on the identical split.
"""
import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import sys
from pathlib import Path

import numpy as np
import polars as pl
import torch
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.preprocessing import BitcoinPreprocessor
from src.data_preparation import create_windows_from_features, evaluation_stride
from src.training.core import run_training, evaluate_model
from src.training.config import get_default_config, merge_configs, validate_config
from src.utils.general import sample_predictions


# CMA-optimized best config
BEST_CONFIG = {
    "window_size": 20,
    "batch_size": 512,
    "learning_rate": 0.0076,
    "epochs": 8,
    "gamma": 0.548,
    "horizon": 73,
    "hidden_size": 176,
    "patience": 3,
    "beta_warmup_epochs": 2,
    "prior_std": 0.459,
    "rho_init": -4.53,
    "likelihood": "gaussian",
    "activation": "leaky_relu",
    "target_mode": "forward_return",
    "grad_clip": 1.0,
    "rho_grad_clip": 1.0,
}

THRESHOLD_SWEEP = [0.0, 0.000036, 0.00009, 0.00018, 0.00027, 0.00036]
PARQUET_PATH = ROOT / "data" / "processed" / "btc_training.parquet"


def build_windows(df, preprocessor, window_size, fit_stats):
    """Preprocess a frame and create non-overlapping evaluation windows.

    Returns (windows_x, windows_y, returns, targets) where returns/targets are
    the normalized arrays prior to windowing.
    """
    norm_x, norm_y = preprocessor.preprocess_for_training(
        df, window_size, fit_stats=fit_stats
    )
    if len(norm_y) == 0:
        return (
            np.zeros((0, window_size, norm_x.shape[1]), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            norm_x,
            norm_y,
        )
    win_x, win_y = create_windows_from_features(
        norm_x, norm_y, window_size,
        stride=evaluation_stride(window_size, preprocessor.horizon)
    )
    return win_x, win_y, norm_x, norm_y


def standardize(train_win_x, *others):
    feat_mean = train_win_x.reshape(-1, train_win_x.shape[-1]).mean(axis=0)
    feat_std = train_win_x.reshape(-1, train_win_x.shape[-1]).std(axis=0)
    out = [((train_win_x - feat_mean) / (feat_std + 1e-8)).astype(np.float32)]
    for arr in others:
        if arr.shape[0] > 0:
            arr = ((arr - feat_mean) / (feat_std + 1e-8)).astype(np.float32)
        out.append(arr)
    return out, feat_mean, feat_std


def main():
    seed = 42
    torch.manual_seed(seed)
    np.random.seed(seed)

    config = validate_config(merge_configs(get_default_config(), BEST_CONFIG))
    config["threshold_sweep"] = THRESHOLD_SWEEP
    config["num_workers"] = 0  # avoid torch collate resize bug in workers on this env
    window_size = config["window_size"]
    horizon = config["horizon"]
    gamma = config["gamma"]
    target_mode = config["target_mode"]

    print(f"Loading {PARQUET_PATH} ...")
    df = pl.read_parquet(PARQUET_PATH)
    print(f"Rows: {len(df)}")

    # ---- Outer split: train (first 80%) / held-out test (last 20%) ----
    split_point = int(len(df) * 0.8)
    train_full_df = df[:split_point]
    test_df = df[split_point:]
    print(f"Outer split -> train_full: {len(train_full_df)}, test: {len(test_df)}")

    # ---- Inner split of train for early-stopping validation ----
    # Mirror prepare_tensors: gap avoids leakage between train and val windows.
    gap = horizon + window_size + 100
    inner_split = int(len(train_full_df) * 0.8)
    inner_train_df = train_full_df[: inner_split - gap]
    inner_val_df = train_full_df[inner_split:]
    print(
        f"Inner split -> train: {len(inner_train_df)}, val: {len(inner_val_df)}"
    )

    # ---- Fit preprocessor on inner_train only ----
    preprocessor = BitcoinPreprocessor(
        gamma=gamma, horizon=horizon, target_mode=target_mode
    )
    train_win_x, train_win_y, _, _ = build_windows(
        inner_train_df, preprocessor, window_size, fit_stats=True
    )
    val_win_x, val_win_y, _, _ = build_windows(
        inner_val_df, preprocessor, window_size, fit_stats=False
    )
    test_win_x, test_win_y, _, _ = build_windows(
        test_df, preprocessor, window_size, fit_stats=False
    )
    print(
        f"Windows -> train: {train_win_x.shape}, val: {val_win_x.shape}, "
        f"test: {test_win_x.shape}"
    )

    (train_win_x, val_win_x, test_win_x), feat_mean, feat_std = standardize(
        train_win_x, val_win_x, test_win_x
    )

    # ---- Build asset_stats for val (used during training) ----
    val_target_median, val_target_iqr = preprocessor.target_stats
    val_asset_stats = {
        "input_stats": {"mean": feat_mean.astype(np.float32),
                        "std": feat_std.astype(np.float32)},
        "_val_target_medians": torch.full(
            (val_win_y.shape[0],), float(val_target_median), dtype=torch.float32
        ),
        "_val_target_iqrs": torch.full(
            (val_win_y.shape[0],), float(val_target_iqr), dtype=torch.float32
        ),
    }

    # ---- Test asset_stats (same target stats from train) ----
    test_asset_stats = {
        "input_stats": {"mean": feat_mean.astype(np.float32),
                        "std": feat_std.astype(np.float32)},
        "_val_target_medians": torch.full(
            (test_win_y.shape[0],), float(val_target_median), dtype=torch.float32
        ),
        "_val_target_iqrs": torch.full(
            (test_win_y.shape[0],), float(val_target_iqr), dtype=torch.float32
        ),
    }

    def t(x):
        return torch.tensor(np.ascontiguousarray(x), dtype=torch.float32)

    train_ds = TensorDataset(t(train_win_x), t(train_win_y))
    val_ds = TensorDataset(t(val_win_x), t(val_win_y))

    device = "mps" if torch.backends.mps.is_available() else (
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print(f"Device: {device}")

    # ---- Train BNN on train portion only ----
    print("\n=== Training BNN on train split ===")
    result = run_training(
        config,
        device=device,
        preloaded_data=(train_ds, val_ds, val_asset_stats),
    )
    model = result["model"]
    print(
        f"Training done in {result['duration']:.1f}s | "
        f"best train_loss={result['final_metrics']['train_loss']:.4f} "
        f"val_corr={result['final_metrics']['main_correlation']:.4f}"
    )

    # ---- Held-out test evaluation ----
    print("\n=== Held-out test evaluation (BNN) ===")
    test_x_tensor = torch.from_numpy(test_win_x).float()
    test_y_tensor = torch.from_numpy(test_win_y).float()
    test_loader = DataLoader(
        TensorDataset(test_x_tensor, test_y_tensor),
        batch_size=config["batch_size"],
        shuffle=False,
        num_workers=0,
    )
    test_metrics = evaluate_model(
        model, test_loader, device, asset_stats=test_asset_stats, config=config
    )

    # ---- Posterior std via deterministic PFP on the test set ----
    model.eval()
    device_obj = torch.device(device)
    total_stds = []
    means = []
    with torch.no_grad():
        for x, _ in test_loader:
            x = x.to(device_obj)
            p = sample_predictions(model, x, n_samples=50)
            total_stds.append(p["total_std"].cpu())
            means.append(p["mean"].cpu())
    total_std_all = torch.cat(total_stds).squeeze()
    mean_all = torch.cat(means).squeeze()
    posterior_std_mean = float(total_std_all.mean())
    posterior_std_median = float(total_std_all.median())

    print(
        f"\nBNN held-out test:\n"
        f"  correlation          = {test_metrics['main_correlation']:.4f}\n"
        f"  directional_accuracy = {test_metrics['directional_accuracy']:.4f}\n"
        f"  active_dir_accuracy  = {test_metrics['active_directional_accuracy']:.4f}\n"
        f"  posterior_std (mean) = {posterior_std_mean:.6f}\n"
        f"  posterior_std (median) = {posterior_std_median:.6f}\n"
        f"  best threshold       = {test_metrics['strategy_threshold']:.6f}\n"
        f"  net_return           = {test_metrics['strategy_net_return']:.6f}\n"
        f"  trade_coverage       = {test_metrics['trade_coverage']:.4f}\n"
        f"  active_trade_count   = {test_metrics['active_trade_count']}"
    )

    print("\nThreshold sweep (BNN held-out):")
    print(f"  {'threshold':>12} {'net_ret':>12} {'gross':>12} {'coverage':>10} {'active_da':>10} {'n_active':>10}")
    for row in test_metrics["threshold_sweep"]:
        print(
            f"  {row['threshold']:>12.6f} {row['net_return']:>12.6f} "
            f"{row['gross_return']:>12.6f} {row['coverage']:>10.4f} "
            f"{row['active_directional_accuracy']:>10.4f} {row['active_trade_count']:>10d}"
        )

    # ---- Linear regression baseline on identical held-out split ----
    print("\n=== Linear regression baseline (identical split) ===")
    from sklearn.linear_model import LinearRegression
    from sklearn.preprocessing import StandardScaler

    # Use standardized flattened windows already aligned with train/test.
    # Baseline trains on the SAME inner-train windows the BNN saw.
    X_train_flat = train_win_x.reshape(train_win_x.shape[0], -1)
    X_test_flat = test_win_x.reshape(test_win_x.shape[0], -1)
    y_train = train_win_y
    y_test = test_win_y

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train_flat)
    X_test_s = scaler.transform(X_test_flat)

    lr = LinearRegression()
    lr.fit(X_train_s, y_train)
    pred_lr = lr.predict(X_test_s)

    # Denormalize predictions/targets with the SAME target stats so metrics
    # are comparable to the BNN (which reports on denormalized scale).
    t_med = float(val_target_median)
    t_iqr = float(val_target_iqr)
    pred_raw = pred_lr * t_iqr + t_med
    y_test_raw = y_test * t_iqr + t_med

    def lin_metrics(pred_raw, y_raw, fee_bps=0.0):
        p = pred_raw
        y = y_raw
        if np.std(p) < 1e-10 or np.std(y) < 1e-10:
            corr = 0.0
        else:
            corr = float(np.corrcoef(p, y)[0, 1])
            if np.isnan(corr):
                corr = 0.0
        pred_sign = np.sign(p)
        target_sign = np.sign(y)
        da = float((pred_sign == target_sign).mean())
        positions = np.sign(p)
        gross = float(np.sum(y[positions != 0] * positions[positions != 0]))
        trades = np.abs(np.diff(positions, prepend=0))
        fee_rate = fee_bps / 10000.0
        net = float(np.sum(positions * y - trades * fee_rate))
        coverage = float(np.mean(positions != 0))
        return {
            "correlation": corr,
            "directional_accuracy": da,
            "gross_return": gross,
            "net_return": net,
            "coverage": coverage,
        }

    lr_metrics = lin_metrics(pred_raw, y_test_raw, fee_bps=0.0)
    print(
        f"\nLinear baseline held-out test:\n"
        f"  correlation          = {lr_metrics['correlation']:.4f}\n"
        f"  directional_accuracy = {lr_metrics['directional_accuracy']:.4f}\n"
        f"  net_return           = {lr_metrics['net_return']:.6f}\n"
        f"  coverage             = {lr_metrics['coverage']:.4f}"
    )

    # ---- Side-by-side comparison ----
    print("\n" + "=" * 78)
    print("HELD-OUT TEST COMPARISON")
    print("=" * 78)
    print(
        f"{'Model':<22} {'Corr':>8} {'DirAcc':>8} {'ActiveDA':>9} "
        f"{'NetRet':>12} {'Coverage':>9} {'PostStd':>10}"
    )
    print("-" * 78)
    print(
        f"{'BNN':<22} {test_metrics['main_correlation']:>8.4f} "
        f"{test_metrics['directional_accuracy']:>8.4f} "
        f"{test_metrics['active_directional_accuracy']:>9.4f} "
        f"{test_metrics['strategy_net_return']:>12.6f} "
        f"{test_metrics['trade_coverage']:>9.4f} "
        f"{posterior_std_mean:>10.6f}"
    )
    print(
        f"{'Linear-Regression':<22} {lr_metrics['correlation']:>8.4f} "
        f"{lr_metrics['directional_accuracy']:>8.4f} "
        f"{0.0:>9.4f} {lr_metrics['net_return']:>12.6f} "
        f"{lr_metrics['coverage']:>9.4f} {'n/a':>10}"
    )
    print("=" * 78)

    return {
        "bnn": test_metrics,
        "bnn_posterior_std_mean": posterior_std_mean,
        "bnn_posterior_std_median": posterior_std_median,
        "linear": lr_metrics,
    }


if __name__ == "__main__":
    main()
