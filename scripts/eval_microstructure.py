#!/usr/bin/env python3
"""Final validation of the BNN with MICROSTRUCTURE_CONFIG after the 5 fixes.

Fixes under test:
  1. Config tuning: prior_std 0.5 -> 0.05, max_beta 0.1 -> 0.01, horizon 5-10
  2. Lag-1 return feature (6th column, r=-0.67 autocorr signal)
  3. PFP-only eval: deterministic predict_with_pfp() for NPN models
  4. EB enabled by default (per-layer prior variance adaptation)
  5. Code cleanup: duplicate prefill_noise removed

Trains on BTC with the microstructure preset (forward_return, horizon=5,
prior_std=0.05), logs per-epoch diagnostics, then evaluates correlation,
direction accuracy, calibration, and uncertainty informativeness.
"""
import sys
import os
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from src.models import BNN
from src.training.config import get_preset_config, return_horizon_kwargs, validate_config
from src.training.core import evaluate_model, calibrate_uncertainty
from src.data_preparation import prepare_tensors
from src.utils import compute_loss, beta_schedule


def get_diagnostics(model):
    """KL, mean posterior std across all layers, and layer-0 prior variance."""
    kl = float(model.kl_divergence().item())
    post_std = float(model.posterior_width_diagnostics())
    prior_var = float(model.bnn_layers[0].prior_var.item())
    # Per-layer prior var for completeness
    layer_prior_vars = [float(l.prior_var.item()) for l in model.bnn_layers]
    return kl, post_std, prior_var, layer_prior_vars


def collect_pfp_predictions(model, loader, device):
    """Run deterministic PFP over a loader; return flat mean/std/target arrays."""
    model.eval()
    means, stds, targets = [], [], []
    ws, nf = model.window_size, model.num_features
    with torch.no_grad():
        for x_price, target in loader:
            x_price = x_price.to(device)
            if x_price.dim() == 2:
                x_price = x_price.reshape(-1, ws, nf)
            pfp = model.predict_with_pfp(x_price)
            means.append(pfp["mean"].cpu().numpy().ravel())
            stds.append(pfp["total_std"].cpu().numpy().ravel())
            targets.append(target.cpu().numpy().ravel())
    return (
        np.concatenate(means),
        np.concatenate(stds),
        np.concatenate(targets),
    )


def main():
    device = "mps" if torch.backends.mps.is_available() else (
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print(f"Device: {device}")

    btc_file = "data/processed/btc_training.parquet"
    if not os.path.exists(btc_file):
        print(f"ERROR: BTC data not found at {btc_file}")
        sys.exit(1)

    # --- Load microstructure preset, override epochs to 25 ---
    config = get_preset_config("microstructure")
    config["epochs"] = 25
    config["patience"] = 30  # don't early-stop, we want a full trajectory
    config = validate_config(config)

    print("\n=== MICROSTRUCTURE_CONFIG (effective) ===")
    for k in (
        "window_size", "num_features", "hidden_size", "prior_std", "rho_init",
        "likelihood", "activation", "learning_rate", "epochs", "batch_size",
        "beta_schedule", "beta_warmup_epochs", "max_beta", "target_mode",
        "gamma", "horizon", "eb_enabled", "eb_burnin_epochs", "grad_clip",
    ):
        print(f"  {k:<22} = {config[k]}")

    # --- Prepare data ---
    print("\nLoading and preprocessing BTC data...")
    t0 = time.time()
    train_tensors, val_tensors, asset_stats = prepare_tensors([btc_file], config)
    print(f"Data prepared in {time.time() - t0:.1f}s")

    train_ds = TensorDataset(train_tensors[0], train_tensors[1])
    val_ds = TensorDataset(val_tensors[0], val_tensors[1])
    print(f"Train windows: {len(train_ds):,} | Val windows: {len(val_ds):,}")
    print(f"Train X shape: {tuple(train_tensors[0].shape)} | Val X shape: {tuple(val_tensors[0].shape)}")

    train_loader = DataLoader(
        train_ds, batch_size=config["batch_size"], shuffle=True,
        num_workers=2, pin_memory=True, persistent_workers=False,
    )
    val_loader = DataLoader(
        val_ds, batch_size=config["batch_size"], shuffle=False,
        num_workers=2, pin_memory=True, persistent_workers=False,
    )

    # --- Model ---
    model = BNN(
        window_size=config["window_size"],
        bnn_sizes=[
            config["hidden_size"],
            config["hidden_size"] // 2,
            2,  # gaussian -> (mean, raw_var)
        ],
        prior_std=config["prior_std"],
        likelihood=config["likelihood"],
        num_features=config["num_features"],
        activation=config["activation"],
        rho_init=config["rho_init"],
        **return_horizon_kwargs(config),
        student_t_df=config.get("student_t_df", 3.0),
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"\nModel: {type(model).__name__} | total params: {total_params:,}")
    print(f"Architecture: in={config['window_size'] * config['num_features']} -> "
          f"{config['hidden_size']} -> {config['hidden_size'] // 2} -> 2")

    # --- Initial diagnostics ---
    kl0, post0, pvar0, lpv0 = get_diagnostics(model)
    print(f"\nPre-training: KL={kl0:.4e} post_std={post0:.6f} "
          f"prior_var(layer0)={pvar0:.4e}")
    print(f"Per-layer prior_var (pre): {[f'{v:.4e}' for v in lpv0]}")

    # --- Optimizer (same as run_training) ---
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

    # --- Training loop ---
    print("\n=== Training (per-epoch diagnostics) ===")
    header = (
        f"{'Ep':>3} {'EB':>2} | "
        f"{'train_loss':>11} {'KL':>11} {'post_std':>10} "
        f"{'prior_var':>11} {'beta':>9} | "
        f"{'val_corr':>9} {'val_loss':>10} {'val_dir_acc':>11}"
    )
    print(header)
    print("-" * len(header))

    traj = {
        "epoch": [], "eb": [], "train_loss": [], "kl": [],
        "post_std": [], "prior_var": [], "beta": [],
        "val_corr": [], "val_loss": [], "val_dir_acc": [],
    }
    dataset_size = len(train_loader.dataset)

    for epoch in range(config["epochs"]):
        model.train()

        warmup_ratio = config["beta_warmup_epochs"] / config["epochs"]
        beta = beta_schedule(
            epoch, config["epochs"], dataset_size,
            by="epoch", schedule_type=config["beta_schedule"],
            warmup_ratio=warmup_ratio, max_beta=config["max_beta"],
        )

        batch_main_losses = []
        for x_price, target in train_loader:
            x_price = x_price.to(device)
            target = target.to(device)
            optimizer.zero_grad(set_to_none=True)

            # PFP-only training forward for NPN
            outputs = model.forward_pfp_train(x_price)
            main_loss, kl_div = compute_loss(
                outputs, target, likelihood=model.likelihood
            )
            total_loss = main_loss + beta * kl_div / dataset_size

            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config["grad_clip"])
            optimizer.step()

            batch_main_losses.append(main_loss.detach().item())

        avg_train_loss = float(np.mean(batch_main_losses))

        # EB update (per-layer) after burn-in
        eb_active = False
        if config.get("eb_enabled", False) and epoch >= config.get("eb_burnin_epochs", 10):
            eb_active = True
            for layer in model.bnn_layers:
                layer.eb_update(beta=beta)

        # Diagnostics
        kl, post_std, prior_var, _ = get_diagnostics(model)

        # Validation
        val_metrics = evaluate_model(model, val_loader, device, asset_stats, config)
        val_corr = val_metrics["main_correlation"]
        val_loss = val_metrics["val_loss"]
        val_dir = val_metrics["directional_accuracy"]

        traj["epoch"].append(epoch)
        traj["eb"].append(eb_active)
        traj["train_loss"].append(avg_train_loss)
        traj["kl"].append(kl)
        traj["post_std"].append(post_std)
        traj["prior_var"].append(prior_var)
        traj["beta"].append(beta)
        traj["val_corr"].append(val_corr)
        traj["val_loss"].append(val_loss)
        traj["val_dir_acc"].append(val_dir)

        print(
            f"{epoch:>3d} {'Y' if eb_active else '.':>2} | "
            f"{avg_train_loss:>11.6f} {kl:>11.4e} {post_std:>10.6f} "
            f"{prior_var:>11.4e} {beta:>9.5f} | "
            f"{val_corr:>9.4f} {val_loss:>10.6f} {val_dir:>11.4f}"
        )

    # --- Trajectory summary ---
    print("\n=== Trajectory summary ===")
    print(f"train_loss:  {traj['train_loss'][0]:.6f} -> {traj['train_loss'][-1]:.6f}")
    print(f"KL:          {traj['kl'][0]:.4e} -> {traj['kl'][-1]:.4e}")
    print(f"post_std:    {traj['post_std'][0]:.6f} -> {traj['post_std'][-1]:.6f}")
    print(f"prior_var:   {traj['prior_var'][0]:.4e} -> {traj['prior_var'][-1]:.4e}")
    print(f"val_corr:    {traj['val_corr'][0]:.4f} -> {traj['val_corr'][-1]:.4f}")
    print(f"val_dir_acc: {traj['val_dir_acc'][0]:.4f} -> {traj['val_dir_acc'][-1]:.4f}")
    eb_count = sum(traj["eb"])
    print(f"EB active:   {eb_count}/{config['epochs']} epochs")

    _, _, _, lpv_final = get_diagnostics(model)
    print(f"\nPer-layer prior_var (final): {[f'{v:.4e}' for v in lpv_final]}")

    # --- Posterior collapse check ---
    init_softplus_rho = float(F.softplus(torch.tensor(config["rho_init"])).item())
    print(f"\nsoftplus(rho_init={config['rho_init']}) = {init_softplus_rho:.6f}")
    ratio = traj["post_std"][-1] / max(init_softplus_rho, 1e-12)
    print(f"final post_std / init softplus = {ratio:.4f}x")
    if traj["post_std"][-1] < init_softplus_rho * 1.2:
        print("  => posterior near init (may indicate weak learning signal)")
    elif traj["post_std"][-1] > init_softplus_rho * 3.0:
        print("  => posterior expanded substantially")
    else:
        print("  => posterior moderately above init")

    # ============== FINAL EVALUATION ==============
    print("\n" + "=" * 70)
    print("FINAL EVALUATION")
    print("=" * 70)

    # 1) Deterministic PFP predictions
    means, stds, targets = collect_pfp_predictions(model, val_loader, device)
    valid = (
        np.isfinite(means) & np.isfinite(stds)
        & np.isfinite(targets) & (stds > 1e-12)
    )
    m, s, y = means[valid], stds[valid], targets[valid]
    print(f"Valid PFP predictions: {len(m):,} / {len(means):,}")

    # 2) Correlation
    corr = float(np.corrcoef(m, y)[0, 1]) if len(m) > 1 else 0.0

    # 3) Direction accuracy (sign agreement on nonzero targets)
    nonzero = np.abs(y) > 1e-12
    dir_acc = float((np.sign(m[nonzero]) == np.sign(y[nonzero])).mean()) if nonzero.any() else 0.0

    print(f"\nCorrelation (predicted vs actual):   {corr:.4f}")
    print(f"Direction accuracy (sign agreement): {dir_acc:.4f}")

    # 4) Calibration (1-sigma and 2-sigma coverage)
    cov_1s = float(((y >= m - s) & (y <= m + s)).mean())
    cov_2s = float(((y >= m - 2 * s) & (y <= m + 2 * s)).mean())
    print(f"\nCalibration (raw PFP scale=1.0):")
    print(f"  1-sigma coverage: {cov_1s:.4f}  (ideal: 0.6827)")
    print(f"  2-sigma coverage: {cov_2s:.4f}  (ideal: 0.9545)")

    # 4b) Calibration after CRPS-optimal scaling
    scale, crps = calibrate_uncertainty(model, val_loader, device)
    s_cal = s * scale
    cov_1s_cal = float(((y >= m - s_cal) & (y <= m + s_cal)).mean())
    cov_2s_cal = float(((y >= m - 2 * s_cal) & (y <= m + 2 * s_cal)).mean())
    print(f"\nCalibration (CRPS-optimal scale={scale:.3f}, crps={crps:.6f}):")
    print(f"  1-sigma coverage: {cov_1s_cal:.4f}  (ideal: 0.6827)")
    print(f"  2-sigma coverage: {cov_2s_cal:.4f}  (ideal: 0.9545)")

    # 5) Uncertainty informativeness (std when correct vs wrong)
    errors = np.abs(y - m)
    median_err = np.median(errors)
    correct_mask = errors < median_err
    wrong_mask = ~correct_mask
    std_when_correct = float(s[correct_mask].mean()) if correct_mask.any() else 0.0
    std_when_wrong = float(s[wrong_mask].mean()) if wrong_mask.any() else 0.0

    # High-vs-low uncertainty error ratio
    median_s = np.median(s)
    low_unc = s < median_s
    high_unc = ~low_unc
    if low_unc.any() and high_unc.any():
        err_low_unc = float(errors[low_unc].mean())
        err_high_unc = float(errors[high_unc].mean())
        info_ratio = err_high_unc / max(err_low_unc, 1e-12)
    else:
        err_low_unc = err_high_unc = 0.0
        info_ratio = 1.0

    print(f"\nUncertainty informativeness:")
    print(f"  std when correct:  {std_when_correct:.6f}")
    print(f"  std when wrong:    {std_when_wrong:.6f}")
    print(f"  ratio (wrong/correct): {std_when_wrong / max(std_when_correct, 1e-12):.4f}")
    print(f"  error low-unc:     {err_low_unc:.6f}")
    print(f"  error high-unc:    {err_high_unc:.6f}")
    print(f"  informativeness ratio (high/low): {info_ratio:.4f}  (>1.1 = informative)")

    # ============== BASELINE COMPARISON ==============
    print("\n" + "=" * 70)
    print("BASELINE COMPARISON")
    print("=" * 70)
    print(f"{'Method':<42} {'Corr':>8} {'DirAcc':>8}")
    print("-" * 60)
    print(f"{'Previous BNN (pre-fixes, reported)':<42} {'0.0210':>8} {'0.5100':>8}")
    print(f"{'Last-value baseline (reported)':<42} {'0.1980':>8} {'n/a':>8}")
    print(f"{'Current BNN (microstructure + 5 fixes)':<42} {corr:>8.4f} {dir_acc:>8.4f}")

    # ============== VERDICT ==============
    print("\n" + "=" * 70)
    print("VERDICT")
    print("=" * 70)
    beats_prev_bnn = corr > 0.021
    beats_prev_acc = dir_acc > 0.51
    beats_lastval = corr > 0.198
    print(f"corr > prev BNN (0.021):                {'YES' if beats_prev_bnn else 'NO'}  ({corr:.4f})")
    print(f"dir_acc > prev BNN (0.51):              {'YES' if beats_prev_acc else 'NO'}  ({dir_acc:.4f})")
    print(f"corr > last-value baseline (0.198):     {'YES' if beats_lastval else 'NO'}  ({corr:.4f})")
    print(f"uncertainty informative (ratio > 1.1):  {'YES' if info_ratio > 1.1 else 'NO'}  ({info_ratio:.4f})")


if __name__ == "__main__":
    main()
