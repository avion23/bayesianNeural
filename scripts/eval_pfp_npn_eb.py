#!/usr/bin/env python3
"""Evaluate BNN with deterministic PFP training + Empirical Bayes.

Trains on BTC data for 15 epochs with:
- NPN activation (deterministic PFP forward path)
- EB updates enabled (eb_burnin_epochs=3)
- Per-epoch logging: KL, posterior std, prior var, train loss, val corr

Then runs full evaluation:
- Direction accuracy vs baseline
- Correlation vs baseline
- Calibration (1-sigma and 2-sigma coverage)
- Uncertainty informativeness (std when correct vs wrong)
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import torch.nn.functional as F
import numpy as np
import time
from torch.utils.data import DataLoader, TensorDataset

from src.models import BNN
from src.training.config import get_default_config, validate_config
from src.training.core import evaluate_model, calibrate_uncertainty, run_training
from src.data_preparation import prepare_tensors
from src.utils import compute_loss, compute_metrics, beta_schedule


def log_epoch_diagnostics(epoch, model, train_loss, val_metrics, beta, kl_value, posterior_std, prior_var, eb_active):
    eb_marker = " [EB]" if eb_active else ""
    print(
        f"Epoch {epoch:3d}{eb_marker} | "
        f"train_loss={train_loss:.6f} | "
        f"kl={kl_value:.6e} | "
        f"post_std={posterior_std:.6f} | "
        f"prior_var={prior_var:.6e} | "
        f"val_corr={val_metrics.get('main_correlation', 0.0):.4f} | "
        f"val_loss={val_metrics.get('val_loss', 0.0):.6f} | "
        f"beta={beta:.6f}"
    )


def get_diagnostics(model):
    """Extract diagnostic quantities from the model."""
    kl = model.kl_divergence().item()
    post_std = model.posterior_width_diagnostics()
    prior_var = model.bnn_layers[0].prior_var.item()
    return kl, post_std, prior_var


def evaluate_calibration_pfp(model, val_loader, device):
    """Calibration via PFP uncertainty scale + coverage diagnostics."""
    scale, crps = calibrate_uncertainty(model, val_loader, device)
    return scale, crps


def evaluate_calibration_mc(model, val_loader, device, n_samples=20):
    """MC-based calibration for non-NPN models."""
    model.eval()
    all_means, all_stds, all_targets = [], [], []
    with torch.no_grad():
        for x_price, target in val_loader:
            x_price = x_price.to(device)
            mc_means = []
            for _ in range(n_samples):
                out = model(x_price, sample=True)
                mc_means.append(out["mean"])
            mc_means = torch.stack(mc_means)
            mean_pred = mc_means.mean(dim=0)
            epistemic_var = mc_means.var(dim=0, unbiased=True)
            out = model(x_price, sample=True)
            if "log_var" in out:
                aleatoric_var = out["log_var"].exp()
            else:
                aleatoric_var = torch.zeros_like(mean_pred)
            total_var = epistemic_var + aleatoric_var
            total_std = torch.sqrt(total_var + 1e-8)
            all_means.append(mean_pred.cpu())
            all_stds.append(total_std.cpu())
            all_targets.append(target.cpu())

    all_means = torch.cat(all_means).numpy().ravel()
    all_stds = torch.cat(all_stds).numpy().ravel()
    all_targets = torch.cat(all_targets).numpy().ravel()

    cov_1s = float(((all_targets >= all_means - all_stds) & (all_targets <= all_means + all_stds)).mean())
    cov_2s = float(((all_targets >= all_means - 2 * all_stds) & (all_targets <= all_means + 2 * all_stds)).mean())
    return cov_1s, cov_2s, all_means, all_stds, all_targets


def evaluate_uncertainty_informativeness(all_means, all_stds, all_targets):
    """Check if uncertainty is higher when predictions are wrong."""
    errors = np.abs(all_targets - all_means)
    median_std = np.median(all_stds)
    low_unc_mask = all_stds < median_std
    high_unc_mask = all_stds >= median_std

    if low_unc_mask.sum() == 0 or high_unc_mask.sum() == 0:
        return None

    mean_err_low = errors[low_unc_mask].mean()
    mean_err_high = errors[high_unc_mask].mean()
    ratio = mean_err_high / max(mean_err_low, 1e-10)

    # Also compute: std of correct vs incorrect predictions
    correct_mask = errors < np.median(errors)
    incorrect_mask = errors >= np.median(errors)

    std_when_correct = all_stds[correct_mask].mean() if correct_mask.sum() > 0 else 0.0
    std_when_wrong = all_stds[incorrect_mask].mean() if incorrect_mask.sum() > 0 else 0.0

    return {
        "mean_err_low_unc": float(mean_err_low),
        "mean_err_high_unc": float(mean_err_high),
        "informativeness_ratio": float(ratio),
        "std_when_correct": float(std_when_correct),
        "std_when_wrong": float(std_when_wrong),
        "is_informative": ratio > 1.1,
    }


def run_evaluation():
    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    btc_file = "data/processed/btc_training.csv"
    if not os.path.exists(btc_file):
        print(f"BTC data not found at {btc_file}")
        sys.exit(1)

    # Config: NPN activation, gaussian likelihood, 15 epochs, EB enabled
    config = get_default_config()
    config.update({
        "epochs": 15,
        "likelihood": "gaussian",
        "activation": "npn",
        "prior_std": 0.5,
        "rho_init": -3.0,
        "beta_schedule": "cosine",
        "max_beta": 0.1,
        "beta_warmup_epochs": 3,
        "hidden_size": 128,
        "window_size": 30,
        "batch_size": 256,
        "learning_rate": 0.003,
        "eval_interval": 1,
        "num_threads": 1,
        "grad_clip": 1.0,
        # EB config
        "eb_enabled": True,
        "eb_burnin_epochs": 3,
    })
    config = validate_config(config)

    # Prepare data
    print("Loading and preprocessing BTC data...")
    t0 = time.time()
    train_tensors, val_tensors, asset_stats = prepare_tensors([btc_file], config)
    print(f"Data prepared in {time.time() - t0:.1f}s")

    train_dataset = TensorDataset(train_tensors[0], train_tensors[1])
    val_dataset = TensorDataset(val_tensors[0], val_tensors[1])
    print(f"Train: {len(train_dataset)} samples, Val: {len(val_dataset)} samples")

    train_loader = DataLoader(train_dataset, batch_size=config["batch_size"], shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=config["batch_size"], shuffle=False, num_workers=2)

    # Create model
    model = BNN(
        window_size=config["window_size"],
        bnn_sizes=[config["hidden_size"], config["hidden_size"] // 2, 2],
        prior_std=config["prior_std"],
        likelihood=config["likelihood"],
        num_features=config.get("num_features", 5),
        activation=config.get("activation", "npn"),
        rho_init=config.get("rho_init", -3.0),
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    var_params = sum(p.numel() for n, p in model.named_parameters() if "rho" in n)
    print(f"Total params: {total_params}, Variational (rho) params: {var_params}")

    # Initial diagnostics
    print("\n--- Initial state (before training) ---")
    kl_init, post_std_init, prior_var_init = get_diagnostics(model)
    print(f"KL: {kl_init:.6e}, Posterior std: {post_std_init:.6f}, Prior var: {prior_var_init:.6e}")

    # Optimizer
    mu_params = [p for n, p in model.named_parameters() if "mu" in n]
    rho_params = [p for n, p in model.named_parameters() if "rho" in n]
    other_params = [p for n, p in model.named_parameters() if "mu" not in n and "rho" not in n]
    optimizer = torch.optim.AdamW([
        {"params": mu_params, "weight_decay": 0.0},
        {"params": rho_params, "weight_decay": 0.0},
        {"params": other_params, "weight_decay": 1e-5},
    ], lr=config["learning_rate"])

    # Training loop with diagnostics
    print("\n--- Training with per-epoch diagnostics (NPN + EB) ---")
    print(f"{'Epoch':>5} | {'train_loss':>12} | {'KL':>12} | {'post_std':>10} | {'prior_var':>12} | {'val_corr':>10} | {'val_loss':>12} | {'beta':>10} | {'EB':>3}")
    print("-" * 120)

    kl_trajectory = []
    post_std_trajectory = []
    prior_var_trajectory = []
    train_loss_trajectory = []
    val_corr_trajectory = []
    beta_trajectory = []
    eb_active_trajectory = []

    for epoch in range(config["epochs"]):
        model.train()
        model.prefill_noise(config["batch_size"])

        warmup_ratio = config["beta_warmup_epochs"] / config["epochs"]
        beta = beta_schedule(
            epoch, config["epochs"], len(train_loader.dataset),
            by="epoch", schedule_type=config["beta_schedule"],
            warmup_ratio=warmup_ratio, max_beta=config.get("max_beta", 1.0),
        )

        epoch_losses = []
        epoch_kls = []
        for x_price, target in train_loader:
            x_price, target = x_price.to(device), target.to(device)
            optimizer.zero_grad(set_to_none=True)

            # Deterministic PFP forward for NPN models
            if getattr(model, "activation_name", None) == "npn":
                outputs = model.forward_pfp_train(x_price)
            else:
                outputs = model(x_price)

            main_loss, kl_div = compute_loss(outputs, target, likelihood=model.likelihood)
            total_loss = main_loss + beta * kl_div / len(train_loader.dataset)

            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config["grad_clip"])
            optimizer.step()

            epoch_losses.append(main_loss.detach().item())
            epoch_kls.append(kl_div.detach().item())

        model.reset_noise_prefill()

        avg_train_loss = np.mean(epoch_losses)
        avg_kl = np.mean(epoch_kls)

        # EB update after burn-in
        eb_active = False
        if config.get("eb_enabled", False):
            eb_burnin = config.get("eb_burnin_epochs", 10)
            if epoch >= eb_burnin:
                eb_active = True
                for layer in model.bnn_layers:
                    layer.eb_update(beta=beta)

        # Diagnostics
        kl, post_std, prior_var = get_diagnostics(model)

        # Validation
        val_metrics = evaluate_model(model, val_loader, device, asset_stats, config)
        val_corr = val_metrics.get("main_correlation", 0.0)
        val_loss = val_metrics.get("val_loss", 0.0)

        kl_trajectory.append(kl)
        post_std_trajectory.append(post_std)
        prior_var_trajectory.append(prior_var)
        train_loss_trajectory.append(avg_train_loss)
        val_corr_trajectory.append(val_corr)
        beta_trajectory.append(beta)
        eb_active_trajectory.append(eb_active)

        log_epoch_diagnostics(epoch, model, avg_train_loss, val_metrics, beta, kl, post_std, prior_var, eb_active)

    # Summary of trajectories
    print("\n=== Trajectory Summary ===")
    print(f"KL divergence:      {kl_trajectory[0]:.6e} -> {kl_trajectory[-1]:.6e} (ratio: {kl_trajectory[-1] / max(kl_trajectory[0], 1e-30):.2f}x)")
    print(f"Posterior std:      {post_std_trajectory[0]:.6f} -> {post_std_trajectory[-1]:.6f}")
    print(f"Prior variance:     {prior_var_trajectory[0]:.6e} -> {prior_var_trajectory[-1]:.6e}")
    print(f"Train loss:         {train_loss_trajectory[0]:.6f} -> {train_loss_trajectory[-1]:.6f}")
    print(f"Val correlation:    {val_corr_trajectory[0]:.4f} -> {val_corr_trajectory[-1]:.4f}")
    print(f"EB active epochs:   {sum(eb_active_trajectory)}/{config['epochs']}")

    # Collapse analysis
    print("\n=== Collapse Analysis ===")
    initial_softplus_rho = F.softplus(torch.tensor(-3.0)).item()
    print(f"Initial softplus(rho_init=-3.0) = {initial_softplus_rho:.6f}")
    print(f"Posterior std ratio to init: {post_std_trajectory[-1] / initial_softplus_rho:.4f}")

    if post_std_trajectory[-1] < initial_softplus_rho * 1.5:
        print("=> POSTERIOR LIKELY COLLAPSED: std barely above initial")
    elif post_std_trajectory[-1] > initial_softplus_rho * 3.0:
        print("=> POSTERIOR IS EXPANDING: std significantly above initial")
    else:
        print("=> POSTERIOR UNCLEAR: std slightly above initial")

    if abs(kl_trajectory[-1]) < 0.01:
        print("=> KL NEAR ZERO: probabilistic part may not be contributing")
    elif kl_trajectory[-1] > kl_trajectory[0] * 1.5:
        print("=> KL IS GROWING: posterior diverging from prior")
    else:
        print("=> KL STABLE or SHRINKING")

    if eb_active_trajectory[-1]:
        prior_change = abs(prior_var_trajectory[-1] - prior_var_trajectory[0]) / prior_var_trajectory[0]
        print(f"EB: Prior variance changed by {prior_change:.4f} ({prior_var_trajectory[0]:.6e} -> {prior_var_trajectory[-1]:.6e})")
        if prior_change < 0.01:
            print("=> EB: Prior barely changed — posterior already matches prior")
        elif prior_var_trajectory[-1] > prior_var_trajectory[0]:
            print("=> EB: Prior INCREASED — posterior is wider than initial prior")
        else:
            print("=> EB: Prior DECREASED — posterior is tighter than initial prior")

    # Full evaluation
    print("\n=== Full Evaluation ===")
    model.eval()
    val_metrics = evaluate_model(model, val_loader, device, asset_stats, config)
    print(f"Directional accuracy: {val_metrics.get('directional_accuracy', 0.0):.4f}")
    print(f"Correlation:          {val_metrics.get('main_correlation', 0.0):.4f}")
    print(f"Long/short edge:      {val_metrics.get('long_short_edge', 0.0):.4f}")
    print(f"Strategy net return:  {val_metrics.get('strategy_net_return', 0.0):.6f}")
    print(f"Trade coverage:       {val_metrics.get('trade_coverage', 0.0):.4f}")
    print(f"Strategy threshold:  {val_metrics.get('strategy_threshold', 0.0):.6f}")
    print(f"KL divergence (final): {model.kl_divergence().item():.6e}")

    # Calibration
    print("\n=== Calibration (PFP) ===")
    scale, crps = calibrate_uncertainty(model, val_loader, device)
    print(f"Uncertainty scale: {scale:.4f}")
    print(f"CRPS: {crps:.6f}")

    # Compute coverage after calibration
    all_means_list, all_stds_list, all_targets_list = [], [], []
    with torch.no_grad():
        for x_price, target in val_loader:
            x_price = x_price.to(device)
            ws = model.window_size
            nf = model.num_features
            if x_price.dim() == 2:
                x_price = x_price.reshape(-1, ws, nf)
            pfp = model.predict_with_pfp(x_price)
            all_means_list.append(pfp["mean"].cpu())
            all_stds_list.append(pfp["total_std"].cpu())
            all_targets_list.append(target.cpu())

    all_means = torch.cat(all_means_list).numpy().ravel()
    all_stds = torch.cat(all_stds_list).numpy().ravel()
    all_targets = torch.cat(all_targets_list).numpy().ravel()

    valid = np.isfinite(all_means) & np.isfinite(all_stds) & np.isfinite(all_targets) & (all_stds > 1e-10)
    all_means_v = all_means[valid]
    all_stds_v = all_stds[valid]
    all_targets_v = all_targets[valid]

    cov_1s = float(((all_targets_v >= all_means_v - all_stds_v) & (all_targets_v <= all_means_v + all_stds_v)).mean())
    cov_2s = float(((all_targets_v >= all_means_v - 2 * all_stds_v) & (all_targets_v <= all_means_v + 2 * all_stds_v)).mean())
    print(f"1-sigma coverage: {cov_1s:.4f} (expected ~0.683)")
    print(f"2-sigma coverage: {cov_2s:.4f} (expected ~0.954)")

    # Uncertainty informativeness
    print("\n=== Uncertainty Informativeness ===")
    unc_info = evaluate_uncertainty_informativeness(all_means_v, all_stds_v, all_targets_v)
    if unc_info:
        print(f"Mean error (low uncertainty):  {unc_info['mean_err_low_unc']:.6f}")
        print(f"Mean error (high uncertainty): {unc_info['mean_err_high_unc']:.6f}")
        print(f"Informativeness ratio:         {unc_info['informativeness_ratio']:.4f}")
        print(f"Std when correct:              {unc_info['std_when_correct']:.6f}")
        print(f"Std when wrong:                {unc_info['std_when_wrong']:.6f}")
        if unc_info["is_informative"]:
            print("=> UNCERTAINTY IS INFORMATIVE: model is more uncertain when wrong")
        else:
            print("=> UNCERTAINTY NOT INFORMATIVE: uncertainty doesn't predict errors")
    else:
        print("Could not compute informativeness (insufficient data)")

    # Baseline comparison
    print("\n=== Baseline Comparison ===")
    all_targets_list = []
    for _, target in val_loader:
        all_targets_list.append(target)
    all_targets_flat = torch.cat(all_targets_list)

    # Zero prediction baseline
    zero_preds = torch.zeros_like(all_targets_flat)
    baseline_corr = float(np.corrcoef(zero_preds.numpy(), all_targets_flat.numpy())[0, 1]) if len(all_targets_flat) > 1 else 0.0
    baseline_dir_acc = float(((zero_preds * all_targets_flat) > 0).float().mean().item())

    # Last-value baseline
    if len(all_targets_flat) > 1:
        last_val_preds = all_targets_flat[:-1]
        last_val_targets = all_targets_flat[1:]
        last_val_corr = float(np.corrcoef(last_val_preds.numpy(), last_val_targets.numpy())[0, 1])
        last_val_dir_acc = float(((last_val_preds * last_val_targets) > 0).float().mean().item())
    else:
        last_val_corr = 0.0
        last_val_dir_acc = 0.5

    print(f"{'Method':<35} {'Correlation':>12} {'Dir Accuracy':>14}")
    print("-" * 65)
    print(f"{'Zero-prediction baseline':<35} {baseline_corr:>12.4f} {baseline_dir_acc:>14.4f}")
    print(f"{'Last-value baseline':<35} {last_val_corr:>12.4f} {last_val_dir_acc:>14.4f}")
    print(f"{'BNN (NPN + PFP + EB)':<35} {val_metrics.get('main_correlation', 0.0):>12.4f} {val_metrics.get('directional_accuracy', 0.0):>14.4f}")

    # Previous stochastic baseline comparison
    print("\n=== Previous Stochastic Baseline Comparison ===")
    print(f"{'Method':<35} {'Correlation':>12} {'Dir Accuracy':>14}")
    print("-" * 65)
    print(f"{'Previous stochastic (reported)':<35} {'0.0110':>12} {'0.5100':>14}")
    print(f"{'Previous baseline (reported)':<35} {'0.1980':>12} {'N/A':>14}")
    print(f"{'Current deterministic PFP':<35} {val_metrics.get('main_correlation', 0.0):>12.4f} {val_metrics.get('directional_accuracy', 0.0):>14.4f}")
    print(f"{'Current zero-prediction':<35} {baseline_corr:>12.4f} {baseline_dir_acc:>14.4f}")

    # Summary
    print("\n=== FINAL SUMMARY ===")
    print(f"Training config: NPN activation, PFP deterministic training, EB enabled (burnin=3)")
    print(f"Epochs completed: {len(train_loss_trajectory)}")
    print(f"Final KL divergence: {kl_trajectory[-1]:.6e}")
    print(f"Final posterior std: {post_std_trajectory[-1]:.6f}")
    print(f"Final prior variance: {prior_var_trajectory[-1]:.6e}")
    print(f"Final val correlation: {val_corr_trajectory[-1]:.4f}")
    print(f"Final val loss: {val_metrics.get('val_loss', 0.0):.6f}")
    print(f"Direction accuracy: {val_metrics.get('directional_accuracy', 0.0):.4f}")
    print(f"Calibration scale: {scale:.4f}")
    print(f"1-sigma coverage: {cov_1s:.4f}")
    print(f"2-sigma coverage: {cov_2s:.4f}")
    if unc_info:
        print(f"Uncertainty informativeness: {'YES' if unc_info['is_informative'] else 'NO'} (ratio={unc_info['informativeness_ratio']:.4f})")
    print(f"")
    if val_metrics.get('main_correlation', 0.0) > 0.011:
        print(f"RESULT: Deterministic PFP IMPROVED correlation ({val_metrics.get('main_correlation', 0.0):.4f} > 0.011)")
    else:
        print(f"RESULT: Deterministic PFP did NOT improve correlation ({val_metrics.get('main_correlation', 0.0):.4f} <= 0.011)")

    return {
        "kl_trajectory": kl_trajectory,
        "post_std_trajectory": post_std_trajectory,
        "prior_var_trajectory": prior_var_trajectory,
        "train_loss_trajectory": train_loss_trajectory,
        "val_corr_trajectory": val_corr_trajectory,
        "beta_trajectory": beta_trajectory,
        "eb_active_trajectory": eb_active_trajectory,
        "val_metrics": val_metrics,
        "calibration_scale": scale,
        "calibration_crps": crps,
        "coverage_1sigma": cov_1s,
        "coverage_2sigma": cov_2s,
        "uncertainty_informativeness": unc_info,
    }


if __name__ == "__main__":
    run_evaluation()
