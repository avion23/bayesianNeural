#!/usr/bin/env python3
"""Diagnose posterior collapse in the BNN VariationalLayer.

Trains on BTC data for 10 epochs, logging:
- KL divergence per epoch
- Posterior std (softplus(rho)) per epoch
- Prior var per epoch
- Train loss per epoch
- Val correlation per epoch

Then runs full evaluation with direction accuracy, correlation, calibration,
and uncertainty informativeness.  Compares to a trivial baseline.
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
from src.training.core import evaluate_model, calibrate_uncertainty
from src.data_preparation import prepare_tensors
from src.utils import compute_loss, compute_metrics, beta_schedule


def log_epoch_diagnostics(epoch, model, train_loss, val_metrics, beta, kl_value, posterior_std, prior_var):
    print(
        f"Epoch {epoch:3d} | "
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
    # KL divergence
    kl = model.kl_divergence().item()

    # Posterior std: softplus(rho) averaged across all layers
    post_std = model.posterior_width_diagnostics()

    # Prior var: from first layer (all layers share via EB)
    prior_var = model.bnn_layers[0].prior_var.item()

    return kl, post_std, prior_var


def run_diagnostics():
    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    btc_file = "data/processed/btc_training.csv"
    if not os.path.exists(btc_file):
        print(f"BTC data not found at {btc_file}")
        sys.exit(1)

    # Config: gaussian likelihood, 10 epochs, default architecture
    config = get_default_config()
    config.update({
        "epochs": 10,
        "likelihood": "gaussian",
        "activation": "leaky_relu",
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
        activation=config.get("activation", "leaky_relu"),
        rho_init=config.get("rho_init", -3.0),
    ).to(device)

    # Count parameters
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
    optimizer = torch.optim.AdamW([
        {"params": mu_params, "weight_decay": 0.0},
        {"params": rho_params, "weight_decay": 0.0},
    ], lr=config["learning_rate"])

    # Training loop with diagnostics
    print("\n--- Training with per-epoch diagnostics ---")
    print(f"{'Epoch':>5} | {'train_loss':>12} | {'KL':>12} | {'post_std':>10} | {'prior_var':>12} | {'val_corr':>10} | {'val_loss':>12} | {'beta':>10}")
    print("-" * 105)

    kl_trajectory = []
    post_std_trajectory = []
    prior_var_trajectory = []
    train_loss_trajectory = []
    val_corr_trajectory = []
    beta_trajectory = []

    for epoch in range(config["epochs"]):
        model.train()

        # Beta schedule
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

            # Forward pass (stochastic: sample=True by default)
            outputs = model(x_price)
            main_loss, kl_div = compute_loss(outputs, target, likelihood=model.likelihood)
            total_loss = main_loss + beta * kl_div / len(train_loader.dataset)

            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config["grad_clip"])
            optimizer.step()

            epoch_losses.append(main_loss.detach().item())
            epoch_kls.append(kl_div.detach().item())

        avg_train_loss = np.mean(epoch_losses)
        avg_kl = np.mean(epoch_kls)

        # Diagnostics
        kl, post_std, prior_var = get_diagnostics(model)

        # Validation
        val_metrics = evaluate_model(model, val_loader, device, asset_stats, config)
        val_corr = val_metrics.get("main_correlation", 0.0)
        val_loss = val_metrics.get("val_loss", 0.0)

        # Store trajectories
        kl_trajectory.append(kl)
        post_std_trajectory.append(post_std)
        prior_var_trajectory.append(prior_var)
        train_loss_trajectory.append(avg_train_loss)
        val_corr_trajectory.append(val_corr)
        beta_trajectory.append(beta)

        log_epoch_diagnostics(epoch, model, avg_train_loss, val_metrics, beta, kl, post_std, prior_var)

    # Summary of trajectories
    print("\n--- KL Divergence Trajectory ---")
    for i, kl in enumerate(kl_trajectory):
        print(f"  Epoch {i}: {kl:.6e}")

    print("\n--- Posterior Std Trajectory (softplus(rho) avg) ---")
    for i, ps in enumerate(post_std_trajectory):
        print(f"  Epoch {i}: {ps:.6f}")

    print("\n--- Prior Variance Trajectory ---")
    for i, pv in enumerate(prior_var_trajectory):
        print(f"  Epoch {i}: {pv:.6e}")

    # Check for collapse
    print("\n--- Collapse Analysis ---")
    kl_start = kl_trajectory[0]
    kl_end = kl_trajectory[-1]
    post_start = post_std_trajectory[0]
    post_end = post_std_trajectory[-1]
    prior_start = prior_var_trajectory[0]
    prior_end = prior_var_trajectory[-1]

    print(f"KL divergence: {kl_start:.6e} -> {kl_end:.6e} (ratio: {kl_end / max(kl_start, 1e-30):.2f}x)")
    print(f"Posterior std: {post_start:.6f} -> {post_end:.6f}")
    print(f"Prior var:     {prior_start:.6e} -> {prior_end:.6e}")

    # Posterior std starts at softplus(-3.0) ~ 0.049
    # If it stays near 0.049 or decreases, posterior collapsed to prior
    # If it grows, posterior is learning
    initial_softplus_rho = F.softplus(torch.tensor(-3.0)).item()
    print(f"\nInitial softplus(rho_init=-3.0) = {initial_softplus_rho:.6f}")
    print(f"Posterior std ratio to init: {post_end / initial_softplus_rho:.4f}")

    if post_end < initial_softplus_rho * 1.5:
        print("=> POSTERIOR LIKELY COLLAPSED: std barely above initial")
    elif post_end > initial_softplus_rho * 3.0:
        print("=> POSTERIOR IS EXPANDING: std significantly above initial")
    else:
        print("=> POSTERIOR UNCLEAR: std slightly above initial")

    if abs(kl_end) < 0.01:
        print("=> KL NEAR ZERO: probabilistic part may not be contributing")
    elif kl_end > kl_start * 1.5:
        print("=> KL IS GROWING: posterior diverging from prior")
    else:
        print("=> KL STABLE or SHRINKING")

    # Full evaluation
    print("\n--- Full Evaluation ---")
    model.eval()
    val_metrics = evaluate_model(model, val_loader, device, asset_stats, config)
    print(f"Directional accuracy: {val_metrics.get('directional_accuracy', 0.0):.4f}")
    print(f"Correlation: {val_metrics.get('main_correlation', 0.0):.4f}")
    print(f"Long/short edge: {val_metrics.get('long_short_edge', 0.0):.4f}")
    print(f"Strategy net return: {val_metrics.get('strategy_net_return', 0.0):.6f}")
    print(f"Trade coverage: {val_metrics.get('trade_coverage', 0.0):.4f}")
    print(f"Strategy threshold: {val_metrics.get('strategy_threshold', 0.0):.6f}")

    # Calibration check via PFP if possible
    if config.get("activation") == "npn":
        print("\n--- Calibration (PFP) ---")
        scale, crps = calibrate_uncertainty(model, val_loader, device)
        print(f"Uncertainty scale: {scale:.4f}")
        print(f"CRPS: {crps:.6f}")
    else:
        # MC-based calibration
        print("\n--- Calibration (MC sampling) ---")
        model.eval()
        all_means, all_stds, all_targets = [], [], []
        with torch.no_grad():
            for x_price, target in val_loader:
                x_price = x_price.to(device)
                # Run multiple stochastic passes
                mc_means = []
                for _ in range(20):
                    out = model(x_price, sample=True)
                    mc_means.append(out["mean"])
                mc_means = torch.stack(mc_means)
                mean_pred = mc_means.mean(dim=0)
                epistemic_var = mc_means.var(dim=0, unbiased=True)
                # Also get aleatoric from one pass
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

        # Coverage at 1-sigma and 2-sigma
        cov_1s = ((all_targets >= all_means - all_stds) & (all_targets <= all_means + all_stds)).mean()
        cov_2s = ((all_targets >= all_means - 2 * all_stds) & (all_targets <= all_means + 2 * all_stds)).mean()
        print(f"1-sigma coverage: {cov_1s:.4f} (expected ~0.68)")
        print(f"2-sigma coverage: {cov_2s:.4f} (expected ~0.95)")

        # Uncertainty informativeness: is the model more uncertain when wrong?
        errors = np.abs(all_targets - all_means)
        median_error = np.median(errors)
        low_unc_mask = all_stds < np.median(all_stds)
        high_unc_mask = all_stds >= np.median(all_stds)
        if low_unc_mask.sum() > 0 and high_unc_mask.sum() > 0:
            mean_err_low_unc = errors[low_unc_mask].mean()
            mean_err_high_unc = errors[high_unc_mask].mean()
            print(f"Mean error (low uncertainty): {mean_err_low_unc:.6f}")
            print(f"Mean error (high uncertainty): {mean_err_high_unc:.6f}")
            print(f"Uncertainty informativeness ratio: {mean_err_high_unc / max(mean_err_low_unc, 1e-10):.4f}")
            if mean_err_high_unc > mean_err_low_unc * 1.1:
                print("=> UNCERTAINTY IS INFORMATIVE: model is more uncertain when wrong")
            else:
                print("=> UNCERTAINTY NOT INFORMATIVE: uncertainty doesn't predict errors")

    # Baseline comparison
    print("\n--- Baseline Comparison ---")
    # Trivial baseline: predict 0 (majority class for centered returns)
    # On validation set, compute metrics for zero-prediction baseline
    all_targets_list = []
    for _, target in val_loader:
        all_targets_list.append(target)
    all_targets_flat = torch.cat(all_targets_list)

    # Zero prediction baseline
    zero_preds = torch.zeros_like(all_targets_flat)
    baseline_corr = np.corrcoef(zero_preds.numpy(), all_targets_flat.numpy())[0, 1] if len(all_targets_flat) > 1 else 0.0
    baseline_dir_acc = ((zero_preds * all_targets_flat) > 0).float().mean().item()

    # Last-value baseline (predict previous return as next return)
    # Shift targets by 1
    if len(all_targets_flat) > 1:
        last_val_preds = all_targets_flat[:-1]
        last_val_targets = all_targets_flat[1:]
        last_val_corr = np.corrcoef(last_val_preds.numpy(), last_val_targets.numpy())[0, 1]
        last_val_dir_acc = ((last_val_preds * last_val_targets) > 0).float().mean().item()
    else:
        last_val_corr = 0.0
        last_val_dir_acc = 0.5

    print(f"Zero-prediction baseline: corr={baseline_corr:.4f}, dir_acc={baseline_dir_acc:.4f}")
    print(f"Last-value baseline:      corr={last_val_corr:.4f}, dir_acc={last_val_dir_acc:.4f}")
    print(f"BNN model:                corr={val_metrics.get('main_correlation', 0.0):.4f}, dir_acc={val_metrics.get('directional_accuracy', 0.0):.4f}")

    # Stochastic forward path analysis
    print("\n--- Stochastic Forward Path Analysis ---")
    print("The training loop in core.py calls model(x_price) with sample=True (default).")
    print("This means each training forward pass samples different weights via:")
    print("  out = mean + activation_std * noise")
    print("This is MC-style weight noise, NOT the deterministic PFP path.")
    print(f"forward_pfp_train() exists but is NOT used in the default training loop.")
    print(f"The stochastic sampling adds noise to every forward pass during training,")
    print(f"which may prevent convergence of the posterior parameters.")

    # Check if forward_pfp_train is used anywhere
    import inspect
    from src.training import core as training_core
    source = inspect.getsource(training_core)
    if "forward_pfp_train" in source:
        print("=> forward_pfp_train IS referenced in training core")
    else:
        print("=> forward_pfp_train is NOT referenced in training core")
        print("   Only the stochastic forward() path is used for training.")

    return {
        "kl_trajectory": kl_trajectory,
        "post_std_trajectory": post_std_trajectory,
        "prior_var_trajectory": prior_var_trajectory,
        "train_loss_trajectory": train_loss_trajectory,
        "val_corr_trajectory": val_corr_trajectory,
        "beta_trajectory": beta_trajectory,
        "val_metrics": val_metrics,
    }


if __name__ == "__main__":
    run_diagnostics()
