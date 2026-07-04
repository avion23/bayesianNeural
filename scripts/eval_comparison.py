#!/usr/bin/env python3
"""Quick comparison: NPN vs leaky_relu, with and without EB.

Runs 4 configurations for 15 epochs each on BTC data:
1. LeakyReLU (baseline, stochastic forward)
2. LeakyReLU + EB
3. NPN (PFP deterministic)
4. NPN + EB (PFP deterministic)

Logs per-epoch metrics and final evaluation for each.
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


def get_diagnostics(model):
    kl = model.kl_divergence().item()
    post_std = model.posterior_width_diagnostics()
    prior_var = model.bnn_layers[0].prior_var.item()
    return kl, post_std, prior_var


def run_single_experiment(name, config, train_tensors, val_tensors, asset_stats, device):
    """Train and evaluate a single configuration."""
    print(f"\n{'='*80}")
    print(f"EXPERIMENT: {name}")
    print(f"Config: activation={config['activation']}, eb_enabled={config.get('eb_enabled', False)}, lr={config['learning_rate']}")
    print(f"{'='*80}")

    train_dataset = TensorDataset(train_tensors[0], train_tensors[1])
    val_dataset = TensorDataset(val_tensors[0], val_tensors[1])
    train_loader = DataLoader(train_dataset, batch_size=config["batch_size"], shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=config["batch_size"], shuffle=False, num_workers=2)

    model = BNN(
        window_size=config["window_size"],
        bnn_sizes=[config["hidden_size"], config["hidden_size"] // 2, 2],
        prior_std=config["prior_std"],
        likelihood=config["likelihood"],
        num_features=config.get("num_features", 5),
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

    kl_traj, post_std_traj, prior_var_traj = [], [], []
    train_loss_traj, val_corr_traj = [], []

    print(f"{'Ep':>3} | {'loss':>9} | {'KL':>10} | {'post_std':>9} | {'prior_var':>10} | {'val_corr':>8} | {'beta':>8}")
    print("-" * 80)

    for epoch in range(config["epochs"]):
        model.train()
        if hasattr(model, 'prefill_noise'):
            model.prefill_noise(config["batch_size"])

        warmup_ratio = config["beta_warmup_epochs"] / config["epochs"]
        beta = beta_schedule(
            epoch, config["epochs"], len(train_loader.dataset),
            by="epoch", schedule_type=config["beta_schedule"],
            warmup_ratio=warmup_ratio, max_beta=config.get("max_beta", 1.0),
        )

        epoch_losses = []
        for x_price, target in train_loader:
            x_price, target = x_price.to(device), target.to(device)
            optimizer.zero_grad(set_to_none=True)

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

        if hasattr(model, 'reset_noise_prefill'):
            model.reset_noise_prefill()

        # EB update
        if config.get("eb_enabled", False):
            eb_burnin = config.get("eb_burnin_epochs", 10)
            if epoch >= eb_burnin:
                for layer in model.bnn_layers:
                    layer.eb_update(beta=beta)

        kl, post_std, prior_var = get_diagnostics(model)
        val_metrics = evaluate_model(model, val_loader, device, asset_stats, config)
        val_corr = val_metrics.get("main_correlation", 0.0)
        avg_loss = np.mean(epoch_losses)

        kl_traj.append(kl)
        post_std_traj.append(post_std)
        prior_var_traj.append(prior_var)
        train_loss_traj.append(avg_loss)
        val_corr_traj.append(val_corr)

        print(f"{epoch:3d} | {avg_loss:9.6f} | {kl:10.4e} | {post_std:9.6f} | {prior_var:10.6e} | {val_corr:8.4f} | {beta:8.6f}")

    # Final evaluation
    model.eval()
    val_metrics = evaluate_model(model, val_loader, device, asset_stats, config)

    # Calibration and coverage
    is_npn = config.get("activation") == "npn"
    if is_npn:
        scale, crps = calibrate_uncertainty(model, val_loader, device)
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
    else:
        # MC-based calibration for non-NPN
        scale, crps = 1.0, float("inf")
        model.eval()
        all_means_list, all_stds_list, all_targets_list = [], [], []
        with torch.no_grad():
            for x_price, target in val_loader:
                x_price = x_price.to(device)
                mc_means = []
                for _ in range(20):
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
                all_means_list.append(mean_pred.cpu())
                all_stds_list.append(total_std.cpu())
                all_targets_list.append(target.cpu())
        all_means = torch.cat(all_means_list).numpy().ravel()
        all_stds = torch.cat(all_stds_list).numpy().ravel()
        all_targets = torch.cat(all_targets_list).numpy().ravel()

    valid = np.isfinite(all_means) & np.isfinite(all_stds) & np.isfinite(all_targets) & (all_stds > 1e-10)
    m, s, t = all_means[valid], all_stds[valid], all_targets[valid]
    cov_1s = float(((t >= m - s) & (t <= m + s)).mean()) if len(m) > 0 else 0.0
    cov_2s = float(((t >= m - 2*s) & (t <= m + 2*s)).mean()) if len(m) > 0 else 0.0

    # Uncertainty informativeness
    unc_ratio = 1.0
    if len(m) > 10:
        errors = np.abs(t - m)
        median_std = np.median(s)
        low_mask = s < median_std
        high_mask = s >= median_std
        if low_mask.sum() > 0 and high_mask.sum() > 0:
            unc_ratio = errors[high_mask].mean() / max(errors[low_mask].mean(), 1e-10)

    print(f"\n--- {name} Final ---")
    print(f"  Correlation:        {val_metrics.get('main_correlation', 0.0):.4f}")
    print(f"  Direction accuracy: {val_metrics.get('directional_accuracy', 0.0):.4f}")
    print(f"  Val loss:           {val_metrics.get('val_loss', 0.0):.6f}")
    print(f"  KL divergence:      {model.kl_divergence().item():.4e}")
    print(f"  Posterior std:      {post_std_traj[-1]:.6f}")
    print(f"  Prior variance:     {prior_var_traj[-1]:.6e}")
    print(f"  Calibration scale:  {scale:.4f}")
    print(f"  1-sigma coverage:   {cov_1s:.4f}")
    print(f"  2-sigma coverage:   {cov_2s:.4f}")
    print(f"  Uncertainty ratio:  {unc_ratio:.4f}")

    return {
        "name": name,
        "correlation": val_metrics.get("main_correlation", 0.0),
        "direction_accuracy": val_metrics.get("directional_accuracy", 0.0),
        "val_loss": val_metrics.get("val_loss", 0.0),
        "kl_final": model.kl_divergence().item(),
        "post_std_final": post_std_traj[-1],
        "prior_var_final": prior_var_traj[-1],
        "calibration_scale": scale,
        "coverage_1sigma": cov_1s,
        "coverage_2sigma": cov_2s,
        "uncertainty_ratio": unc_ratio,
        "kl_trajectory": kl_traj,
        "post_std_trajectory": post_std_traj,
        "val_corr_trajectory": val_corr_traj,
    }


def main():
    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    btc_file = "data/processed/btc_training.csv"
    if not os.path.exists(btc_file):
        print(f"BTC data not found at {btc_file}")
        sys.exit(1)

    # Shared config
    base_config = get_default_config()
    base_config.update({
        "epochs": 15,
        "likelihood": "gaussian",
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

    # Prepare data once
    print("Loading BTC data...")
    t0 = time.time()
    train_tensors, val_tensors, asset_stats = prepare_tensors([btc_file], base_config)
    print(f"Data prepared in {time.time() - t0:.1f}s")

    # Define experiments
    experiments = []

    # 1. LeakyReLU baseline (stochastic forward)
    c1 = base_config.copy()
    c1["activation"] = "leaky_relu"
    c1["eb_enabled"] = False
    experiments.append(("LeakyReLU (stochastic)", c1))

    # 2. LeakyReLU + EB
    c2 = base_config.copy()
    c2["activation"] = "leaky_relu"
    c2["eb_enabled"] = True
    c2["eb_burnin_epochs"] = 3
    experiments.append(("LeakyReLU + EB", c2))

    # 3. NPN (PFP deterministic)
    c3 = base_config.copy()
    c3["activation"] = "npn"
    c3["eb_enabled"] = False
    experiments.append(("NPN (PFP deterministic)", c3))

    # 4. NPN + EB
    c4 = base_config.copy()
    c4["activation"] = "npn"
    c4["eb_enabled"] = True
    c4["eb_burnin_epochs"] = 3
    experiments.append(("NPN + EB (PFP deterministic)", c4))

    # Run all experiments
    results = []
    for name, config in experiments:
        config = validate_config(config)
        result = run_single_experiment(name, config, train_tensors, val_tensors, asset_stats, device)
        results.append(result)

    # Summary comparison table
    print("\n" + "=" * 90)
    print("COMPARISON SUMMARY")
    print("=" * 90)
    print(f"{'Method':<30} {'Corr':>8} {'DirAcc':>8} {'KL':>10} {'PostStd':>8} {'PriorVar':>10} {'Cov1s':>6} {'Cov2s':>6} {'UncRat':>7}")
    print("-" * 90)
    for r in results:
        print(f"{r['name']:<30} {r['correlation']:>8.4f} {r['direction_accuracy']:>8.4f} {r['kl_final']:>10.4e} {r['post_std_final']:>8.4f} {r['prior_var_final']:>10.6e} {r['coverage_1sigma']:>6.3f} {r['coverage_2sigma']:>6.3f} {r['uncertainty_ratio']:>7.3f}")

    # Previous baseline
    print(f"\n{'Previous stochastic (reported)':<30} {'0.0110':>8} {'0.5100':>8}")
    print(f"{'Last-value baseline':<30} {'0.1977':>8} {'0.5519':>8}")

    # Best method
    best = max(results, key=lambda r: abs(r["correlation"]))
    print(f"\nBest method by |correlation|: {best['name']} ({best['correlation']:.4f})")


if __name__ == "__main__":
    main()
