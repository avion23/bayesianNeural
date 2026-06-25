import torch
import polars as pl

import numpy as np
from torch.utils.data import DataLoader, ConcatDataset

from ..models import BNN
from ..data_preparation import prepare_tensors
from torch.utils.data import TensorDataset
from ..utils import (
    beta_schedule,
    compute_loss,
    compute_metrics,
    compute_threshold_sweep,
)

from .config import validate_config


def _batch_train_step(
    model, optimizer, x_price, target, dataset_size, beta, scaler=None,
    rho_params=None, rho_grad_clip=None, grad_clip=None,
):
    optimizer.zero_grad(set_to_none=True)

    with torch.autocast(device_type=x_price.device.type, enabled=(scaler is not None)):
        outputs = model(x_price)
        main_loss, kl_div = compute_loss(outputs, target, likelihood=model.likelihood)
        total_loss = main_loss + beta * kl_div / dataset_size

    # NaN guard: skip this batch instead of propagating bad gradients
    if not torch.isfinite(total_loss):
        return None

    if scaler is not None:
        scaler.scale(total_loss).backward()
        scaler.unscale_(optimizer)
        if grad_clip is not None and grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        if rho_grad_clip is not None and rho_params:
            torch.nn.utils.clip_grad_norm_(rho_params, rho_grad_clip)
        scaler.step(optimizer)
        scaler.update()
    else:
        total_loss.backward()
        if grad_clip is not None and grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        if rho_grad_clip is not None and rho_params:
            torch.nn.utils.clip_grad_norm_(rho_params, rho_grad_clip)
        optimizer.step()

    return total_loss.detach()




def evaluate_model(model, loader, device, asset_stats=None, config=None):
    model.eval()

    losses = []
    predictions_main = []
    actuals_main = []

    device_obj = torch.device(device)
    with torch.no_grad():
        for x_price, target in loader:
            x_price, target = x_price.to(device_obj), target.to(device_obj)
            outputs = model(x_price, sample=False)
            main_loss, kl_div = compute_loss(
                outputs, target, likelihood=model.likelihood
            )

            losses.append(main_loss)
            predictions_main.append(outputs["mean"])
            actuals_main.append(target)

    predictions_main = torch.cat(predictions_main)
    actuals_main = torch.cat(actuals_main)

    target_medians = None
    target_iqrs = None
    if asset_stats:
        target_medians = asset_stats.get("_val_target_medians")
        target_iqrs = asset_stats.get("_val_target_iqrs")

    config = config or {}
    val_metrics_dict = compute_metrics(
        predictions_main,
        actuals_main,
        target_medians=target_medians,
        target_iqrs=target_iqrs,
        fee_bps=config.get("fee_bps", 0.0),
        trade_threshold=config.get("trade_threshold", 0.0),
    )
    if not config.get("_skip_threshold_sweep", False):
        threshold_sweep = config.get("threshold_sweep") or [
            0.0,
            0.005,
            0.01,
            0.02,
            0.03,
            0.05,
            0.1,
        ]
        if threshold_sweep:
            sweep = compute_threshold_sweep(
                predictions_main,
                actuals_main,
                threshold_sweep,
                target_medians=target_medians,
                target_iqrs=target_iqrs,
                fee_bps=config.get("fee_bps", 0.0),
            )
            best_threshold_metrics = sweep["best_metrics"]
            val_metrics_dict.update(
                {
                    "strategy_gross_return": best_threshold_metrics["gross_return"],
                    "strategy_fee_return": best_threshold_metrics["fee_return"],
                    "strategy_net_return": best_threshold_metrics["net_return"],
                    "strategy_turnover": best_threshold_metrics["turnover"],
                    "trade_coverage": best_threshold_metrics["coverage"],
                    "strategy_threshold": sweep["best_threshold"],
                    "active_directional_accuracy": best_threshold_metrics[
                        "active_directional_accuracy"
                    ],
                    "active_trade_count": best_threshold_metrics["active_trade_count"],
                    "threshold_sweep": sweep["thresholds"],
                }
            )
        else:
            val_metrics_dict["strategy_threshold"] = config.get("trade_threshold", 0.0)
    else:
        # Skip threshold sweep during CMA fitness evaluation to prevent
        # fitting the threshold to the validation data it scores on.
        val_metrics_dict["strategy_threshold"] = 0.0
        val_metrics_dict["threshold_sweep"] = [0.0]
        # Recompute strategy metrics with fixed threshold=0
        fixed = compute_threshold_sweep(
            predictions_main,
            actuals_main,
            [0.0],
            target_medians=target_medians,
            target_iqrs=target_iqrs,
            fee_bps=config.get("fee_bps", 0.0),
        )
        fm = fixed["best_metrics"]
        val_metrics_dict.update({
            "strategy_gross_return": fm["gross_return"],
            "strategy_fee_return": fm["fee_return"],
            "strategy_net_return": fm["net_return"],
            "strategy_turnover": fm["turnover"],
            "trade_coverage": fm["coverage"],
            "active_directional_accuracy": fm["active_directional_accuracy"],
            "active_trade_count": fm["active_trade_count"],
        })

    return {
        "val_loss": torch.stack(losses).mean().item(),
        "main_correlation": np.nan_to_num(val_metrics_dict["correlation"]),
        "directional_accuracy": val_metrics_dict["directional_accuracy"],
        "long_short_edge": val_metrics_dict["long_short_edge"],
        "strategy_gross_return": val_metrics_dict["strategy_gross_return"],
        "strategy_fee_return": val_metrics_dict["strategy_fee_return"],
        "strategy_net_return": val_metrics_dict["strategy_net_return"],
        "strategy_turnover": val_metrics_dict["strategy_turnover"],
        "trade_coverage": val_metrics_dict["trade_coverage"],
        "strategy_threshold": val_metrics_dict["strategy_threshold"],
        "active_directional_accuracy": val_metrics_dict.get(
            "active_directional_accuracy", 0.0
        ),
        "active_trade_count": val_metrics_dict.get("active_trade_count", 0),
        "threshold_sweep": val_metrics_dict.get("threshold_sweep", []),
    }


def score_metrics(metrics, target_mode="delayed_reward"):
    if target_mode == "forward_return":
        # Single objective: net-of-fee return with coverage floor
        net_return = metrics.get("strategy_net_return", 0.0)
        coverage = metrics.get("trade_coverage", 0.0)
        min_coverage = 0.05  # 5% floor: must actually trade
        coverage_ratio = coverage / min_coverage if min_coverage > 0 else 1.0
        coverage_penalty = min(1.0, coverage_ratio)

        # Directional accuracy: penalize below random (0.5)
        active_dir = metrics.get("active_directional_accuracy", 0.5)
        dir_penalty = min(1.0, 2.0 * active_dir)
        # dir_penalty = 0.0 at da=0, 0.5 at da=0.25, 1.0 at da>=0.5

        return net_return * coverage_penalty * dir_penalty
    
    # delayed_reward: correlation-based but with coverage floor
    corr = metrics.get("main_correlation", 0.0)
    coverage = metrics.get("trade_coverage", 0.0)
    min_coverage = 0.05
    coverage_penalty = min(1.0, coverage / min_coverage) if min_coverage > 0 else 1.0
    return corr * coverage_penalty


@torch.no_grad()
def calibrate_uncertainty(model, val_loader, device):
    """Post-hoc calibration of PFP uncertainty (scale + min_std) via CRPS.

    Jointly optimizes a scalar ``scale`` and a ``min_std`` floor that the
    predicted std is clamped to. The floor fixes overconfident predictions
    when the posterior std collapses near zero. Both values are written back
    into model buffers (``uncertainty_scale``, ``min_pred_std``).

    Returns (scale, min_std, CRPS).
    """
    from scipy.optimize import minimize
    from scipy.stats import norm as sp_norm

    if not hasattr(model, "predict_with_pfp") or not hasattr(model, "uncertainty_scale"):
        return 1.0, 0.0, float("inf")

    was_training = model.training
    model.eval()
    model.uncertainty_scale.fill_(1.0)
    if hasattr(model, "min_pred_std"):
        model.min_pred_std.fill_(0.0)

    device_obj = torch.device(device)
    all_mean, all_std, all_target = [], [], []

    for x_price, target in val_loader:
        x_price = x_price.to(device_obj)
        target = target.to(device_obj)
        # Need 3D for PFP: (batch, window, features)
        ws = model.window_size
        nf = model.num_features
        if x_price.dim() == 2:
            x_price = x_price.reshape(-1, ws, nf)
        pfp = model.predict_with_pfp(x_price)
        all_mean.append(pfp["mean"].cpu())
        all_std.append(pfp["total_std"].cpu())
        all_target.append(target.cpu())

    mean_np = torch.cat(all_mean).numpy().ravel()
    std_np = torch.cat(all_std).numpy().ravel()
    target_np = torch.cat(all_target).numpy().ravel()

    valid = np.isfinite(mean_np) & np.isfinite(std_np) & np.isfinite(target_np) & (std_np > 1e-10)
    if valid.sum() < 10:
        return 1.0, 0.0, float("inf")

    mean_np = mean_np[valid]
    std_np = std_np[valid]
    target_np = target_np[valid]

    def crps_objective(params):
        scale, min_std = float(params[0]), float(params[1])
        s = np.maximum(std_np * scale, min_std)
        z = (target_np - mean_np) / (s + 1e-10)
        crps = s * (z * (2 * sp_norm.cdf(z) - 1) + 2 * sp_norm.pdf(z) - 1 / (np.pi ** 0.5))
        return crps.mean()

    result = minimize(
        crps_objective,
        x0=[1.5, 0.0],
        method="Nelder-Mead",
        options={"maxiter": 50, "xatol": 1e-4, "fatol": 1e-6},
    )
    scale = max(0.1, float(result.x[0]))
    min_std = max(0.0, float(result.x[1]))
    model.uncertainty_scale.fill_(scale)
    if hasattr(model, "min_pred_std"):
        model.min_pred_std.fill_(min_std)

    # Compute coverage diagnostics
    std_cal = np.maximum(std_np * scale, min_std)
    cov1 = float(((target_np >= mean_np - std_cal) & (target_np <= mean_np + std_cal)).mean())
    cov2 = float(((target_np >= mean_np - 2 * std_cal) & (target_np <= mean_np + 2 * std_cal)).mean())

    if was_training:
        model.train()

    return scale, min_std, result.fun


def run_training(
    config,
    asset_files = None,
    device = None,
    preloaded_data = None,
):
    config["likelihood"] = config.get("likelihood", "gaussian")
    config = validate_config(config)

    if device is None:
        if torch.backends.mps.is_available():
            device = "mps"
        elif torch.cuda.is_available():
            device = "cuda"
        else:
            device = "cpu"

    torch.set_float32_matmul_precision("high")

    device_obj = torch.device(device)
    
    if preloaded_data:
        train_dataset, val_dataset, asset_stats = preloaded_data
    else:
        train_tensors, val_tensors, asset_stats = prepare_tensors(asset_files, config)
        train_dataset = TensorDataset(train_tensors[0], train_tensors[1])
        val_dataset = TensorDataset(val_tensors[0], val_tensors[1])

    num_workers = int(config.get("num_workers", 2))
    train_loader = DataLoader(
        train_dataset,
        batch_size=config["batch_size"],
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=False,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config["batch_size"],
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=False,
    )

    model = BNN(
        window_size=config["window_size"],
        bnn_sizes=[
            config["hidden_size"],
            config["hidden_size"] // 2,
            (2 if config["likelihood"] == "gaussian" else 1),
        ],
        prior_std=config["prior_std"],
        likelihood=config["likelihood"],
        num_features=config.get("num_features", 5),
        activation=config.get("activation", "leaky_relu"),
        rho_init=config.get("rho_init", -3.0),
    ).to(device)

    mu_params = [p for n, p in model.named_parameters() if "mu" in n]
    rho_params = [p for n, p in model.named_parameters() if "rho" in n and "mu" not in n]
    other_params = [
        p for n, p in model.named_parameters()
        if "mu" not in n and "rho" not in n
    ]
    optimizer = torch.optim.AdamW(
        [
            {"params": mu_params, "weight_decay": 0.01},
            {"params": rho_params, "weight_decay": 0.0},  # rho must stay free; KL handles regularization
            {"params": other_params, "weight_decay": 0.01},
        ],
        lr=config["learning_rate"],
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.8, patience=10
    )
    scaler = torch.cuda.amp.GradScaler() if device == "cuda" else None
    grad_clip = config.get("grad_clip")
    rho_grad_clip = config.get("rho_grad_clip")

    history = {
        k: []
        for k in [
            "train_loss",
            "val_loss",
            "main_correlation",
            "combined_fitness",
            "beta_values",
            "learning_rates",
        ]
    }

    best_fitness = -float("inf")
    best_val_metrics = None
    best_train_loss = None
    best_state_dict = None
    plateau_counter = 0
    import time
    start_time = time.time()

    # Single-threaded BLAS is faster on CPU for our small matrices (thread-pool
    # sync overhead dominates compute). Save and restore around training so eval
    # can use the default thread count.
    saved_threads = torch.get_num_threads()
    eval_interval = config.get("eval_interval", 5)
    num_threads = config.get("num_threads", 1)
    is_cpu = device == "cpu"
    if is_cpu:
        torch.set_num_threads(num_threads)

    try:
        for epoch in range(config["epochs"]):
            model.train()

            beta_warmup_epochs = config.get("beta_warmup_epochs", 10)
            warmup_ratio = (
                beta_warmup_epochs / config["epochs"] if config["epochs"] > 0 else 0.0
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
                x_price, target = x_price.to(device_obj), target.to(device_obj)
                loss_tensor = _batch_train_step(
                    model,
                    optimizer,
                    x_price,
                    target,
                    len(train_loader.dataset),
                    beta,
                    scaler=scaler,
                    rho_params=rho_params,
                    rho_grad_clip=rho_grad_clip,
                    grad_clip=grad_clip,
                )
                if loss_tensor is None:
                    # NaN/Inf loss; optimizer step was skipped
                    continue
                epoch_train_losses.append(loss_tensor)

            is_last_epoch = epoch == config["epochs"] - 1
            should_eval = (epoch % eval_interval == 0) or is_last_epoch

            if should_eval:
                # Restore threads for evaluation
                if is_cpu:
                    torch.set_num_threads(saved_threads)
                val_metrics = evaluate_model(
                    model, val_loader, device, asset_stats, config
                )
                if is_cpu:
                    torch.set_num_threads(num_threads)
            else:
                # Reuse last val_metrics; still need history entries
                val_metrics = (
                    val_metrics if "val_metrics" in locals() else None
                )

            main_correlation = (
                val_metrics["main_correlation"] if val_metrics else 0.0
            )
            current_fitness = (
                score_metrics(val_metrics, config.get("target_mode"))
                if val_metrics
                else best_fitness
            )

            avg_train_loss = (
                torch.stack(epoch_train_losses).mean().item()
                if epoch_train_losses
                else float("nan")
            )
            history["train_loss"].append(avg_train_loss)
            history["val_loss"].append(
                val_metrics["val_loss"] if val_metrics else float("nan")
            )
            history["main_correlation"].append(main_correlation)
            history["combined_fitness"].append(current_fitness)
            history["beta_values"].append(beta)
            history["learning_rates"].append(optimizer.param_groups[0]["lr"])

            if should_eval and val_metrics is not None:
                scheduler.step(main_correlation)

            if should_eval and val_metrics is not None and current_fitness > best_fitness:
                best_fitness = current_fitness
                best_val_metrics = val_metrics.copy()
                best_train_loss = avg_train_loss
                best_state_dict = {
                    k: v.detach().clone() for k, v in model.state_dict().items()
                }
                plateau_counter = 0
            elif should_eval:
                plateau_counter += 1

            patience = config.get("patience", 30)
            if plateau_counter >= patience and epoch >= config.get("min_epochs", 10):
                break
    finally:
        if is_cpu:
            torch.set_num_threads(saved_threads)

    # Restore best model found during training so downstream eval/inference
    # uses the peak-fitness weights rather than the (possibly overfit) final ones.
    if best_state_dict is not None:
        model.load_state_dict(best_state_dict)

    final_val_metrics = best_val_metrics if best_val_metrics is not None else (
        val_metrics if "val_metrics" in locals() else {}
    )
    final_metrics = {
        "train_loss": best_train_loss if best_train_loss is not None else (history["train_loss"][-1] if history["train_loss"] else 0.0),
        "val_loss": final_val_metrics.get("val_loss", 0.0),
        "main_correlation": final_val_metrics.get("main_correlation", 0.0),
        "combined_fitness": best_fitness if best_fitness > -float("inf") else 0.0,
        "kl_divergence": model.kl_divergence().item() if hasattr(model, "kl_divergence") else 0.0,
        "directional_accuracy": final_val_metrics.get("directional_accuracy", 0.0),
        "long_short_edge": final_val_metrics.get("long_short_edge", 0.0),
        "strategy_gross_return": final_val_metrics.get("strategy_gross_return", 0.0),
        "strategy_fee_return": final_val_metrics.get("strategy_fee_return", 0.0),
        "strategy_net_return": final_val_metrics.get("strategy_net_return", 0.0),
        "strategy_turnover": final_val_metrics.get("strategy_turnover", 0.0),
        "trade_coverage": final_val_metrics.get("trade_coverage", 0.0),
        "strategy_threshold": final_val_metrics.get("strategy_threshold", 0.0),
        "active_directional_accuracy": final_val_metrics.get("active_directional_accuracy", 0.0),
        "active_trade_count": final_val_metrics.get("active_trade_count", 0),
        "threshold_sweep": final_val_metrics.get("threshold_sweep", []),
    }

    result = {
        "model": model,
        "config": config,
        "history": history,
        "final_metrics": final_metrics,
        "asset_stats": asset_stats,
        "duration": time.time() - start_time,
    }

    del train_loader, val_loader
    if device == "mps" and torch.backends.mps.is_available():
        torch.mps.empty_cache()
    elif device == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()

    return result
