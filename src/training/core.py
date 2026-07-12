import torch
import numpy as np
import os
import subprocess
from functools import lru_cache
from torch.utils.data import DataLoader

from ..models import BNN
from ..data_preparation import prepare_tensors
from torch.utils.data import TensorDataset
from ..utils import (
    beta_schedule,
    compute_loss,
    compute_metrics,
    compute_threshold_sweep,
)

from .config import return_horizon_factors, validate_config


@lru_cache(maxsize=1)
def _detect_physical_cores() -> int:
    """Detect performance cores. On Apple Silicon this is P-cores only.

    M-series chips have P-cores (perflevel0) and E-cores (perflevel1).
    We want P-core count for thread pinning — E-cores are too slow for
    tight training loops and cause contention.
    """
    try:
        for key in ("hw.perflevel0.physicalcpu", "hw.physicalcpu"):
            result = subprocess.run(
                ["sysctl", "-n", key],
                capture_output=True, text=True, timeout=5,
            )
            if result.returncode == 0 and result.stdout.strip():
                n = int(result.stdout.strip())
                if n > 0:
                    return n
    except Exception:
        pass
    return os.cpu_count() or 4


def _batch_train_step(
    model, optimizer, x_price, target, dataset_size, beta, scaler=None, config=None
):
    optimizer.zero_grad(set_to_none=True)

    with torch.autocast(device_type=x_price.device.type, enabled=(scaler is not None)):
        outputs = model.forward_pfp_train(x_price)
        main_loss, kl_div = compute_loss(outputs, target, likelihood=model.likelihood)
        total_loss = main_loss + beta * kl_div / dataset_size

    if not torch.isfinite(total_loss):
        raise FloatingPointError(
            "Non-finite training loss: "
            f"total={total_loss.detach().item()}, "
            f"likelihood={main_loss.detach().item()}, "
            f"kl={kl_div.detach().item()}, beta={beta}, "
            f"dataset_size={dataset_size}"
        )

    if scaler is not None:
        scaler.scale(total_loss).backward()
        scaler.unscale_(optimizer)
        _validate_and_clip_gradients(model, config)
        scaler.step(optimizer)
        scaler.update()
    else:
        total_loss.backward()
        _validate_and_clip_gradients(model, config)
        optimizer.step()

    return total_loss.detach()


def _assert_finite_gradients(model):
    invalid = [
        name for name, parameter in model.named_parameters()
        if parameter.grad is not None and not torch.isfinite(parameter.grad).all()
    ]
    if invalid:
        raise FloatingPointError(
            "Non-finite gradients in parameters: " + ", ".join(invalid[:8])
        )


def _validate_and_clip_gradients(model, config):
    grad_clip = 0.0 if config is None else config.get("grad_clip", 0.0)
    if grad_clip > 0:
        try:
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), grad_clip, error_if_nonfinite=True
            )
        except RuntimeError as error:
            _assert_finite_gradients(model)
            raise FloatingPointError("Non-finite gradients") from error
    else:
        _assert_finite_gradients(model)
    rho_grad_clip = 0.0 if config is None else config.get("rho_grad_clip", 0.0)
    if rho_grad_clip > 0:
        rho_params = [p for n, p in model.named_parameters() if "rho" in n]
        if rho_params:
            try:
                torch.nn.utils.clip_grad_norm_(
                    rho_params, rho_grad_clip, error_if_nonfinite=True
                )
            except RuntimeError as error:
                _assert_finite_gradients(model)
                raise FloatingPointError(
                    "Non-finite gradients in rho parameters"
                ) from error




def evaluate_model(model, loader, device, asset_stats=None, config=None):
    model.eval()

    losses = []
    predictions_main = []
    actuals_main = []
    probabilities_up = []

    device_obj = torch.device(device)
    with torch.no_grad():
        for x_price, target in loader:
            x_price, target = x_price.to(device_obj), target.to(device_obj)
            # Deterministic diagonal-ADF: local scalar moments are analytical,
            # while hidden covariance and non-Gaussian dependence are omitted.
            pfp = model.predict_with_pfp(x_price, include_intervals=False)
            outputs = {
                "mean": pfp["mean"],
                "log_var": pfp["total_var"].clamp_min(1e-8).log(),
                "location": pfp["location"],
                "student_t_scale": pfp["student_t_scale"],
                "student_t_df": pfp["student_t_df"],
                "kl": torch.tensor(0.0, device=device_obj),
            }
            main_loss, kl_div = compute_loss(
                outputs, target, likelihood=model.likelihood
            )

            losses.append(float(main_loss.item()))
            # Validation metrics require the full vectors, but not accelerator
            # residency. Transfer each batch immediately to bound device memory.
            predictions_main.append(outputs["mean"].detach().cpu())
            actuals_main.append(target.detach().cpu())
            probabilities_up.append(pfp["p_up"].reshape(-1).detach().cpu())

    predictions_main = torch.cat(predictions_main)
    actuals_main = torch.cat(actuals_main)
    probabilities_up = torch.cat(probabilities_up)

    target_medians = None
    target_iqrs = None
    if asset_stats:
        target_medians = asset_stats.get("_val_target_medians")
        target_iqrs = asset_stats.get("_val_target_iqrs")

    config = config or {}
    target_mode = config.get("target_mode", "forward_return")
    if target_mode in ("direction", "reversal"):
        binary_target = actuals_main.float()
    else:
        binary_target = (actuals_main > 0).float()
    directional_log_loss = torch.nn.functional.binary_cross_entropy(
        probabilities_up.clamp(1e-7, 1.0 - 1e-7), binary_target
    ).item()
    brier_score = torch.mean((probabilities_up - binary_target).square()).item()
    val_metrics_dict = compute_metrics(
        predictions_main,
        actuals_main,
        target_medians=target_medians,
        target_iqrs=target_iqrs,
        fee_bps=config.get("fee_bps", 0.0),
        trade_threshold=config.get("trade_threshold", 0.0),
    )
    if target_mode in ("direction", "reversal"):
        preds_np = predictions_main.cpu().numpy()
        targets_np = actuals_main.cpu().numpy()
        if target_mode == "reversal":
            valid = targets_np >= 0
            preds_np = preds_np[valid]
            targets_np = targets_np[valid]
        if len(targets_np) > 0:
            binary_preds = (preds_np > 0.5).astype(float)
            hit_rate = float((binary_preds == targets_np).mean())
            base_rate = float(targets_np.mean())
            val_metrics_dict["hit_rate"] = hit_rate
            val_metrics_dict["base_rate"] = base_rate
            val_metrics_dict["lift"] = hit_rate - base_rate
            val_metrics_dict["n_class_samples"] = len(targets_np)
    threshold_sweep = config.get("threshold_sweep", None)
    if threshold_sweep is None:
        threshold_sweep = [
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

    return {
        "val_loss": float(np.mean(losses)),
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
        "hit_rate": val_metrics_dict.get("hit_rate", None),
        "base_rate": val_metrics_dict.get("base_rate", None),
        "lift": val_metrics_dict.get("lift", None),
        "n_class_samples": val_metrics_dict.get("n_class_samples", None),
        "n_samples": int(actuals_main.numel()),
        "directional_log_loss": directional_log_loss,
        "brier_score": brier_score,
    }


def score_metrics(metrics, target_mode="forward_return"):
    if target_mode == "forward_return":
        # Single objective: net-of-fee return with coverage floor
        net_return = metrics.get("strategy_net_return", 0.0)
        coverage = metrics.get("trade_coverage", 0.0)
        min_coverage = 0.05  # 5% floor: must actually trade
        coverage_ratio = coverage / min_coverage if min_coverage > 0 else 1.0
        coverage_penalty = min(1.0, coverage_ratio)

        # Reward only active directional accuracy above random.
        active_dir = metrics.get("active_directional_accuracy", 0.5)
        direction_quality = max(0.0, 2.0 * (active_dir - 0.5))

        if net_return > 0.0:
            return net_return * coverage_penalty * direction_quality
        return net_return
    
    if target_mode in ("direction", "reversal"):
        hit_rate = metrics.get("hit_rate", 0.5)
        coverage = metrics.get("trade_coverage", 0.0)
        min_coverage = 0.05
        coverage_penalty = min(1.0, coverage / min_coverage) if min_coverage > 0 else 1.0
        # Reward hit rate above random (0.5), penalized by coverage
        return (hit_rate - 0.5) * coverage_penalty
    
    # delayed_reward: correlation-based but with coverage floor
    corr = metrics.get("main_correlation", 0.0)
    coverage = metrics.get("trade_coverage", 0.0)
    min_coverage = 0.05
    coverage_penalty = min(1.0, coverage / min_coverage) if min_coverage > 0 else 1.0
    return corr * coverage_penalty


@torch.no_grad()
def calibrate_uncertainty(model, val_loader, device):
    """Post-hoc calibration of PFP Student-t scale via exact CRPS.

    Finds the scalar that minimizes closed-form Student-t CRPS between the
    moment-matched predictive distribution and observed targets.
    Returns calibrated scale and CRPS value.
    """
    from scipy.optimize import minimize_scalar
    from ..probabilistic import student_t_crps_numpy

    if not hasattr(model, "predict_with_pfp") or not hasattr(model, "uncertainty_scale"):
        return 1.0, float("inf")

    was_training = model.training
    model.eval()
    model.uncertainty_scale.fill_(1.0)

    device_obj = torch.device(device)
    all_mean, all_scale, all_target = [], [], []
    df = None

    for x_price, target in val_loader:
        x_price = x_price.to(device_obj)
        target = target.to(device_obj)
        # Need 3D for PFP: (batch, window, features)
        ws = model.window_size
        nf = model.num_features
        if x_price.dim() == 2:
            x_price = x_price.reshape(-1, ws, nf)
        pfp = model.predict_with_pfp(x_price, include_intervals=False)
        all_mean.append(pfp["mean"].cpu())
        all_scale.append(pfp["student_t_scale"].cpu())
        all_target.append(target.cpu())
        df = float(pfp["student_t_df"].cpu())

    mean_np = torch.cat(all_mean).numpy().ravel()
    scale_np = torch.cat(all_scale).numpy().ravel()
    target_np = torch.cat(all_target).numpy().ravel()

    valid = np.isfinite(mean_np) & np.isfinite(scale_np) & np.isfinite(target_np) & (scale_np > 1e-10)
    if valid.sum() < 10:
        model.train(was_training)
        return 1.0, float("inf")

    mean_np = mean_np[valid]
    scale_np = scale_np[valid]
    target_np = target_np[valid]

    def crps_objective(scale):
        return float(student_t_crps_numpy(
            mean_np, scale_np * scale, df, target_np
        ).mean())

    result = minimize_scalar(crps_objective, bounds=(0.1, 50.0), method="bounded")
    scale = float(result.x)
    model.uncertainty_scale.fill_(scale)

    if was_training:
        model.train()

    return scale, result.fun


def compute_coverage_metrics(model, val_loader, device):
    """Compute 1-sigma and 2-sigma coverage for PFP models.

    Returns dict with coverage_1sigma, coverage_2sigma, crps, calibration_scale.
    """
    if not hasattr(model, 'predict_with_pfp'):
        return {}

    scale, crps = calibrate_uncertainty(model, val_loader, device)

    device_obj = torch.device(device)
    all_mean, all_std, all_target = [], [], []

    with torch.no_grad():
        for x_price, target in val_loader:
            x_price = x_price.to(device_obj)
            target = target.to(device_obj)
            ws = model.window_size
            nf = model.num_features
            if x_price.dim() == 2:
                x_price = x_price.reshape(-1, ws, nf)
            pfp = model.predict_with_pfp(x_price, include_intervals=False)
            all_mean.append(pfp["mean"].cpu())
            all_std.append(pfp["total_std"].cpu())
            all_target.append(target.cpu())

    mean_np = torch.cat(all_mean).numpy().ravel()
    std_np = torch.cat(all_std).numpy().ravel()
    target_np = torch.cat(all_target).numpy().ravel()

    valid = np.isfinite(mean_np) & np.isfinite(std_np) & np.isfinite(target_np) & (std_np > 1e-10)
    if valid.sum() < 10:
        return {"coverage_1sigma": 0.0, "coverage_2sigma": 0.0, "crps": crps, "calibration_scale": scale}

    mean_np = mean_np[valid]
    std_np = std_np[valid]
    target_np = target_np[valid]

    cov_1s = float(((target_np >= mean_np - std_np) & (target_np <= mean_np + std_np)).mean())
    cov_2s = float(((target_np >= mean_np - 2 * std_np) & (target_np <= mean_np + 2 * std_np)).mean())

    # Uncertainty informativeness: correlation between std and |error|
    errors = np.abs(target_np - mean_np)
    if np.std(std_np) > 1e-10 and np.std(errors) > 1e-10:
        unc_err_corr = float(np.corrcoef(std_np, errors)[0, 1])
        if np.isnan(unc_err_corr):
            unc_err_corr = 0.0
    else:
        unc_err_corr = 0.0

    return {
        "coverage_1sigma": cov_1s,
        "coverage_2sigma": cov_2s,
        "crps": crps,
        "calibration_scale": scale,
        "uncertainty_error_correlation": unc_err_corr,
    }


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

    train_loader = DataLoader(
        train_dataset,
        batch_size=config["batch_size"],
        shuffle=True,
        num_workers=2,
        pin_memory=True,
        persistent_workers=False,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config["batch_size"],
        shuffle=False,
        num_workers=2,
        pin_memory=True,
        persistent_workers=False,
    )

    horizon_location, horizon_variance = return_horizon_factors(config)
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
        activation=config.get("activation", "npn"),
        rho_init=config.get("rho_init", -3.0),
        horizon_steps=horizon_location,
        horizon_variance_steps=horizon_variance,
        student_t_df=config.get("student_t_df", 3.0),
        predict_mu=config.get("predict_mu", True),
    ).to(device)

    mu_params = [p for n, p in model.named_parameters() if "mu" in n]
    rho_params = [p for n, p in model.named_parameters() if "rho" in n]
    other_params = [
        p for n, p in model.named_parameters()
        if "mu" not in n and "rho" not in n
    ]
    optimizer = torch.optim.AdamW(
        [
            {"params": mu_params, "weight_decay": 0.0},  # KL prior handles regularization
            {"params": rho_params, "weight_decay": 0.0},
            {"params": other_params, "weight_decay": 1e-5},
        ],
        lr=config["learning_rate"],
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.8, patience=10
    )
    scaler = torch.cuda.amp.GradScaler() if device == "cuda" else None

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
    best_state = None
    plateau_counter = 0
    last_val_metrics = None
    import time
    start_time = time.time()

    # Thread pinning: single-threaded BLAS is faster for small matrices
    restore_threads = None
    num_threads = config.get("num_threads", 1)
    if num_threads:
        cur = torch.get_num_threads()
        if cur != num_threads:
            restore_threads = cur
            torch.set_num_threads(num_threads)
    else:
        # Auto-detect physical cores for single-threaded BLAS speedup
        target_threads = _detect_physical_cores()
        cur = torch.get_num_threads()
        if cur != target_threads:
            restore_threads = cur
            torch.set_num_threads(target_threads)

    try:
        for epoch in range(config["epochs"]):
            model.train()

            beta_warmup_epochs = config.get("beta_warmup_epochs", 10)
            warmup_ratio = (
                beta_warmup_epochs / config["epochs"] if config["epochs"] > 0 else 0.0
            )

            beta = beta_schedule(
                epoch + 1,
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
                    config=config,
                )
                epoch_train_losses.append(loss_tensor)

            # Empirical Bayes: update per-layer prior variance after burn-in
            if config.get("eb_enabled", True):
                eb_burnin = config.get("eb_burnin_epochs", 10)
                if epoch >= eb_burnin:
                    for layer in model.bnn_layers:
                        layer.eb_update(beta=beta)

            # Eval interval: only evaluate validation set every N epochs
            # Always evaluate on last epoch
            eval_interval = config.get("eval_interval", 1)
            is_last_epoch = epoch == config["epochs"] - 1
            if is_last_epoch or (epoch % eval_interval == 0):
                val_metrics = evaluate_model(model, val_loader, device, asset_stats, config)
            else:
                val_metrics = last_val_metrics if last_val_metrics is not None else None

            if val_metrics is not None:
                last_val_metrics = val_metrics

            main_correlation = val_metrics["main_correlation"] if val_metrics else 0.0
            current_fitness = score_metrics(val_metrics, config.get("target_mode")) if val_metrics else 0.0

            avg_train_loss = torch.stack(epoch_train_losses).mean().item()
            history["train_loss"].append(avg_train_loss)
            history["val_loss"].append(val_metrics["val_loss"] if val_metrics else 0.0)
            history["main_correlation"].append(main_correlation)
            history["combined_fitness"].append(current_fitness)
            history["beta_values"].append(beta)
            history["learning_rates"].append(optimizer.param_groups[0]["lr"])

            if val_metrics is not None:
                scheduler.step(main_correlation)

                if current_fitness > best_fitness:
                    best_fitness = current_fitness
                    best_val_metrics = val_metrics.copy()
                    best_train_loss = avg_train_loss
                    best_state = {
                        key: value.detach().cpu().clone()
                        for key, value in model.state_dict().items()
                    }
                    plateau_counter = 0
                else:
                    plateau_counter += 1

            patience = config.get("patience", 30)
            if plateau_counter >= patience and epoch >= config.get("min_epochs", 10):
                break
    finally:
        if restore_threads is not None:
            torch.set_num_threads(restore_threads)

    if best_state is not None:
        model.load_state_dict(best_state)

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
        "hit_rate": final_val_metrics.get("hit_rate"),
        "base_rate": final_val_metrics.get("base_rate"),
        "lift": final_val_metrics.get("lift"),
        "n_class_samples": final_val_metrics.get("n_class_samples"),
    }

    # Persist eval artifacts to JSON
    import json as _json
    from pathlib import Path as _Path

    output_dir = _Path("results") / f"train_{config.get('target_mode', 'unknown')}"
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(output_dir / "config.json", "w") as f:
        _json.dump({k: v for k, v in config.items() if not callable(v)}, f, indent=2, default=str)

    with open(output_dir / "final_metrics.json", "w") as f:
        _json.dump(final_metrics, f, indent=2, default=str)

    with open(output_dir / "history.json", "w") as f:
        _json.dump(history, f, indent=2, default=str)

    # Save training history plot
    try:
        from src.utils.plot_history import plot_training_history
        plot_training_history(history, save_path=str(output_dir / "training_history.png"))
    except Exception:
        pass  # matplotlib not available or plot failed

    torch.save(model.state_dict(), output_dir / "model.pth")
    checkpoint_config = dict(config)
    checkpoint_config["num_features"] = int(model.num_features)
    torch.save(
        {
            "config": checkpoint_config,
            "asset_stats": asset_stats,
            "model_state_dict": model.state_dict(),
            "final_metrics": final_metrics,
        },
        output_dir / "checkpoint.pt",
    )

    result = {
        "model": model,
        "config": config,
        "history": history,
        "final_metrics": final_metrics,
        "asset_stats": asset_stats,
        "duration": time.time() - start_time,
        "output_dir": str(output_dir),
    }

    del train_loader, val_loader
    if device == "mps" and torch.backends.mps.is_available():
        torch.mps.empty_cache()
    elif device == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()

    return result
