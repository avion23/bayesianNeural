import torch

import numpy as np
import json
import logging
from datetime import datetime

PI = torch.pi


def set_seed(seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)


def setup_mps_device():
    if torch.backends.mps.is_available():
        device = torch.device("mps")
        return device
    else:
        raise RuntimeError("MPS not available. This system requires Apple Silicon.")


def add_kl_term(loss, kl_div, dataset_size, beta):
    return loss + beta * kl_div / dataset_size


def compute_loss(outputs, targets, likelihood="gaussian"):
    """
    Compute loss based on likelihood type.
    For Gaussian: use negative log likelihood
    For MSE: use mean squared error
    """
    if likelihood == "gaussian":
        mean = outputs["mean"].squeeze(-1)
        log_var = outputs["log_var"].squeeze(-1)

        var = torch.exp(log_var)
        nll = 0.5 * (log_var + ((targets - mean) ** 2) / var + np.log(2 * np.pi))
        main_loss = nll.mean()
    elif likelihood == "mse":
        mean = outputs["mean"].squeeze(-1)
        main_loss = torch.nn.functional.mse_loss(mean, targets)
    else:
        raise ValueError(f"Unsupported likelihood: {likelihood}")

    kl_div = outputs["kl"]
    return main_loss, kl_div


def log_config(config, log_file="progress.json"):
    try:
        with open(log_file, "w") as f:
            json.dump({**config, "start_time": datetime.now().isoformat()}, f, indent=2)
    except Exception as e:
        logging.warning(f"Could not save config: {e}")


def beta_schedule(
    step_or_epoch,
    total_steps_or_epochs,
    dataset_size,
    by="step",
    schedule_type="linear",
    warmup_ratio=0.5,
    min_beta=0.0,
    max_beta=1.0,
    smooth=False,
):
    warmup_threshold = (
        int(total_steps_or_epochs * warmup_ratio)
        if by == "step"
        else max(1, int(total_steps_or_epochs * warmup_ratio))
    )

    if step_or_epoch < warmup_threshold:
        return min_beta

    progress = (step_or_epoch - warmup_threshold) / max(
        1, total_steps_or_epochs - warmup_threshold
    )
    progress = min(1.0, progress)

    if smooth and schedule_type == "sigmoid":
        import math

        beta_factor = 1 / (1 + math.exp(-10.0 * (progress - 0.5)))
    elif schedule_type == "cosine":
        beta_factor = 0.5 * (1 - np.cos(np.pi * progress))
    elif schedule_type == "cyclical":
        cycle_progress = (progress * 4) % 1.0
        beta_factor = 0.5 * (1 - np.cos(np.pi * cycle_progress))
    elif schedule_type == "exponential":
        beta_factor = progress**2
    else:
        beta_factor = progress

    return min_beta + (max_beta - min_beta) * beta_factor


def sample_predictions(model, x_price, n_samples=10, return_samples=False):
    model.eval()

    if (
        getattr(model, "activation_name", None) == "npn"
        and hasattr(model, "predict_with_pfp")
        and not return_samples
    ):
        return model.predict_with_pfp(x_price)

    samples, aleatoric_vars = [], []

    with torch.no_grad():
        for _ in range(n_samples):
            outputs = model(x_price, sample=True)
            pred_mean = outputs["mean"]

            if model.likelihood == "gaussian":
                aleatoric_var = outputs["log_var"].exp().clamp_min(1e-8)
            else:
                aleatoric_var = torch.zeros_like(pred_mean)

            samples.append(pred_mean)
            aleatoric_vars.append(aleatoric_var)

    samples = torch.stack(samples)
    aleatoric_vars = torch.stack(aleatoric_vars)

    mean_pred = samples.mean(dim=0)
    epistemic_var = samples.var(dim=0, unbiased=True)
    aleatoric_var = aleatoric_vars.mean(dim=0)
    total_var = epistemic_var + aleatoric_var
    total_std = torch.sqrt(total_var + 1e-8)

    result = {
        "mean": mean_pred,
        "epistemic_var": epistemic_var,
        "aleatoric_var": aleatoric_var,
        "total_var": total_var,
        "total_std": total_std,
        "pred_interval_95": {
            "lower": mean_pred - 1.96 * total_std,
            "upper": mean_pred + 1.96 * total_std,
        },
        "pred_interval_80": {
            "lower": mean_pred - 1.28 * total_std,
            "upper": mean_pred + 1.28 * total_std,
        },
    }

    if return_samples:
        result["samples"] = samples
    return result


def validate_data_schema(data):
    required_cols = ["open"]
    missing_cols = [col for col in required_cols if col not in data.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    if data["open"].isna().any():
        raise ValueError("Open price contains NaN values")
    if (data["open"] <= 0).any():
        raise ValueError("Open price contains non-positive values")


def compute_metrics(
    predictions,
    targets,
    target_stats=None,
    include_uncertainty=False,
    predictions_dict=None,
):
    if isinstance(predictions, np.ndarray):
        predictions = torch.from_numpy(predictions)
    if isinstance(targets, np.ndarray):
        targets = torch.from_numpy(targets)

    device = (
        predictions.device if hasattr(predictions, "device") else torch.device("cpu")
    )
    predictions = predictions.to(device)
    targets = targets.to(device)

    predictions = predictions.flatten()
    targets = targets.flatten()

    if target_stats:
        target_median, target_iqr = target_stats
        if hasattr(target_median, "item"):
            target_median, target_iqr = target_median.item(), target_iqr.item()
        predictions = predictions * target_iqr + target_median
        targets = targets * target_iqr + target_median

    if torch.std(targets) > 1e-8 and torch.std(predictions) > 1e-8:
        p_np, t_np = predictions.cpu().numpy(), targets.cpu().numpy()
        try:
            correlation = np.corrcoef(p_np, t_np)[0, 1]
            correlation = 0.0 if np.isnan(correlation) else correlation
        except Exception as e:
            logging.warning(f"Correlation computation failed: {e}")
            correlation = 0.0
        correlation_p = 0.0
    else:
        correlation, correlation_p = 0.0, 1.0

    mae = torch.mean(torch.abs(targets - predictions)).item()
    mse = torch.mean((targets - predictions) ** 2).item()
    rmse = np.sqrt(mse)
    pred_sign = torch.where(predictions >= 0, 1.0, -1.0)
    target_sign = torch.where(targets >= 0, 1.0, -1.0)
    directional_accuracy = (pred_sign == target_sign).float().mean().item()
    long_short_edge = (pred_sign * targets).mean().item()

    result = {
        "loss": mse,
        "mse": mse,
        "rmse": rmse,
        "correlation": correlation,
        "correlation_p": correlation_p,
        "mae": mae,
        "directional_accuracy": directional_accuracy,
        "long_short_edge": long_short_edge,
    }

    return result
