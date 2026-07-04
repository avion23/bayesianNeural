import torch

import numpy as np
import json
import logging
from datetime import datetime

from ..constants import EPS_PROB

PI = torch.pi


def expected_calibration_error(p_up, y, n_bins=15):
    """Vectorized Expected Calibration Error for binary predictions.

    Args:
        p_up: 1-D array of predicted probabilities of "up".
        y:    1-D array of binary targets (any values; thresholded at 0.5).
        n_bins: number of equal-width bins over [0, 1].

    Returns:
        ECE in [0, 1]. Returns ``nan`` if inputs are empty.
    """
    p = np.asarray(p_up, dtype=np.float64).reshape(-1)
    y_arr = np.asarray(y, dtype=np.float64).reshape(-1)
    valid = np.isfinite(p) & np.isfinite(y_arr)
    p = p[valid]
    y_arr = y_arr[valid]
    if p.size == 0:
        return float("nan")
    p = np.clip(p, EPS_PROB, 1.0 - EPS_PROB)
    y_bin = (y_arr >= 0.5).astype(np.float64)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_idx = np.clip(np.digitize(p, edges) - 1, 0, n_bins - 1)
    n = len(y_bin)
    counts = np.bincount(bin_idx, minlength=n_bins)[:n_bins].astype(np.float64)
    sum_y = np.bincount(bin_idx, weights=y_bin, minlength=n_bins)[:n_bins]
    sum_p = np.bincount(bin_idx, weights=p, minlength=n_bins)[:n_bins]
    nz = counts > 0
    bin_acc = np.zeros(n_bins)
    bin_conf = np.zeros(n_bins)
    bin_acc[nz] = sum_y[nz] / counts[nz]
    bin_conf[nz] = sum_p[nz] / counts[nz]
    return float(np.sum(counts[nz] / n * np.abs(bin_acc[nz] - bin_conf[nz])))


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


def _as_flat_tensor(values, device=None):
    if isinstance(values, np.ndarray):
        values = torch.from_numpy(values)
    if device is not None:
        values = values.to(device)
    return values.flatten()


def _denormalize_targets(
    predictions,
    targets,
    target_stats=None,
    target_medians=None,
    target_iqrs=None,
):
    if isinstance(predictions, np.ndarray):
        predictions = torch.from_numpy(predictions)
    if isinstance(targets, np.ndarray):
        targets = torch.from_numpy(targets)

    device = (
        predictions.device if hasattr(predictions, "device") else torch.device("cpu")
    )
    predictions = _as_flat_tensor(predictions, device)
    targets = _as_flat_tensor(targets, device)

    raw_predictions = predictions
    raw_targets = targets

    if target_medians is not None and target_iqrs is not None:
        target_medians = _as_flat_tensor(target_medians, device)
        target_iqrs = _as_flat_tensor(target_iqrs, device)
        raw_predictions = predictions * target_iqrs + target_medians
        raw_targets = targets * target_iqrs + target_medians
    elif target_stats:
        target_median, target_iqr = target_stats
        if hasattr(target_median, "item"):
            target_median, target_iqr = target_median.item(), target_iqr.item()
        raw_predictions = predictions * target_iqr + target_median
        raw_targets = targets * target_iqr + target_median

    return predictions, targets, raw_predictions, raw_targets, device


def _strategy_metrics_for_threshold(raw_predictions, raw_targets, fee_bps, threshold):
    threshold = float(threshold)
    positions = torch.where(
        raw_predictions > threshold,
        torch.ones_like(raw_predictions),
        torch.where(
            raw_predictions < -threshold,
            -torch.ones_like(raw_predictions),
            torch.zeros_like(raw_predictions),
        ),
    )
    gross_returns = positions * raw_targets
    if positions.numel() == 0:
        return {
            "strategy_gross_return": 0.0,
            "strategy_fee_return": 0.0,
            "strategy_net_return": 0.0,
            "strategy_turnover": 0.0,
            "trade_coverage": 0.0,
            "active_directional_accuracy": 0.0,
            "active_trade_count": 0,
        }

    previous_positions = torch.cat(
        [torch.zeros(1, device=positions.device), positions[:-1]]
    )
    turnover = torch.abs(positions - previous_positions)
    fee_rate = float(fee_bps) / 10_000.0
    fee_returns = turnover * fee_rate
    net_returns = gross_returns - fee_returns
    active_mask = positions != 0

    if active_mask.any():
        target_sign = torch.sign(raw_targets)
        active_directional_accuracy = (
            positions[active_mask] == target_sign[active_mask]
        ).float().mean().item()
    else:
        active_directional_accuracy = 0.0

    return {
        "strategy_gross_return": gross_returns.mean().item(),
        "strategy_fee_return": fee_returns.mean().item(),
        "strategy_net_return": net_returns.mean().item(),
        "strategy_turnover": turnover.mean().item(),
        "trade_coverage": active_mask.float().mean().item(),
        "active_directional_accuracy": active_directional_accuracy,
        "active_trade_count": int(active_mask.sum().item()),
    }


def compute_threshold_sweep(
    predictions,
    targets,
    thresholds,
    target_stats=None,
    target_medians=None,
    target_iqrs=None,
    fee_bps=0.0,
):
    _, _, raw_predictions, raw_targets, _ = _denormalize_targets(
        predictions,
        targets,
        target_stats=target_stats,
        target_medians=target_medians,
        target_iqrs=target_iqrs,
    )

    threshold_values = [float(threshold) for threshold in thresholds]
    if not threshold_values:
        raise ValueError("thresholds must contain at least one value")
    if any(threshold < 0 for threshold in threshold_values):
        raise ValueError("thresholds must be non-negative absolute values")

    rows = []
    for threshold in threshold_values:
        strategy_metrics = _strategy_metrics_for_threshold(
            raw_predictions, raw_targets, fee_bps, threshold
        )
        rows.append(
            {
                "threshold": threshold,
                "gross_return": strategy_metrics["strategy_gross_return"],
                "fee_return": strategy_metrics["strategy_fee_return"],
                "net_return": strategy_metrics["strategy_net_return"],
                "turnover": strategy_metrics["strategy_turnover"],
                "coverage": strategy_metrics["trade_coverage"],
                "active_directional_accuracy": strategy_metrics[
                    "active_directional_accuracy"
                ],
                "active_trade_count": strategy_metrics["active_trade_count"],
            }
        )

    best_metrics = max(rows, key=lambda row: row["net_return"])
    return {
        "thresholds": rows,
        "best_threshold": best_metrics["threshold"],
        "best_metrics": best_metrics,
    }


def compute_metrics(
    predictions,
    targets,
    target_stats=None,
    target_medians=None,
    target_iqrs=None,
    fee_bps=0.0,
    trade_threshold=0.0,
    include_uncertainty=False,
    predictions_dict=None,
):
    predictions, targets, raw_predictions, raw_targets, _ = _denormalize_targets(
        predictions,
        targets,
        target_stats=target_stats,
        target_medians=target_medians,
        target_iqrs=target_iqrs,
    )

    if torch.std(raw_targets) > 1e-8 and torch.std(raw_predictions) > 1e-8:
        p_np = raw_predictions.cpu().numpy()
        t_np = raw_targets.cpu().numpy()
        try:
            correlation = np.corrcoef(p_np, t_np)[0, 1]
            correlation = 0.0 if np.isnan(correlation) else correlation
        except Exception as e:
            logging.warning(f"Correlation computation failed: {e}")
            correlation = 0.0
        correlation_p = 0.0
    else:
        correlation, correlation_p = 0.0, 1.0

    mae = torch.mean(torch.abs(raw_targets - raw_predictions)).item()
    mse = torch.mean((raw_targets - raw_predictions) ** 2).item()
    rmse = np.sqrt(mse)
    pred_sign = torch.sign(raw_predictions)
    directional_accuracy = ((raw_predictions * raw_targets) > 0).float().mean().item()
    long_short_edge = (pred_sign * raw_targets).mean().item()

    # Directional confidence: correlation between prediction magnitude and target magnitude
    # This is more meaningful than the previous sigmoid-based ECE for regression targets.
    abs_pred = raw_predictions.abs().cpu().numpy()
    abs_target = raw_targets.abs().cpu().numpy()
    if np.std(abs_pred) > 1e-10 and np.std(abs_target) > 1e-10:
        directional_confidence = float(np.corrcoef(abs_pred, abs_target)[0, 1])
        if np.isnan(directional_confidence):
            directional_confidence = 0.0
    else:
        directional_confidence = 0.0

    strategy_metrics = _strategy_metrics_for_threshold(
        raw_predictions, raw_targets, fee_bps, trade_threshold
    )

    result = {
        "loss": mse,
        "mse": mse,
        "rmse": rmse,
        "correlation": correlation,
        "correlation_p": correlation_p,
        "mae": mae,
        "directional_accuracy": directional_accuracy,
        "long_short_edge": long_short_edge,
        "directional_confidence": directional_confidence,
        "strategy_gross_return": strategy_metrics["strategy_gross_return"],
        "strategy_fee_return": strategy_metrics["strategy_fee_return"],
        "strategy_net_return": strategy_metrics["strategy_net_return"],
        "strategy_turnover": strategy_metrics["strategy_turnover"],
        "trade_coverage": strategy_metrics["trade_coverage"],
    }

    return result


def compute_reversal_metrics(predictions, targets, current_returns, confidence_threshold=0.5):
    """Compute metrics for reversal/direction classification tasks.
    
    Args:
        predictions: model output (continuous, threshold at 0.5 for binary)
        targets: ground truth (0/1, or -1 for skip)
        current_returns: the current bar's return (for conditioning)
        confidence_threshold: decision threshold on model output
    Returns:
        dict of metrics
    """
    # Filter out skip targets
    valid = targets >= 0
    if valid.sum() == 0:
        return {"error": "no valid samples"}
    
    preds_valid = predictions[valid]
    targets_valid = targets[valid]
    current_valid = current_returns[valid]
    
    # Binary predictions via threshold
    binary_preds = (preds_valid > confidence_threshold).astype(float)
    
    # Overall hit rate
    hit_rate = (binary_preds == targets_valid).mean()
    
    # Base rate
    base_rate = targets_valid.mean()
    
    # Conditioned hit rates by move magnitude
    sigma = np.std(current_valid)
    metrics = {
        "hit_rate": float(hit_rate),
        "base_rate": float(base_rate),
        "n_samples": int(valid.sum()),
        "lift": float(hit_rate - base_rate),
    }
    
    for label, low, high in [
        ("small", 0, 1.0),
        ("medium", 1.0, 2.0),
        ("large", 2.0, 3.0),
        ("extreme", 3.0, float("inf")),
    ]:
        mask = (np.abs(current_valid) >= low * sigma) & (np.abs(current_valid) < high * sigma)
        if mask.sum() > 10:
            metrics[f"hit_rate_{label}"] = float((binary_preds[mask] == targets_valid[mask]).mean())
            metrics[f"n_{label}"] = int(mask.sum())
    
    # Profit factor for a simple reversal strategy
    # If prediction says reversal: bet against current move
    positions = np.zeros(len(preds_valid))
    positions[binary_preds == 1] = np.where(current_valid[binary_preds == 1] > 0, -1, 1)
    
    strategy_returns = positions * current_valid  # returns from next bar
    if strategy_returns.std() > 0:
        gross = strategy_returns.sum()
        wins = strategy_returns[strategy_returns > 0].sum()
        losses = abs(strategy_returns[strategy_returns < 0].sum())
        metrics["profit_factor"] = float(wins / (losses + 1e-10))
        metrics["total_return"] = float(gross)
        metrics["n_trades"] = int((positions != 0).sum())
    
    return metrics
