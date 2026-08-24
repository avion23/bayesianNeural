"""Small, side-effect-free training and evaluation helpers."""
from __future__ import annotations

import logging
import warnings

import numpy as np
import torch

from ..probabilistic import student_t_nll, student_t_variational_nll_bound


def compute_loss(outputs, targets, likelihood="gaussian"):
    """Return data loss and analytical KL.

    Bayesian-last-layer training exposes a conditional Student-t scale and the
    Gaussian location variance. That path uses the closed-form variational
    bound. Evaluation dictionaries expose only the moment-matched predictive
    scale and therefore use the proper predictive log score.
    """
    targets = targets.reshape(-1)
    if "conditional_student_t_scale" in outputs:
        main_loss = student_t_variational_nll_bound(
            outputs["location"].reshape(-1),
            outputs["conditional_student_t_scale"].reshape(-1),
            outputs["student_t_df"],
            targets,
            outputs["epistemic_var"].reshape(-1),
        )
    elif "student_t_scale" in outputs:
        main_loss = student_t_nll(
            outputs["location"].reshape(-1),
            outputs["student_t_scale"].reshape(-1),
            outputs["student_t_df"],
            targets,
        )
    elif likelihood == "gaussian":
        mean = outputs["mean"].reshape(-1)
        log_var = outputs["log_var"].reshape(-1)
        variance = torch.exp(log_var)
        main_loss = (
            0.5
            * (
                log_var
                + (targets - mean).square() / variance
                + np.log(2.0 * np.pi)
            )
        ).mean()
    elif likelihood == "mse":
        main_loss = torch.nn.functional.mse_loss(
            outputs["mean"].reshape(-1), targets
        )
    else:
        raise ValueError(f"unsupported likelihood: {likelihood}")
    return main_loss, outputs["kl"]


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
    del dataset_size, by
    warmup_threshold = max(1, int(total_steps_or_epochs * warmup_ratio))
    progress = min(1.0, max(0.0, step_or_epoch / warmup_threshold))
    if smooth and schedule_type == "sigmoid":
        import math

        factor = 1.0 / (1.0 + math.exp(-10.0 * (progress - 0.5)))
    elif schedule_type == "cosine":
        factor = 0.5 * (1.0 - np.cos(np.pi * progress))
    elif schedule_type == "cyclical":
        cycle_progress = (progress * 4.0) % 1.0
        factor = 0.5 * (1.0 - np.cos(np.pi * cycle_progress))
    elif schedule_type == "exponential":
        factor = progress**2
    else:
        factor = progress
    return min_beta + (max_beta - min_beta) * factor


def sample_predictions(model, x_price, n_samples=None, return_samples=False):
    """Deprecated name for one deterministic analytical prediction."""
    if n_samples is not None or return_samples:
        warnings.warn(
            "sampling arguments are deprecated; inference uses exactly one "
            "deterministic pass",
            DeprecationWarning,
            stacklevel=2,
        )
    if hasattr(model, "predict_with_pfp"):
        return model.predict_with_pfp(x_price)
    raise ValueError("model must implement predict_with_pfp")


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
    device = predictions.device if hasattr(predictions, "device") else torch.device("cpu")
    predictions = _as_flat_tensor(predictions, device)
    targets = _as_flat_tensor(targets, device)
    raw_predictions = predictions
    raw_targets = targets
    if target_medians is not None and target_iqrs is not None:
        medians = _as_flat_tensor(target_medians, device)
        iqrs = _as_flat_tensor(target_iqrs, device)
        raw_predictions = predictions * iqrs + medians
        raw_targets = targets * iqrs + medians
    elif target_stats:
        median, iqr = target_stats
        if hasattr(median, "item"):
            median, iqr = median.item(), iqr.item()
        raw_predictions = predictions * iqr + median
        raw_targets = targets * iqr + median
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
    gross_returns = positions * raw_targets
    previous = torch.cat(
        (torch.zeros(1, device=positions.device, dtype=positions.dtype), positions[:-1])
    )
    turnover = torch.abs(positions - previous)
    fee_returns = turnover * (float(fee_bps) / 10_000.0)
    net_returns = gross_returns - fee_returns
    active = positions != 0
    accuracy = (
        float((positions[active] == torch.sign(raw_targets[active])).float().mean())
        if active.any()
        else 0.0
    )
    return {
        "strategy_gross_return": float(gross_returns.mean()),
        "strategy_fee_return": float(fee_returns.mean()),
        "strategy_net_return": float(net_returns.mean()),
        "strategy_turnover": float(turnover.mean()),
        "trade_coverage": float(active.float().mean()),
        "active_directional_accuracy": accuracy,
        "active_trade_count": int(active.sum()),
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
    threshold_values = [float(value) for value in thresholds]
    if not threshold_values:
        raise ValueError("thresholds must contain at least one value")
    if any(value < 0 for value in threshold_values):
        raise ValueError("thresholds must be non-negative absolute values")
    rows = []
    for threshold in threshold_values:
        metrics = _strategy_metrics_for_threshold(
            raw_predictions, raw_targets, fee_bps, threshold
        )
        rows.append(
            {
                "threshold": threshold,
                "gross_return": metrics["strategy_gross_return"],
                "fee_return": metrics["strategy_fee_return"],
                "net_return": metrics["strategy_net_return"],
                "turnover": metrics["strategy_turnover"],
                "coverage": metrics["trade_coverage"],
                "active_directional_accuracy": metrics[
                    "active_directional_accuracy"
                ],
                "active_trade_count": metrics["active_trade_count"],
            }
        )
    best = max(rows, key=lambda row: row["net_return"])
    return {"thresholds": rows, "best_threshold": best["threshold"], "best_metrics": best}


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
    del include_uncertainty, predictions_dict
    predictions, targets, raw_predictions, raw_targets, _ = _denormalize_targets(
        predictions,
        targets,
        target_stats=target_stats,
        target_medians=target_medians,
        target_iqrs=target_iqrs,
    )
    if (
        torch.std(raw_targets, unbiased=False) > 1e-8
        and torch.std(raw_predictions, unbiased=False) > 1e-8
    ):
        try:
            correlation = float(
                np.corrcoef(
                    raw_predictions.detach().cpu().numpy(),
                    raw_targets.detach().cpu().numpy(),
                )[0, 1]
            )
            if np.isnan(correlation):
                correlation = 0.0
        except Exception as error:
            logging.warning("correlation computation failed: %s", error)
            correlation = 0.0
    else:
        correlation = 0.0
    errors = raw_targets - raw_predictions
    mse = float(errors.square().mean())
    mae = float(errors.abs().mean())
    direction_accuracy = float(
        ((raw_predictions * raw_targets) > 0).float().mean()
    )
    prediction_sign = torch.sign(raw_predictions)
    long_short_edge = float((prediction_sign * raw_targets).mean())
    abs_prediction = raw_predictions.abs().detach().cpu().numpy()
    abs_target = raw_targets.abs().detach().cpu().numpy()
    if np.std(abs_prediction) > 1e-10 and np.std(abs_target) > 1e-10:
        directional_confidence = float(
            np.corrcoef(abs_prediction, abs_target)[0, 1]
        )
        if np.isnan(directional_confidence):
            directional_confidence = 0.0
    else:
        directional_confidence = 0.0
    strategy = _strategy_metrics_for_threshold(
        raw_predictions, raw_targets, fee_bps, trade_threshold
    )
    return {
        "loss": mse,
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "correlation": correlation,
        "correlation_p": 0.0,
        "mae": mae,
        "directional_accuracy": direction_accuracy,
        "long_short_edge": long_short_edge,
        "directional_confidence": directional_confidence,
        **strategy,
    }
