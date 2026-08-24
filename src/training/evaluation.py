"""Predictive evaluation and post-hoc uncertainty diagnostics."""
from __future__ import annotations

import numpy as np
import torch

from ..target_distribution import (
    denormalize_predictive_distribution,
    denormalize_target,
)
from ..utils import compute_loss, compute_metrics, compute_threshold_sweep


def _validation_normalization(asset_stats):
    if not asset_stats:
        return None, None
    return (
        asset_stats.get("_val_target_medians"),
        asset_stats.get("_val_target_iqrs"),
    )


def _batch_stat(values, offset, count, device, default, name):
    if values is None:
        return torch.tensor(default, device=device, dtype=torch.float32)
    tensor = torch.as_tensor(values, dtype=torch.float32)
    if tensor.numel() == 1:
        return tensor.to(device)
    if offset + count > tensor.numel():
        raise ValueError(
            f"{name} has {tensor.numel()} values for at least "
            f"{offset + count} validation rows"
        )
    return tensor.reshape(-1)[offset : offset + count].to(device)


def evaluate_model(model, loader, device, asset_stats=None, config=None):
    """Evaluate predictive scores and one fixed trading policy.

    The density score is evaluated in normalized target coordinates. Raw-return
    metrics and sign probabilities are transformed with each row's train-fitted
    target median and IQR before they are reported.
    """
    config = config or {}
    device = torch.device(device)
    target_medians, target_iqrs = _validation_normalization(asset_stats)
    weighted_loss = 0.0
    sample_count = 0
    predictions = []
    targets = []
    probabilities_up = []
    offset = 0
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            for x_price, target in loader:
                x_price = x_price.to(device)
                target = target.to(device)
                batch_size = int(target.numel())
                predictive = model.predict_with_pfp(
                    x_price, include_intervals=False
                )
                output = {
                    "location": predictive["location"],
                    "student_t_scale": predictive["student_t_scale"],
                    "student_t_df": predictive["student_t_df"],
                    "kl": target.new_zeros(()),
                }
                loss, _ = compute_loss(output, target)
                weighted_loss += float(loss) * batch_size
                sample_count += batch_size

                median = _batch_stat(
                    target_medians,
                    offset,
                    batch_size,
                    device,
                    0.0,
                    "target medians",
                )
                iqr = _batch_stat(
                    target_iqrs,
                    offset,
                    batch_size,
                    device,
                    1.0,
                    "target IQRs",
                )
                raw_predictive = denormalize_predictive_distribution(
                    predictive, median, iqr
                )
                raw_target = denormalize_target(target, median, iqr)
                predictions.append(raw_predictive["mean"].reshape(-1).cpu())
                targets.append(raw_target.reshape(-1).cpu())
                probabilities_up.append(
                    raw_predictive["p_up"].reshape(-1).cpu()
                )
                offset += batch_size
    finally:
        model.train(was_training)

    if sample_count == 0:
        raise ValueError("validation loader is empty")
    for values, name in (
        (target_medians, "target medians"),
        (target_iqrs, "target IQRs"),
    ):
        if values is not None and torch.as_tensor(values).numel() not in {
            1,
            sample_count,
        }:
            raise ValueError(
                f"{name} must be scalar or contain exactly {sample_count} rows"
            )

    predictions = torch.cat(predictions)
    targets = torch.cat(targets)
    probabilities_up = torch.cat(probabilities_up)
    binary_target = (targets > 0.0).float()
    directional_log_loss = float(
        torch.nn.functional.binary_cross_entropy(
            probabilities_up.clamp(1e-7, 1.0 - 1e-7), binary_target
        )
    )
    brier_score = float((probabilities_up - binary_target).square().mean())
    metrics = compute_metrics(
        predictions,
        targets,
        fee_bps=config.get("fee_bps", 0.0),
        trade_threshold=config.get("trade_threshold", 0.0),
    )
    fixed_threshold = float(config.get("trade_threshold", 0.0))

    threshold_rows = []
    best_threshold = None
    best_net_return = None
    diagnostic_sweep = config.get("threshold_sweep", []) or []
    if diagnostic_sweep:
        sweep = compute_threshold_sweep(
            predictions,
            targets,
            diagnostic_sweep,
            fee_bps=config.get("fee_bps", 0.0),
        )
        threshold_rows = sweep["thresholds"]
        best_threshold = sweep["best_threshold"]
        best_net_return = sweep["best_metrics"]["net_return"]

    return {
        "val_loss": weighted_loss / sample_count,
        "main_correlation": float(np.nan_to_num(metrics["correlation"])),
        "directional_accuracy": metrics["directional_accuracy"],
        "long_short_edge": metrics["long_short_edge"],
        "strategy_gross_return": metrics["strategy_gross_return"],
        "strategy_fee_return": metrics["strategy_fee_return"],
        "strategy_net_return": metrics["strategy_net_return"],
        "strategy_turnover": metrics["strategy_turnover"],
        "trade_coverage": metrics["trade_coverage"],
        "strategy_threshold": fixed_threshold,
        "active_directional_accuracy": metrics["active_directional_accuracy"],
        "active_trade_count": metrics["active_trade_count"],
        "threshold_sweep": threshold_rows,
        "diagnostic_best_threshold": best_threshold,
        "diagnostic_best_net_return": best_net_return,
        "n_samples": sample_count,
        "directional_log_loss": directional_log_loss,
        "brier_score": brier_score,
    }


def predictive_selection_score(metrics) -> float:
    """Return the proper checkpoint score; higher is better."""
    return -float(metrics["val_loss"])


def score_metrics(metrics, target_mode="forward_return"):
    """Economic diagnostic retained for reports and historical outer searches."""
    if target_mode == "forward_return":
        net_return = metrics.get("strategy_net_return", 0.0)
        coverage = metrics.get("trade_coverage", 0.0)
        coverage_penalty = min(1.0, coverage / 0.05)
        active_direction = metrics.get("active_directional_accuracy", 0.5)
        direction_quality = max(0.0, 2.0 * (active_direction - 0.5))
        if net_return > 0.0:
            return net_return * coverage_penalty * direction_quality
        return net_return
    correlation = metrics.get("main_correlation", 0.0)
    coverage = metrics.get("trade_coverage", 0.0)
    return correlation * min(1.0, coverage / 0.05)


def _collect_predictive_arrays(model, loader, device):
    locations = []
    scales = []
    standard_deviations = []
    targets = []
    df = None
    for x_price, target in loader:
        x_price = x_price.to(device)
        predictive = model.predict_with_pfp(x_price, include_intervals=False)
        locations.append(predictive["location"].cpu())
        scales.append(predictive["student_t_scale"].cpu())
        standard_deviations.append(predictive["total_std"].cpu())
        targets.append(target.cpu())
        df = float(predictive["student_t_df"].cpu())
    if not targets:
        return None
    return {
        "location": torch.cat(locations).numpy().ravel(),
        "scale": torch.cat(scales).numpy().ravel(),
        "std": torch.cat(standard_deviations).numpy().ravel(),
        "target": torch.cat(targets).numpy().ravel(),
        "df": df,
    }


def _finite_predictive_rows(arrays, uncertainty_key):
    valid = (
        np.isfinite(arrays["location"])
        & np.isfinite(arrays[uncertainty_key])
        & np.isfinite(arrays["target"])
        & (arrays[uncertainty_key] > 1e-10)
    )
    if valid.sum() < 10:
        return None
    return (
        arrays["location"][valid],
        arrays[uncertainty_key][valid],
        arrays["target"][valid],
    )


@torch.no_grad()
def calibrate_uncertainty(model, val_loader, device):
    """Fit one post-hoc scale with normalized-target CRPS."""
    from scipy.optimize import minimize_scalar

    from ..probabilistic import student_t_crps_numpy

    if not hasattr(model, "predict_with_pfp") or not hasattr(
        model, "uncertainty_scale"
    ):
        return 1.0, float("inf")

    was_training = model.training
    model.eval()
    model.uncertainty_scale.fill_(1.0)
    try:
        arrays = _collect_predictive_arrays(model, val_loader, torch.device(device))
        if arrays is None:
            return 1.0, float("inf")
        values = _finite_predictive_rows(arrays, "scale")
        if values is None:
            return 1.0, float("inf")
        location, scale, target = values

        def objective(multiplier):
            return float(
                student_t_crps_numpy(
                    location,
                    scale * multiplier,
                    arrays["df"],
                    target,
                ).mean()
            )

        result = minimize_scalar(
            objective, bounds=(0.1, 50.0), method="bounded"
        )
        multiplier = float(result.x)
        model.uncertainty_scale.fill_(multiplier)
        return multiplier, float(result.fun)
    finally:
        model.train(was_training)


def compute_coverage_metrics(model, val_loader, device):
    """Calibrate once, then report coverage of actual Student-t intervals."""
    from scipy.stats import t

    if not hasattr(model, "predict_with_pfp"):
        return {}
    scale, crps = calibrate_uncertainty(model, val_loader, device)
    arrays = _collect_predictive_arrays(model, val_loader, torch.device(device))
    empty = {
        "coverage_80": 0.0,
        "coverage_95": 0.0,
        "normalized_crps": crps,
        "calibration_scale": scale,
    }
    if arrays is None:
        return empty
    scale_values = _finite_predictive_rows(arrays, "scale")
    std_values = _finite_predictive_rows(arrays, "std")
    if scale_values is None or std_values is None:
        return empty

    mean, predictive_scale, target = scale_values
    _, predictive_std, _ = std_values
    error = np.abs(target - mean)
    correlation = 0.0
    if np.std(predictive_std) > 1e-10 and np.std(error) > 1e-10:
        correlation = float(
            np.nan_to_num(np.corrcoef(predictive_std, error)[0, 1])
        )

    quantile_80 = float(t.ppf(0.90, df=arrays["df"]))
    quantile_95 = float(t.ppf(0.975, df=arrays["df"]))
    half_width_80 = predictive_scale * quantile_80
    half_width_95 = predictive_scale * quantile_95
    return {
        "coverage_80": float((error <= half_width_80).mean()),
        "coverage_95": float((error <= half_width_95).mean()),
        "normalized_crps": crps,
        "calibration_scale": scale,
        "uncertainty_error_correlation": correlation,
    }
