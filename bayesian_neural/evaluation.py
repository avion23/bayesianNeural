"""Proper-score evaluation, calibration, and fixed-policy diagnostics."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np
import torch

from .baseline import UnconditionalStudentT
from .config import RunConfig
from .data import Normalizer
from .model import BayesianReturnModel
from .probability import (
    probability_positive,
    student_t_crps_numpy,
    student_t_nll,
    student_t_quantile,
)


@dataclass(frozen=True, slots=True)
class PredictionArrays:
    location: np.ndarray
    predictive_scale: np.ndarray
    location_variance: np.ndarray
    aleatoric_variance: np.ndarray
    total_variance: np.ndarray
    target: np.ndarray
    degrees_of_freedom: float

    def __post_init__(self) -> None:
        count = len(self.target)
        for name in (
            "location",
            "predictive_scale",
            "location_variance",
            "aleatoric_variance",
            "total_variance",
        ):
            value = np.asarray(getattr(self, name), dtype=np.float64).reshape(-1)
            if len(value) != count:
                raise ValueError("prediction arrays must have equal length")
            object.__setattr__(self, name, value)
        object.__setattr__(
            self, "target", np.asarray(self.target, dtype=np.float64).reshape(-1)
        )
        if count == 0:
            raise ValueError("prediction arrays must not be empty")
        if self.degrees_of_freedom <= 2.0:
            raise ValueError("degrees_of_freedom must be greater than two")


@dataclass(frozen=True, slots=True)
class EvaluationResult:
    metrics: dict[str, Any]
    predictions: PredictionArrays


@torch.no_grad()
def collect_predictions(
    model: BayesianReturnModel,
    loader: Iterable,
    device: torch.device,
) -> PredictionArrays:
    locations: list[torch.Tensor] = []
    scales: list[torch.Tensor] = []
    location_variances: list[torch.Tensor] = []
    aleatoric_variances: list[torch.Tensor] = []
    total_variances: list[torch.Tensor] = []
    targets: list[torch.Tensor] = []
    degrees_of_freedom = None

    was_training = model.training
    model.eval()
    try:
        for inputs, target in loader:
            output = model(inputs.to(device))
            locations.append(output.location.cpu())
            scales.append(output.predictive_scale.cpu())
            location_variances.append(output.location_variance.cpu())
            aleatoric_variances.append(output.aleatoric_variance.cpu())
            total_variances.append(output.total_variance.cpu())
            targets.append(target.reshape(-1).cpu())
            degrees_of_freedom = float(output.degrees_of_freedom.cpu())
    finally:
        model.train(was_training)

    if not targets or degrees_of_freedom is None:
        raise ValueError("evaluation loader is empty")
    return PredictionArrays(
        location=torch.cat(locations).numpy(),
        predictive_scale=torch.cat(scales).numpy(),
        location_variance=torch.cat(location_variances).numpy(),
        aleatoric_variance=torch.cat(aleatoric_variances).numpy(),
        total_variance=torch.cat(total_variances).numpy(),
        target=torch.cat(targets).numpy(),
        degrees_of_freedom=degrees_of_freedom,
    )


def predictive_nll(
    predictions: PredictionArrays,
    calibration_scale: float = 1.0,
) -> float:
    if calibration_scale <= 0.0:
        raise ValueError("calibration_scale must be positive")
    return float(
        student_t_nll(
            torch.from_numpy(predictions.location),
            torch.from_numpy(predictions.predictive_scale * calibration_scale),
            predictions.degrees_of_freedom,
            torch.from_numpy(predictions.target),
        )
    )


def fit_calibration_scale(predictions: PredictionArrays) -> tuple[float, float]:
    """Fit one deterministic post-hoc scale on validation CRPS."""
    from scipy.optimize import minimize_scalar

    valid = (
        np.isfinite(predictions.location)
        & np.isfinite(predictions.predictive_scale)
        & np.isfinite(predictions.target)
        & (predictions.predictive_scale > 0.0)
    )
    if valid.sum() < 10:
        return 1.0, float("inf")

    location = predictions.location[valid]
    scale = predictions.predictive_scale[valid]
    target = predictions.target[valid]

    def objective(multiplier: float) -> float:
        return float(
            student_t_crps_numpy(
                location,
                scale * multiplier,
                predictions.degrees_of_freedom,
                target,
            ).mean()
        )

    result = minimize_scalar(
        objective,
        bounds=(0.1, 20.0),
        method="bounded",
        options={"xatol": 1e-6},
    )
    if not result.success or not np.isfinite(result.fun):
        return 1.0, objective(1.0)
    return float(result.x), float(result.fun)


def _strategy_metrics(
    location: np.ndarray,
    target: np.ndarray,
    threshold: float,
    fee_bps: float,
) -> dict[str, Any]:
    if threshold < 0.0 or fee_bps < 0.0:
        raise ValueError("threshold and fee_bps must be non-negative")
    position = np.where(
        location > threshold,
        1.0,
        np.where(location < -threshold, -1.0, 0.0),
    )
    previous = np.concatenate(([0.0], position[:-1]))
    turnover = np.abs(position - previous)
    gross = position * target
    fees = turnover * (fee_bps / 10_000.0)
    net = gross - fees
    active = position != 0.0
    active_accuracy = (
        float(np.mean(position[active] == np.sign(target[active])))
        if np.any(active)
        else 0.0
    )
    return {
        "strategy_threshold": float(threshold),
        "strategy_gross_return": float(np.mean(gross)),
        "strategy_fee_return": float(np.mean(fees)),
        "strategy_net_return": float(np.mean(net)),
        "strategy_turnover": float(np.mean(turnover)),
        "trade_coverage": float(np.mean(active)),
        "active_directional_accuracy": active_accuracy,
        "active_trade_count": int(np.sum(active)),
    }


def threshold_sweep(
    location: np.ndarray,
    target: np.ndarray,
    thresholds: tuple[float, ...],
    fee_bps: float,
) -> list[dict[str, Any]]:
    """Diagnostic sweep; callers must not use it for checkpoint selection."""
    return [
        _strategy_metrics(location, target, threshold, fee_bps)
        for threshold in thresholds
    ]


def evaluate_predictions(
    predictions: PredictionArrays,
    normalizer: Normalizer,
    config: RunConfig,
    *,
    calibration_scale: float = 1.0,
    include_threshold_sweep: bool = False,
    baseline: UnconditionalStudentT | None = None,
) -> EvaluationResult:
    if calibration_scale <= 0.0:
        raise ValueError("calibration_scale must be positive")

    target_scale = normalizer.target_scale
    location = predictions.location * target_scale
    target = predictions.target * target_scale
    predictive_scale = (
        predictions.predictive_scale * calibration_scale * target_scale
    )
    probability_up = probability_positive(
        torch.from_numpy(location),
        torch.from_numpy(predictive_scale),
        predictions.degrees_of_freedom,
    ).numpy()
    probability_down = 1.0 - probability_up
    binary_target = (target > 0.0).astype(np.float64)
    clipped_probability = np.clip(probability_up, 1e-7, 1.0 - 1e-7)
    directional_log_loss = float(
        -np.mean(
            binary_target * np.log(clipped_probability)
            + (1.0 - binary_target) * np.log(1.0 - clipped_probability)
        )
    )
    brier = float(np.mean((probability_up - binary_target) ** 2))

    error = target - location
    mse = float(np.mean(error**2))
    mae = float(np.mean(np.abs(error)))
    correlation = 0.0
    if np.std(location) > 1e-12 and np.std(target) > 1e-12:
        correlation = float(np.nan_to_num(np.corrcoef(location, target)[0, 1]))
    directional_accuracy = float(np.mean(location * target > 0.0))

    quantile_80 = student_t_quantile(
        0.90, predictions.degrees_of_freedom
    )
    quantile_95 = student_t_quantile(
        0.975, predictions.degrees_of_freedom
    )
    absolute_error = np.abs(error)
    half_width_80 = quantile_80 * predictive_scale
    half_width_95 = quantile_95 * predictive_scale
    coverage_80 = float(np.mean(absolute_error <= half_width_80))
    coverage_95 = float(np.mean(absolute_error <= half_width_95))
    raw_crps = float(
        student_t_crps_numpy(
            location,
            predictive_scale,
            predictions.degrees_of_freedom,
            target,
        ).mean()
    )

    strategy = _strategy_metrics(
        location,
        target,
        config.trade_threshold,
        config.fee_bps,
    )
    metrics: dict[str, Any] = {
        "n_samples": int(len(target)),
        "predictive_nll_normalized": predictive_nll(
            predictions, calibration_scale
        ),
        "crps_raw_return": raw_crps,
        "mse_raw_return": mse,
        "rmse_raw_return": float(np.sqrt(mse)),
        "mae_raw_return": mae,
        "correlation": correlation,
        "directional_accuracy": directional_accuracy,
        "directional_log_loss": directional_log_loss,
        "brier_score": brier,
        "coverage_80": coverage_80,
        "coverage_95": coverage_95,
        "mean_interval_width_80": float(np.mean(2.0 * half_width_80)),
        "mean_interval_width_95": float(np.mean(2.0 * half_width_95)),
        "calibration_scale": float(calibration_scale),
        "degrees_of_freedom": predictions.degrees_of_freedom,
        "mean_aleatoric_std_raw": float(
            np.mean(np.sqrt(predictions.aleatoric_variance) * target_scale)
        ),
        "mean_epistemic_std_raw": float(
            np.mean(np.sqrt(predictions.location_variance) * target_scale)
        ),
        "mean_total_std_raw_calibrated": float(
            np.mean(np.sqrt(predictions.total_variance) * calibration_scale * target_scale)
        ),
        **strategy,
    }
    if baseline is not None:
        baseline_nll = baseline.nll(predictions.target)
        baseline_probability_up = baseline.probability_up()
        baseline_probability_up = float(
            np.clip(baseline_probability_up, 1e-7, 1.0 - 1e-7)
        )
        baseline_directional_log_loss = float(
            -np.mean(
                binary_target * np.log(baseline_probability_up)
                + (1.0 - binary_target)
                * np.log(1.0 - baseline_probability_up)
            )
        )
        baseline_brier = float(
            np.mean((baseline_probability_up - binary_target) ** 2)
        )
        baseline_crps = float(
            student_t_crps_numpy(
                np.full_like(target, baseline.location * target_scale),
                np.full_like(target, baseline.scale * target_scale),
                baseline.degrees_of_freedom,
                target,
            ).mean()
        )
        metrics.update(
            {
                "baseline_predictive_nll_normalized": baseline_nll,
                "nll_improvement_vs_unconditional": baseline_nll
                - metrics["predictive_nll_normalized"],
                "baseline_crps_raw_return": baseline_crps,
                "crps_improvement_vs_unconditional": baseline_crps - raw_crps,
                "baseline_directional_log_loss": baseline_directional_log_loss,
                "directional_log_loss_improvement_vs_unconditional":
                    baseline_directional_log_loss - directional_log_loss,
                "baseline_brier_score": baseline_brier,
                "brier_improvement_vs_unconditional": baseline_brier - brier,
            }
        )

    if include_threshold_sweep and config.threshold_sweep:
        metrics["diagnostic_threshold_sweep"] = threshold_sweep(
            location, target, config.threshold_sweep, config.fee_bps
        )
    return EvaluationResult(metrics, predictions)
