"""Proper-score evaluation and fixed-policy diagnostics."""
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
    epistemic_variance: np.ndarray
    aleatoric_variance: np.ndarray
    total_variance: np.ndarray
    target: np.ndarray
    degrees_of_freedom: float

    def __post_init__(self) -> None:
        target = np.asarray(self.target, dtype=np.float64).reshape(-1)
        count = len(target)
        if count == 0:
            raise ValueError("prediction arrays must not be empty")
        object.__setattr__(self, "target", target)
        for name in (
            "location",
            "predictive_scale",
            "epistemic_variance",
            "aleatoric_variance",
            "total_variance",
        ):
            value = np.asarray(getattr(self, name), dtype=np.float64).reshape(-1)
            if len(value) != count:
                raise ValueError("prediction arrays must have equal length")
            if not np.isfinite(value).all():
                raise ValueError(f"{name} contains non-finite values")
            object.__setattr__(self, name, value)
        if np.any(self.predictive_scale <= 0.0):
            raise ValueError("predictive_scale must be positive")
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
    epistemic: list[torch.Tensor] = []
    aleatoric: list[torch.Tensor] = []
    total: list[torch.Tensor] = []
    targets: list[torch.Tensor] = []
    degrees_of_freedom = None
    was_training = model.training
    model.eval()
    try:
        for inputs, target in loader:
            output = model(inputs.to(device))
            locations.append(output.location.cpu())
            scales.append(output.predictive_scale.cpu())
            epistemic.append(output.epistemic_variance.cpu())
            aleatoric.append(output.aleatoric_variance.cpu())
            total.append(output.total_variance.cpu())
            targets.append(target.reshape(-1).cpu())
            degrees_of_freedom = float(output.degrees_of_freedom.cpu())
    finally:
        model.train(was_training)
    if not targets or degrees_of_freedom is None:
        raise ValueError("evaluation loader is empty")
    return PredictionArrays(
        torch.cat(locations).numpy(),
        torch.cat(scales).numpy(),
        torch.cat(epistemic).numpy(),
        torch.cat(aleatoric).numpy(),
        torch.cat(total).numpy(),
        torch.cat(targets).numpy(),
        degrees_of_freedom,
    )


def predictive_nll(predictions: PredictionArrays) -> float:
    return float(
        student_t_nll(
            torch.from_numpy(predictions.location),
            torch.from_numpy(predictions.predictive_scale),
            predictions.degrees_of_freedom,
            torch.from_numpy(predictions.target),
        )
    )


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
    return [
        _strategy_metrics(location, target, threshold, fee_bps)
        for threshold in thresholds
    ]


def evaluate_predictions(
    predictions: PredictionArrays,
    normalizer: Normalizer,
    config: RunConfig,
    *,
    include_threshold_sweep: bool = False,
    baseline: UnconditionalStudentT | None = None,
) -> EvaluationResult:
    target_scale = normalizer.target_scale
    location = predictions.location * target_scale
    target = predictions.target * target_scale
    predictive_scale = predictions.predictive_scale * target_scale
    probability_up = probability_positive(
        torch.from_numpy(location),
        torch.from_numpy(predictive_scale),
        predictions.degrees_of_freedom,
    ).numpy()
    binary_target = (target > 0.0).astype(np.float64)
    clipped = np.clip(probability_up, 1e-7, 1.0 - 1e-7)
    directional_log_loss = float(
        -np.mean(
            binary_target * np.log(clipped)
            + (1.0 - binary_target) * np.log(1.0 - clipped)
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

    q80 = student_t_quantile(0.90, predictions.degrees_of_freedom)
    q95 = student_t_quantile(0.975, predictions.degrees_of_freedom)
    absolute_error = np.abs(error)
    half_width_80 = q80 * predictive_scale
    half_width_95 = q95 * predictive_scale
    crps = float(
        student_t_crps_numpy(
            location,
            predictive_scale,
            predictions.degrees_of_freedom,
            target,
        ).mean()
    )

    metrics: dict[str, Any] = {
        "n_samples": int(len(target)),
        "predictive_nll_normalized": predictive_nll(predictions),
        "crps_raw_return": crps,
        "mse_raw_return": mse,
        "rmse_raw_return": float(np.sqrt(mse)),
        "mae_raw_return": mae,
        "correlation": correlation,
        "directional_accuracy": directional_accuracy,
        "directional_log_loss": directional_log_loss,
        "brier_score": brier,
        "coverage_80": float(np.mean(absolute_error <= half_width_80)),
        "coverage_95": float(np.mean(absolute_error <= half_width_95)),
        "mean_interval_width_80": float(np.mean(2.0 * half_width_80)),
        "mean_interval_width_95": float(np.mean(2.0 * half_width_95)),
        "degrees_of_freedom": predictions.degrees_of_freedom,
        "mean_aleatoric_std_raw": float(
            np.mean(np.sqrt(predictions.aleatoric_variance)) * target_scale
        ),
        "mean_epistemic_std_raw": float(
            np.mean(np.sqrt(predictions.epistemic_variance)) * target_scale
        ),
        "mean_total_std_raw": float(
            np.mean(np.sqrt(predictions.total_variance)) * target_scale
        ),
        **_strategy_metrics(
            location,
            target,
            config.trade_threshold,
            config.fee_bps,
        ),
    }

    if baseline is not None:
        baseline_nll = baseline.nll(predictions.target)
        baseline_probability = float(
            np.clip(baseline.probability_up(), 1e-7, 1.0 - 1e-7)
        )
        baseline_directional_log_loss = float(
            -np.mean(
                binary_target * np.log(baseline_probability)
                + (1.0 - binary_target) * np.log(1.0 - baseline_probability)
            )
        )
        baseline_brier = float(
            np.mean((baseline_probability - binary_target) ** 2)
        )
        baseline_crps = baseline.crps(predictions.target) * target_scale
        metrics.update(
            {
                "baseline_predictive_nll_normalized": baseline_nll,
                "nll_improvement_vs_unconditional": baseline_nll
                - metrics["predictive_nll_normalized"],
                "baseline_crps_raw_return": baseline_crps,
                "crps_improvement_vs_unconditional": baseline_crps - crps,
                "baseline_directional_log_loss": baseline_directional_log_loss,
                "directional_log_loss_improvement_vs_unconditional":
                    baseline_directional_log_loss - directional_log_loss,
                "baseline_brier_score": baseline_brier,
                "brier_improvement_vs_unconditional": baseline_brier - brier,
            }
        )

    if include_threshold_sweep and config.threshold_sweep:
        metrics["diagnostic_threshold_sweep"] = threshold_sweep(
            location,
            target,
            config.threshold_sweep,
            config.fee_bps,
        )
    return EvaluationResult(metrics, predictions)
