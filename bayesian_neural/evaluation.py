"""Proper-score evaluation, calibration diagnostics, and fixed-policy metrics."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from .baseline import UnconditionalStudentT
from .config import RunConfig
from .data import Normalizer
from .probability import probability_positive, student_t_crps_numpy, student_t_nll


@dataclass(frozen=True, slots=True)
class PredictionArrays:
    location: np.ndarray
    scale: np.ndarray
    degrees_of_freedom: np.ndarray
    epistemic_variance: np.ndarray
    aleatoric_variance: np.ndarray
    total_variance: np.ndarray
    leverage: np.ndarray
    target: np.ndarray

    def __post_init__(self) -> None:
        target = np.asarray(self.target, dtype=np.float64).reshape(-1)
        if len(target) == 0:
            raise ValueError("prediction arrays must not be empty")
        object.__setattr__(self, "target", target)
        for name in (
            "location",
            "scale",
            "degrees_of_freedom",
            "epistemic_variance",
            "aleatoric_variance",
            "total_variance",
            "leverage",
        ):
            value = np.asarray(getattr(self, name), dtype=np.float64).reshape(-1)
            if len(value) != len(target):
                raise ValueError("prediction arrays must have equal length")
            if not np.isfinite(value).all():
                raise ValueError(f"{name} contains non-finite values")
            object.__setattr__(self, name, value)
        if np.any(self.scale <= 0.0) or np.any(self.degrees_of_freedom <= 2.0):
            raise ValueError("invalid predictive Student-t parameters")
        if np.any(self.epistemic_variance < -1e-12):
            raise ValueError("epistemic variance must be non-negative")
        if np.any(self.aleatoric_variance <= 0.0):
            raise ValueError("aleatoric variance must be positive")


@dataclass(frozen=True, slots=True)
class EvaluationResult:
    metrics: dict[str, Any]
    predictions: PredictionArrays


def predictive_nll(predictions: PredictionArrays) -> float:
    return float(
        student_t_nll(
            torch.from_numpy(predictions.location),
            torch.from_numpy(predictions.scale),
            torch.from_numpy(predictions.degrees_of_freedom),
            torch.from_numpy(predictions.target),
        )
    )


def predictive_crps(
    predictions: PredictionArrays,
    target_scale: float,
) -> float:
    return float(
        student_t_crps_numpy(
            predictions.location * target_scale,
            predictions.scale * target_scale,
            predictions.degrees_of_freedom,
            predictions.target * target_scale,
        ).mean()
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
    return {
        "strategy_threshold": float(threshold),
        "strategy_gross_return": float(np.mean(gross)),
        "strategy_fee_return": float(np.mean(fees)),
        "strategy_net_return": float(np.mean(net)),
        "strategy_turnover": float(np.mean(turnover)),
        "trade_coverage": float(np.mean(active)),
        "active_directional_accuracy": (
            float(np.mean(position[active] == np.sign(target[active])))
            if np.any(active)
            else 0.0
        ),
        "active_trade_count": int(np.sum(active)),
    }


def _candidate_scores(
    predictions: PredictionArrays,
    target_scale: float,
) -> dict[str, float]:
    return {
        "nll": predictive_nll(predictions),
        "crps": predictive_crps(predictions, target_scale),
    }


def _direction_calibration_error(
    probability: np.ndarray,
    target: np.ndarray,
    bins: int = 10,
) -> float:
    """Equal-mass expected calibration error for the positive-return event."""
    order = np.argsort(probability, kind="stable")
    groups = np.array_split(order, min(bins, len(order)))
    error = 0.0
    for group in groups:
        if len(group) == 0:
            continue
        weight = len(group) / len(order)
        error += weight * abs(
            float(np.mean(probability[group])) - float(np.mean(target[group]))
        )
    return float(error)


def evaluate_predictions(
    predictions: PredictionArrays,
    normalizer: Normalizer,
    config: RunConfig,
    *,
    baseline: UnconditionalStudentT,
    dynamic_baseline_predictions: PredictionArrays,
    standard_static_predictions: PredictionArrays,
    standard_dynamic_predictions: PredictionArrays,
    rich_static_predictions: PredictionArrays,
    include_threshold_sweep: bool = False,
) -> EvaluationResult:
    from scipy.stats import kstest, spearmanr, t

    target_scale = normalizer.target_scale
    location = predictions.location * target_scale
    target = predictions.target * target_scale
    scale = predictions.scale * target_scale
    df = predictions.degrees_of_freedom

    probability_up = probability_positive(
        torch.from_numpy(location),
        torch.from_numpy(scale),
        torch.from_numpy(df),
    ).numpy()
    probability_down = 1.0 - probability_up
    binary = (target > 0.0).astype(np.float64)
    clipped = np.clip(probability_up, 1e-7, 1.0 - 1e-7)
    directional_log_loss = float(
        -np.mean(
            binary * np.log(clipped)
            + (1.0 - binary) * np.log(1.0 - clipped)
        )
    )
    brier = float(np.mean((probability_up - binary) ** 2))
    direction_ece = _direction_calibration_error(probability_up, binary)

    error = target - location
    absolute_error = np.abs(error)
    standardized = error / scale
    pit = t.cdf(standardized, df=df)
    pit_ks = float(kstest(pit, "uniform").statistic)
    calibration_levels = np.arange(0.05, 1.0, 0.05)
    quantiles = location[None, :] + scale[None, :] * t.ppf(
        calibration_levels[:, None],
        df=df[None, :],
    )
    empirical = np.mean(target[None, :] <= quantiles, axis=1)
    quantile_calibration_rmse = float(
        np.sqrt(np.mean((empirical - calibration_levels) ** 2))
    )

    intervals: dict[int, tuple[np.ndarray, float]] = {}
    for level in (50, 80, 95):
        quantile = t.ppf(0.5 + level / 200.0, df=df)
        half_width = quantile * scale
        intervals[level] = (
            half_width,
            float(np.mean(absolute_error <= half_width)),
        )

    final_nll = predictive_nll(predictions)
    final_crps = predictive_crps(predictions, target_scale)
    dynamic_baseline = _candidate_scores(
        dynamic_baseline_predictions,
        target_scale,
    )
    standard_static = _candidate_scores(
        standard_static_predictions,
        target_scale,
    )
    standard_dynamic = _candidate_scores(
        standard_dynamic_predictions,
        target_scale,
    )
    rich_static = _candidate_scores(rich_static_predictions, target_scale)

    correlation = 0.0
    if np.std(location) > 1e-12 and np.std(target) > 1e-12:
        correlation = float(np.nan_to_num(np.corrcoef(location, target)[0, 1]))
    total_std = np.sqrt(predictions.total_variance) * target_scale
    epistemic_std = np.sqrt(predictions.epistemic_variance) * target_scale
    total_error_rank = float(
        np.nan_to_num(spearmanr(total_std, absolute_error).statistic)
    )
    epistemic_error_rank = float(
        np.nan_to_num(spearmanr(epistemic_std, absolute_error).statistic)
    )

    metrics: dict[str, Any] = {
        "sample_count": int(len(target)),
        "predictive_nll_normalized": final_nll,
        "crps_raw_return": final_crps,
        "mse_raw_return": float(np.mean(error**2)),
        "rmse_raw_return": float(np.sqrt(np.mean(error**2))),
        "mae_raw_return": float(np.mean(absolute_error)),
        "correlation": correlation,
        "directional_accuracy": float(np.mean(location * target > 0.0)),
        "directional_log_loss": directional_log_loss,
        "brier_score": brier,
        "direction_calibration_ece": direction_ece,
        "pit_mean": float(np.mean(pit)),
        "pit_variance": float(np.var(pit)),
        "pit_uniform_ks": pit_ks,
        "quantile_calibration_rmse": quantile_calibration_rmse,
        "coverage_50": intervals[50][1],
        "coverage_80": intervals[80][1],
        "coverage_95": intervals[95][1],
        "coverage_error_50": intervals[50][1] - 0.50,
        "coverage_error_80": intervals[80][1] - 0.80,
        "coverage_error_95": intervals[95][1] - 0.95,
        "mean_interval_width_50": float(np.mean(2.0 * intervals[50][0])),
        "mean_interval_width_80": float(np.mean(2.0 * intervals[80][0])),
        "mean_interval_width_95": float(np.mean(2.0 * intervals[95][0])),
        "mean_probability_up": float(np.mean(probability_up)),
        "mean_probability_down": float(np.mean(probability_down)),
        "mean_degrees_of_freedom": float(np.mean(df)),
        "mean_aleatoric_std_raw": float(
            np.mean(np.sqrt(predictions.aleatoric_variance) * target_scale)
        ),
        "mean_epistemic_std_raw": float(
            np.mean(np.sqrt(predictions.epistemic_variance) * target_scale)
        ),
        "mean_total_std_raw": float(
            np.mean(total_std)
        ),
        "total_uncertainty_error_spearman": total_error_rank,
        "epistemic_uncertainty_error_spearman": epistemic_error_rank,
        "mean_leverage": float(np.mean(predictions.leverage)),
        "max_leverage": float(np.max(predictions.leverage)),
        **_strategy_metrics(
            location,
            target,
            config.trade_threshold,
            config.fee_bps,
        ),
    }

    baseline_nll = baseline.nll(predictions.target)
    baseline_crps = baseline.crps(predictions.target) * target_scale
    baseline_probability = float(
        np.clip(baseline.probability_up(), 1e-7, 1.0 - 1e-7)
    )
    baseline_directional_log_loss = float(
        -np.mean(
            binary * np.log(baseline_probability)
            + (1.0 - binary) * np.log(1.0 - baseline_probability)
        )
    )
    baseline_brier = float(np.mean((baseline_probability - binary) ** 2))

    dynamic_baseline_location = (
        dynamic_baseline_predictions.location * target_scale
    )
    dynamic_baseline_scale = dynamic_baseline_predictions.scale * target_scale
    dynamic_baseline_probability = probability_positive(
        torch.from_numpy(dynamic_baseline_location),
        torch.from_numpy(dynamic_baseline_scale),
        torch.from_numpy(dynamic_baseline_predictions.degrees_of_freedom),
    ).numpy()
    dynamic_baseline_probability = np.clip(
        dynamic_baseline_probability, 1e-7, 1.0 - 1e-7
    )
    dynamic_baseline_directional_log_loss = float(
        -np.mean(
            binary * np.log(dynamic_baseline_probability)
            + (1.0 - binary) * np.log(1.0 - dynamic_baseline_probability)
        )
    )
    dynamic_baseline_brier = float(
        np.mean((dynamic_baseline_probability - binary) ** 2)
    )
    metrics.update(
        {
            "baseline_predictive_nll_normalized": baseline_nll,
            "nll_improvement_vs_unconditional": baseline_nll - final_nll,
            "baseline_crps_raw_return": baseline_crps,
            "crps_improvement_vs_unconditional": baseline_crps - final_crps,
            "baseline_directional_log_loss": baseline_directional_log_loss,
            "directional_log_loss_improvement_vs_unconditional":
                baseline_directional_log_loss - directional_log_loss,
            "baseline_brier_score": baseline_brier,
            "brier_improvement_vs_unconditional": baseline_brier - brier,
            "dynamic_unconditional_nll": dynamic_baseline["nll"],
            "nll_improvement_vs_dynamic_unconditional":
                dynamic_baseline["nll"] - final_nll,
            "dynamic_unconditional_crps": dynamic_baseline["crps"],
            "crps_improvement_vs_dynamic_unconditional":
                dynamic_baseline["crps"] - final_crps,
            "dynamic_unconditional_directional_log_loss":
                dynamic_baseline_directional_log_loss,
            "directional_log_loss_improvement_vs_dynamic_unconditional":
                dynamic_baseline_directional_log_loss - directional_log_loss,
            "dynamic_unconditional_brier_score": dynamic_baseline_brier,
            "brier_improvement_vs_dynamic_unconditional":
                dynamic_baseline_brier - brier,
            "standard_static_bll_nll": standard_static["nll"],
            "standard_static_bll_crps": standard_static["crps"],
            "standard_dynamic_bll_nll": standard_dynamic["nll"],
            "standard_dynamic_bll_crps": standard_dynamic["crps"],
            "rich_static_bll_nll": rich_static["nll"],
            "rich_static_bll_crps": rich_static["crps"],
            "rich_static_nll_gain_vs_standard_static":
                standard_static["nll"] - rich_static["nll"],
            "rich_static_crps_gain_vs_standard_static":
                standard_static["crps"] - rich_static["crps"],
            "dynamic_nll_gain_over_rich_static": rich_static["nll"] - final_nll,
            "dynamic_crps_gain_over_rich_static": rich_static["crps"] - final_crps,
            "rich_dynamic_nll_gain_vs_standard_dynamic":
                standard_dynamic["nll"] - final_nll,
            "rich_dynamic_crps_gain_vs_standard_dynamic":
                standard_dynamic["crps"] - final_crps,
        }
    )

    if include_threshold_sweep and config.threshold_sweep:
        metrics["diagnostic_threshold_sweep"] = [
            _strategy_metrics(location, target, value, config.fee_bps)
            for value in config.threshold_sweep
        ]
    return EvaluationResult(metrics, predictions)
