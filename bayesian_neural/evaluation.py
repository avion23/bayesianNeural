"""Proper Gaussian scores, calibration, direction, and fee diagnostics."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, cast

import numpy as np
import torch
from scipy.special import ndtr, ndtri
from scipy.stats import kstest, spearmanr

from .baseline import UnconditionalGaussian
from .config import RunConfig
from .data import Normalizer
from .probability import gaussian_crps_numpy, gaussian_nll

_QUANTILE_LEVELS = np.arange(0.05, 1.0, 0.05)
_QUANTILE_Z = ndtri(_QUANTILE_LEVELS)[:, None]
_INTERVAL_HALF_Z = {level: float(ndtri(0.5 + level / 200.0)) for level in (50, 80, 95)}


@dataclass(frozen=True, slots=True)
class PredictionArrays:
    """Normalized predictive moments collected in flat Structure-of-Arrays form."""

    location: np.ndarray
    aleatoric_variance: np.ndarray
    epistemic_variance: np.ndarray
    total_variance: np.ndarray
    target: np.ndarray

    def __post_init__(self) -> None:
        target = np.asarray(self.target, dtype=np.float64).reshape(-1)
        if len(target) == 0 or not np.isfinite(target).all():
            raise ValueError("prediction arrays require finite non-empty targets")
        object.__setattr__(self, "target", np.ascontiguousarray(target))
        for name in (
            "location",
            "aleatoric_variance",
            "epistemic_variance",
            "total_variance",
        ):
            value = np.asarray(getattr(self, name), dtype=np.float64).reshape(-1)
            if len(value) != len(target) or not np.isfinite(value).all():
                raise ValueError("prediction arrays must have equal finite lengths")
            object.__setattr__(self, name, np.ascontiguousarray(value))
        if np.any(self.aleatoric_variance <= 0.0):
            raise ValueError("aleatoric variance must be positive")
        if np.any(self.epistemic_variance < -1e-12):
            raise ValueError("epistemic variance must be non-negative")
        if np.any(self.total_variance <= 0.0):
            raise ValueError("total variance must be positive")

    @property
    def mean(self) -> np.ndarray:
        return self.location


@dataclass(frozen=True, slots=True)
class EvaluationResult:
    metrics: dict[str, Any]
    predictions: PredictionArrays


def predictive_nll(predictions: PredictionArrays) -> float:
    return float(
        gaussian_nll(
            torch.from_numpy(predictions.location),
            torch.from_numpy(predictions.total_variance),
            torch.from_numpy(predictions.target),
        )
    )


def predictive_student_t_nll(
    predictions: PredictionArrays,
    *,
    df: float = 4.5,
) -> float:
    """Variance-matched Student-t predictive NLL using total predictive variance."""
    if not np.isfinite(df) or df <= 2.0:
        raise ValueError("Student-t df must be finite and strictly greater than 2")
    variance = np.maximum(
        np.asarray(predictions.total_variance, dtype=np.float64),
        np.finfo(np.float64).tiny,
    )
    scale_sq = ((df - 2.0) / df) * variance
    diff_sq = (
        np.asarray(predictions.target, dtype=np.float64)
        - np.asarray(predictions.location, dtype=np.float64)
    ) ** 2
    log_norm = (
        math.lgamma(0.5 * (df + 1.0))
        - math.lgamma(0.5 * df)
        - 0.5 * math.log(math.pi * df)
    )
    nll = (
        -log_norm
        + 0.5 * np.log(scale_sq)
        + 0.5 * (df + 1.0) * np.log1p(diff_sq / (df * scale_sq))
    )
    return float(np.mean(nll))


def predictive_crps(predictions: PredictionArrays, target_scale: float = 1.0) -> float:
    if not np.isfinite(target_scale) or target_scale <= 0.0:
        raise ValueError("target_scale must be positive and finite")
    scale = float(target_scale)
    return float(
        gaussian_crps_numpy(
            predictions.location * scale,
            np.sqrt(predictions.total_variance) * scale,
            predictions.target * scale,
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
    turnover = np.empty_like(position)
    turnover[0] = abs(float(position[0]))
    turnover[1:] = np.abs(position[1:] - position[:-1])
    gross = position * target
    fees = turnover * (fee_bps / 10_000.0)
    active = position != 0.0
    return {
        "strategy_threshold": float(threshold),
        "strategy_gross_return": float(np.mean(gross)),
        "strategy_fee_return": float(np.mean(fees)),
        "strategy_net_return": float(np.mean(gross - fees)),
        "strategy_turnover": float(np.mean(turnover)),
        "trade_coverage": float(np.mean(active)),
        "active_directional_accuracy": (
            float(np.mean(position[active] == np.sign(target[active])))
            if np.any(active)
            else 0.0
        ),
        "active_trade_count": int(np.sum(active)),
    }


def _direction_calibration_error(
    probability: np.ndarray,
    event: np.ndarray,
    bins: int = 10,
) -> float:
    order = np.argsort(probability, kind="stable")
    error = 0.0
    for group in np.array_split(order, min(bins, len(order))):
        if len(group):
            error += (
                len(group)
                / len(order)
                * abs(
                    float(np.mean(probability[group])) - float(np.mean(event[group]))
                )
            )
    return float(error)


def evaluate_predictions(
    predictions: PredictionArrays,
    normalizer: Normalizer,
    config: RunConfig,
    *,
    baseline: UnconditionalGaussian | None = None,
    include_threshold_sweep: bool = False,
) -> EvaluationResult:
    """Evaluate a frozen split using pure vectorized NumPy/Cephes ufuncs."""
    target_scale = normalizer.target_scale
    location = np.asarray(
        normalizer.denormalize_targets(predictions.location), dtype=np.float64
    )
    target = np.asarray(
        normalizer.denormalize_targets(predictions.target), dtype=np.float64
    )
    total_std = np.sqrt(predictions.total_variance) * target_scale
    error = target - location
    absolute_error = np.abs(error)
    probability_up = ndtr(location / total_std)
    target_positive_rate = float(np.mean(target > 0.0))
    target_sign_degenerate = bool(np.all(target > 0.0) or np.all(target < 0.0))
    if target_sign_degenerate:
        directional_log_loss: float | None = None
        brier: float | None = None
        calibration_ece: float | None = None
    else:
        event = (target > 0.0).astype(np.float64)
        clipped = np.clip(probability_up, 1e-7, 1.0 - 1e-7)
        directional_log_loss = float(
            -np.mean(event * np.log(clipped) + (1.0 - event) * np.log1p(-clipped))
        )
        brier = float(np.mean((probability_up - event) ** 2))
        calibration_ece = _direction_calibration_error(probability_up, event)

    standardized = error / total_std
    pit = ndtr(standardized)
    pit_ks = float(kstest(pit, "uniform").statistic)
    quantiles = location[None, :] + total_std[None, :] * _QUANTILE_Z
    calibration_rmse = float(
        np.sqrt(
            np.mean((np.mean(target[None, :] <= quantiles, axis=1) - _QUANTILE_LEVELS) ** 2)
        )
    )

    interval_metrics: dict[str, float] = {}
    for level, z_mult in _INTERVAL_HALF_Z.items():
        half_width = z_mult * total_std
        coverage = float(np.mean(absolute_error <= half_width))
        interval_metrics[f"coverage_{level}"] = coverage
        interval_metrics[f"coverage_error_{level}"] = coverage - level / 100.0
        interval_metrics[f"mean_interval_width_{level}"] = float(2.0 * np.mean(half_width))

    correlation = 0.0
    if np.std(location) > 1e-12 and np.std(target) > 1e-12:
        correlation = float(np.nan_to_num(np.corrcoef(location, target)[0, 1]))
    uncertainty_rank = 0.0
    if np.std(total_std) > 1e-12 and np.std(absolute_error) > 1e-12:
        spearman_result = spearmanr(total_std, absolute_error)
        uncertainty_rank = float(np.nan_to_num(cast(float, spearman_result[0])))

    final_nll = predictive_nll(predictions)
    final_crps = predictive_crps(predictions, target_scale)
    mse = float(np.mean(error * error))
    metrics: dict[str, Any] = {
        "sample_count": int(len(target)),
        "predictive_nll_normalized": final_nll,
        "gaussian_nll_normalized": final_nll,
        "crps_raw_return": final_crps,
        "gaussian_crps_raw_return": final_crps,
        "mse_raw_return": mse,
        "rmse_raw_return": math.sqrt(mse),
        "mae_raw_return": float(np.mean(absolute_error)),
        "correlation": correlation,
        "target_positive_rate": target_positive_rate,
        "target_sign_degenerate": target_sign_degenerate,
        "directional_metrics_valid": not target_sign_degenerate,
        "directional_accuracy": (
            None if target_sign_degenerate else float(np.mean(location * target > 0.0))
        ),
        "directional_log_loss": directional_log_loss,
        "brier_score": brier,
        "direction_calibration_ece": calibration_ece,
        "pit_mean": float(np.mean(pit)),
        "pit_variance": float(np.var(pit)),
        "pit_uniform_ks": pit_ks,
        "quantile_calibration_rmse": calibration_rmse,
        "total_uncertainty_error_spearman": uncertainty_rank,
        "mean_probability_up": float(np.mean(probability_up)),
        "mean_probability_down": float(np.mean(1.0 - probability_up)),
        "mean_aleatoric_std_raw": float(
            np.mean(np.sqrt(predictions.aleatoric_variance) * target_scale)
        ),
        "mean_epistemic_std_raw": float(
            np.mean(
                np.sqrt(np.maximum(predictions.epistemic_variance, 0.0)) * target_scale
            )
        ),
        "mean_total_std_raw": float(np.mean(total_std)),
        **interval_metrics,
    }
    if target_sign_degenerate:
        metrics["directional_accuracy_note"] = "undefined: target has a single sign"
        metrics["strategy_metrics_note"] = "undefined: target has a single sign"
    else:
        metrics.update(
            _strategy_metrics(location, target, config.trade_threshold, config.fee_bps)
        )
    if baseline is not None:
        baseline_nll = baseline.nll(predictions.target)
        baseline_crps = baseline.crps(predictions.target) * target_scale
        metrics.update(
            {
                "baseline_predictive_nll_normalized": baseline_nll,
                "nll_improvement_vs_unconditional": baseline_nll - final_nll,
                "baseline_crps_raw_return": baseline_crps,
                "crps_improvement_vs_unconditional": baseline_crps - final_crps,
            }
        )
    if (
        include_threshold_sweep
        and config.threshold_sweep
        and not target_sign_degenerate
    ):
        metrics["diagnostic_threshold_sweep"] = [
            _strategy_metrics(location, target, threshold, config.fee_bps)
            for threshold in config.threshold_sweep
        ]
    return EvaluationResult(metrics, predictions)


__all__ = [
    "EvaluationResult",
    "PredictionArrays",
    "evaluate_predictions",
    "predictive_crps",
    "predictive_nll",
]
