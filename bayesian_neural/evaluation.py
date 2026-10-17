"""Proper Gaussian scores, calibration, direction, and fee diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, cast

import numpy as np
import torch

from .baseline import UnconditionalGaussian
from .config import RunConfig
from .data import Normalizer
from .probability import gaussian_crps_numpy, gaussian_nll


@dataclass(frozen=True, slots=True)
class PredictionArrays:
    """Normalized predictive moments collected for one split."""

    location: np.ndarray
    aleatoric_variance: np.ndarray
    epistemic_variance: np.ndarray
    total_variance: np.ndarray
    target: np.ndarray

    def __post_init__(self) -> None:
        target = np.asarray(self.target, dtype=np.float64).reshape(-1)
        if len(target) == 0 or not np.isfinite(target).all():
            raise ValueError("prediction arrays require finite non-empty targets")
        object.__setattr__(self, "target", target)
        for name in (
            "location",
            "aleatoric_variance",
            "epistemic_variance",
            "total_variance",
        ):
            value = np.asarray(getattr(self, name), dtype=np.float64).reshape(-1)
            if len(value) != len(target) or not np.isfinite(value).all():
                raise ValueError("prediction arrays must have equal finite lengths")
            object.__setattr__(self, name, value)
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
    turnover = np.abs(position - np.concatenate(([0.0], position[:-1])))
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
                * abs(float(np.mean(probability[group])) - float(np.mean(event[group])))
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
    """Evaluate a frozen split without using trading metrics for selection.

    Directional metrics assume the target takes both signs.  When every
    target value is positive (or negative), ``(prediction * target) > 0``
    is trivially satisfied and the directional accuracy is meaningless, so
    it is reported as ``None`` and flagged through ``directional_metrics_valid``
    plus a ``directional_accuracy_note``.  The probabilistic directional
    scores (``directional_log_loss``, ``brier_score``, and
    ``direction_calibration_ece``) are conditioned on the same degenerate
    sign event and are reported as ``None`` under the same note.  Strategy
    metrics are gated out for the same reason and replaced by
    ``strategy_metrics_note``.
    """
    from scipy.stats import kstest, norm, spearmanr

    target_scale = normalizer.target_scale
    location = predictions.location * target_scale
    target = predictions.target * target_scale
    total_std = np.sqrt(predictions.total_variance) * target_scale
    error = target - location
    absolute_error = np.abs(error)
    probability_up = norm.cdf(location / total_std)
    target_positive_rate = float(np.mean(target > 0.0))
    target_sign_degenerate = bool(np.all(target > 0.0) or np.all(target < 0.0))
    if target_sign_degenerate:
        # Conditioned on the degenerate sign event, these scores are
        # meaningless; report JSON nulls (allow_nan=False-safe) like
        # directional_accuracy instead of numbers over a constant event.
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
    pit = norm.cdf(standardized)
    pit_ks = float(kstest(pit, "uniform").statistic)
    levels = np.arange(0.05, 1.0, 0.05)
    quantiles = location[None, :] + total_std[None, :] * norm.ppf(levels[:, None])
    calibration_rmse = float(
        np.sqrt(np.mean((np.mean(target[None, :] <= quantiles, axis=1) - levels) ** 2))
    )

    interval_data: dict[int, tuple[float, float]] = {}
    for level in (50, 80, 95):
        half_width = norm.ppf(0.5 + level / 200.0) * total_std
        interval_data[level] = (
            float(np.mean(absolute_error <= half_width)),
            float(np.mean(2.0 * half_width)),
        )

    correlation = 0.0
    if np.std(location) > 1e-12 and np.std(target) > 1e-12:
        correlation = float(np.nan_to_num(np.corrcoef(location, target)[0, 1]))
    spearman_result = spearmanr(total_std, absolute_error)
    uncertainty_rank = float(np.nan_to_num(cast(float, spearman_result[0])))
    final_nll = predictive_nll(predictions)
    final_crps = predictive_crps(predictions, target_scale)
    metrics: dict[str, Any] = {
        "sample_count": int(len(target)),
        "predictive_nll_normalized": final_nll,
        "gaussian_nll_normalized": final_nll,
        "crps_raw_return": final_crps,
        "gaussian_crps_raw_return": final_crps,
        "mse_raw_return": float(np.mean(error**2)),
        "rmse_raw_return": float(np.sqrt(np.mean(error**2))),
        "mae_raw_return": float(np.mean(absolute_error)),
        "correlation": correlation,
        "target_positive_rate": target_positive_rate,
        "target_sign_degenerate": target_sign_degenerate,
        "directional_metrics_valid": not target_sign_degenerate,
        # None (JSON null) instead of NaN: progress persistence serializes
        # with allow_nan=False and plain json.dump would emit invalid JSON.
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
            np.mean(np.sqrt(predictions.epistemic_variance) * target_scale)
        ),
        "mean_total_std_raw": float(np.mean(total_std)),
        **{
            f"coverage_{level}": coverage
            for level, (coverage, _width) in interval_data.items()
        },
        **{
            f"coverage_error_{level}": coverage - level / 100.0
            for level, (coverage, _width) in interval_data.items()
        },
        **{
            f"mean_interval_width_{level}": width
            for level, (_coverage, width) in interval_data.items()
        },
    }
    if target_sign_degenerate:
        metrics["directional_accuracy_note"] = "undefined: target has a single sign"
        metrics["strategy_metrics_note"] = "undefined: target has a single sign"
    else:
        metrics.update(
            _strategy_metrics(
                location,
                target,
                config.trade_threshold,
                config.fee_bps,
            )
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
