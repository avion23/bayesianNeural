"""Sampling-free Gaussian (mu, sigma) calibration and split-conformal intervals."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

__all__ = [
    "CalibratedIntervals",
    "LogVarianceCalibrator",
    "apply_dispersion_scale",
    "apply_log_variance_calibrator",
    "asymmetric_conformal_multipliers",
    "calibrate_intervals",
    "conformal_multipliers",
    "fit_center_offset",
    "fit_dispersion_scale",
    "fit_log_variance_calibrator",
]

_DEFAULT_LEVELS = (0.5, 0.8, 0.95)


def _validated_vector(values: Iterable[float], name: str) -> np.ndarray:
    """Return ``values`` as a finite, non-empty, 1-D float64 array."""
    if not isinstance(values, (np.ndarray, list, tuple)):
        values = list(values)
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1:
        raise ValueError(f"{name} must be 1-D, got shape {array.shape}")
    if array.size == 0:
        raise ValueError(f"{name} must be non-empty")
    if not np.isfinite(array).all():
        count = int((~np.isfinite(array)).sum())
        raise ValueError(f"{name} must be finite ({count} non-finite entries)")
    return array


def fit_dispersion_scale(z: Iterable[float], tail_fraction: float = 1.0) -> float:
    """Fit variance dispersion multiplier ``c = mean(z^2)`` on trailing validation z-scores."""
    array = _validated_vector(z, "z")
    fraction = float(tail_fraction)
    if not np.isfinite(fraction) or not 0.0 < fraction <= 1.0:
        raise ValueError(f"tail_fraction must be in (0, 1], got {tail_fraction!r}")
    count = max(1, int(array.size * fraction))
    mean_square = float(np.mean(array[-count:] ** 2))
    return max(mean_square, float(np.finfo(np.float64).tiny))


def fit_center_offset(residuals: Iterable[float], tail_fraction: float = 1.0) -> float:
    """Fit additive mean offset ``mean(y - mu)`` on trailing validation residuals."""
    array = _validated_vector(residuals, "residuals")
    fraction = float(tail_fraction)
    if not np.isfinite(fraction) or not 0.0 < fraction <= 1.0:
        raise ValueError(f"tail_fraction must be in (0, 1], got {tail_fraction!r}")
    count = max(1, int(array.size * fraction))
    return float(np.mean(array[-count:]))


def apply_dispersion_scale(sigma: Iterable[float], scale: float) -> np.ndarray:
    """Scale predictive standard deviations by ``sqrt(scale)``."""
    array = _validated_vector(sigma, "sigma")
    if np.any(array < 0.0):
        raise ValueError("sigma must be non-negative")
    constant = float(scale)
    if not np.isfinite(constant) or constant <= 0.0:
        raise ValueError(f"scale must be finite and > 0, got {scale!r}")
    return array * np.sqrt(constant)


def conformal_multipliers(
    z: Iterable[float], levels: Iterable[float] = _DEFAULT_LEVELS
) -> dict[float, float]:
    """Finite-sample split-conformal central interval multipliers from validation ``|z|``."""
    array = _validated_vector(z, "z")
    scores = np.sort(np.abs(array))
    n = scores.size
    result: dict[float, float] = {}
    for level in levels:
        probability = float(level)
        if not np.isfinite(probability) or not 0.0 < probability <= 1.0:
            raise ValueError(f"levels must be in (0, 1], got {level!r}")
        rank = int(np.ceil((n + 1) * probability))
        if rank > n:
            raise ValueError(
                f"level {probability!r} requires rank {rank} > n={n}; "
                f"largest achievable level with a finite-sample guarantee is "
                f"n/(n+1) = {n / (n + 1)!r}"
            )
        result[probability] = float(scores[rank - 1])
    return result


def asymmetric_conformal_multipliers(
    z: Iterable[float],
    levels: Iterable[float] = _DEFAULT_LEVELS,
    *,
    lower_tail_share: float = 0.5,
) -> dict[float, tuple[float, float]]:
    """Finite-sample split-conformal lower/upper multipliers ``(q_lo, q_hi)`` from ``z``.

    For signed residuals ``z = (y - mu) / sigma``, intervals
    ``[mu - q_lo * sigma, mu + q_hi * sigma]`` achieve finite-sample coverage
    ``>= level`` via separate conformal quantiles on ``-z`` and ``+z``.
    """
    share = float(lower_tail_share)
    if not np.isfinite(share) or not 0.0 < share < 1.0:
        raise ValueError(f"lower_tail_share must be finite and in (0, 1), got {lower_tail_share!r}")
    array = _validated_vector(z, "z")
    lower_scores = np.sort(-array)
    upper_scores = np.sort(array)
    n = array.size
    result: dict[float, tuple[float, float]] = {}
    for level in levels:
        probability = float(level)
        if not np.isfinite(probability) or not 0.0 < probability < 1.0:
            raise ValueError(f"levels must be in (0, 1), got {level!r}")
        alpha = 1.0 - probability
        lower_prob = 1.0 - share * alpha
        upper_prob = 1.0 - (1.0 - share) * alpha
        rank_lo = int(np.ceil((n + 1) * lower_prob))
        rank_hi = int(np.ceil((n + 1) * upper_prob))
        max_rank = max(rank_lo, rank_hi)
        if max_rank > n:
            max_tail_prob = max(lower_prob, upper_prob)
            raise ValueError(
                f"level {probability!r} (tail prob {max_tail_prob!r}) requires rank "
                f"{max_rank} > n={n}; largest achievable tail prob is n/(n+1) = {n / (n + 1)!r}"
            )
        result[probability] = (
            float(lower_scores[rank_lo - 1]),
            float(upper_scores[rank_hi - 1]),
        )
    return result


@dataclass(frozen=True)
class CalibratedIntervals:
    """Calibrated predictive centers, standard deviations, dispersion scale, and multipliers."""

    mu: np.ndarray
    sigma: np.ndarray
    scale: float
    multipliers: dict[float, float]


def calibrate_intervals(
    mu: Iterable[float],
    sigma: Iterable[float],
    z: Iterable[float],
    tail_fraction: float = 1.0,
    levels: Iterable[float] = _DEFAULT_LEVELS,
) -> CalibratedIntervals:
    """Fit dispersion scale and split-conformal multipliers on ``z`` and apply to ``(mu, sigma)``."""
    center = _validated_vector(mu, "mu")
    spread = _validated_vector(sigma, "sigma")
    z_vector = _validated_vector(z, "z")
    if center.shape != spread.shape:
        raise ValueError(
            f"mu and sigma must have the same shape, got {center.shape} vs {spread.shape}"
        )
    scale = fit_dispersion_scale(z_vector, tail_fraction=tail_fraction)
    multipliers = conformal_multipliers(z_vector / np.sqrt(scale), levels=levels)
    return CalibratedIntervals(
        mu=np.array(center, dtype=np.float64, copy=True),
        sigma=apply_dispersion_scale(spread, scale),
        scale=scale,
        multipliers=multipliers,
    )


@dataclass(frozen=True)
class LogVarianceCalibrator:
    """2-parameter positive log-variance calibrator: ``scale * exp(a + b * log(var))``."""

    intercept: float
    slope: float
    scale: float = 1.0

    def __post_init__(self) -> None:
        a = float(self.intercept)
        b = float(self.slope)
        s = float(self.scale)
        if not np.isfinite(a):
            raise ValueError(f"intercept must be finite, got {self.intercept!r}")
        if not np.isfinite(b) or b <= 0.0:
            raise ValueError(f"slope must be finite and > 0, got {self.slope!r}")
        if not np.isfinite(s) or s <= 0.0:
            raise ValueError(f"scale must be finite and > 0, got {self.scale!r}")
        object.__setattr__(self, "intercept", a)
        object.__setattr__(self, "slope", b)
        object.__setattr__(self, "scale", s)


def fit_log_variance_calibrator(
    pred_mean: np.ndarray,
    pred_var: np.ndarray,
    target: np.ndarray,
) -> LogVarianceCalibrator:
    """Fit ``v_cal = exp(a + b * log(max(pred_var, 1e-12)))`` by minimizing Gaussian NLL."""
    mu = _validated_vector(pred_mean, "pred_mean")
    var = _validated_vector(pred_var, "pred_var")
    y = _validated_vector(target, "target")
    if var.size != mu.size or y.size != mu.size:
        raise ValueError("pred_mean, pred_var, and target must have equal lengths")
    if np.any(var < 0.0):
        raise ValueError("pred_var must be non-negative")

    err_sq = (y - mu) ** 2
    log_v = np.log(np.maximum(var, 1e-12))

    def _nll_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        a = float(params[0])
        b = float(params[1])
        eta = np.clip(a + b * log_v, -60.0, 60.0)
        v_cal = np.exp(eta)
        ratio = err_sq / v_cal
        loss = 0.5 * float(np.mean(eta + ratio))
        grad_eta = 0.5 * (1.0 - ratio) / mu.size
        grad_a = float(np.sum(grad_eta))
        grad_b = float(np.dot(grad_eta, log_v))
        return loss, np.array([grad_a, grad_b], dtype=np.float64)

    result = minimize(
        _nll_and_grad,
        x0=np.array([0.0, 1.0], dtype=np.float64),
        method="L-BFGS-B",
        jac=True,
        bounds=[(-50.0, 50.0), (1e-4, 100.0)],
        options={"ftol": 1e-12, "gtol": 1e-9},
    )
    return LogVarianceCalibrator(
        intercept=float(result.x[0]),
        slope=max(float(result.x[1]), 1e-4),
        scale=1.0,
    )


def apply_log_variance_calibrator(
    pred_var: np.ndarray,
    cal: LogVarianceCalibrator,
) -> np.ndarray:
    """Apply a fitted ``LogVarianceCalibrator`` to predicted variances."""
    var = _validated_vector(pred_var, "pred_var")
    if np.any(var < 0.0):
        raise ValueError("pred_var must be non-negative")
    log_v = np.log(np.maximum(var, 1e-12))
    eta = np.clip(cal.intercept + cal.slope * log_v, -60.0, 60.0)
    return np.ascontiguousarray(cal.scale * np.exp(eta), dtype=np.float64)
