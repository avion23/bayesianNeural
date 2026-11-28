"""Small flat reference baselines: unconditional Gaussian and log-RV OLS."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .data import RV_VARIANCE_FLOOR
from .probability import gaussian_crps_numpy

# Corsi (2009) HAR-RV trailing multipliers in units of target horizon.
_HAR_WINDOW_MULTIPLIERS = (1, 5, 22)
_LOG_TWO_PI = math.log(2.0 * math.pi)


def _gaussian_nll_const_var(
    mean: np.ndarray | float, variance: float, target: np.ndarray
) -> float:
    values = np.asarray(target, dtype=np.float64).reshape(-1)
    safe_var = max(float(variance), np.finfo(np.float64).tiny)
    diff = values - mean
    return float(0.5 * (_LOG_TWO_PI + math.log(safe_var) + np.mean(diff * diff) / safe_var))


def _ols_predict(features: np.ndarray, coefficients: np.ndarray) -> np.ndarray:
    return float(coefficients[0]) + features @ coefficients[1:]


def _fit_ols_on_design(
    features: np.ndarray, targets: np.ndarray
) -> tuple[np.ndarray, float]:
    values = np.asarray(targets, dtype=np.float64).reshape(-1)
    if len(values) != len(features) or not np.isfinite(values).all():
        raise ValueError("targets must be finite and match the anchor count")
    design = np.column_stack((np.ones(len(features), dtype=np.float64), features))
    coefficients = np.linalg.lstsq(design, values, rcond=None)[0]
    residuals = values - design @ coefficients
    return coefficients, max(float(np.var(residuals)), np.finfo(np.float64).tiny)


@dataclass(frozen=True, slots=True)
class UnconditionalGaussian:
    mean: float
    variance: float

    def nll(self, target: np.ndarray) -> float:
        return _gaussian_nll_const_var(self.mean, self.variance, target)

    def crps(self, target: np.ndarray) -> float:
        values = np.asarray(target, dtype=np.float64)
        return float(
            gaussian_crps_numpy(
                np.full_like(values, self.mean),
                np.full_like(values, math.sqrt(self.variance)),
                values,
            ).mean()
        )

    def to_dict(self) -> dict[str, float]:
        return {"mean": self.mean, "variance": self.variance}


def fit_unconditional_gaussian(target: np.ndarray) -> UnconditionalGaussian:
    values = np.asarray(target, dtype=np.float64).reshape(-1)
    if len(values) == 0 or not np.isfinite(values).all():
        raise ValueError("cannot fit an unconditional model to empty/non-finite data")
    return UnconditionalGaussian(
        mean=float(np.mean(values)),
        variance=max(float(np.var(values)), np.finfo(np.float64).tiny),
    )


def multi_scale_log_rv_features(
    close: np.ndarray,
    *,
    horizons_bars: Sequence[int],
    anchors: np.ndarray,
) -> np.ndarray:
    """Causal trailing log realized-variance columns at arbitrary bar horizons."""
    horizons = tuple(int(horizon) for horizon in horizons_bars)
    if not horizons or any(horizon <= 0 for horizon in horizons):
        raise ValueError("horizons_bars must be non-empty and positive")
    prices = np.asarray(close, dtype=np.float64).reshape(-1)
    if len(prices) < 2 or np.any(prices <= 0.0) or not np.isfinite(prices).all():
        raise ValueError("close prices must be finite, positive, and span the features")
    rows = np.asarray(anchors, dtype=np.int64).reshape(-1)
    if len(rows) == 0 or np.any(rows < 0) or np.any(rows >= len(prices)):
        raise ValueError(
            "anchors must be non-empty bar indices inside the close series"
        )
    with np.errstate(divide="raise", invalid="raise"):
        returns = np.diff(np.log(prices))
    prefix = np.concatenate(
        (np.zeros(1, dtype=np.float64), np.cumsum(returns * returns))
    )
    out = np.empty((len(rows), len(horizons)), dtype=np.float64)
    for idx, horizon in enumerate(horizons):
        start = np.maximum(rows - horizon, 0)
        counts = np.maximum(rows - start, 1)
        mean_variance = (prefix[rows] - prefix[start]) / counts
        out[:, idx] = np.log(np.maximum(mean_variance, RV_VARIANCE_FLOOR))
    return out


def har_rv_features(
    close: np.ndarray,
    *,
    horizon: int,
    anchors: np.ndarray,
) -> np.ndarray:
    """Causal HAR-RV design columns (1x, 5x, 22x horizon)."""
    if horizon <= 0:
        raise ValueError("horizon must be positive")
    return multi_scale_log_rv_features(
        close,
        horizons_bars=tuple(horizon * m for m in _HAR_WINDOW_MULTIPLIERS),
        anchors=anchors,
    )


@dataclass(frozen=True, slots=True)
class HarRvOls:
    """Heterogeneous-autoregressive (HAR-RV) Gaussian log-volatility baseline."""

    horizon: int
    coefficients: np.ndarray
    residual_variance: float

    def __post_init__(self) -> None:
        if self.horizon <= 0:
            raise ValueError("horizon must be positive")
        coefficients = np.asarray(self.coefficients, dtype=np.float64).reshape(-1)
        if (
            len(coefficients) != 1 + len(_HAR_WINDOW_MULTIPLIERS)
            or not np.isfinite(coefficients).all()
        ):
            raise ValueError("coefficients must be finite with one entry per feature")
        if not np.isfinite(self.residual_variance) or self.residual_variance <= 0.0:
            raise ValueError("residual_variance must be positive and finite")
        object.__setattr__(self, "coefficients", np.ascontiguousarray(coefficients))
        object.__setattr__(self, "residual_variance", float(self.residual_variance))

    def predict(self, close: np.ndarray, anchors: np.ndarray) -> np.ndarray:
        features = har_rv_features(close, horizon=self.horizon, anchors=anchors)
        return _ols_predict(features, self.coefficients)

    def nll(self, close: np.ndarray, anchors: np.ndarray, target: np.ndarray) -> float:
        return _gaussian_nll_const_var(
            self.predict(close, anchors), self.residual_variance, target
        )

    def crps(self, close: np.ndarray, anchors: np.ndarray, target: np.ndarray) -> float:
        values = np.asarray(target, dtype=np.float64)
        mean = self.predict(close, anchors)
        return float(
            gaussian_crps_numpy(
                mean, np.full_like(values, math.sqrt(self.residual_variance)), values
            ).mean()
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "horizon": self.horizon,
            "coefficients": self.coefficients.tolist(),
            "residual_variance": self.residual_variance,
        }


@dataclass(frozen=True, slots=True)
class RvOls:
    """Multi-horizon Gaussian log-volatility OLS baseline."""

    horizons_bars: tuple[int, ...]
    coefficients: np.ndarray
    residual_variance: float

    def __post_init__(self) -> None:
        horizons = tuple(int(horizon) for horizon in self.horizons_bars)
        if not horizons or any(horizon <= 0 for horizon in horizons):
            raise ValueError("horizons_bars must be non-empty and positive")
        coefficients = np.asarray(self.coefficients, dtype=np.float64).reshape(-1)
        if (
            len(coefficients) != 1 + len(horizons)
            or not np.isfinite(coefficients).all()
        ):
            raise ValueError("coefficients must be finite with one entry per feature")
        if not np.isfinite(self.residual_variance) or self.residual_variance <= 0.0:
            raise ValueError("residual_variance must be positive and finite")
        object.__setattr__(self, "horizons_bars", horizons)
        object.__setattr__(self, "coefficients", np.ascontiguousarray(coefficients))
        object.__setattr__(self, "residual_variance", float(self.residual_variance))

    def predict(self, close: np.ndarray, anchors: np.ndarray) -> np.ndarray:
        features = multi_scale_log_rv_features(
            close, horizons_bars=self.horizons_bars, anchors=anchors
        )
        return _ols_predict(features, self.coefficients)

    def nll(self, close: np.ndarray, anchors: np.ndarray, target: np.ndarray) -> float:
        return _gaussian_nll_const_var(
            self.predict(close, anchors), self.residual_variance, target
        )

    def crps(self, close: np.ndarray, anchors: np.ndarray, target: np.ndarray) -> float:
        values = np.asarray(target, dtype=np.float64)
        mean = self.predict(close, anchors)
        return float(
            gaussian_crps_numpy(
                mean, np.full_like(values, math.sqrt(self.residual_variance)), values
            ).mean()
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "horizons_bars": list(self.horizons_bars),
            "coefficients": self.coefficients.tolist(),
            "residual_variance": self.residual_variance,
        }


def fit_har_rv(
    close: np.ndarray,
    *,
    horizon: int,
    anchors: np.ndarray,
    targets: np.ndarray,
) -> HarRvOls:
    features = har_rv_features(close, horizon=horizon, anchors=anchors)
    coefficients, residual_variance = _fit_ols_on_design(features, targets)
    return HarRvOls(horizon, coefficients, residual_variance)


def fit_rv_ols(
    close: np.ndarray,
    *,
    horizons_bars: Sequence[int],
    anchors: np.ndarray,
    targets: np.ndarray,
) -> RvOls:
    horizons = tuple(int(horizon) for horizon in horizons_bars)
    features = multi_scale_log_rv_features(
        close, horizons_bars=horizons, anchors=anchors
    )
    coefficients, residual_variance = _fit_ols_on_design(features, targets)
    return RvOls(horizons, coefficients, residual_variance)
