"""Small flat reference baselines: unconditional Gaussian and log-RV OLS."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..core import gaussian_crps_numpy
from .data import (
    RV_VARIANCE_FLOOR,
    MarketSeries,
    infer_interval_ns,
    multiscale_volatility_features,
)

# Corsi (2009) HAR-RV trailing multipliers in units of target horizon.
_HAR_WINDOW_MULTIPLIERS = (1, 5, 22)
_LOG_TWO_PI = math.log(2.0 * math.pi)
_DEFAULT_RIDGE_ALPHAS: tuple[float, ...] = (
    1e-4,
    1e-3,
    1e-2,
    0.1,
    1.0,
    10.0,
    100.0,
    1000.0,
)


def _gaussian_nll_const_var(mean: np.ndarray | float, variance: float, target: np.ndarray) -> float:
    values = np.asarray(target, dtype=np.float64).reshape(-1)
    safe_var = max(float(variance), np.finfo(np.float64).tiny)
    diff = values - mean
    return float(0.5 * (_LOG_TWO_PI + math.log(safe_var) + np.mean(diff * diff) / safe_var))


def _ols_predict(features: np.ndarray, coefficients: np.ndarray) -> np.ndarray:
    return float(coefficients[0]) + features @ coefficients[1:]


def _fit_ols_on_design(features: np.ndarray, targets: np.ndarray) -> tuple[np.ndarray, float]:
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
        raise ValueError("anchors must be non-empty bar indices inside the close series")
    with np.errstate(divide="raise", invalid="raise"):
        returns = np.diff(np.log(prices))
    prefix = np.concatenate((np.zeros(1, dtype=np.float64), np.cumsum(returns * returns)))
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
        return _gaussian_nll_const_var(self.predict(close, anchors), self.residual_variance, target)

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
        if len(coefficients) != 1 + len(horizons) or not np.isfinite(coefficients).all():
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
        return _gaussian_nll_const_var(self.predict(close, anchors), self.residual_variance, target)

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
    features = multi_scale_log_rv_features(close, horizons_bars=horizons, anchors=anchors)
    coefficients, residual_variance = _fit_ols_on_design(features, targets)
    return RvOls(horizons, coefficients, residual_variance)


def _validate_horizon_tuple(horizons: Sequence[int], name: str) -> tuple[int, ...]:
    parsed = tuple(int(h) for h in horizons)
    if any(h <= 0 for h in parsed):
        raise ValueError(f"{name} entries must be positive")
    return parsed


def _resolve_multiscale_feature_names(
    num_features: int,
    feature_names: Sequence[str] | None,
    rv_horizons: tuple[int, ...],
    gk_horizons: tuple[int, ...],
    semivariance_horizons: tuple[int, ...],
) -> tuple[str, ...]:
    if feature_names is not None:
        names = tuple(str(name) for name in feature_names)
        if len(names) != num_features or any(not name for name in names):
            raise ValueError(f"feature_names must contain {num_features} non-empty names")
        return names
    if rv_horizons or gk_horizons or semivariance_horizons:
        names = (
            *(f"log_rv_{h}" for h in rv_horizons),
            *(f"log_gk_{h}" for h in gk_horizons),
            *(f"log_semivar_{h}" for h in semivariance_horizons),
        )
        if len(names) != num_features:
            raise ValueError(
                f"horizon counts ({len(names)}) do not match feature width ({num_features})"
            )
        return names
    return tuple(f"feature_{idx}" for idx in range(num_features))


@dataclass(frozen=True, slots=True)
class MultiscaleVolLinear:
    """Matched-feature SVD OLS/Ridge baseline over multiscale volatility features."""

    feature_names: tuple[str, ...]
    weights: np.ndarray
    bias: float
    residual_std: float
    ridge_alpha: float = 0.0
    rv_horizons: tuple[int, ...] = ()
    gk_horizons: tuple[int, ...] = ()
    semivariance_horizons: tuple[int, ...] = ()
    interval_ns: int | None = None

    def __post_init__(self) -> None:
        names = tuple(str(name) for name in self.feature_names)
        if not names or any(not name for name in names):
            raise ValueError("feature_names must be non-empty strings")
        weights = np.asarray(self.weights, dtype=np.float64).reshape(-1)
        if len(weights) != len(names) or not np.isfinite(weights).all():
            raise ValueError("weights must be finite and match feature_names length")
        bias = float(self.bias)
        residual_std = float(self.residual_std)
        ridge_alpha = float(self.ridge_alpha)
        if not np.isfinite(bias):
            raise ValueError("bias must be finite")
        if not np.isfinite(residual_std) or residual_std <= 0.0:
            raise ValueError("residual_std must be positive and finite")
        if not np.isfinite(ridge_alpha) or ridge_alpha < 0.0:
            raise ValueError("ridge_alpha must be non-negative and finite")
        rv_h = _validate_horizon_tuple(self.rv_horizons, "rv_horizons")
        gk_h = _validate_horizon_tuple(self.gk_horizons, "gk_horizons")
        sv_h = _validate_horizon_tuple(self.semivariance_horizons, "semivariance_horizons")
        if (rv_h or gk_h or sv_h) and (len(rv_h) + len(gk_h) + len(sv_h) != len(names)):
            raise ValueError("horizon metadata length must match feature_names")
        interval = None if self.interval_ns is None else int(self.interval_ns)
        if interval is not None and interval <= 0:
            raise ValueError("interval_ns must be positive when provided")

        object.__setattr__(self, "feature_names", names)
        object.__setattr__(self, "weights", np.ascontiguousarray(weights))
        object.__setattr__(self, "bias", bias)
        object.__setattr__(self, "residual_std", residual_std)
        object.__setattr__(self, "ridge_alpha", ridge_alpha)
        object.__setattr__(self, "rv_horizons", rv_h)
        object.__setattr__(self, "gk_horizons", gk_h)
        object.__setattr__(self, "semivariance_horizons", sv_h)
        object.__setattr__(self, "interval_ns", interval)

    @property
    def residual_variance(self) -> float:
        return self.residual_std * self.residual_std

    def _extract_features(
        self,
        features: np.ndarray | MarketSeries,
        anchors: np.ndarray | None = None,
        *,
        interval_ns: int | None = None,
    ) -> np.ndarray:
        if isinstance(features, MarketSeries):
            if anchors is None:
                raise ValueError("anchors must be provided when predicting from MarketSeries")
            if not (self.rv_horizons or self.gk_horizons or self.semivariance_horizons):
                raise ValueError(
                    "horizon metadata is required to predict directly from MarketSeries"
                )
            resolved_interval = (
                int(interval_ns)
                if interval_ns is not None
                else (
                    self.interval_ns
                    if self.interval_ns is not None
                    else infer_interval_ns(features.timestamp_ns)
                )
            )
            arr = multiscale_volatility_features(
                features,
                rv_horizons=self.rv_horizons,
                gk_horizons=self.gk_horizons,
                semivariance_horizons=self.semivariance_horizons,
                anchors=anchors,
                interval_ns=resolved_interval,
            )
        else:
            if anchors is not None:
                raise ValueError("anchors only apply when predicting from MarketSeries")
            arr = np.asarray(features, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != len(self.weights):
            raise ValueError(
                f"features must have shape [examples, {len(self.weights)}], got {arr.shape}"
            )
        if not np.isfinite(arr).all():
            raise ValueError("features must be finite")
        return arr

    def predict(
        self,
        features: np.ndarray | MarketSeries,
        anchors: np.ndarray | None = None,
        *,
        interval_ns: int | None = None,
    ) -> np.ndarray:
        arr = self._extract_features(features, anchors, interval_ns=interval_ns)
        return self.bias + arr @ self.weights

    def nll(
        self,
        features: np.ndarray | MarketSeries,
        target: np.ndarray,
        *,
        anchors: np.ndarray | None = None,
        interval_ns: int | None = None,
    ) -> float:
        mean = self.predict(features, anchors, interval_ns=interval_ns)
        return _gaussian_nll_const_var(mean, self.residual_variance, target)

    def crps(
        self,
        features: np.ndarray | MarketSeries,
        target: np.ndarray,
        *,
        anchors: np.ndarray | None = None,
        interval_ns: int | None = None,
    ) -> float:
        values = np.asarray(target, dtype=np.float64).reshape(-1)
        mean = self.predict(features, anchors, interval_ns=interval_ns)
        return float(
            gaussian_crps_numpy(mean, np.full_like(values, self.residual_std), values).mean()
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature_names": list(self.feature_names),
            "weights": self.weights.tolist(),
            "bias": self.bias,
            "residual_std": self.residual_std,
            "residual_variance": self.residual_variance,
            "ridge_alpha": self.ridge_alpha,
            "rv_horizons": list(self.rv_horizons),
            "gk_horizons": list(self.gk_horizons),
            "semivariance_horizons": list(self.semivariance_horizons),
            "interval_ns": self.interval_ns,
        }


def _svd_decompose_centered(
    features: np.ndarray,
    targets: np.ndarray,
    *,
    standardize: bool = False,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    float,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    x = np.asarray(features, dtype=np.float64)
    y = np.asarray(targets, dtype=np.float64).reshape(-1)
    if x.ndim != 2 or x.shape[0] == 0 or x.shape[1] == 0:
        raise ValueError("features must be a non-empty 2D array")
    if len(y) != x.shape[0]:
        raise ValueError("targets length must match features row count")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("features and targets must be finite")

    x_mean = np.mean(x, axis=0)
    y_mean = float(np.mean(y))
    x_centered = x - x_mean
    y_centered = y - y_mean
    if standardize:
        x_std = np.std(x_centered, axis=0)
        safe_scale = np.where(x_std > 1e-12, x_std, 1.0)
        x_work = x_centered / safe_scale
    else:
        safe_scale = np.ones(x.shape[1], dtype=np.float64)
        x_work = x_centered

    u, s, vt = np.linalg.svd(x_work, full_matrices=False)
    ut_y = u.T @ y_centered
    return x, y, x_mean, y_mean, safe_scale, s, vt, ut_y


def _solve_from_svd(
    x: np.ndarray,
    y: np.ndarray,
    x_mean: np.ndarray,
    y_mean: float,
    safe_scale: np.ndarray,
    s: np.ndarray,
    vt: np.ndarray,
    ut_y: np.ndarray,
    *,
    alpha: float,
) -> tuple[np.ndarray, float, float]:
    if not np.isfinite(alpha) or alpha < 0.0:
        raise ValueError("alpha must be finite and non-negative")
    if alpha == 0.0:
        s_max = float(s[0]) if len(s) and s[0] > 0.0 else 1.0
        tol = np.finfo(np.float64).eps * max(x.shape) * s_max
        filter_factors = np.where(s > tol, 1.0 / np.where(s > tol, s, 1.0), 0.0)
    else:
        filter_factors = s / (s * s + alpha)
    w_work = vt.T @ (filter_factors * ut_y)
    weights = w_work / safe_scale
    bias = float(y_mean - np.dot(x_mean, weights))
    residuals = y - (bias + x @ weights)
    residual_var = max(float(np.var(residuals)), np.finfo(np.float64).tiny)
    return weights, bias, math.sqrt(residual_var)


def fit_multiscale_vol_linear(
    features: np.ndarray,
    targets: np.ndarray,
    *,
    feature_names: Sequence[str] | None = None,
    standardize: bool = False,
    rv_horizons: Sequence[int] = (),
    gk_horizons: Sequence[int] = (),
    semivariance_horizons: Sequence[int] = (),
    interval_ns: int | None = None,
) -> MultiscaleVolLinear:
    """Fit matched-feature OLS via centered thin SVD (unpenalized intercept)."""
    return fit_multiscale_vol_ridge(
        features,
        targets,
        alpha=0.0,
        feature_names=feature_names,
        standardize=standardize,
        rv_horizons=rv_horizons,
        gk_horizons=gk_horizons,
        semivariance_horizons=semivariance_horizons,
        interval_ns=interval_ns,
    )


def fit_multiscale_vol_ridge(
    features: np.ndarray,
    targets: np.ndarray,
    *,
    alpha: float = 1.0,
    feature_names: Sequence[str] | None = None,
    standardize: bool = False,
    rv_horizons: Sequence[int] = (),
    gk_horizons: Sequence[int] = (),
    semivariance_horizons: Sequence[int] = (),
    interval_ns: int | None = None,
) -> MultiscaleVolLinear:
    """Fit matched-feature Ridge regression via centered thin SVD (unpenalized intercept)."""
    rv_h = _validate_horizon_tuple(rv_horizons, "rv_horizons")
    gk_h = _validate_horizon_tuple(gk_horizons, "gk_horizons")
    sv_h = _validate_horizon_tuple(semivariance_horizons, "semivariance_horizons")
    x, y, x_mean, y_mean, safe_scale, s, vt, ut_y = _svd_decompose_centered(
        features, targets, standardize=standardize
    )
    names = _resolve_multiscale_feature_names(x.shape[1], feature_names, rv_h, gk_h, sv_h)
    weights, bias, residual_std = _solve_from_svd(
        x, y, x_mean, y_mean, safe_scale, s, vt, ut_y, alpha=float(alpha)
    )
    return MultiscaleVolLinear(
        feature_names=names,
        weights=weights,
        bias=bias,
        residual_std=residual_std,
        ridge_alpha=float(alpha),
        rv_horizons=rv_h,
        gk_horizons=gk_h,
        semivariance_horizons=sv_h,
        interval_ns=interval_ns,
    )


def select_multiscale_vol_ridge(
    train_features: np.ndarray,
    train_targets: np.ndarray,
    val_features: np.ndarray,
    val_targets: np.ndarray,
    *,
    alphas: Sequence[float] = _DEFAULT_RIDGE_ALPHAS,
    feature_names: Sequence[str] | None = None,
    standardize: bool = False,
    rv_horizons: Sequence[int] = (),
    gk_horizons: Sequence[int] = (),
    semivariance_horizons: Sequence[int] = (),
    interval_ns: int | None = None,
) -> MultiscaleVolLinear:
    """Fit Ridge across ``alphas`` using one SVD and pick lowest validation MSE."""
    alpha_list = tuple(float(a) for a in alphas)
    if not alpha_list or any(not np.isfinite(a) or a < 0.0 for a in alpha_list):
        raise ValueError("alphas must be non-empty finite non-negative numbers")
    rv_h = _validate_horizon_tuple(rv_horizons, "rv_horizons")
    gk_h = _validate_horizon_tuple(gk_horizons, "gk_horizons")
    sv_h = _validate_horizon_tuple(semivariance_horizons, "semivariance_horizons")
    x, y, x_mean, y_mean, safe_scale, s, vt, ut_y = _svd_decompose_centered(
        train_features, train_targets, standardize=standardize
    )
    vx = np.asarray(val_features, dtype=np.float64)
    vy = np.asarray(val_targets, dtype=np.float64).reshape(-1)
    if vx.ndim != 2 or vx.shape[1] != x.shape[1] or len(vx) != len(vy) or len(vy) == 0:
        raise ValueError("validation features and targets must match training feature width")
    if not np.isfinite(vx).all() or not np.isfinite(vy).all():
        raise ValueError("validation features and targets must be finite")
    names = _resolve_multiscale_feature_names(x.shape[1], feature_names, rv_h, gk_h, sv_h)

    best_model: MultiscaleVolLinear | None = None
    best_mse = math.inf
    for alpha in alpha_list:
        weights, bias, residual_std = _solve_from_svd(
            x, y, x_mean, y_mean, safe_scale, s, vt, ut_y, alpha=alpha
        )
        preds = bias + vx @ weights
        mse = float(np.mean((vy - preds) ** 2))
        if mse < best_mse:
            best_mse = mse
            best_model = MultiscaleVolLinear(
                feature_names=names,
                weights=weights,
                bias=bias,
                residual_std=residual_std,
                ridge_alpha=alpha,
                rv_horizons=rv_h,
                gk_horizons=gk_h,
                semivariance_horizons=sv_h,
                interval_ns=interval_ns,
            )
    assert best_model is not None
    return best_model


_HALF_PI = 0.5 * math.pi
_RQ_FLOOR = RV_VARIANCE_FLOOR * RV_VARIANCE_FLOOR
_DEFAULT_HARQ_SHORT_THRESHOLD = 60


def patton_qlike(
    realized_var: np.ndarray | Sequence[float],
    pred_var: np.ndarray | Sequence[float],
    *,
    variance_floor: float = RV_VARIANCE_FLOOR,
) -> float:
    """Patton (2011) QLIKE loss: mean(realized / pred - log(realized / pred) - 1)."""
    if not np.isfinite(variance_floor) or variance_floor <= 0.0:
        raise ValueError("variance_floor must be positive and finite")
    rv = np.asarray(realized_var, dtype=np.float64).reshape(-1)
    pv = np.asarray(pred_var, dtype=np.float64).reshape(-1)
    if len(rv) == 0 or len(rv) != len(pv):
        raise ValueError("realized_var and pred_var must be non-empty arrays of equal length")
    if not np.isfinite(rv).all() or not np.isfinite(pv).all():
        raise ValueError("realized_var and pred_var must be finite")
    if np.any(rv < 0.0) or np.any(pv <= 0.0):
        raise ValueError("realized_var must be non-negative and pred_var must be strictly positive")
    rv_safe = np.maximum(rv, variance_floor)
    pv_safe = np.maximum(pv, variance_floor)
    log_ratio = np.log(rv_safe) - np.log(pv_safe)
    return float(np.mean(np.exp(np.clip(log_ratio, -300.0, 300.0)) - log_ratio - 1.0))


def _resolve_harq_horizons(
    horizons: tuple[int, ...],
    harq_horizons: Sequence[int] | None,
) -> tuple[int, ...]:
    if harq_horizons is not None:
        return _validate_horizon_tuple(harq_horizons, "harq_horizons")
    short = tuple(h for h in horizons if h <= _DEFAULT_HARQ_SHORT_THRESHOLD)
    return short if short else (min(horizons),)


def harq_bv_jump_feature_names(
    horizons: Sequence[int],
    *,
    harq_horizons: Sequence[int] | None = None,
    include_log_rv: bool = False,
) -> tuple[str, ...]:
    """Column names produced by ``harq_bv_jump_features`` in exact emission order."""
    parsed = _validate_horizon_tuple(horizons, "horizons")
    if not parsed:
        raise ValueError("horizons must be non-empty")
    resolved_harq = _resolve_harq_horizons(parsed, harq_horizons)
    names: list[str] = []
    if include_log_rv:
        names.extend(f"log_rv_{h}" for h in parsed)
    for h in parsed:
        names.append(f"log_bv_{h}")
        names.append(f"log_jv_{h}")
        names.append(f"jump_ratio_{h}")
    for h in resolved_harq:
        names.append(f"log_rq_{h}")
        names.append(f"harq_interact_{h}")
    return tuple(names)


def harq_bv_jump_features(
    market: MarketSeries,
    *,
    horizons: Sequence[int],
    anchors: np.ndarray,
    interval_ns: int | None = None,
    harq_horizons: Sequence[int] | None = None,
    include_log_rv: bool = False,
) -> np.ndarray:
    """Causal O(N) prefix-sum Bipower Variation, Jump Variation, and HARQ quarticity features.

    For each horizon ``h`` at anchor bar ``t``, features use strictly bars ``<= t``:
      - ``log_bv_{h}``: ``log(max(BV_h, RV_VARIANCE_FLOOR))`` where
        ``BV_k = (pi/2) * |r_k| |r_{k-1}| / sqrt(dt_k * dt_{k-1})``.
      - ``log_jv_{h}``: ``log(max(RV_h - BV_h, RV_VARIANCE_FLOOR))``.
      - ``jump_ratio_{h}``: ``log(1 + max(RV_h - BV_h, 0) / max(BV_h, RV_VARIANCE_FLOOR))``.
    For each short horizon ``h`` in ``harq_horizons``:
      - ``log_rq_{h}``: ``log(max(RQ_h, RV_VARIANCE_FLOOR**2))`` where
        ``RQ_k = (1/3) * r_k^4 / dt_k^2``.
      - ``harq_interact_{h}``: ``log_rv_{h} * sqrt(RQ_h)`` (Bollerslev-Patton-Quaedvlieg 2016).
    """
    parsed = _validate_horizon_tuple(horizons, "horizons")
    if not parsed:
        raise ValueError("horizons must be non-empty")
    resolved_harq = _resolve_harq_horizons(parsed, harq_horizons)
    rows = np.asarray(anchors, dtype=np.int64).reshape(-1)
    if len(rows) == 0 or np.any(rows < 0) or np.any(rows >= market.bars):
        raise ValueError("anchors must be non-empty bar indices inside the market series")
    resolved_interval = (
        infer_interval_ns(market.timestamp_ns) if interval_ns is None else int(interval_ns)
    )
    if resolved_interval <= 0:
        raise ValueError("interval_ns must be positive")

    dt_bars = np.maximum(np.diff(market.timestamp_ns) / float(resolved_interval), 1.0)
    with np.errstate(divide="raise", invalid="raise"):
        returns = np.diff(np.log(market.close))

    sq_rate = (returns * returns) / dt_bars
    abs_std_ret = np.abs(returns) / np.sqrt(dt_bars)
    bv_rate = np.zeros_like(sq_rate)
    if len(abs_std_ret) > 1:
        bv_rate[1:] = _HALF_PI * abs_std_ret[1:] * abs_std_ret[:-1]
    rq_rate = (sq_rate * sq_rate) / 3.0

    zero = np.zeros(1, dtype=np.float64)
    prefix_rv = np.concatenate((zero, np.cumsum(sq_rate)))
    prefix_bv = np.concatenate((zero, np.cumsum(bv_rate)))
    prefix_rq = np.concatenate((zero, np.cumsum(rq_rate)))

    columns: list[np.ndarray] = []
    rv_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    def _window_rv(h: int) -> tuple[np.ndarray, np.ndarray]:
        cached = rv_cache.get(h)
        if cached is not None:
            return cached
        start = np.maximum(rows - h, 0)
        counts = np.maximum(rows - start, 1)
        mean_rv = (prefix_rv[rows] - prefix_rv[start]) / counts
        log_rv = np.log(np.maximum(mean_rv, RV_VARIANCE_FLOOR))
        rv_cache[h] = (mean_rv, log_rv)
        return mean_rv, log_rv

    if include_log_rv:
        for h in parsed:
            _, log_rv = _window_rv(h)
            columns.append(log_rv)

    for h in parsed:
        start = np.maximum(rows - h, 0)
        mean_rv, _ = _window_rv(h)
        # At start == 0, bv_rate[0] is 0.0 so only (rows - 1) adjacent return pairs exist.
        bv_counts = np.where(start == 0, np.maximum(rows - 1, 1), np.maximum(rows - start, 1))
        mean_bv = (prefix_bv[rows] - prefix_bv[start]) / bv_counts
        bv_safe = np.maximum(mean_bv, RV_VARIANCE_FLOOR)
        jv_excess = np.maximum(mean_rv - mean_bv, 0.0)
        columns.append(np.log(bv_safe))
        columns.append(np.log(np.maximum(mean_rv - mean_bv, RV_VARIANCE_FLOOR)))
        columns.append(np.log1p(jv_excess / bv_safe))

    for h in resolved_harq:
        start = np.maximum(rows - h, 0)
        counts = np.maximum(rows - start, 1)
        _, log_rv = _window_rv(h)
        mean_rq = np.maximum((prefix_rq[rows] - prefix_rq[start]) / counts, 0.0)
        columns.append(np.log(np.maximum(mean_rq, _RQ_FLOOR)))
        columns.append(log_rv * np.sqrt(mean_rq))

    return np.ascontiguousarray(np.column_stack(columns), dtype=np.float64)


def _harq_bv_j_design(
    market: MarketSeries,
    *,
    anchors: np.ndarray,
    rv_horizons: tuple[int, ...],
    gk_horizons: tuple[int, ...],
    semivariance_horizons: tuple[int, ...],
    bv_horizons: tuple[int, ...],
    harq_horizons: tuple[int, ...],
    include_log_rv: bool,
    interval_ns: int,
) -> np.ndarray:
    parts: list[np.ndarray] = []
    if rv_horizons or gk_horizons or semivariance_horizons:
        parts.append(
            multiscale_volatility_features(
                market,
                rv_horizons=rv_horizons,
                gk_horizons=gk_horizons,
                semivariance_horizons=semivariance_horizons,
                anchors=anchors,
                interval_ns=interval_ns,
            )
        )
    parts.append(
        harq_bv_jump_features(
            market,
            horizons=bv_horizons,
            anchors=anchors,
            interval_ns=interval_ns,
            harq_horizons=harq_horizons,
            include_log_rv=include_log_rv,
        )
    )
    return np.ascontiguousarray(np.hstack(parts), dtype=np.float64)


@dataclass(frozen=True, slots=True)
class HarqBvJLinear:
    """Causal HARQ-BV-J (RV + GK + SV + BV + JV + RQ/HARQ) Ridge log-volatility baseline."""

    linear: MultiscaleVolLinear
    bv_horizons: tuple[int, ...]
    harq_horizons: tuple[int, ...]
    rv_horizons: tuple[int, ...] = ()
    gk_horizons: tuple[int, ...] = ()
    semivariance_horizons: tuple[int, ...] = ()
    include_log_rv: bool = False

    def __post_init__(self) -> None:
        rv_h = _validate_horizon_tuple(self.rv_horizons, "rv_horizons")
        gk_h = _validate_horizon_tuple(self.gk_horizons, "gk_horizons")
        sv_h = _validate_horizon_tuple(self.semivariance_horizons, "semivariance_horizons")
        bv_h = _validate_horizon_tuple(self.bv_horizons, "bv_horizons")
        if not bv_h:
            raise ValueError("bv_horizons must be non-empty")
        harq_h = _validate_horizon_tuple(self.harq_horizons, "harq_horizons")
        expected_width = (
            len(rv_h)
            + len(gk_h)
            + len(sv_h)
            + len(
                harq_bv_jump_feature_names(
                    bv_h,
                    harq_horizons=harq_h,
                    include_log_rv=self.include_log_rv,
                )
            )
        )
        if expected_width != len(self.linear.weights):
            raise ValueError(
                f"HARQ-BV-J metadata width ({expected_width}) does not match weights "
                f"({len(self.linear.weights)})"
            )
        object.__setattr__(self, "rv_horizons", rv_h)
        object.__setattr__(self, "gk_horizons", gk_h)
        object.__setattr__(self, "semivariance_horizons", sv_h)
        object.__setattr__(self, "bv_horizons", bv_h)
        object.__setattr__(self, "harq_horizons", harq_h)

    @property
    def feature_names(self) -> tuple[str, ...]:
        return self.linear.feature_names

    @property
    def weights(self) -> np.ndarray:
        return self.linear.weights

    @property
    def bias(self) -> float:
        return self.linear.bias

    @property
    def residual_std(self) -> float:
        return self.linear.residual_std

    @property
    def residual_variance(self) -> float:
        return self.linear.residual_variance

    @property
    def ridge_alpha(self) -> float:
        return self.linear.ridge_alpha

    def extract_features(
        self,
        features: np.ndarray | MarketSeries,
        anchors: np.ndarray | None = None,
        *,
        interval_ns: int | None = None,
    ) -> np.ndarray:
        if isinstance(features, MarketSeries):
            if anchors is None:
                raise ValueError("anchors must be provided when predicting from MarketSeries")
            resolved_interval = (
                int(interval_ns)
                if interval_ns is not None
                else (
                    self.linear.interval_ns
                    if self.linear.interval_ns is not None
                    else infer_interval_ns(features.timestamp_ns)
                )
            )
            arr = _harq_bv_j_design(
                features,
                anchors=np.asarray(anchors, dtype=np.int64).reshape(-1),
                rv_horizons=self.rv_horizons,
                gk_horizons=self.gk_horizons,
                semivariance_horizons=self.semivariance_horizons,
                bv_horizons=self.bv_horizons,
                harq_horizons=self.harq_horizons,
                include_log_rv=self.include_log_rv,
                interval_ns=resolved_interval,
            )
            return self.linear._extract_features(arr)
        return self.linear._extract_features(features, anchors, interval_ns=interval_ns)

    def predict(
        self,
        features: np.ndarray | MarketSeries,
        anchors: np.ndarray | None = None,
        *,
        interval_ns: int | None = None,
    ) -> np.ndarray:
        arr = self.extract_features(features, anchors, interval_ns=interval_ns)
        return self.linear.predict(arr)

    def nll(
        self,
        features: np.ndarray | MarketSeries,
        target: np.ndarray,
        *,
        anchors: np.ndarray | None = None,
        interval_ns: int | None = None,
    ) -> float:
        mean = self.predict(features, anchors, interval_ns=interval_ns)
        return _gaussian_nll_const_var(mean, self.residual_variance, target)

    def crps(
        self,
        features: np.ndarray | MarketSeries,
        target: np.ndarray,
        *,
        anchors: np.ndarray | None = None,
        interval_ns: int | None = None,
    ) -> float:
        values = np.asarray(target, dtype=np.float64).reshape(-1)
        mean = self.predict(features, anchors, interval_ns=interval_ns)
        return float(
            gaussian_crps_numpy(mean, np.full_like(values, self.residual_std), values).mean()
        )

    def to_dict(self) -> dict[str, Any]:
        payload = self.linear.to_dict()
        payload["rv_horizons"] = list(self.rv_horizons)
        payload["gk_horizons"] = list(self.gk_horizons)
        payload["semivariance_horizons"] = list(self.semivariance_horizons)
        payload["bv_horizons"] = list(self.bv_horizons)
        payload["harq_horizons"] = list(self.harq_horizons)
        payload["include_log_rv"] = self.include_log_rv
        return payload


def fit_harq_bv_j(
    market: MarketSeries,
    *,
    train_anchors: np.ndarray,
    train_targets: np.ndarray,
    val_anchors: np.ndarray | None = None,
    val_targets: np.ndarray | None = None,
    rv_horizons: Sequence[int] = (5, 15, 60, 240, 1440),
    gk_horizons: Sequence[int] = (),
    semivariance_horizons: Sequence[int] = (),
    bv_horizons: Sequence[int] | None = None,
    harq_horizons: Sequence[int] | None = None,
    alphas: Sequence[float] = _DEFAULT_RIDGE_ALPHAS,
    alpha: float = 1.0,
    standardize: bool = True,
    interval_ns: int | None = None,
) -> HarqBvJLinear:
    """Fit a causal HARQ-BV-J Ridge log-volatility baseline on ``MarketSeries``.

    When ``val_anchors`` and ``val_targets`` are provided, selects the Ridge
    penalty across ``alphas`` by lowest validation MSE (identical to
    ``select_multiscale_vol_ridge``). Otherwise fits with fixed ``alpha``.
    """
    rv_h = _validate_horizon_tuple(rv_horizons, "rv_horizons")
    gk_h = _validate_horizon_tuple(gk_horizons, "gk_horizons")
    sv_h = _validate_horizon_tuple(semivariance_horizons, "semivariance_horizons")
    bv_h = _validate_horizon_tuple(
        rv_h if bv_horizons is None else bv_horizons,
        "bv_horizons",
    )
    if not bv_h:
        raise ValueError("bv_horizons (or rv_horizons when bv_horizons is None) must be non-empty")
    resolved_harq = _resolve_harq_horizons(bv_h, harq_horizons)

    resolved_interval = (
        infer_interval_ns(market.timestamp_ns) if interval_ns is None else int(interval_ns)
    )
    if resolved_interval <= 0:
        raise ValueError("interval_ns must be positive")

    include_log_rv = not rv_h
    tr_anchors = np.asarray(train_anchors, dtype=np.int64).reshape(-1)
    tr_x = _harq_bv_j_design(
        market,
        anchors=tr_anchors,
        rv_horizons=rv_h,
        gk_horizons=gk_h,
        semivariance_horizons=sv_h,
        bv_horizons=bv_h,
        harq_horizons=resolved_harq,
        include_log_rv=include_log_rv,
        interval_ns=resolved_interval,
    )
    feature_names = (
        *(f"log_rv_{h}" for h in rv_h),
        *(f"log_gk_{h}" for h in gk_h),
        *(f"log_semivar_{h}" for h in sv_h),
        *harq_bv_jump_feature_names(
            bv_h, harq_horizons=resolved_harq, include_log_rv=include_log_rv
        ),
    )

    if (val_anchors is None) != (val_targets is None):
        raise ValueError("val_anchors and val_targets must both be provided or both be None")
    if val_anchors is not None and val_targets is not None:
        va_anchors = np.asarray(val_anchors, dtype=np.int64).reshape(-1)
        va_x = _harq_bv_j_design(
            market,
            anchors=va_anchors,
            rv_horizons=rv_h,
            gk_horizons=gk_h,
            semivariance_horizons=sv_h,
            bv_horizons=bv_h,
            harq_horizons=resolved_harq,
            include_log_rv=include_log_rv,
            interval_ns=resolved_interval,
        )
        linear = select_multiscale_vol_ridge(
            tr_x,
            train_targets,
            va_x,
            val_targets,
            alphas=alphas,
            feature_names=feature_names,
            standardize=standardize,
            interval_ns=resolved_interval,
        )
    else:
        linear = fit_multiscale_vol_ridge(
            tr_x,
            train_targets,
            alpha=alpha,
            feature_names=feature_names,
            standardize=standardize,
            interval_ns=resolved_interval,
        )

    return HarqBvJLinear(
        linear=linear,
        bv_horizons=bv_h,
        harq_horizons=resolved_harq,
        rv_horizons=rv_h,
        gk_horizons=gk_h,
        semivariance_horizons=sv_h,
        include_log_rv=include_log_rv,
    )
