"""Small flat reference baselines: unconditional Gaussian and log-RV OLS."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import minimize

from ..core import gaussian_crps_numpy
from .data import (
    RV_VARIANCE_FLOOR,
    ExampleSplit,
    MarketSeries,
    Normalizer,
    harq_bv_jump_features_causal,
    infer_interval_ns,
    multiscale_volatility_features,
)

# Corsi (2009) HAR-RV trailing multipliers in units of target horizon.
_HAR_WINDOW_MULTIPLIERS = (1, 5, 22)
_LOG_TWO_PI = math.log(2.0 * math.pi)
_INPUT_SOFT_CLIP = 10.0
_DEFAULT_INPUT_LEAK = 0.05
_SUMMARY_LOG_EPS = 1e-4
_HETERO_ETA_CLIP = 30.0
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

    return harq_bv_jump_features_causal(
        market,
        bv_horizons=parsed,
        harq_horizons=resolved_harq,
        anchors=rows,
        interval_ns=resolved_interval,
        include_log_rv=include_log_rv,
        _dtype=np.float64,
    )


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
    if not include_log_rv:
        return np.ascontiguousarray(
            multiscale_volatility_features(
                market,
                rv_horizons=rv_horizons,
                gk_horizons=gk_horizons,
                semivariance_horizons=semivariance_horizons,
                bv_horizons=bv_horizons,
                harq_horizons=harq_horizons,
                anchors=anchors,
                interval_ns=interval_ns,
            ),
            dtype=np.float64,
        )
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


def _validate_input_leak(input_leak: float) -> float:
    leak = float(input_leak)
    if not math.isfinite(leak) or not 0.0 <= leak < 1.0:
        raise ValueError("input_leak must be finite and in [0, 1)")
    return leak


def bounded_soft_clip(
    values: np.ndarray,
    *,
    input_leak: float = _DEFAULT_INPUT_LEAK,
) -> np.ndarray:
    """Compute ``b(x) = 10*tanh(x/10) + leak*clip(x, -1e4, 1e4)`` in float64."""
    leak = _validate_input_leak(input_leak)
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0 or not np.isfinite(arr).all():
        raise ValueError("values must be non-empty and finite")
    bounded = _INPUT_SOFT_CLIP * np.tanh(arr / _INPUT_SOFT_CLIP)
    if leak > 0.0:
        bounded = bounded + leak * np.clip(arr, -1.0e4, 1.0e4)
    return np.ascontiguousarray(bounded, dtype=np.float64)


def johnson_asinh_skip(values: np.ndarray) -> np.ndarray:
    """Compute ``10*arcsinh(x/10)`` in float64 matching ``BayesianReturnModel._skip_source``."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0 or not np.isfinite(arr).all():
        raise ValueError("values must be non-empty and finite")
    return np.ascontiguousarray(
        _INPUT_SOFT_CLIP * np.arcsinh(arr / _INPUT_SOFT_CLIP),
        dtype=np.float64,
    )


def _validate_window_and_static(
    norm_window: np.ndarray,
    norm_static: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray | None]:
    win = np.asarray(norm_window, dtype=np.float64)
    if win.ndim != 3 or win.shape[0] == 0 or win.shape[1] == 0 or win.shape[2] == 0:
        raise ValueError("norm_window must have non-empty shape [examples, window, features]")
    if not np.isfinite(win).all():
        raise ValueError("norm_window must be finite")
    if norm_static is None:
        return win, None
    static = np.asarray(norm_static, dtype=np.float64)
    if static.ndim != 2 or static.shape[0] != win.shape[0]:
        raise ValueError("norm_static must have shape [examples, static_features]")
    if not np.isfinite(static).all():
        raise ValueError("norm_static must be finite")
    if static.shape[1] == 0:
        return win, None
    return win, static


def _resolve_rv_static_count(
    num_static: int,
    num_rv_static_features: int | None,
) -> int:
    if num_rv_static_features is None:
        return num_static
    if isinstance(num_rv_static_features, bool) or not isinstance(num_rv_static_features, int):
        raise ValueError("num_rv_static_features must be an integer or None")
    if not 0 <= num_rv_static_features <= num_static:
        raise ValueError(
            f"num_rv_static_features ({num_rv_static_features}) must be in [0, {num_static}]"
        )
    return num_rv_static_features


def matched_summary_features(
    norm_window: np.ndarray,
    norm_static: np.ndarray | None = None,
) -> np.ndarray:
    """Build ``[static_norm, win_mean, win_log_rms, win_latest]`` in float64 NumPy."""
    win, static = _validate_window_and_static(norm_window, norm_static)
    win_skip = johnson_asinh_skip(win)
    win_mean = np.mean(win_skip, axis=1)
    win_log_rms = 0.5 * np.log(np.mean(win_skip * win_skip, axis=1) + _SUMMARY_LOG_EPS)
    win_latest = win_skip[:, -1, :]
    parts = [win_mean, win_log_rms, win_latest]
    if static is not None:
        parts.insert(0, static)
    return np.ascontiguousarray(np.concatenate(parts, axis=1), dtype=np.float64)


def matched_vov_features(
    norm_window: np.ndarray,
    norm_static: np.ndarray | None = None,
    *,
    input_leak: float = _DEFAULT_INPUT_LEAK,
    num_rv_static_features: int | None = None,
) -> np.ndarray:
    """Build float64 VoV/jump/RV-dispersion features matching ``BayesianReturnModel._vov_features``."""
    leak = _validate_input_leak(input_leak)
    win, static = _validate_window_and_static(norm_window, norm_static)
    bounded_win = bounded_soft_clip(win, input_leak=leak)
    abs_bx = np.abs(bounded_win)
    msq = np.mean(bounded_win * bounded_win, axis=1)
    abs_mean = np.mean(abs_bx, axis=1, keepdims=True)
    vov = np.log(np.mean((abs_bx - abs_mean) ** 2, axis=1) + _SUMMARY_LOG_EPS)
    max_jump = np.max(abs_bx, axis=1) - np.sqrt(msq + _SUMMARY_LOG_EPS)

    static_count = 0 if static is None else static.shape[1]
    rv_count = _resolve_rv_static_count(static_count, num_rv_static_features)
    if rv_count > 0:
        assert static is not None
        bounded_static = bounded_soft_clip(static[:, :rv_count], input_leak=leak)
        rv_dev = bounded_static - np.mean(bounded_static, axis=-1, keepdims=True)
        rv_std = np.sqrt(np.mean(rv_dev * rv_dev, axis=-1, keepdims=True) + _SUMMARY_LOG_EPS)
        rv_slope = np.abs(bounded_static[:, 0] - bounded_static[:, -1])[:, None]
        rv_max = np.max(np.abs(rv_dev), axis=-1, keepdims=True)
        return np.ascontiguousarray(
            np.concatenate((vov, max_jump, rv_std, rv_slope, rv_max), axis=1),
            dtype=np.float64,
        )
    return np.ascontiguousarray(np.concatenate((vov, max_jump), axis=1), dtype=np.float64)


@dataclass(frozen=True, slots=True)
class MatchedControlFeatures:
    """Matched-information design matrices for homoscedastic and heteroscedastic linear baselines."""

    mean_features: np.ndarray
    var_features: np.ndarray
    vov_features: np.ndarray
    mean_feature_names: tuple[str, ...]
    var_feature_names: tuple[str, ...]


def _resolve_control_names(
    num_win: int,
    num_static: int,
    has_rv_dispersion: bool,
    window_feature_names: Sequence[str] | None,
    static_feature_names: Sequence[str] | None,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    if window_feature_names is None:
        win_cols = tuple(f"win_{idx}" for idx in range(num_win))
    else:
        win_cols = tuple(str(name) for name in window_feature_names)
        if len(win_cols) != num_win or any(not name for name in win_cols):
            raise ValueError(f"window_feature_names must contain {num_win} non-empty names")
    if num_static == 0:
        stat_cols: tuple[str, ...] = ()
    elif static_feature_names is None:
        stat_cols = tuple(f"static_{idx}" for idx in range(num_static))
    else:
        stat_cols = tuple(str(name) for name in static_feature_names)
        if len(stat_cols) != num_static or any(not name for name in stat_cols):
            raise ValueError(f"static_feature_names must contain {num_static} non-empty names")

    mean_names = (
        *stat_cols,
        *(f"win_mean_{col}" for col in win_cols),
        *(f"win_log_rms_{col}" for col in win_cols),
        *(f"win_latest_{col}" for col in win_cols),
    )
    vov_names: list[str] = [
        *(f"vov_{col}" for col in win_cols),
        *(f"max_jump_{col}" for col in win_cols),
    ]
    if has_rv_dispersion:
        vov_names.extend(("static_rv_std", "static_rv_slope", "static_rv_max"))
    return mean_names, (*mean_names, *vov_names)


def build_matched_control_features_from_arrays(
    norm_window: np.ndarray,
    norm_static: np.ndarray | None = None,
    *,
    input_leak: float = _DEFAULT_INPUT_LEAK,
    num_rv_static_features: int | None = None,
    window_feature_names: Sequence[str] | None = None,
    static_feature_names: Sequence[str] | None = None,
) -> MatchedControlFeatures:
    """Build matched mean (``[static_norm, window_summary]``) and variance (``+ vov``) matrices."""
    win, static = _validate_window_and_static(norm_window, norm_static)
    static_count = 0 if static is None else static.shape[1]
    rv_count = _resolve_rv_static_count(static_count, num_rv_static_features)
    mean_x = matched_summary_features(win, static)
    vov_x = matched_vov_features(
        win,
        static,
        input_leak=input_leak,
        num_rv_static_features=rv_count,
    )
    var_z = np.ascontiguousarray(np.concatenate((mean_x, vov_x), axis=1), dtype=np.float64)
    mean_names, var_names = _resolve_control_names(
        win.shape[2],
        static_count,
        rv_count > 0,
        window_feature_names,
        static_feature_names,
    )
    return MatchedControlFeatures(
        mean_features=mean_x,
        var_features=var_z,
        vov_features=vov_x,
        mean_feature_names=mean_names,
        var_feature_names=var_names,
    )


def build_matched_control_features(
    split: ExampleSplit,
    normalizer: Normalizer,
    *,
    input_leak: float = _DEFAULT_INPUT_LEAK,
    num_rv_static_features: int | None = None,
    window_feature_names: Sequence[str] | None = None,
    static_feature_names: Sequence[str] | None = None,
) -> MatchedControlFeatures:
    """Normalize an ``ExampleSplit`` with ``Normalizer`` and build matched mean+VoV features."""
    norm_win = normalizer.normalize_inputs(split.inputs).astype(np.float64, copy=False)
    norm_static: np.ndarray | None = None
    if split.static_inputs is not None and split.static_inputs.shape[1] > 0:
        norm_static = normalizer.normalize_static(split.static_inputs).astype(
            np.float64, copy=False
        )
    return build_matched_control_features_from_arrays(
        norm_win,
        norm_static,
        input_leak=input_leak,
        num_rv_static_features=num_rv_static_features,
        window_feature_names=window_feature_names,
        static_feature_names=static_feature_names,
    )


@dataclass(frozen=True, slots=True)
class HeteroscedasticLinearBaseline:
    """Matched-feature linear mean (SVD Ridge) + log-linear conditional variance baseline."""

    mean_model: MultiscaleVolLinear
    var_feature_names: tuple[str, ...]
    var_weights: np.ndarray
    var_bias: float
    var_ridge_alpha: float = 0.0
    eta_clip: float = _HETERO_ETA_CLIP
    standardize_var: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.mean_model, MultiscaleVolLinear):
            raise TypeError("mean_model must be a MultiscaleVolLinear instance")
        names = tuple(str(name) for name in self.var_feature_names)
        if not names or any(not name for name in names):
            raise ValueError("var_feature_names must be non-empty strings")
        var_weights = np.asarray(self.var_weights, dtype=np.float64).reshape(-1)
        if len(var_weights) != len(names) or not np.isfinite(var_weights).all():
            raise ValueError("var_weights must be finite and match var_feature_names length")
        var_bias = float(self.var_bias)
        var_alpha = float(self.var_ridge_alpha)
        eta_clip = float(self.eta_clip)
        if not math.isfinite(var_bias):
            raise ValueError("var_bias must be finite")
        if not math.isfinite(var_alpha) or var_alpha < 0.0:
            raise ValueError("var_ridge_alpha must be finite and non-negative")
        if not math.isfinite(eta_clip) or eta_clip <= 0.0:
            raise ValueError("eta_clip must be positive and finite")

        object.__setattr__(self, "var_feature_names", names)
        object.__setattr__(self, "var_weights", np.ascontiguousarray(var_weights))
        object.__setattr__(self, "var_bias", var_bias)
        object.__setattr__(self, "var_ridge_alpha", var_alpha)
        object.__setattr__(self, "eta_clip", eta_clip)
        object.__setattr__(self, "standardize_var", bool(self.standardize_var))

    @property
    def mean_feature_names(self) -> tuple[str, ...]:
        return self.mean_model.feature_names

    @property
    def mean_weights(self) -> np.ndarray:
        return self.mean_model.weights

    @property
    def mean_bias(self) -> float:
        return self.mean_model.bias

    @property
    def mean_ridge_alpha(self) -> float:
        return self.mean_model.ridge_alpha

    def _validate_var_features(self, var_features: np.ndarray) -> np.ndarray:
        arr = np.asarray(var_features, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] != len(self.var_weights):
            raise ValueError(
                f"var_features must have shape [examples, {len(self.var_weights)}], got {arr.shape}"
            )
        if not np.isfinite(arr).all():
            raise ValueError("var_features must be finite")
        return arr

    def predict_mean(self, mean_features: np.ndarray) -> np.ndarray:
        return self.mean_model.predict(mean_features)

    def predict_log_variance(self, var_features: np.ndarray) -> np.ndarray:
        arr = self._validate_var_features(var_features)
        raw_eta = self.var_bias + arr @ self.var_weights
        return np.ascontiguousarray(
            np.clip(raw_eta, -self.eta_clip, self.eta_clip),
            dtype=np.float64,
        )

    def predict_variance(self, var_features: np.ndarray) -> np.ndarray:
        eta = self.predict_log_variance(var_features)
        return np.ascontiguousarray(
            np.maximum(np.exp(eta), np.finfo(np.float64).tiny),
            dtype=np.float64,
        )

    def predict_std(self, var_features: np.ndarray) -> np.ndarray:
        return np.ascontiguousarray(np.sqrt(self.predict_variance(var_features)), dtype=np.float64)

    def predict(
        self,
        mean_features: np.ndarray,
        var_features: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Predict conditional ``(mean, variance)`` arrays."""
        mean = self.predict_mean(mean_features)
        variance = self.predict_variance(var_features)
        if len(mean) != len(variance):
            raise ValueError(
                f"mean_features ({len(mean)}) and var_features ({len(variance)}) row counts differ"
            )
        return mean, variance

    def nll(
        self,
        mean_features: np.ndarray,
        var_features: np.ndarray,
        target: np.ndarray,
    ) -> float:
        values = np.asarray(target, dtype=np.float64).reshape(-1)
        mean = self.predict_mean(mean_features)
        eta = self.predict_log_variance(var_features)
        if len(values) != len(mean) or len(values) != len(eta):
            raise ValueError("target length must match feature row count")
        if not np.isfinite(values).all():
            raise ValueError("target must be finite")
        diff = values - mean
        return float(0.5 * np.mean(_LOG_TWO_PI + eta + (diff * diff) * np.exp(-eta)))

    def crps(
        self,
        mean_features: np.ndarray,
        var_features: np.ndarray,
        target: np.ndarray,
    ) -> float:
        values = np.asarray(target, dtype=np.float64).reshape(-1)
        mean, variance = self.predict(mean_features, var_features)
        if len(values) != len(mean):
            raise ValueError("target length must match feature row count")
        if not np.isfinite(values).all():
            raise ValueError("target must be finite")
        return float(np.mean(gaussian_crps_numpy(mean, np.sqrt(variance), values)))

    def to_dict(self) -> dict[str, Any]:
        return {
            "mean_model": self.mean_model.to_dict(),
            "var_feature_names": list(self.var_feature_names),
            "var_weights": self.var_weights.tolist(),
            "var_bias": self.var_bias,
            "var_ridge_alpha": self.var_ridge_alpha,
            "eta_clip": self.eta_clip,
            "standardize_var": self.standardize_var,
        }


def _resolve_var_feature_names(
    num_features: int,
    var_feature_names: Sequence[str] | None,
) -> tuple[str, ...]:
    if var_feature_names is None:
        return tuple(f"var_feature_{idx}" for idx in range(num_features))
    names = tuple(str(name) for name in var_feature_names)
    if len(names) != num_features or any(not name for name in names):
        raise ValueError(f"var_feature_names must contain {num_features} non-empty names")
    return names


def _fit_log_variance_lbfgsb(
    var_features: np.ndarray,
    residuals: np.ndarray,
    *,
    var_alpha: float,
    standardize: bool = True,
    eta_clip: float = _HETERO_ETA_CLIP,
) -> tuple[np.ndarray, float]:
    """Fit ``log V(z) = z @ gamma + c`` via L-BFGS-B with exact analytical gradient."""
    z = np.asarray(var_features, dtype=np.float64)
    res = np.asarray(residuals, dtype=np.float64).reshape(-1)
    if z.ndim != 2 or z.shape[0] == 0 or z.shape[1] == 0:
        raise ValueError("var_features must be a non-empty 2D array")
    if len(res) != z.shape[0]:
        raise ValueError("residuals length must match var_features row count")
    if not np.isfinite(z).all() or not np.isfinite(res).all():
        raise ValueError("var_features and residuals must be finite")
    lam = float(var_alpha)
    if not math.isfinite(lam) or lam < 0.0:
        raise ValueError("var_alpha must be finite and non-negative")
    clip_lim = float(eta_clip)
    if not math.isfinite(clip_lim) or clip_lim <= 0.0:
        raise ValueError("eta_clip must be positive and finite")

    z_mean = np.mean(z, axis=0)
    z_centered = z - z_mean
    if standardize:
        z_std = np.std(z_centered, axis=0)
        safe_scale = np.where(z_std > 1e-12, z_std, 1.0)
        z_work = z_centered / safe_scale
    else:
        safe_scale = np.ones(z.shape[1], dtype=np.float64)
        z_work = z_centered

    err_sq = res * res
    n_float = float(z_work.shape[0])
    d_z = z_work.shape[1]
    mean_err_sq = max(float(np.mean(err_sq)), 1e-12)
    c_init = float(np.clip(math.log(mean_err_sq), -clip_lim + 1.0, clip_lim - 1.0))
    x0 = np.zeros(d_z + 1, dtype=np.float64)
    x0[-1] = c_init

    def _obj_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        gamma = params[:-1]
        intercept = float(params[-1])
        raw_eta = z_work @ gamma + intercept
        eta = np.clip(raw_eta, -clip_lim, clip_lim)
        exp_neg_eta = np.exp(-eta)
        inv_var_err_sq = err_sq * exp_neg_eta
        loss = 0.5 * float(np.mean(eta + inv_var_err_sq)) + 0.5 * lam * float(np.dot(gamma, gamma))

        # Mask out clipped samples so gradient stays exact for the clipped objective.
        active = (raw_eta > -clip_lim) & (raw_eta < clip_lim)
        d_eta = np.where(active, 0.5 * (1.0 - inv_var_err_sq) / n_float, 0.0)
        grad = np.empty_like(params)
        grad[:-1] = z_work.T @ d_eta + lam * gamma
        grad[-1] = float(np.sum(d_eta))
        return loss, grad

    result = minimize(
        _obj_and_grad,
        x0=x0,
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 2000, "ftol": 1e-10, "gtol": 1e-7},
    )
    if not result.success:
        raise RuntimeError(f"L-BFGS-B failed to converge for var_alpha={lam:g}: {result.message}")

    gamma_work = np.asarray(result.x[:-1], dtype=np.float64)
    intercept_work = float(result.x[-1])
    var_weights = gamma_work / safe_scale
    var_bias = float(intercept_work - np.dot(z_mean, var_weights))
    if not np.isfinite(var_weights).all() or not math.isfinite(var_bias):
        raise RuntimeError(
            f"L-BFGS-B produced non-finite variance parameters for var_alpha={lam:g}"
        )
    return np.ascontiguousarray(var_weights, dtype=np.float64), var_bias


def fit_heteroscedastic_linear(
    mean_features: np.ndarray,
    var_features: np.ndarray,
    targets: np.ndarray,
    *,
    mean_alpha: float = 1.0,
    var_alpha: float = 1e-2,
    mean_feature_names: Sequence[str] | None = None,
    var_feature_names: Sequence[str] | None = None,
    standardize_mean: bool = False,
    standardize_var: bool = True,
    eta_clip: float = _HETERO_ETA_CLIP,
    interval_ns: int | None = None,
) -> HeteroscedasticLinearBaseline:
    """Fit matched-feature SVD Ridge mean + L-BFGS-B log-linear conditional variance."""
    mean_model = fit_multiscale_vol_ridge(
        mean_features,
        targets,
        alpha=mean_alpha,
        feature_names=mean_feature_names,
        standardize=standardize_mean,
        interval_ns=interval_ns,
    )
    y = np.asarray(targets, dtype=np.float64).reshape(-1)
    residuals = y - mean_model.predict(mean_features)
    z = np.asarray(var_features, dtype=np.float64)
    if z.ndim != 2 or z.shape[0] != len(y):
        raise ValueError("var_features row count must match targets length")
    v_names = _resolve_var_feature_names(z.shape[1], var_feature_names)
    var_weights, var_bias = _fit_log_variance_lbfgsb(
        z,
        residuals,
        var_alpha=var_alpha,
        standardize=standardize_var,
        eta_clip=eta_clip,
    )
    return HeteroscedasticLinearBaseline(
        mean_model=mean_model,
        var_feature_names=v_names,
        var_weights=var_weights,
        var_bias=var_bias,
        var_ridge_alpha=float(var_alpha),
        eta_clip=float(eta_clip),
        standardize_var=standardize_var,
    )


def select_heteroscedastic_linear(
    train_mean_features: np.ndarray,
    train_var_features: np.ndarray,
    train_targets: np.ndarray,
    val_mean_features: np.ndarray,
    val_var_features: np.ndarray,
    val_targets: np.ndarray,
    *,
    mean_alphas: Sequence[float] = _DEFAULT_RIDGE_ALPHAS,
    var_alphas: Sequence[float] = _DEFAULT_RIDGE_ALPHAS,
    mean_feature_names: Sequence[str] | None = None,
    var_feature_names: Sequence[str] | None = None,
    standardize_mean: bool = False,
    standardize_var: bool = True,
    eta_clip: float = _HETERO_ETA_CLIP,
    interval_ns: int | None = None,
) -> HeteroscedasticLinearBaseline:
    """Select mean Ridge alpha by val MSE and variance L2 penalty by val Gaussian NLL."""
    var_alpha_list = tuple(float(a) for a in var_alphas)
    if not var_alpha_list or any(not math.isfinite(a) or a < 0.0 for a in var_alpha_list):
        raise ValueError("var_alphas must be non-empty finite non-negative numbers")

    mean_model = select_multiscale_vol_ridge(
        train_mean_features,
        train_targets,
        val_mean_features,
        val_targets,
        alphas=mean_alphas,
        feature_names=mean_feature_names,
        standardize=standardize_mean,
        interval_ns=interval_ns,
    )

    tr_y = np.asarray(train_targets, dtype=np.float64).reshape(-1)
    va_y = np.asarray(val_targets, dtype=np.float64).reshape(-1)
    tr_z = np.asarray(train_var_features, dtype=np.float64)
    va_z = np.asarray(val_var_features, dtype=np.float64)
    if tr_z.ndim != 2 or tr_z.shape[0] != len(tr_y) or tr_z.shape[1] == 0:
        raise ValueError("train_var_features must be a non-empty 2D array matching train_targets")
    if va_z.ndim != 2 or va_z.shape[0] != len(va_y) or va_z.shape[1] != tr_z.shape[1]:
        raise ValueError(
            "val_var_features must match train_var_features width and val_targets length"
        )
    if not np.isfinite(tr_z).all() or not np.isfinite(va_z).all():
        raise ValueError("var_features must be finite")

    v_names = _resolve_var_feature_names(tr_z.shape[1], var_feature_names)
    tr_residuals = tr_y - mean_model.predict(train_mean_features)

    best_model: HeteroscedasticLinearBaseline | None = None
    best_val_nll = math.inf
    for var_alpha in var_alpha_list:
        var_weights, var_bias = _fit_log_variance_lbfgsb(
            tr_z,
            tr_residuals,
            var_alpha=var_alpha,
            standardize=standardize_var,
            eta_clip=eta_clip,
        )
        candidate = HeteroscedasticLinearBaseline(
            mean_model=mean_model,
            var_feature_names=v_names,
            var_weights=var_weights,
            var_bias=var_bias,
            var_ridge_alpha=var_alpha,
            eta_clip=float(eta_clip),
            standardize_var=standardize_var,
        )
        val_nll = candidate.nll(val_mean_features, va_z, va_y)
        if val_nll < best_val_nll:
            best_val_nll = val_nll
            best_model = candidate
    assert best_model is not None
    return best_model
