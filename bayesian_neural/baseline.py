"""Small reference baselines: unconditional Gaussian and log-RV OLS models."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from .data import RV_VARIANCE_FLOOR
from .probability import gaussian_crps_numpy, gaussian_nll

# HAR-RV trailing windows in units of the realized-variance horizon
# (Corsi's 2009 heterogenous autoregression: daily, weekly, monthly).
_HAR_WINDOW_MULTIPLIERS = (1, 5, 22)


@dataclass(frozen=True, slots=True)
class UnconditionalGaussian:
    mean: float
    variance: float

    def nll(self, target: np.ndarray) -> float:
        values = torch.as_tensor(target, dtype=torch.float64)
        return float(
            gaussian_nll(
                torch.full_like(values, self.mean),
                torch.full_like(values, self.variance),
                values,
            )
        )

    def crps(self, target: np.ndarray) -> float:
        values = np.asarray(target, dtype=np.float64)
        return float(
            gaussian_crps_numpy(
                np.full_like(values, self.mean),
                np.full_like(values, np.sqrt(self.variance)),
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


def har_rv_features(
    close: np.ndarray,
    *,
    horizon: int,
    anchors: np.ndarray,
) -> np.ndarray:
    """Build the causal HAR-RV design columns for the given anchors.

    For anchor ``a`` and multiplier ``m`` the column is the log mean squared
    raw close log return over the trailing ``m * horizon`` returns ending at
    bar ``a`` (transitions ``a - m * horizon`` through ``a - 1``), so no
    return at or after the anchor's close enters a feature.  Anchors with
    less than a full trailing window average over the available prefix; this
    keeps every anchor evaluable on the identical anchor set as the BNN and
    only affects the earliest bars of a series.
    Windows may span timestamp gaps; gap validity is the caller's contract,
    since this builder accepts prices and bar indices, not timestamps.
    """
    if horizon <= 0:
        raise ValueError("horizon must be positive")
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
    columns = []
    for multiplier in _HAR_WINDOW_MULTIPLIERS:
        start = np.maximum(rows - horizon * multiplier, 0)
        counts = np.maximum(rows - start, 1)
        mean_variance = (prefix[rows] - prefix[start]) / counts
        columns.append(np.log(np.maximum(mean_variance, RV_VARIANCE_FLOOR)))
    return np.column_stack(columns)


def multi_scale_log_rv_features(
    close: np.ndarray,
    *,
    horizons_bars: Sequence[int],
    anchors: np.ndarray,
) -> np.ndarray:
    """Trailing log realized-variance columns at arbitrary bar horizons.

    Generalizes :func:`har_rv_features`: for anchor ``a`` and horizon ``h``
    the column is the log mean squared raw close log return over the trailing
    ``h`` returns ending at bar ``a`` (transitions ``a - h`` through
    ``a - 1``), so no return at or after the anchor's close enters a feature.
    Anchors with less than a full trailing window average over the available
    prefix; the mean variance is floored at :data:`RV_VARIANCE_FLOOR` before
    the logarithm, exactly like :func:`har_rv_features` and the realized-vol
    target.  Calling this with ``horizons_bars=(h, 5*h, 22*h)`` reproduces
    :func:`har_rv_features(close, horizon=h, anchors=...)` bitwise (guarded by
    ``tests/test_multiscale_features.py``); the default code path of the
    package never uses this function.
    Windows may span timestamp gaps; gap validity is the caller's contract,
    since this builder accepts prices and bar indices, not timestamps.
    """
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
    columns = []
    for horizon in horizons:
        start = np.maximum(rows - horizon, 0)
        counts = np.maximum(rows - start, 1)
        mean_variance = (prefix[rows] - prefix[start]) / counts
        columns.append(np.log(np.maximum(mean_variance, RV_VARIANCE_FLOOR)))
    return np.column_stack(columns)


class _TrailingLogRvOls:
    """Shared Gaussian OLS evaluation for trailing log-RV feature models.

    Subclasses are frozen dataclasses declaring the horizon fields plus
    ``coefficients`` (intercept first) and ``residual_variance``; this base
    owns the identical ``predict``/``nll``/``crps`` machinery so
    :class:`HarRvOls` and :class:`RvOls` cannot drift apart.  It is not a
    dataclass itself, so subclass field order (and therefore the historical
    positional constructor of :class:`HarRvOls`) is preserved.
    """

    coefficients: np.ndarray
    residual_variance: float

    def _feature_columns(self, close: np.ndarray, anchors: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def predict(self, close: np.ndarray, anchors: np.ndarray) -> np.ndarray:
        """Return the OLS mean prediction for each anchor bar."""
        features = self._feature_columns(close, anchors)
        design = np.column_stack((np.ones(len(features), dtype=np.float64), features))
        return design @ self.coefficients

    def nll(self, close: np.ndarray, anchors: np.ndarray, target: np.ndarray) -> float:
        values = torch.as_tensor(target, dtype=torch.float64)
        mean = torch.as_tensor(self.predict(close, anchors), dtype=torch.float64)
        return float(
            gaussian_nll(
                mean,
                torch.full_like(values, self.residual_variance),
                values,
            )
        )

    def crps(self, close: np.ndarray, anchors: np.ndarray, target: np.ndarray) -> float:
        values = np.asarray(target, dtype=np.float64)
        return float(
            gaussian_crps_numpy(
                self.predict(close, anchors),
                np.full_like(values, np.sqrt(self.residual_variance)),
                values,
            ).mean()
        )


@dataclass(frozen=True, slots=True)
class HarRvOls(_TrailingLogRvOls):
    """Heterogeneous-autoregressive (HAR-RV) Gaussian log-volatility baseline.

    Ordinary least squares maps trailing log realized-variance columns
    (``h``, ``5h``, ``22h`` bars, where ``h`` is the target horizon) to the
    same log-RV target the BNN trains on.  The training residual variance
    provides a Gaussian predictive density comparable to the BNN and the
    unconditional baseline.  Evaluation methods take the raw close history
    plus anchor bars because the features are computed from prices, not
    from the normalized target array.
    """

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

    def _feature_columns(self, close: np.ndarray, anchors: np.ndarray) -> np.ndarray:
        return har_rv_features(close, horizon=self.horizon, anchors=anchors)

    def to_dict(self) -> dict[str, Any]:
        return {
            "horizon": self.horizon,
            "coefficients": self.coefficients.tolist(),
            "residual_variance": self.residual_variance,
        }


@dataclass(frozen=True, slots=True)
class RvOls(_TrailingLogRvOls):
    """Multi-horizon Gaussian log-volatility OLS baseline.

    Generalizes :class:`HarRvOls`: ordinary least squares maps intercept plus
    trailing log realized-variance columns at the arbitrary bar horizons in
    ``horizons_bars`` (built by :func:`multi_scale_log_rv_features`) to the
    same log-RV target the BNN trains on, with a constant train residual
    variance as the Gaussian predictive scale.  ``horizons_bars=(h, 5*h,
    22*h)`` reproduces :class:`HarRvOls` at horizon ``h`` exactly.  As with
    :class:`HarRvOls`, evaluation takes the raw close history plus anchor
    bars because the features are computed from prices, not from the
    normalized target array.
    """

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

    def _feature_columns(self, close: np.ndarray, anchors: np.ndarray) -> np.ndarray:
        return multi_scale_log_rv_features(
            close, horizons_bars=self.horizons_bars, anchors=anchors
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "horizons_bars": list(self.horizons_bars),
            "coefficients": self.coefficients.tolist(),
            "residual_variance": self.residual_variance,
        }


def _fit_ols_on_design(
    features: np.ndarray, targets: np.ndarray
) -> tuple[np.ndarray, float]:
    """Least squares of ``targets`` on intercept + ``features`` columns.

    Returns the coefficients (intercept first) and the floored training
    residual variance shared by every log-RV OLS fitter.
    """
    values = np.asarray(targets, dtype=np.float64).reshape(-1)
    if len(values) != len(features) or not np.isfinite(values).all():
        raise ValueError("targets must be finite and match the anchor count")
    design = np.column_stack((np.ones(len(features), dtype=np.float64), features))
    coefficients = np.linalg.lstsq(design, values, rcond=None)[0]
    residuals = values - design @ coefficients
    return coefficients, max(
        float(np.var(residuals)),
        np.finfo(np.float64).tiny,
    )


def fit_har_rv(
    close: np.ndarray,
    *,
    horizon: int,
    anchors: np.ndarray,
    targets: np.ndarray,
) -> HarRvOls:
    """Fit HAR-RV OLS weights and train residual variance on given anchors.

    ``targets`` must align with ``anchors`` (typically the normalized train
    targets of one :class:`ExampleSplit`, keeping baseline scores comparable
    in normalized units).
    """
    features = har_rv_features(close, horizon=horizon, anchors=anchors)
    coefficients, residual_variance = _fit_ols_on_design(features, targets)
    return HarRvOls(
        horizon=horizon,
        coefficients=coefficients,
        residual_variance=residual_variance,
    )


def fit_rv_ols(
    close: np.ndarray,
    *,
    horizons_bars: Sequence[int],
    anchors: np.ndarray,
    targets: np.ndarray,
) -> RvOls:
    """Fit multi-horizon log-RV OLS weights and train residual variance.

    Generalizes :func:`fit_har_rv` to arbitrary trailing windows: the design
    columns are built by :func:`multi_scale_log_rv_features` at
    ``horizons_bars``.  ``targets`` must align with ``anchors`` (typically
    the normalized train targets of one :class:`ExampleSplit`, keeping
    baseline scores comparable in normalized units).  Fitting with
    ``horizons_bars=(h, 5*h, 22*h)`` reproduces :func:`fit_har_rv` at
    horizon ``h`` bitwise.
    """
    features = multi_scale_log_rv_features(
        close, horizons_bars=horizons_bars, anchors=anchors
    )
    coefficients, residual_variance = _fit_ols_on_design(features, targets)
    return RvOls(
        horizons_bars=tuple(int(horizon) for horizon in horizons_bars),
        coefficients=coefficients,
        residual_variance=residual_variance,
    )
