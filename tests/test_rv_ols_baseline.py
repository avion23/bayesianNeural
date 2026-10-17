"""Guards for the generalized ``RvOls`` baseline and ``HarRvOls`` compat.

``RvOls`` promotes the phase-8 RV-ladder OLS point-forecast incumbent into
the package: OLS of the log-RV target on intercept plus trailing log-RV
columns at arbitrary bar horizons, with the train residual variance as the
Gaussian predictive scale.  These tests pin (a) exact bitwise equivalence
with ``fit_har_rv`` at the HAR multipliers, (b) closed-form coefficient
recovery, and (c) the unchanged ``HarRvOls`` schema and constructor.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from bayesian_neural.baseline import (
    HarRvOls,
    RvOls,
    fit_har_rv,
    fit_rv_ols,
    multi_scale_log_rv_features,
)


def _random_walk_close(bars: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    steps = rng.normal(loc=0.0, scale=1e-3, size=bars)
    return 100.0 * np.exp(np.cumsum(steps))


def test_fit_rv_ols_reproduces_fit_har_rv_bitwise_at_har_horizons():
    close = _random_walk_close(6000, seed=3)
    horizon = 20
    anchors = np.arange(1200, 5000, 17)
    targets = np.random.default_rng(7).normal(size=len(anchors))
    har = fit_har_rv(close, horizon=horizon, anchors=anchors, targets=targets)
    generalized = fit_rv_ols(
        close,
        horizons_bars=(horizon, 5 * horizon, 22 * horizon),
        anchors=anchors,
        targets=targets,
    )
    assert isinstance(har, HarRvOls)
    assert np.array_equal(har.coefficients, generalized.coefficients)
    assert har.residual_variance == generalized.residual_variance

    probe = np.arange(1300, 5100, 23)
    probe_targets = np.random.default_rng(11).normal(size=len(probe))
    assert np.array_equal(har.predict(close, probe), generalized.predict(close, probe))
    assert har.nll(close, probe, probe_targets) == generalized.nll(
        close, probe, probe_targets
    )
    assert har.crps(close, probe, probe_targets) == generalized.crps(
        close, probe, probe_targets
    )


def test_fit_rv_ols_recovers_exact_linear_target_coefficients():
    close = _random_walk_close(4000, seed=5)
    horizons = (7, 49, 215)
    anchors = np.arange(300, 3900, 11)
    features = multi_scale_log_rv_features(
        close, horizons_bars=horizons, anchors=anchors
    )
    design = np.column_stack((np.ones(len(features), dtype=np.float64), features))
    beta = np.array([0.25, -1.5, 0.75, 0.5])
    targets = design @ beta
    model = fit_rv_ols(
        close, horizons_bars=horizons, anchors=anchors, targets=targets
    )
    assert np.allclose(model.coefficients, beta, rtol=0.0, atol=1e-10)
    assert model.residual_variance < 1e-18
    assert np.allclose(model.predict(close, anchors), targets, atol=1e-9)


def test_rv_ols_to_dict_round_trips_through_the_constructor():
    close = _random_walk_close(3000, seed=1)
    anchors = np.arange(700, 2900, 13)
    targets = np.random.default_rng(2).normal(size=len(anchors))
    model = fit_rv_ols(
        close, horizons_bars=(10, 30), anchors=anchors, targets=targets
    )
    stored = model.to_dict()
    assert stored.keys() == {"horizons_bars", "coefficients", "residual_variance"}
    restored = RvOls(
        horizons_bars=stored["horizons_bars"],
        coefficients=stored["coefficients"],
        residual_variance=stored["residual_variance"],
    )
    assert restored.horizons_bars == model.horizons_bars
    assert np.array_equal(restored.coefficients, model.coefficients)
    assert restored.residual_variance == model.residual_variance
    probe = np.array([800, 1500])
    probe_targets = np.array([0.1, -0.2])
    assert math.isfinite(restored.nll(close, probe, probe_targets))
    assert math.isfinite(restored.crps(close, probe, probe_targets))


def test_rv_ols_single_horizon_column_layout_follows_horizons_bars():
    close = _random_walk_close(3000, seed=4)
    anchors = np.array([900, 1800])
    model = RvOls(
        horizons_bars=(40, 8), coefficients=[0.5, 1.0, -1.0], residual_variance=1.0
    )
    expected = 0.5 + multi_scale_log_rv_features(
        close, horizons_bars=(40, 8), anchors=anchors
    ) @ np.array([1.0, -1.0])
    np.testing.assert_allclose(model.predict(close, anchors), expected, rtol=0.0)


def test_rv_ols_validates_horizons_and_coefficient_count():
    with pytest.raises(ValueError, match="non-empty and positive"):
        RvOls(horizons_bars=(), coefficients=np.ones(1), residual_variance=1.0)
    with pytest.raises(ValueError, match="non-empty and positive"):
        RvOls(horizons_bars=(0,), coefficients=np.ones(2), residual_variance=1.0)
    with pytest.raises(ValueError, match="one entry per feature"):
        RvOls(horizons_bars=(5, 25), coefficients=np.ones(2), residual_variance=1.0)
    with pytest.raises(ValueError, match="residual_variance must be positive"):
        RvOls(horizons_bars=(5,), coefficients=np.ones(2), residual_variance=0.0)


def test_har_rv_ols_schema_and_constructor_are_unchanged():
    close = _random_walk_close(2000, seed=6)
    anchors = np.arange(500, 1900, 22)
    targets = np.random.default_rng(8).normal(size=len(anchors))
    model = fit_har_rv(close, horizon=10, anchors=anchors, targets=targets)
    stored = model.to_dict()
    assert stored.keys() == {"horizon", "coefficients", "residual_variance"}
    assert stored["horizon"] == 10
    assert len(stored["coefficients"]) == 4
    # The historical positional signature and validation messages hold.
    manual = HarRvOls(10, np.arange(4, dtype=np.float64), 0.5)
    assert manual.horizon == 10
    assert manual.residual_variance == 0.5
    with pytest.raises(ValueError, match="one entry per feature"):
        HarRvOls(10, np.ones(5), 0.5)
    with pytest.raises(ValueError, match="horizon must be positive"):
        HarRvOls(0, np.ones(4), 0.5)
    with pytest.raises(ValueError, match="residual_variance must be positive"):
        HarRvOls(10, np.ones(4), -1.0)
    assert isinstance(manual, HarRvOls)
