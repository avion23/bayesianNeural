"""Drift-guard tests for the multi-scale log-RV feature builder.

``multi_scale_log_rv_features`` (added for phase 8) generalizes
``har_rv_features`` to arbitrary bar horizons.  The package default path
never calls it; these tests pin its contract so the extension cannot drift
the historical HAR features or the realized-vol target conventions.
"""

from __future__ import annotations

import numpy as np
import pytest

from bayesian_neural.baseline import (
    har_rv_features,
    multi_scale_log_rv_features,
)
from bayesian_neural.data import RV_VARIANCE_FLOOR


def _random_walk_close(bars: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    steps = rng.normal(loc=0.0, scale=1e-3, size=bars)
    return 100.0 * np.exp(np.cumsum(steps))


def test_bitwise_equal_to_har_rv_features_at_har_multipliers() -> None:
    close = _random_walk_close(30000)
    anchors = np.arange(12500, 24000, 549)
    expected = har_rv_features(close, horizon=549, anchors=anchors)
    actual = multi_scale_log_rv_features(
        close, horizons_bars=(549, 2745, 12078), anchors=anchors
    )
    assert actual.shape == (len(anchors), 3)
    assert np.array_equal(actual, expected)


def test_causality_no_lookahead() -> None:
    close = _random_walk_close(5000)
    anchors = np.array([3000, 4500])
    horizons = (10, 500)
    base = multi_scale_log_rv_features(close, horizons_bars=horizons, anchors=anchors)
    # Perturbing any bar strictly after each anchor's close must not change
    # that anchor's features.
    for anchor in anchors:
        for offset in (1, 7, 499):
            perturbed = close.copy()
            perturbed[anchor + offset] *= 1.7
            after = multi_scale_log_rv_features(
                perturbed, horizons_bars=horizons, anchors=np.array([anchor])
            )
            assert np.array_equal(after, base[anchors == anchor])
    # Perturbing a price inside the trailing window must change the feature.
    perturbed = close.copy()
    perturbed[4450] *= 1.7  # inside the 500-bar window of anchor 4500
    changed = multi_scale_log_rv_features(
        perturbed, horizons_bars=horizons, anchors=np.array([4500])
    )
    assert not np.array_equal(changed, base[1])


def test_prefix_averaging_for_early_anchors() -> None:
    close = _random_walk_close(200)
    anchors = np.array([5, 37])
    horizon = 100
    columns = multi_scale_log_rv_features(
        close, horizons_bars=(horizon,), anchors=anchors
    )
    returns = np.diff(np.log(close))
    for row, anchor in enumerate(anchors):
        start = max(anchor - horizon, 0)
        window = returns[start:anchor]
        expected = np.log(max(np.mean(window * window), RV_VARIANCE_FLOOR))
        assert columns[row, 0] == pytest.approx(expected, rel=1e-12)


def test_flat_prices_hit_the_floor_and_stay_finite() -> None:
    close = np.full(400, 5.0)
    columns = multi_scale_log_rv_features(
        close, horizons_bars=(7, 100), anchors=np.array([50, 399])
    )
    assert np.isfinite(columns).all()
    assert np.allclose(columns, np.log(RV_VARIANCE_FLOOR))


def test_column_order_follows_horizon_order() -> None:
    close = _random_walk_close(9000)
    anchors = np.array([100, 8000])
    ascending = multi_scale_log_rv_features(
        close, horizons_bars=(50, 300, 1500), anchors=anchors
    )
    descending = multi_scale_log_rv_features(
        close, horizons_bars=(1500, 300, 50), anchors=anchors
    )
    assert np.array_equal(ascending, descending[:, ::-1])


def test_input_validation() -> None:
    close = _random_walk_close(100)
    with pytest.raises(ValueError, match="non-empty and positive"):
        multi_scale_log_rv_features(close, horizons_bars=(), anchors=np.array([50]))
    with pytest.raises(ValueError, match="non-empty and positive"):
        multi_scale_log_rv_features(close, horizons_bars=(0,), anchors=np.array([50]))
    with pytest.raises(ValueError, match="anchors"):
        multi_scale_log_rv_features(close, horizons_bars=(10,), anchors=np.array([100]))
    with pytest.raises(ValueError, match="close prices"):
        multi_scale_log_rv_features(
            np.full(100, -1.0), horizons_bars=(10,), anchors=np.array([50])
        )
