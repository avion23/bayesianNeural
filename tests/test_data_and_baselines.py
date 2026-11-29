"""Data pipeline causality, purged chronological splits, targets, multiscale features, and OLS baselines."""

from __future__ import annotations

import numpy as np
import pytest

from bayesian_neural.baseline import (
    HarRvOls,
    fit_har_rv,
    fit_rv_ols,
    multi_scale_log_rv_features,
)
from bayesian_neural.config import RunConfig
from bayesian_neural.data import (
    RV_VARIANCE_FLOOR,
    MarketSeries,
    compute_features,
    prepare_data,
    realized_vol_targets,
)


def _synthetic_market(count: int = 800, seed: int = 0) -> MarketSeries:
    rng = np.random.default_rng(seed)
    steps = rng.normal(0.0, 0.004, size=count)
    close = 100.0 * np.exp(np.cumsum(steps))
    open_ = np.concatenate(([close[0]], close[:-1]))
    high = np.maximum(open_, close) * (1.0 + np.abs(rng.normal(0.0, 0.001, size=count)))
    low = np.minimum(open_, close) * (1.0 - np.abs(rng.normal(0.0, 0.001, size=count)))
    volume = rng.lognormal(mean=4.0, sigma=0.3, size=count)
    ts = np.arange(count, dtype=np.int64) * 60_000_000_000
    return MarketSeries(ts, open_, high, low, close, volume)


def test_features_and_multiscale_rv_are_strictly_causal():
    market = _synthetic_market(300, seed=1)
    mutated_close = market.close.copy()
    mutated_close[200:] *= 1.5
    mutated = MarketSeries(
        market.timestamp_ns,
        market.open,
        np.maximum(market.high, mutated_close),
        np.minimum(market.low, mutated_close),
        mutated_close,
        market.volume,
    )
    np.testing.assert_allclose(
        compute_features(market)[:199], compute_features(mutated)[:199]
    )
    anchors = np.arange(50, 199)
    np.testing.assert_allclose(
        multi_scale_log_rv_features(
            market.close, horizons_bars=(5, 20, 45), anchors=anchors
        ),
        multi_scale_log_rv_features(
            mutated.close, horizons_bars=(5, 20, 45), anchors=anchors
        ),
    )


def test_purged_splits_gap_rejection_and_train_only_normalizer():
    market = _synthetic_market(600, seed=2)
    # Inject a timestamp gap in the middle of train.
    ts = market.timestamp_ns.copy()
    ts[150:] += 600_000_000_000
    gapped = MarketSeries(
        ts, market.open, market.high, market.low, market.close, market.volume
    )
    cfg = RunConfig(
        window_size=8,
        horizon=5,
        target_mode="log_realized_volatility",
        rv_horizons=(5, 20),
        gk_horizons=(5, 20),
        semivariance_horizons=(5, 20),
    )
    data = prepare_data(gapped, cfg)
    assert data.gap_dropped_examples["train"] > 0
    # Strict chronological purging: train targets end before validation features begin.
    assert int(data.train.target_end_bar[-1]) < int(data.validation.start_bar[0])
    assert int(data.validation.target_end_bar[-1]) < int(data.test.start_bar[0])
    # Non-overlapping evaluation windows.
    assert np.all(data.validation.end_bar[1:] >= data.validation.target_end_bar[:-1])
    assert np.all(data.test.end_bar[1:] >= data.test.target_end_bar[:-1])

    # Perturbing test prices must not change train-fitted normalizer statistics.
    shifted_close = gapped.close.copy()
    shifted_close[500:] *= 3.0
    shifted = MarketSeries(
        gapped.timestamp_ns,
        gapped.open,
        np.maximum(gapped.high, shifted_close),
        np.minimum(gapped.low, shifted_close),
        shifted_close,
        gapped.volume,
    )
    data2 = prepare_data(shifted, cfg)
    np.testing.assert_array_equal(
        data.normalizer.feature_center, data2.normalizer.feature_center
    )
    assert data.normalizer.target_scale == data2.normalizer.target_scale


def test_realized_vol_targets_and_ols_baselines():
    flat = np.full(40, 100.0)
    targets = realized_vol_targets(flat, horizon=5)
    np.testing.assert_allclose(targets, np.log(RV_VARIANCE_FLOOR))

    market = _synthetic_market(600, seed=5)
    anchors = np.arange(100, 500, 5)
    horizons = (5, 20, 60)
    feats = multi_scale_log_rv_features(
        market.close, horizons_bars=horizons, anchors=anchors
    )
    true_w = np.array([0.4, 0.35, 0.2])
    y = 0.25 + feats @ true_w
    ols = fit_rv_ols(market.close, horizons_bars=horizons, anchors=anchors, targets=y)
    np.testing.assert_allclose(ols.coefficients, np.concatenate(([0.25], true_w)), atol=1e-5)
    assert ols.to_dict()["horizons_bars"] == list(horizons)

    har = fit_har_rv(market.close, horizon=5, anchors=anchors, targets=y)
    assert isinstance(har, HarRvOls)
    assert np.isfinite(har.predict(market.close, anchors)).all()

    with pytest.raises(ValueError):
        fit_rv_ols(market.close, horizons_bars=(), anchors=anchors, targets=y)
