"""Tests for matched-feature SVD OLS/Ridge multiscale volatility baselines."""

from __future__ import annotations

import numpy as np
import pytest

from bayesian_neural.market import (
    HarRvOls,
    MarketSeries,
    fit_har_rv,
    fit_rv_ols,
    multiscale_volatility_features,
)
from bayesian_neural.market.baseline import (
    MultiscaleVolLinear,
    fit_multiscale_vol_linear,
    fit_multiscale_vol_ridge,
    select_multiscale_vol_ridge,
)


def _synthetic_market(count: int = 320, seed: int = 7) -> MarketSeries:
    rng = np.random.default_rng(seed)
    steps = rng.normal(0.0, 0.005, size=count)
    close = 100.0 * np.exp(np.cumsum(steps))
    open_ = np.concatenate(([close[0]], close[:-1]))
    high = np.maximum(open_, close) * (1.0 + np.abs(rng.normal(0.0, 0.002, size=count)))
    low = np.minimum(open_, close) * (1.0 - np.abs(rng.normal(0.0, 0.002, size=count)))
    volume = rng.lognormal(mean=4.0, sigma=0.3, size=count)
    ts = np.arange(count, dtype=np.int64) * 60_000_000_000
    return MarketSeries(ts, open_, high, low, close, volume)


def test_multiscale_vol_linear_exact_ols_and_collinear_svd() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(120, 4))
    true_w = np.array([1.2, -0.5, 0.3, 0.8])
    true_b = -2.4
    y = true_b + x @ true_w

    model = fit_multiscale_vol_linear(x, y, feature_names=("f0", "f1", "f2", "f3"))
    assert isinstance(model, MultiscaleVolLinear)
    assert model.ridge_alpha == 0.0
    assert model.feature_names == ("f0", "f1", "f2", "f3")
    np.testing.assert_allclose(model.weights, true_w, atol=1e-10)
    assert model.bias == pytest.approx(true_b, abs=1e-10)
    np.testing.assert_allclose(model.predict(x), y, atol=1e-10)
    assert np.isfinite(model.nll(x, y))
    assert np.isfinite(model.crps(x, y))

    # Rank-deficient / strictly collinear design must still solve via SVD minimum norm.
    x_collinear = np.column_stack((x[:, 0], 2.0 * x[:, 0], x[:, 1]))
    y_col = 0.5 + 3.0 * x[:, 0] - 1.5 * x[:, 1]
    col_model = fit_multiscale_vol_linear(x_collinear, y_col)
    np.testing.assert_allclose(col_model.predict(x_collinear), y_col, atol=1e-10)
    # Minimum-norm solution along (1, 2) splits weight proportional to (1, 2): w1 = 2 * w0.
    assert col_model.weights[1] == pytest.approx(2.0 * col_model.weights[0], abs=1e-10)


def test_multiscale_vol_ridge_shrinkage_unpenalized_intercept_and_standardize() -> None:
    rng = np.random.default_rng(1)
    x = rng.normal(size=(150, 5))
    x[:, 1] = x[:, 0] + rng.normal(scale=0.05, size=150)
    y = 1.7 + 0.9 * x[:, 0] - 0.4 * x[:, 2] + rng.normal(scale=0.3, size=150)

    ols = fit_multiscale_vol_linear(x, y)
    ridge0 = fit_multiscale_vol_ridge(x, y, alpha=0.0)
    np.testing.assert_allclose(ridge0.weights, ols.weights, atol=1e-12)
    assert ridge0.bias == pytest.approx(ols.bias, abs=1e-12)

    norms = []
    for alpha in (0.01, 1.0, 100.0, 10_000.0):
        m = fit_multiscale_vol_ridge(x, y, alpha=alpha)
        assert m.ridge_alpha == alpha
        norms.append(float(np.linalg.norm(m.weights)))
        # Exact normal equations check on centered data: (X_c^T X_c + alpha I) w = X_c^T y_c.
        xc = x - np.mean(x, axis=0)
        yc = y - np.mean(y)
        np.testing.assert_allclose(
            (xc.T @ xc + alpha * np.eye(x.shape[1])) @ m.weights,
            xc.T @ yc,
            atol=1e-9,
        )
    assert norms[0] > norms[1] > norms[2] > norms[3]

    # Intercept must not be penalized when targets are shifted by a constant.
    m_base = fit_multiscale_vol_ridge(x, y, alpha=25.0)
    m_shift = fit_multiscale_vol_ridge(x, y + 500.0, alpha=25.0)
    np.testing.assert_allclose(m_shift.weights, m_base.weights, atol=1e-10)
    assert m_shift.bias == pytest.approx(m_base.bias + 500.0, abs=1e-10)
    assert m_shift.residual_std == pytest.approx(m_base.residual_std, rel=1e-10)

    # standardize=True handles heterogeneous scales and zero-variance columns safely.
    x_scaled = np.column_stack((x[:, 0] * 1000.0, np.full(len(x), 7.0), x[:, 2]))
    m_std = fit_multiscale_vol_ridge(x_scaled, y, alpha=10.0, standardize=True)
    assert m_std.weights[1] == 0.0
    assert np.isfinite(m_std.predict(x_scaled)).all()


def test_select_multiscale_vol_ridge_beats_collinear_ols_on_validation() -> None:
    rng = np.random.default_rng(3)
    n_tr, n_va, n_te = 80, 200, 200
    z = rng.normal(size=(n_tr + n_va + n_te, 1))
    x = np.hstack([z + rng.normal(scale=0.02, size=(len(z), 12)), rng.normal(size=(len(z), 8))])
    y = 0.5 + 1.5 * z[:, 0] + rng.normal(scale=0.4, size=len(z))

    x_tr, x_va, x_te = x[:n_tr], x[n_tr : n_tr + n_va], x[n_tr + n_va :]
    y_tr, y_va, y_te = y[:n_tr], y[n_tr : n_tr + n_va], y[n_tr + n_va :]

    ols = fit_multiscale_vol_linear(x_tr, y_tr)
    ridge = select_multiscale_vol_ridge(
        x_tr,
        y_tr,
        x_va,
        y_va,
        alphas=(0.0, 0.1, 1.0, 10.0, 100.0, 1000.0),
    )
    assert ridge.ridge_alpha > 0.0
    ols_mse = float(np.mean((y_te - ols.predict(x_te)) ** 2))
    ridge_mse = float(np.mean((y_te - ridge.predict(x_te)) ** 2))
    assert ridge_mse < ols_mse


def test_multiscale_vol_linear_market_prediction_and_validation() -> None:
    market = _synthetic_market()
    anchors = np.arange(60, 280, 5)
    rv_h = (5, 20)
    gk_h = (5, 20)
    sv_h = (10,)
    interval_ns = 60_000_000_000
    feats = multiscale_volatility_features(
        market,
        rv_horizons=rv_h,
        gk_horizons=gk_h,
        semivariance_horizons=sv_h,
        anchors=anchors,
        interval_ns=interval_ns,
    )
    rng = np.random.default_rng(9)
    y = (
        -10.0
        + feats @ np.array([0.3, 0.2, 0.25, 0.15, 0.1])
        + rng.normal(scale=0.05, size=len(anchors))
    )

    model = fit_multiscale_vol_ridge(
        feats,
        y,
        alpha=0.5,
        rv_horizons=rv_h,
        gk_horizons=gk_h,
        semivariance_horizons=sv_h,
        interval_ns=interval_ns,
    )
    assert model.feature_names == (
        "log_rv_5",
        "log_rv_20",
        "log_gk_5",
        "log_gk_20",
        "log_semivar_10",
    )
    np.testing.assert_allclose(model.predict(market, anchors), model.predict(feats), rtol=1e-12)
    as_dict = model.to_dict()
    assert as_dict["ridge_alpha"] == 0.5
    assert as_dict["rv_horizons"] == [5, 20]
    assert as_dict["gk_horizons"] == [5, 20]
    assert as_dict["semivariance_horizons"] == [10]

    with pytest.raises(ValueError):
        fit_multiscale_vol_linear(feats[:, :0], y)
    with pytest.raises(ValueError):
        fit_multiscale_vol_ridge(feats, y, alpha=-1.0)
    with pytest.raises(ValueError):
        model.predict(feats[:, :-1])
    with pytest.raises(ValueError):
        model.predict(market)

    # Legacy close-only HAR-RV and RvOls remain intact.
    har = fit_har_rv(market.close, horizon=5, anchors=anchors, targets=y)
    rv = fit_rv_ols(market.close, horizons_bars=(5, 20), anchors=anchors, targets=y)
    assert isinstance(har, HarRvOls)
    assert np.isfinite(rv.predict(market.close, anchors)).all()
