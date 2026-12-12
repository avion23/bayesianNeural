"""Tests for causal HARQ + Bipower Variation + Jump Variation + Quarticity + Patton QLIKE."""

from __future__ import annotations

import math

import numpy as np
import pytest

from bayesian_neural.market import (
    RV_VARIANCE_FLOOR,
    HarqBvJLinear,
    MarketSeries,
    fit_harq_bv_j,
    harq_bv_jump_feature_names,
    harq_bv_jump_features,
    multiscale_volatility_features,
    patton_qlike,
)


def _synthetic_market(bars: int = 400, seed: int = 123, *, with_gap: bool = False) -> MarketSeries:
    rng = np.random.default_rng(seed)
    returns = rng.normal(0.0, 0.004, size=bars)
    close = 100.0 * np.exp(np.cumsum(returns))
    open_ = np.concatenate(([close[0]], close[:-1]))
    high = np.maximum(open_, close) * (1.0 + np.abs(rng.normal(0.0, 0.0015, size=bars)))
    low = np.minimum(open_, close) * (1.0 - np.abs(rng.normal(0.0, 0.0015, size=bars)))
    volume = rng.lognormal(mean=5.0, sigma=0.4, size=bars)
    ts = np.arange(bars, dtype=np.int64) * 60_000_000_000
    if with_gap:
        ts[120:] += 180_000_000_000
    return MarketSeries(ts, open_, high, low, close, volume)


def _mutate_after(market: MarketSeries, anchor_t: int) -> MarketSeries:
    sl = slice(anchor_t + 1, None)
    open_ = market.open.copy()
    high = market.high.copy()
    low = market.low.copy()
    close = market.close.copy()
    volume = market.volume.copy()
    open_[sl] = open_[sl] * 1.75 + 3.0
    close[sl] = close[sl] * 0.55 + 1.5
    high[sl] = np.maximum(open_[sl], close[sl]) * 1.35
    low[sl] = np.minimum(open_[sl], close[sl]) * 0.65
    volume[sl] = volume[sl] * 12.0 + 50.0
    return MarketSeries(market.timestamp_ns, open_, high, low, close, volume)


def test_harq_bv_jump_features_strictly_causal_bitwise() -> None:
    """Mutating bars > t leaves features and predictions at anchors <= t bitwise identical."""
    market = _synthetic_market(360, seed=17, with_gap=True)
    anchor_t = 210
    mutated = _mutate_after(market, anchor_t)
    anchors = np.array([1, 5, 20, 60, 125, anchor_t], dtype=np.int64)

    feats_orig = harq_bv_jump_features(
        market,
        horizons=(5, 15, 60, 240),
        anchors=anchors,
        interval_ns=60_000_000_000,
    )
    feats_mut = harq_bv_jump_features(
        mutated,
        horizons=(5, 15, 60, 240),
        anchors=anchors,
        interval_ns=60_000_000_000,
    )
    assert np.array_equal(feats_orig, feats_mut)

    # Negative control: mutating bar t itself alters features at anchor_t.
    altered_at_t = _mutate_after(market, anchor_t - 1)
    feats_at_t = harq_bv_jump_features(
        altered_at_t,
        horizons=(5, 15, 60, 240),
        anchors=np.array([anchor_t], dtype=np.int64),
        interval_ns=60_000_000_000,
    )
    assert not np.array_equal(feats_at_t[0], feats_orig[-1])


def test_harq_bv_jump_features_match_naive_loop_reference() -> None:
    """Prefix-sum O(N) output matches explicit per-window loop formulas including dt_bars > 1."""
    market = _synthetic_market(180, seed=9, with_gap=True)
    interval_ns = 60_000_000_000
    horizons = (4, 15, 90)
    harq_horizons = (4, 15)
    anchors = np.array([1, 2, 4, 10, 120, 121, 160], dtype=np.int64)

    got = harq_bv_jump_features(
        market,
        horizons=horizons,
        anchors=anchors,
        interval_ns=interval_ns,
        harq_horizons=harq_horizons,
        include_log_rv=True,
    )
    names = harq_bv_jump_feature_names(horizons, harq_horizons=harq_horizons, include_log_rv=True)
    assert got.shape == (len(anchors), len(names))

    returns = np.diff(np.log(market.close))
    dt_bars = np.maximum(np.diff(market.timestamp_ns) / float(interval_ns), 1.0)
    rq_floor = RV_VARIANCE_FLOOR * RV_VARIANCE_FLOOR

    expected_rows = []
    for t in anchors:
        row: list[float] = []
        rv_by_h: dict[int, tuple[float, float]] = {}
        for h in horizons:
            start = max(int(t) - h, 0)
            cnt = max(int(t) - start, 1)
            mean_rv = sum((returns[k] ** 2) / dt_bars[k] for k in range(start, int(t))) / cnt
            log_rv = math.log(max(mean_rv, RV_VARIANCE_FLOOR))
            rv_by_h[h] = (mean_rv, log_rv)
            row.append(log_rv)

        for h in horizons:
            start = max(int(t) - h, 0)
            start_prod = min(max(int(t) - h + 1, 1), int(t))
            bv_cnt = max(int(t) - start_prod, 1)
            bv_sum = 0.0
            for k in range(start_prod, int(t)):
                bv_sum += (
                    0.5
                    * math.pi
                    * abs(returns[k])
                    / math.sqrt(dt_bars[k])
                    * abs(returns[k - 1])
                    / math.sqrt(dt_bars[k - 1])
                )
            mean_bv = bv_sum / bv_cnt
            mean_rv = rv_by_h[h][0]
            bv_safe = max(mean_bv, RV_VARIANCE_FLOOR)
            jv_excess = max(mean_rv - mean_bv, 0.0)
            row.append(math.log(bv_safe))
            row.append(math.log(max(mean_rv - mean_bv, RV_VARIANCE_FLOOR)))
            row.append(math.log1p(jv_excess / bv_safe))

        for h in harq_horizons:
            start = max(int(t) - h, 0)
            cnt = max(int(t) - start, 1)
            mean_rq = (
                sum((returns[k] ** 4) / (3.0 * dt_bars[k] ** 2) for k in range(start, int(t))) / cnt
            )
            log_rv = rv_by_h[h][1]
            row.append(math.log(max(mean_rq, rq_floor)))
            row.append(log_rv * math.sqrt(max(mean_rq, 0.0)))
        expected_rows.append(row)

    np.testing.assert_allclose(
        got, np.asarray(expected_rows, dtype=np.float64), rtol=1e-12, atol=1e-12
    )


def test_jump_isolation_increases_jv_and_ratio_more_than_bv() -> None:
    """An isolated price jump spikes JV and jump_ratio while BV remains robust."""
    bars = 120
    rng = np.random.default_rng(4)
    returns = rng.normal(0.0, 0.001, size=bars - 1)
    close_clean = 100.0 * np.exp(np.concatenate(([0.0], np.cumsum(returns))))
    returns_jump = returns.copy()
    returns_jump[99] = 0.08  # single 8% isolated jump at bar 100
    close_jump = 100.0 * np.exp(np.concatenate(([0.0], np.cumsum(returns_jump))))

    def _mk(close: np.ndarray) -> MarketSeries:
        open_ = np.concatenate(([close[0]], close[:-1]))
        high = np.maximum(open_, close) * 1.0005
        low = np.minimum(open_, close) * 0.9995
        ts = np.arange(bars, dtype=np.int64) * 60_000_000_000
        return MarketSeries(ts, open_, high, low, close, np.ones(bars))

    anchor = np.array([105], dtype=np.int64)
    clean_f = harq_bv_jump_features(_mk(close_clean), horizons=(15,), anchors=anchor)
    jump_f = harq_bv_jump_features(_mk(close_jump), horizons=(15,), anchors=anchor)
    names = harq_bv_jump_feature_names((15,))
    idx = {name: i for i, name in enumerate(names)}

    delta_bv = jump_f[0, idx["log_bv_15"]] - clean_f[0, idx["log_bv_15"]]
    delta_jv = jump_f[0, idx["log_jv_15"]] - clean_f[0, idx["log_jv_15"]]
    assert jump_f[0, idx["jump_ratio_15"]] > clean_f[0, idx["jump_ratio_15"]] + 1.0
    assert delta_jv > delta_bv + 5.0


def test_patton_qlike_properties_and_lognormal_unbiased_dominance() -> None:
    """QLIKE is zero at truth, positive elsewhere, and minimized by exp(mu + 0.5 * var)."""
    truth = np.array([0.01, 0.04, 0.09])
    assert patton_qlike(truth, truth) == pytest.approx(0.0, abs=1e-15)
    assert patton_qlike(truth, truth * 1.5) > 0.0
    assert patton_qlike(truth, truth * 0.5) > 0.0

    rng = np.random.default_rng(77)
    mu = -12.0
    sigma_sq = 0.64
    log_rv = rng.normal(mu, math.sqrt(sigma_sq), size=50_000)
    realized_var = np.exp(log_rv)
    q_unbiased = patton_qlike(
        realized_var, np.full_like(realized_var, math.exp(mu + 0.5 * sigma_sq))
    )
    q_median = patton_qlike(realized_var, np.full_like(realized_var, math.exp(mu)))
    assert q_unbiased < q_median

    with pytest.raises(ValueError):
        patton_qlike(np.array([-0.1, 0.2]), np.array([0.1, 0.2]))
    with pytest.raises(ValueError):
        patton_qlike(np.array([0.1, 0.2]), np.array([0.0, 0.2]))


def test_fit_harq_bv_j_end_to_end_and_prediction_parity() -> None:
    """fit_harq_bv_j fits via Ridge/SVD and predicts identically from MarketSeries or array."""
    market = _synthetic_market(500, seed=31)
    rv_h = (5, 15, 60)
    gk_h = (5, 15)
    sv_h = (15,)
    train_anchors = np.arange(80, 300, 5, dtype=np.int64)
    val_anchors = np.arange(310, 400, 5, dtype=np.int64)
    test_anchors = np.arange(410, 480, 5, dtype=np.int64)

    rng = np.random.default_rng(31)

    def _targets(anchors: np.ndarray) -> np.ndarray:
        ms = multiscale_volatility_features(
            market,
            rv_horizons=rv_h,
            gk_horizons=gk_h,
            semivariance_horizons=sv_h,
            anchors=anchors,
            interval_ns=60_000_000_000,
        )
        hf = harq_bv_jump_features(
            market,
            horizons=rv_h,
            anchors=anchors,
            interval_ns=60_000_000_000,
        )
        return -11.0 + 0.6 * ms[:, 0] + 0.25 * hf[:, 0] + rng.normal(0.0, 0.05, size=len(anchors))

    tr_y = _targets(train_anchors)
    va_y = _targets(val_anchors)
    te_y = _targets(test_anchors)

    model = fit_harq_bv_j(
        market,
        train_anchors=train_anchors,
        train_targets=tr_y,
        val_anchors=val_anchors,
        val_targets=va_y,
        rv_horizons=rv_h,
        gk_horizons=gk_h,
        semivariance_horizons=sv_h,
        interval_ns=60_000_000_000,
    )
    assert isinstance(model, HarqBvJLinear)
    preds_from_market = model.predict(market, test_anchors)
    design_test = model.extract_features(market, test_anchors)
    preds_from_array = model.predict(design_test)
    np.testing.assert_allclose(preds_from_market, preds_from_array, rtol=1e-12, atol=1e-12)
    assert np.isfinite(model.nll(market, te_y, anchors=test_anchors))
    assert np.isfinite(model.crps(market, te_y, anchors=test_anchors))
    assert model.to_dict()["bv_horizons"] == list(rv_h)

    # Standalone mode without rv_horizons (include_log_rv=True).
    standalone = fit_harq_bv_j(
        market,
        train_anchors=train_anchors,
        train_targets=tr_y,
        rv_horizons=(),
        bv_horizons=(5, 15),
        alpha=1.0,
        interval_ns=60_000_000_000,
    )
    assert standalone.include_log_rv is True
    assert standalone.feature_names[:2] == ("log_rv_5", "log_rv_15")
    assert np.isfinite(standalone.predict(market, test_anchors)).all()


def test_bv_excludes_pre_window_cross_boundary_return() -> None:
    """Perturbing return anchor - h - 1 changes BV_h, JV_h, and RV_h by exactly 0.0."""
    market = _synthetic_market(120, seed=55)
    interval_ns = 60_000_000_000
    anchor = 60
    h = 5
    anchors = np.array([anchor], dtype=np.int64)

    def _scale_prefix(src: MarketSeries, stop_exclusive: int, factor: float) -> MarketSeries:
        open_ = src.open.copy()
        high = src.high.copy()
        low = src.low.copy()
        close = src.close.copy()
        open_[:stop_exclusive] *= factor
        high[:stop_exclusive] *= factor
        low[:stop_exclusive] *= factor
        close[:stop_exclusive] *= factor
        return MarketSeries(src.timestamp_ns, open_, high, low, close, src.volume)

    # Scaling bars < anchor - h perturbs ONLY returns[anchor - h - 1], leaving returns[anchor - h : anchor] untouched.
    pre_window_perturbed = _scale_prefix(market, anchor - h, 1.05)
    orig = harq_bv_jump_features(
        market,
        horizons=(1, h, 15),
        anchors=anchors,
        interval_ns=interval_ns,
        include_log_rv=True,
    )
    pert = harq_bv_jump_features(
        pre_window_perturbed,
        horizons=(1, h, 15),
        anchors=anchors,
        interval_ns=interval_ns,
        include_log_rv=True,
    )
    names = harq_bv_jump_feature_names((1, h, 15), include_log_rv=True)
    idx = {name: i for i, name in enumerate(names)}

    # h = 1 has zero internal adjacent pairs, so log_bv_1 floors cleanly at log(RV_VARIANCE_FLOOR).
    assert orig[0, idx["log_bv_1"]] == pytest.approx(math.log(RV_VARIANCE_FLOOR), abs=1e-12)
    for prefix in ("log_rv", "log_bv", "log_jv", "jump_ratio"):
        assert pert[0, idx[f"{prefix}_{h}"]] == pytest.approx(
            orig[0, idx[f"{prefix}_{h}"]], abs=1e-12
        )

    # Also verify exact 0.0 float32 invariance on the production static feature path.
    orig_f32 = multiscale_volatility_features(
        market,
        rv_horizons=(h,),
        bv_horizons=(h,),
        anchors=anchors,
        interval_ns=interval_ns,
        _dtype=np.float32,
    )
    pert_f32 = multiscale_volatility_features(
        pre_window_perturbed,
        rv_horizons=(h,),
        bv_horizons=(h,),
        anchors=anchors,
        interval_ns=interval_ns,
        _dtype=np.float32,
    )
    np.testing.assert_array_equal(pert_f32 - orig_f32, np.zeros_like(orig_f32))

    # Negative control: perturbing returns[anchor - h] (inside the window) alters RV_h, BV_h, and JV_h.
    in_window_perturbed = _scale_prefix(market, anchor - h + 1, 1.05)
    in_pert = harq_bv_jump_features(
        in_window_perturbed,
        horizons=(1, h, 15),
        anchors=anchors,
        interval_ns=interval_ns,
        include_log_rv=True,
    )
    for prefix in ("log_rv", "log_bv", "log_jv"):
        assert in_pert[0, idx[f"{prefix}_{h}"]] != orig[0, idx[f"{prefix}_{h}"]]
