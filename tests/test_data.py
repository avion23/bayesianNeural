"""Tests for strictly causal cross-asset exogenous spillover and order-flow features."""

from __future__ import annotations

import math

import numpy as np
import pytest

from bayesian_neural.core import RunConfig
from bayesian_neural.market import (
    ExogenousSeries,
    MarketSeries,
    align_exogenous_asof,
    build_cross_asset_exogenous,
    build_market_exogenous_series,
    latest_window,
    merge_exogenous_series,
    prepare_data,
)


def _synthetic_market(
    count: int = 240,
    *,
    seed: int = 0,
    start_ns: int = 0,
    interval_ns: int = 60_000_000_000,
) -> MarketSeries:
    rng = np.random.default_rng(seed)
    steps = rng.normal(0.0, 0.004, size=count)
    close = 100.0 * np.exp(np.cumsum(steps))
    open_ = np.concatenate(([close[0]], close[:-1]))
    high = np.maximum(open_, close) * (1.0 + np.abs(rng.normal(0.0, 0.001, size=count)))
    low = np.minimum(open_, close) * (1.0 - np.abs(rng.normal(0.0, 0.001, size=count)))
    volume = rng.lognormal(mean=4.0, sigma=0.4, size=count)
    ts = start_ns + np.arange(count, dtype=np.int64) * interval_ns
    return MarketSeries(ts, open_, high, low, close, volume)


def _naive_market_exog_reference(
    market: MarketSeries,
    *,
    rv_horizons: tuple[int, ...],
    return_horizons: tuple[int, ...],
    taker_buy_volume: np.ndarray | None,
    num_trades: np.ndarray | None,
    order_flow_horizons: tuple[int, ...],
    interval_ns: int,
) -> np.ndarray:
    n = market.bars
    r = np.zeros(n, dtype=np.float64)
    dt_bars = np.ones(n, dtype=np.float64)
    for i in range(1, n):
        r[i] = math.log(market.close[i] / market.close[i - 1])
        dt_bars[i] = max((market.timestamp_ns[i] - market.timestamp_ns[i - 1]) / interval_ns, 1.0)

    cols: list[np.ndarray] = []
    for h in rv_horizons:
        col = np.empty(n - 1, dtype=np.float32)
        for t in range(1, n):
            start = max(1, t - h + 1)
            mean_rv = sum((r[k] ** 2) / dt_bars[k] for k in range(start, t + 1)) / (t - start + 1)
            col[t - 1] = np.float32(math.log(mean_rv + 1e-12))
        cols.append(col)

    for h in return_horizons:
        col = np.empty(n - 1, dtype=np.float32)
        for t in range(1, n):
            base = 0 if t < h else t - h
            col[t - 1] = np.float32(math.log(market.close[t] / market.close[base]))
        cols.append(col)

    if taker_buy_volume is not None:
        for w in order_flow_horizons:
            col = np.empty(n - 1, dtype=np.float32)
            for t in range(1, n):
                start = max(0, t - w + 1)
                sum_vol = float(np.sum(market.volume[start : t + 1]))
                sum_tbv = float(np.sum(taker_buy_volume[start : t + 1]))
                if sum_vol <= 0.0:
                    val = 0.0
                else:
                    val = (2.0 * sum_tbv - sum_vol) / max(sum_vol, 1e-12)
                    val = max(-1.0, min(1.0, val))
                col[t - 1] = np.float32(val)
            cols.append(col)

    if num_trades is not None:
        for w in order_flow_horizons:
            col = np.empty(n - 1, dtype=np.float32)
            for t in range(1, n):
                start = max(0, t - w + 1)
                mean_trades = float(np.sum(num_trades[start : t + 1])) / (t - start + 1)
                col[t - 1] = np.float32(math.log1p(max(mean_trades, 0.0)))
            cols.append(col)

    return np.column_stack(cols)


def test_build_market_exogenous_series_matches_exact_reference_with_gaps() -> None:
    interval = 60_000_000_000
    base = _synthetic_market(64, seed=3, interval_ns=interval)
    ts = base.timestamp_ns.copy()
    ts[20:] += 3 * interval  # 4-bar gap between index 19 and 20
    ts[45:] += 2 * interval  # 3-bar gap between index 44 and 45
    market = MarketSeries(ts, base.open, base.high, base.low, base.close, base.volume)

    rng = np.random.default_rng(3)
    tbv = market.volume * rng.uniform(0.1, 0.95, size=market.bars)
    trades = rng.integers(5, 500, size=market.bars).astype(np.float64)

    rv_h = (3, 10, 30)
    ret_h = (4, 15)
    of_h = (3, 12)
    exog = build_market_exogenous_series(
        "  ETH-USDT ",
        market,
        rv_horizons=rv_h,
        return_horizons=ret_h,
        taker_buy_volume=tbv,
        num_trades=trades,
        order_flow_horizons=of_h,
        expected_interval_ns=interval,
        max_staleness_ns=2 * interval,
    )

    assert exog.feature_names == (
        "eth_usdt_log_rv_3",
        "eth_usdt_log_rv_10",
        "eth_usdt_log_rv_30",
        "eth_usdt_log_ret_4",
        "eth_usdt_log_ret_15",
        "eth_usdt_taker_imbalance_3",
        "eth_usdt_taker_imbalance_12",
        "eth_usdt_log_trades_3",
        "eth_usdt_log_trades_12",
    )
    assert exog.max_staleness_ns == 2 * interval
    assert exog.values.dtype == np.float32
    assert exog.values.shape == (market.bars - 1, len(exog.feature_names))
    np.testing.assert_array_equal(exog.timestamp_ns, market.timestamp_ns[1:])

    expected = _naive_market_exog_reference(
        market,
        rv_horizons=rv_h,
        return_horizons=ret_h,
        taker_buy_volume=tbv,
        num_trades=trades,
        order_flow_horizons=of_h,
        interval_ns=interval,
    )
    np.testing.assert_allclose(exog.values, expected, rtol=1e-6, atol=1e-6)


def test_cross_asset_exogenous_strict_zero_lookahead() -> None:
    interval = 60_000_000_000
    primary = _synthetic_market(220, seed=11, start_ns=10 * interval, interval_ns=interval)
    secondary = _synthetic_market(240, seed=22, start_ns=0, interval_ns=interval)

    rng = np.random.default_rng(22)
    tbv = secondary.volume * rng.uniform(0.2, 0.85, size=secondary.bars)
    trades = rng.integers(10, 800, size=secondary.bars).astype(np.float64)

    cutoff_k = 135
    cutoff_ts = int(secondary.timestamp_ns[cutoff_k])

    # Mutate ANY OHLCV, taker_buy_volume, or num_trades at indices i > cutoff_k.
    mut_open = secondary.open.copy()
    mut_close = secondary.close.copy()
    mut_high = secondary.high.copy()
    mut_low = secondary.low.copy()
    mut_vol = secondary.volume.copy()
    mut_tbv = tbv.copy()
    mut_trades = trades.copy()

    sl = slice(cutoff_k + 1, None)
    mut_open[sl] *= 2.3
    mut_close[sl] *= 0.42
    mut_high[sl] = np.maximum(mut_open[sl], mut_close[sl]) * 1.5
    mut_low[sl] = np.minimum(mut_open[sl], mut_close[sl]) * 0.5
    mut_vol[sl] = mut_vol[sl] * 30.0 + 500.0
    mut_tbv[sl] = mut_vol[sl] * 0.99
    mut_trades[sl] = mut_trades[sl] * 40.0 + 1000.0
    secondary_mut = MarketSeries(
        secondary.timestamp_ns, mut_open, mut_high, mut_low, mut_close, mut_vol
    )

    exog_orig = build_market_exogenous_series(
        "eth",
        secondary,
        rv_horizons=(5, 15, 60),
        return_horizons=(5, 20),
        taker_buy_volume=tbv,
        num_trades=trades,
        order_flow_horizons=(5, 20),
        expected_interval_ns=interval,
    )
    exog_mut = build_market_exogenous_series(
        "eth",
        secondary_mut,
        rv_horizons=(5, 15, 60),
        return_horizons=(5, 20),
        taker_buy_volume=mut_tbv,
        num_trades=mut_trades,
        order_flow_horizons=(5, 20),
        expected_interval_ns=interval,
    )

    # All primary timestamps <= secondary.timestamp_ns[cutoff_k] must change by EXACT 0.0.
    mask_le = primary.timestamp_ns <= cutoff_ts
    assert np.any(mask_le)
    aligned_orig = align_exogenous_asof(primary.timestamp_ns[mask_le], exog_orig)
    aligned_mut = align_exogenous_asof(primary.timestamp_ns[mask_le], exog_mut)
    np.testing.assert_array_equal(aligned_orig - aligned_mut, 0.0)
    assert np.array_equal(exog_orig.values[:cutoff_k], exog_mut.values[:cutoff_k])

    # End-to-end causality through build_cross_asset_exogenous + prepare_data + latest_window.
    # Choose primary anchor <= cutoff_ts and verify splits/normalizer/latest_window are invariant.
    primary_prefix = MarketSeries(
        primary.timestamp_ns[mask_le],
        primary.open[mask_le],
        primary.high[mask_le],
        primary.low[mask_le],
        primary.close[mask_le],
        primary.volume[mask_le],
    )
    cross_orig = build_cross_asset_exogenous(
        primary_prefix.timestamp_ns,
        {"eth": secondary},
        rv_horizons=(5, 15),
        return_horizons=(5, 15),
        order_flow={"eth": {"taker_buy_volume": tbv, "num_trades": trades}},
        order_flow_horizons=(5, 15),
        expected_interval_ns=interval,
        max_staleness_ns=2 * interval,
    )
    cross_mut = build_cross_asset_exogenous(
        primary_prefix.timestamp_ns,
        {"eth": secondary_mut},
        rv_horizons=(5, 15),
        return_horizons=(5, 15),
        order_flow={"eth": {"taker_buy_volume": mut_tbv, "num_trades": mut_trades}},
        order_flow_horizons=(5, 15),
        expected_interval_ns=interval,
        max_staleness_ns=2 * interval,
    )
    cfg = RunConfig(window_size=6, horizon=4, rv_horizons=(5, 15))
    prep_orig = prepare_data(primary_prefix, cfg, exogenous=cross_orig)
    prep_mut = prepare_data(primary_prefix, cfg, exogenous=cross_mut)
    assert prep_orig.train.static_inputs is not None
    assert prep_orig.validation.static_inputs is not None
    assert prep_orig.test.static_inputs is not None
    np.testing.assert_array_equal(prep_orig.train.static_inputs, prep_mut.train.static_inputs)
    np.testing.assert_array_equal(
        prep_orig.validation.static_inputs, prep_mut.validation.static_inputs
    )
    np.testing.assert_array_equal(prep_orig.test.static_inputs, prep_mut.test.static_inputs)
    np.testing.assert_array_equal(
        prep_orig.normalizer.static_center, prep_mut.normalizer.static_center
    )
    lw_orig = latest_window(primary_prefix, cfg, interval, exogenous=cross_orig)
    lw_mut = latest_window(primary_prefix, cfg, interval, exogenous=cross_mut)
    np.testing.assert_array_equal(lw_orig.static_inputs, lw_mut.static_inputs)

    # Negative control: mutating bar cutoff_k itself changes aligned features at cutoff_ts.
    mut_at_k_close = secondary.close.copy()
    mut_at_k_close[cutoff_k] *= 1.5
    secondary_at_k = MarketSeries(
        secondary.timestamp_ns,
        secondary.open,
        np.maximum(secondary.high, mut_at_k_close),
        np.minimum(secondary.low, mut_at_k_close),
        mut_at_k_close,
        secondary.volume,
    )
    exog_at_k = build_market_exogenous_series(
        "eth",
        secondary_at_k,
        rv_horizons=(5, 15, 60),
        return_horizons=(5, 20),
        taker_buy_volume=tbv,
        num_trades=trades,
        order_flow_horizons=(5, 20),
        expected_interval_ns=interval,
    )
    aligned_at_k = align_exogenous_asof(np.array([cutoff_ts], dtype=np.int64), exog_at_k)
    aligned_base = align_exogenous_asof(np.array([cutoff_ts], dtype=np.int64), exog_orig)
    assert not np.array_equal(aligned_at_k, aligned_base)


def test_order_flow_zero_volume_clipping_and_validation() -> None:
    interval = 60_000_000_000
    base = _synthetic_market(20, seed=7, interval_ns=interval)

    # Zero-volume region (including a synthetic bar where taker_buy_volume > 0 despite volume == 0),
    # positive-volume clipping region (taker_buy_volume > volume), and exact +1 / 0 / -1 bars.
    volume = np.zeros(20, dtype=np.float64)
    tbv = np.zeros(20, dtype=np.float64)
    trades = np.zeros(20, dtype=np.float64)

    tbv[3] = 5.0  # volume[3] is still 0.0 -> taker_imbalance must remain exactly 0.0
    volume[8] = 10.0
    tbv[8] = 15.0  # > volume -> clipped to +1.0 for w=1
    volume[9] = 10.0
    tbv[9] = 10.0  # exact +1.0 for w=1
    volume[10] = 10.0
    tbv[10] = 5.0  # exact 0.0 for w=1
    volume[11] = 10.0
    tbv[11] = 0.0  # exact -1.0 for w=1
    trades[8:12] = [0.0, 3.0, 9.0, 15.0]

    market = MarketSeries(base.timestamp_ns, base.open, base.high, base.low, base.close, volume)
    exog = build_market_exogenous_series(
        "sol",
        market,
        rv_horizons=(),
        return_horizons=(),
        taker_buy_volume=tbv,
        num_trades=trades,
        order_flow_horizons=(1, 4),
        expected_interval_ns=interval,
    )

    assert np.isfinite(exog.values).all()
    assert exog.feature_names == (
        "sol_taker_imbalance_1",
        "sol_taker_imbalance_4",
        "sol_log_trades_1",
        "sol_log_trades_4",
    )
    # Bars t=1..7 have sum_vol == 0 -> imbalance == 0.0 and log_trades == 0.0.
    np.testing.assert_array_equal(exog.values[:7, :2], 0.0)
    np.testing.assert_array_equal(exog.values[:7, 2:], 0.0)
    # Exact single-bar values at t=8, 9, 10, 11 (row indices 7, 8, 9, 10):
    np.testing.assert_allclose(exog.values[7:11, 0], [1.0, 1.0, 0.0, -1.0], atol=1e-7)
    assert np.all((exog.values[:, :2] >= -1.0) & (exog.values[:, :2] <= 1.0))
    assert exog.values[10, 2] == pytest.approx(math.log1p(15.0), rel=1e-6)
    assert exog.values[10, 3] == pytest.approx(math.log1p((0.0 + 3.0 + 9.0 + 15.0) / 4.0), rel=1e-6)

    # Validation checks: negative inputs, non-finite inputs, wrong lengths, invalid configs.
    neg_tbv = tbv.copy()
    neg_tbv[0] = -1e-4
    with pytest.raises(ValueError, match="non-negative"):
        build_market_exogenous_series("sol", market, taker_buy_volume=neg_tbv)

    neg_trades = trades.copy()
    neg_trades[2] = -1.0
    with pytest.raises(ValueError, match="non-negative"):
        build_market_exogenous_series("sol", market, num_trades=neg_trades)

    nan_tbv = tbv.copy()
    nan_tbv[1] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        build_market_exogenous_series("sol", market, taker_buy_volume=nan_tbv)

    with pytest.raises(ValueError, match="length"):
        build_market_exogenous_series("sol", market, taker_buy_volume=tbv[:-1])

    with pytest.raises(ValueError, match="asset_name"):
        build_market_exogenous_series("---", market)

    with pytest.raises(ValueError, match="duplicates"):
        build_market_exogenous_series("sol", market, rv_horizons=(5, 5))

    with pytest.raises(ValueError, match="positive"):
        build_market_exogenous_series("sol", market, return_horizons=(0,))

    with pytest.raises(ValueError, match="at least one exogenous feature"):
        build_market_exogenous_series("sol", market, rv_horizons=(), return_horizons=())

    with pytest.raises(ValueError, match="order_flow_horizons"):
        build_market_exogenous_series("sol", market, taker_buy_volume=tbv, order_flow_horizons=())

    with pytest.raises(ValueError, match="max_staleness_ns"):
        ExogenousSeries(np.array([10, 20]), np.ones((2, 1)), ("a",), max_staleness_ns=-1)


def test_merge_and_cross_asset_end_to_end_prepare_data_and_latest_window() -> None:
    interval = 60_000_000_000
    # Primary BTC starts at t=0 (180 bars).
    btc = _synthetic_market(180, seed=101, start_ns=0, interval_ns=interval)
    # Secondary ETH starts 15 bars earlier than BTC, with taker buy volume + num_trades.
    eth = _synthetic_market(195, seed=202, start_ns=-15 * interval, interval_ns=interval)
    rng = np.random.default_rng(202)
    eth_tbv = eth.volume * rng.uniform(0.25, 0.75, size=eth.bars)
    eth_trades = rng.integers(20, 400, size=eth.bars).astype(np.float64)

    # Secondary SOL has staggered timestamps (+15s offset), starts 10 bars AFTER BTC t=0,
    # and stops early before the end of BTC so staleness triggers on late BTC bars.
    sol_raw = _synthetic_market(
        120, seed=303, start_ns=10 * interval + 15_000_000_000, interval_ns=interval
    )

    staleness = 90_000_000_000  # 1.5 minutes
    eth_exog = build_market_exogenous_series(
        "eth",
        eth,
        rv_horizons=(15, 60),
        return_horizons=(15,),
        taker_buy_volume=eth_tbv,
        num_trades=eth_trades,
        order_flow_horizons=(15,),
        expected_interval_ns=interval,
        max_staleness_ns=staleness,
    )
    sol_exog = build_market_exogenous_series(
        "sol",
        sol_raw,
        rv_horizons=(15, 60),
        return_horizons=(15,),
        expected_interval_ns=interval,
        max_staleness_ns=staleness,
    )
    merged = merge_exogenous_series(btc.timestamp_ns, [eth_exog, sol_exog])

    cross = build_cross_asset_exogenous(
        btc.timestamp_ns,
        {"eth": eth, "sol": sol_raw},
        rv_horizons=(15, 60),
        return_horizons=(15,),
        order_flow={"eth": {"taker_buy_volume": eth_tbv, "num_trades": eth_trades}},
        order_flow_horizons=(15,),
        expected_interval_ns=interval,
        max_staleness_ns=staleness,
    )
    assert cross.feature_names == merged.feature_names
    assert cross.feature_names == (
        "eth_log_rv_15",
        "eth_log_rv_60",
        "eth_log_ret_15",
        "eth_taker_imbalance_15",
        "eth_log_trades_15",
        "sol_log_rv_15",
        "sol_log_rv_60",
        "sol_log_ret_15",
    )
    np.testing.assert_array_equal(cross.values, merged.values)
    assert np.isfinite(cross.values).all()

    # Before SOL begins (BTC bars 0..11 since SOL first emitted exog row is at 11*interval + 15s),
    # SOL columns are 0.0; after SOL ends + staleness, SOL columns are 0.0 again.
    np.testing.assert_array_equal(cross.values[:12, 5:], 0.0)
    sol_last_ts = int(sol_exog.timestamp_ns[-1])
    stale_sol_mask = btc.timestamp_ns > sol_last_ts + staleness
    assert np.any(stale_sol_mask)
    np.testing.assert_array_equal(cross.values[stale_sol_mask, 5:], 0.0)
    # In the middle where SOL is active, SOL columns match strict backward as-of join.
    active_idx = 50
    expected_sol_active = align_exogenous_asof(
        btc.timestamp_ns[active_idx : active_idx + 1],
        sol_exog,
        max_staleness_ns=staleness,
    )[0]
    np.testing.assert_array_equal(cross.values[active_idx, 5:], expected_sol_active)

    # End-to-end with prepare_data and latest_window.
    cfg = RunConfig(
        window_size=8,
        horizon=4,
        target_mode="log_realized_volatility",
        rv_horizons=(5, 15),
    )
    prepared = prepare_data(btc, cfg, exogenous=cross)
    expected_exog_cols = len(cross.feature_names)
    expected_static_width = len(cfg.rv_horizons) + expected_exog_cols
    assert prepared.train.static_inputs is not None
    assert prepared.validation.static_inputs is not None
    assert prepared.test.static_inputs is not None
    assert prepared.train.static_inputs.shape == (len(prepared.train), expected_static_width)
    assert prepared.validation.static_inputs.shape == (
        len(prepared.validation),
        expected_static_width,
    )
    assert prepared.test.static_inputs.shape == (len(prepared.test), expected_static_width)
    assert np.isfinite(prepared.train.static_inputs).all()
    assert np.isfinite(prepared.validation.static_inputs).all()
    assert np.isfinite(prepared.test.static_inputs).all()

    np.testing.assert_array_equal(
        prepared.train.static_inputs[:, len(cfg.rv_horizons) :],
        cross.values[prepared.train.end_bar],
    )

    lw = latest_window(btc, cfg, prepared.expected_interval_ns, exogenous=cross)
    assert lw.static_inputs.shape == (expected_static_width,)
    assert np.isfinite(lw.static_inputs).all()
    np.testing.assert_array_equal(lw.static_inputs[len(cfg.rv_horizons) :], cross.values[-1])

    # Duplicate feature names and unknown order_flow keys are rejected.
    with pytest.raises(ValueError, match="duplicate exogenous feature name"):
        merge_exogenous_series(btc.timestamp_ns, [eth_exog, eth_exog])
    with pytest.raises(ValueError, match="unknown secondary assets"):
        build_cross_asset_exogenous(
            btc.timestamp_ns,
            {"eth": eth},
            order_flow={"missing": {"num_trades": eth_trades}},
        )
    with pytest.raises(ValueError, match="unsupported fields"):
        build_cross_asset_exogenous(
            btc.timestamp_ns,
            {"eth": eth},
            order_flow={"eth": {"bad_field": eth_trades}},
        )
