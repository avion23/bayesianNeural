"""Eternal law: strict bar-level causality across features, splits, and predictions."""

from __future__ import annotations

import numpy as np
import torch

from bayesian_neural.core import BayesianReturnModel, RunConfig
from bayesian_neural.market import (
    MarketSeries,
    compute_features,
    horizon_return_targets,
    latest_window,
    multiscale_volatility_features,
    prepare_data,
    realized_vol_targets,
)


def _synthetic_market(bars: int = 320, seed: int = 42) -> MarketSeries:
    rng = np.random.default_rng(seed)
    returns = rng.normal(0.0, 0.005, size=bars)
    close = 100.0 * np.exp(np.cumsum(returns))
    open_ = np.concatenate(([close[0]], close[:-1]))
    high = np.maximum(open_, close) * (1.0 + np.abs(rng.normal(0.0, 0.002, size=bars)))
    low = np.minimum(open_, close) * (1.0 - np.abs(rng.normal(0.0, 0.002, size=bars)))
    volume = rng.lognormal(mean=5.0, sigma=0.4, size=bars)
    ts = np.arange(bars, dtype=np.int64) * 60_000_000_000
    return MarketSeries(ts, open_, high, low, close, volume)


def _mutate_after(market: MarketSeries, anchor_t: int) -> MarketSeries:
    """Aggressively mutate OHLCV for bars t+1..end while preserving OHLC validity."""
    sl = slice(anchor_t + 1, None)
    open_ = market.open.copy()
    high = market.high.copy()
    low = market.low.copy()
    close = market.close.copy()
    volume = market.volume.copy()

    open_[sl] = open_[sl] * 1.9 + 5.0
    close[sl] = close[sl] * 0.45 + 2.0
    high[sl] = np.maximum(open_[sl], close[sl]) * 1.4
    low[sl] = np.minimum(open_[sl], close[sl]) * 0.6
    volume[sl] = volume[sl] * 25.0 + 100.0
    return MarketSeries(market.timestamp_ns, open_, high, low, close, volume)


def _slice_prefix(market: MarketSeries, end_inclusive: int) -> MarketSeries:
    sl = slice(0, end_inclusive + 1)
    return MarketSeries(
        market.timestamp_ns[sl],
        market.open[sl],
        market.high[sl],
        market.low[sl],
        market.close[sl],
        market.volume[sl],
    )


def test_dynamic_and_multiscale_features_bitwise_causal() -> None:
    """Mutating bars t+1..end leaves dynamic, multiscale static, and latest_window bitwise identical."""
    market = _synthetic_market(320, seed=7)
    anchor_t = 180
    mutated = _mutate_after(market, anchor_t)

    # compute_features[k] uses bars k and k+1, so rows 0..anchor_t-1 only touch bars <= anchor_t.
    feat_orig = compute_features(market)
    feat_mut = compute_features(mutated)
    assert np.array_equal(feat_orig[:anchor_t], feat_mut[:anchor_t])

    anchors = np.arange(40, anchor_t + 1, dtype=np.int64)
    static_orig = multiscale_volatility_features(
        market,
        rv_horizons=(5, 15, 60),
        gk_horizons=(5, 20),
        semivariance_horizons=(5, 20),
        anchors=anchors,
        interval_ns=60_000_000_000,
    )
    static_mut = multiscale_volatility_features(
        mutated,
        rv_horizons=(5, 15, 60),
        gk_horizons=(5, 20),
        semivariance_horizons=(5, 20),
        anchors=anchors,
        interval_ns=60_000_000_000,
    )
    assert np.array_equal(static_orig, static_mut)

    cfg = RunConfig(
        window_size=12,
        horizon=8,
        rv_horizons=(5, 15, 60),
        gk_horizons=(5, 20),
        semivariance_horizons=(5, 20),
    )
    lw_orig = latest_window(_slice_prefix(market, anchor_t), cfg, 60_000_000_000)
    lw_mut = latest_window(_slice_prefix(mutated, anchor_t), cfg, 60_000_000_000)
    assert np.array_equal(lw_orig.inputs, lw_mut.inputs)
    assert np.array_equal(lw_orig.static_inputs, lw_mut.static_inputs)

    # Negative control: mutating bar t itself DOES alter dynamic and static features at anchor t.
    altered_at_t = _mutate_after(market, anchor_t - 1)
    assert not np.array_equal(compute_features(altered_at_t)[:anchor_t], feat_orig[:anchor_t])
    static_at_t = multiscale_volatility_features(
        altered_at_t,
        rv_horizons=(5, 15, 60),
        gk_horizons=(5, 20),
        semivariance_horizons=(5, 20),
        anchors=np.array([anchor_t], dtype=np.int64),
        interval_ns=60_000_000_000,
    )
    assert not np.array_equal(static_at_t[0], static_orig[-1])


def test_prepared_splits_and_model_predictions_bitwise_causal() -> None:
    """Mutating future bars t+1..end leaves normalizer, splits up to t, and model outputs bitwise identical."""
    market = _synthetic_market(320, seed=19)
    cfg = RunConfig(
        window_size=10,
        horizon=6,
        target_mode="log_realized_volatility",
        rv_horizons=(5, 15),
        gk_horizons=(5,),
        semivariance_horizons=(15,),
        train_fraction=0.50,
        validation_fraction=0.25,
        hidden_sizes=(16, 8),
    )
    prep_orig = prepare_data(market, cfg)
    anchor_t = int(prep_orig.validation.end_bar[0])
    mutated = _mutate_after(market, anchor_t)
    prep_mut = prepare_data(mutated, cfg)

    # Train split and normalizer lie strictly before anchor_t.
    assert np.array_equal(prep_orig.train.inputs, prep_mut.train.inputs)
    assert np.array_equal(prep_orig.train.static_inputs, prep_mut.train.static_inputs)
    assert np.array_equal(prep_orig.train.targets, prep_mut.train.targets)
    assert np.array_equal(prep_orig.normalizer.feature_center, prep_mut.normalizer.feature_center)
    assert np.array_equal(prep_orig.normalizer.feature_scale, prep_mut.normalizer.feature_scale)
    assert np.array_equal(prep_orig.normalizer.static_center, prep_mut.normalizer.static_center)
    assert np.array_equal(prep_orig.normalizer.static_scale, prep_mut.normalizer.static_scale)
    assert prep_orig.normalizer.target_center == prep_mut.normalizer.target_center
    assert prep_orig.normalizer.target_scale == prep_mut.normalizer.target_scale

    # Validation example anchored at anchor_t has bitwise-identical dynamic and static features.
    assert np.array_equal(prep_orig.validation.inputs[0], prep_mut.validation.inputs[0])
    assert prep_orig.validation.static_inputs is not None
    assert prep_mut.validation.static_inputs is not None
    assert np.array_equal(
        prep_orig.validation.static_inputs[0], prep_mut.validation.static_inputs[0]
    )

    torch.manual_seed(101)
    model = BayesianReturnModel(
        window_size=cfg.window_size,
        num_features=cfg.resolved_dynamic_features,
        num_static_features=cfg.resolved_static_features,
        hidden_sizes=cfg.hidden_sizes,
    )
    assert prep_orig.train.static_inputs is not None
    model.fit_summary_whitening(
        torch.from_numpy(prep_orig.normalizer.normalize_inputs(prep_orig.train.inputs)),
        torch.from_numpy(prep_orig.normalizer.normalize_static(prep_orig.train.static_inputs)),
    )

    win_a = torch.from_numpy(
        prep_orig.normalizer.normalize_inputs(prep_orig.validation.inputs[0:1])
    )
    static_a = torch.from_numpy(
        prep_orig.normalizer.normalize_static(prep_orig.validation.static_inputs[0:1])
    )
    win_b = torch.from_numpy(prep_mut.normalizer.normalize_inputs(prep_mut.validation.inputs[0:1]))
    static_b = torch.from_numpy(
        prep_mut.normalizer.normalize_static(prep_mut.validation.static_inputs[0:1])
    )

    out_a = model.predict(win_a, static_a)
    out_b = model.predict(win_b, static_b)
    assert torch.equal(out_a.mean, out_b.mean)
    assert torch.equal(out_a.aleatoric_variance, out_b.aleatoric_variance)
    assert torch.equal(out_a.epistemic_variance, out_b.epistemic_variance)
    assert torch.equal(out_a.total_variance, out_b.total_variance)

    # Targets at anchor_t depend on t..t+horizon and not t+horizon+1..end.
    horizon_mut = _mutate_after(market, anchor_t + cfg.horizon)
    assert np.array_equal(
        realized_vol_targets(market.close, horizon=cfg.horizon)[: anchor_t + 1],
        realized_vol_targets(horizon_mut.close, horizon=cfg.horizon)[: anchor_t + 1],
    )
    assert np.array_equal(
        horizon_return_targets(market.close, horizon=cfg.horizon)[: anchor_t + 1],
        horizon_return_targets(horizon_mut.close, horizon=cfg.horizon)[: anchor_t + 1],
    )

    # Negative control: mutating bar anchor_t changes model predictions at anchor_t.
    lw_orig = latest_window(_slice_prefix(market, anchor_t), cfg, prep_orig.expected_interval_ns)
    lw_t_mut = latest_window(
        _slice_prefix(_mutate_after(market, anchor_t - 1), anchor_t),
        cfg,
        prep_orig.expected_interval_ns,
    )
    out_orig_lw = model.predict(
        torch.from_numpy(prep_orig.normalizer.normalize_inputs(lw_orig.inputs)).unsqueeze(0),
        torch.from_numpy(prep_orig.normalizer.normalize_static(lw_orig.static_inputs)).unsqueeze(0),
    )
    out_mut_lw = model.predict(
        torch.from_numpy(prep_orig.normalizer.normalize_inputs(lw_t_mut.inputs)).unsqueeze(0),
        torch.from_numpy(prep_orig.normalizer.normalize_static(lw_t_mut.static_inputs)).unsqueeze(
            0
        ),
    )
    assert not torch.equal(out_orig_lw.mean, out_mut_lw.mean)


def test_harq_bv_static_features_and_prepared_splits_bitwise_causal() -> None:
    """Mutating future bars > t leaves bv_horizons/harq_horizons static inputs bitwise identical."""
    market = _synthetic_market(360, seed=29)
    ts = market.timestamp_ns.copy()
    ts[90:] += 180_000_000_000
    gapped = MarketSeries(ts, market.open, market.high, market.low, market.close, market.volume)

    cfg = RunConfig(
        window_size=10,
        horizon=6,
        target_mode="log_realized_volatility",
        rv_horizons=(5, 15),
        gk_horizons=(5,),
        semivariance_horizons=(15,),
        bv_horizons=(5, 15, 45),
        harq_horizons=(5, 15),
        train_fraction=0.50,
        validation_fraction=0.25,
        hidden_sizes=(16, 8),
    )
    prep_orig = prepare_data(gapped, cfg)
    anchor_t = int(prep_orig.validation.end_bar[0])
    mutated = _mutate_after(gapped, anchor_t)
    prep_mut = prepare_data(mutated, cfg)

    assert prep_orig.train.static_inputs is not None and prep_mut.train.static_inputs is not None
    assert prep_orig.validation.static_inputs is not None
    assert prep_mut.validation.static_inputs is not None
    assert np.array_equal(prep_orig.train.static_inputs, prep_mut.train.static_inputs)
    assert np.array_equal(prep_orig.normalizer.static_center, prep_mut.normalizer.static_center)
    assert np.array_equal(prep_orig.normalizer.static_scale, prep_mut.normalizer.static_scale)
    assert np.array_equal(
        prep_orig.validation.static_inputs[0], prep_mut.validation.static_inputs[0]
    )

    anchors = np.arange(30, anchor_t + 1, dtype=np.int64)
    ms_orig = multiscale_volatility_features(
        gapped,
        rv_horizons=cfg.rv_horizons,
        gk_horizons=cfg.gk_horizons,
        semivariance_horizons=cfg.semivariance_horizons,
        bv_horizons=cfg.bv_horizons,
        harq_horizons=cfg.harq_horizons,
        anchors=anchors,
        interval_ns=prep_orig.expected_interval_ns,
    )
    ms_mut = multiscale_volatility_features(
        mutated,
        rv_horizons=cfg.rv_horizons,
        gk_horizons=cfg.gk_horizons,
        semivariance_horizons=cfg.semivariance_horizons,
        bv_horizons=cfg.bv_horizons,
        harq_horizons=cfg.harq_horizons,
        anchors=anchors,
        interval_ns=prep_orig.expected_interval_ns,
    )
    assert np.array_equal(ms_orig, ms_mut)

    lw_orig = latest_window(_slice_prefix(gapped, anchor_t), cfg, prep_orig.expected_interval_ns)
    lw_mut = latest_window(_slice_prefix(mutated, anchor_t), cfg, prep_orig.expected_interval_ns)
    assert np.array_equal(lw_orig.static_inputs, lw_mut.static_inputs)

    # Negative control: mutating bar anchor_t itself alters bv_horizons/harq_horizons static inputs.
    altered_at_t = _mutate_after(gapped, anchor_t - 1)
    lw_altered = latest_window(
        _slice_prefix(altered_at_t, anchor_t), cfg, prep_orig.expected_interval_ns
    )
    assert not np.array_equal(lw_orig.static_inputs, lw_altered.static_inputs)
