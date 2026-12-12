"""Data pipeline causality, purged chronological splits, targets, multiscale features, and OLS baselines."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from bayesian_neural.core import (
    FEATURE_NAMES,
    DataConfig,
    InitMethod,
    ModelConfig,
    RunConfig,
    TrainConfig,
    override_config,
)
from bayesian_neural.market import (
    RV_VARIANCE_FLOOR,
    ExogenousSeries,
    HarRvOls,
    InferenceWindow,
    MarketSeries,
    align_exogenous_asof,
    compute_features,
    fit_har_rv,
    fit_rv_ols,
    harq_bv_jump_feature_names,
    harq_bv_jump_features,
    horizon_return_targets,
    latest_window,
    multi_scale_log_rv_features,
    multiscale_volatility_features,
    prepare_data,
    read_parquet,
    realized_vol_targets,
    static_feature_names_for_config,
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
    assert len(FEATURE_NAMES) == 6
    np.testing.assert_allclose(compute_features(market)[:199], compute_features(mutated)[:199])
    anchors = np.arange(50, 199)
    np.testing.assert_allclose(
        multi_scale_log_rv_features(market.close, horizons_bars=(5, 20, 45), anchors=anchors),
        multi_scale_log_rv_features(mutated.close, horizons_bars=(5, 20, 45), anchors=anchors),
    )
    ms = multiscale_volatility_features(
        market,
        rv_horizons=(5, 20),
        gk_horizons=(5,),
        semivariance_horizons=(5,),
        anchors=anchors,
        interval_ns=60_000_000_000,
    )
    assert ms.dtype == np.float64 and ms.shape == (len(anchors), 4)


def test_purged_splits_gap_rejection_and_train_only_normalizer():
    market = _synthetic_market(600, seed=2)
    # Inject a timestamp gap in the middle of train.
    ts = market.timestamp_ns.copy()
    ts[150:] += 600_000_000_000
    gapped = MarketSeries(ts, market.open, market.high, market.low, market.close, market.volume)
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
    assert data.train.inputs.shape[1:] == (8, 6)
    assert data.train.static_inputs is not None
    assert data.train.static_inputs.shape == (len(data.train), 6)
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
    np.testing.assert_array_equal(data.normalizer.feature_center, data2.normalizer.feature_center)
    np.testing.assert_array_equal(data.normalizer.static_center, data2.normalizer.static_center)
    assert data.normalizer.target_scale == data2.normalizer.target_scale

    win = latest_window(market, cfg, data.expected_interval_ns)
    assert isinstance(win, InferenceWindow)
    assert win.inputs.shape == (8, 6)
    assert win.static_inputs.shape == (6,)


def test_data_bug_fixes_interval_from_train_gap_start_and_assume_ns():
    # (a) Interval inferred from train_boundary only, not validation/test:
    # Train (bars 0..99) is 60s; majority of overall transitions (bars 130..259 and
    # 290..359) are 120s so whole-series median would be 120s, while contiguous 60s
    # islands in validation (100..129) and test (260..289) still produce examples.
    market = _synthetic_market(360, seed=8)
    ts = np.empty(360, dtype=np.int64)
    ts[0] = 0
    for idx in range(1, 360):
        step_ns = 60_000_000_000 if (idx <= 129 or 260 <= idx <= 289) else 120_000_000_000
        ts[idx] = ts[idx - 1] + step_ns
    cfg = RunConfig(window_size=6, horizon=4, train_fraction=0.28, validation_fraction=0.42)
    m_bad_val = MarketSeries(ts, market.open, market.high, market.low, market.close, market.volume)
    prepared = prepare_data(m_bad_val, cfg)
    assert prepared.expected_interval_ns == 60_000_000_000

    # (b) Gap on transition immediately feeding start_bar (start_bar - 1 -> start_bar) is rejected.
    market_gap = _synthetic_market(200, seed=11)
    ts_gap = market_gap.timestamp_ns.copy()
    ts_gap[20:] += 120_000_000_000  # gap at 19 -> 20
    prep_gap = prepare_data(
        MarketSeries(
            ts_gap,
            market_gap.open,
            market_gap.high,
            market_gap.low,
            market_gap.close,
            market_gap.volume,
        ),
        RunConfig(window_size=6, horizon=4),
    )
    assert 20 not in prep_gap.train.start_bar

    # (c) timestamp_ns preserves small integer nanoseconds without rescaling.
    small_ns = np.arange(100, dtype=np.int64) * 1_000_000
    m_small = MarketSeries.from_mapping(
        {
            "timestamp_ns": small_ns,
            "open": market.open[:100],
            "high": market.high[:100],
            "low": market.low[:100],
            "close": market.close[:100],
            "volume": market.volume[:100],
        }
    )
    np.testing.assert_array_equal(m_small.timestamp_ns, small_ns)


def test_targets_and_ols_baselines():
    flat = np.full(40, 100.0)
    targets = realized_vol_targets(flat, horizon=5)
    np.testing.assert_allclose(targets, np.log(RV_VARIANCE_FLOOR))

    market = _synthetic_market(600, seed=5)
    hr = horizon_return_targets(market.close, horizon=5)
    np.testing.assert_allclose(hr, np.log(market.close[5:] / market.close[:-5]), rtol=1e-6)

    anchors = np.arange(100, 500, 5)
    horizons = (5, 20, 60)
    feats = multi_scale_log_rv_features(market.close, horizons_bars=horizons, anchors=anchors)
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


def test_partition_normalizer_and_parallel_pipeline_parity(monkeypatch: pytest.MonkeyPatch):
    from bayesian_neural.market import data as mdata

    for n in range(1, 20):
        vec = np.linspace(-2.5, 4.5, n, dtype=np.float32)
        q25, med, q75 = np.quantile(vec, (0.25, 0.50, 0.75))
        expected_scale = max(
            float(q75 - q25) / 1.3489795003921634, float(np.std(vec, dtype=np.float64)), 1e-6
        )
        got_med, got_scale = mdata._fit_column_stats(vec)
        assert got_med == pytest.approx(float(med), abs=1e-6)
        assert got_scale == pytest.approx(expected_scale, abs=1e-6)

    market = _synthetic_market(600, seed=17)
    cfg = RunConfig(
        window_size=12,
        horizon=5,
        target_mode="log_realized_volatility",
        rv_horizons=(5, 20),
        gk_horizons=(5, 20),
        semivariance_horizons=(5,),
    )
    seq_data = prepare_data(market, cfg)
    seq_norm_in = seq_data.normalizer.normalize_inputs(seq_data.train.inputs)
    seq_norm_st = seq_data.normalizer.normalize_static(seq_data.train.static_inputs)

    monkeypatch.setattr(mdata, "_PARALLEL_BARS_THRESHOLD", 100)
    monkeypatch.setattr(mdata, "_PARALLEL_ELEMS_THRESHOLD", 100)
    par_data = prepare_data(market, cfg)
    par_norm_in = par_data.normalizer.normalize_inputs(par_data.train.inputs)
    par_norm_st = par_data.normalizer.normalize_static(par_data.train.static_inputs)

    np.testing.assert_array_equal(seq_data.train.inputs, par_data.train.inputs)
    np.testing.assert_array_equal(seq_data.train.static_inputs, par_data.train.static_inputs)
    np.testing.assert_array_equal(seq_data.train.targets, par_data.train.targets)
    np.testing.assert_array_equal(
        seq_data.normalizer.feature_center, par_data.normalizer.feature_center
    )
    np.testing.assert_array_equal(
        seq_data.normalizer.feature_scale, par_data.normalizer.feature_scale
    )
    np.testing.assert_allclose(seq_norm_in, par_norm_in, rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(seq_norm_st, par_norm_st, rtol=1e-6, atol=1e-7)


def test_harq_bv_config_schema_roundtrip_and_static_propagation() -> None:
    assert InitMethod is not None
    cfg = RunConfig(
        window_size=12,
        horizon=6,
        rv_horizons=(5, 15),
        gk_horizons=(5,),
        semivariance_horizons=(15,),
        bv_horizons=(5, 15, 60),
        harq_horizons=(5, 15),
        init_method="wsp2",
        wsp2_use_swim=False,
    )
    expected_static = 2 + 1 + 1 + 3 * 3 + 2 * 2
    assert cfg.resolved_static_features == expected_static
    assert isinstance(cfg.data_config, DataConfig)
    assert cfg.data_config.bv_horizons == (5, 15, 60)
    assert cfg.data_config.harq_horizons == (5, 15)
    assert cfg.data_config.resolved_static_features == expected_static
    assert isinstance(cfg.model_config, ModelConfig)
    assert cfg.model_config.static_features == expected_static
    assert isinstance(cfg.train_config, TrainConfig)
    assert cfg.train_config.init_method == "wsp2"
    assert cfg.train_config.wsp2_use_swim is False

    expected_names = [
        "log_rv_5",
        "log_rv_15",
        "log_gk_5",
        "log_semivar_15",
        *harq_bv_jump_feature_names((5, 15, 60), harq_horizons=(5, 15), include_log_rv=False),
    ]
    names = static_feature_names_for_config(cfg)
    assert names == expected_names
    assert len(names) == cfg.resolved_static_features

    payload = cfg.to_dict()
    assert payload["bv_horizons"] == [5, 15, 60]
    assert payload["harq_horizons"] == [5, 15]
    assert payload["init_method"] == "wsp2"
    assert payload["wsp2_use_swim"] is False

    roundtrip = RunConfig.from_dict(payload)
    assert roundtrip == cfg

    updated = override_config(
        cfg,
        bv_horizons=(10, 30),
        harq_horizons=(10,),
        init_method="random",
        wsp2_use_swim=True,
    )
    assert updated.bv_horizons == (10, 30)
    assert updated.harq_horizons == (10,)
    assert updated.init_method == "random"
    assert updated.wsp2_use_swim is True
    assert updated.resolved_static_features == 2 + 1 + 1 + 3 * 2 + 2 * 1
    assert updated.model_config.static_features == updated.resolved_static_features

    with pytest.raises(ValueError, match="bv_horizons"):
        RunConfig(bv_horizons=(0, 5))
    with pytest.raises(ValueError, match="bv_horizons"):
        RunConfig(bv_horizons=(5, 5))
    with pytest.raises(ValueError, match="harq_horizons"):
        RunConfig(harq_horizons=(-1,))
    with pytest.raises(ValueError, match="harq_horizons"):
        RunConfig(harq_horizons=(10, 10))
    with pytest.raises(ValueError, match="init_method"):
        RunConfig(init_method="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="wsp2_use_swim"):
        RunConfig(wsp2_use_swim=1)  # type: ignore[arg-type]


def test_harq_bv_prepare_data_latest_window_and_parallel_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from bayesian_neural.market import data as mdata

    market = _synthetic_market(640, seed=23)
    ts = market.timestamp_ns.copy()
    ts[200:] += 180_000_000_000  # gap in train to exercise dt_bars scaling
    gapped = MarketSeries(ts, market.open, market.high, market.low, market.close, market.volume)

    # Deliberately make bv_horizons/harq_horizons larger than window_size to test latest_window lookback.
    cfg = RunConfig(
        window_size=6,
        horizon=5,
        target_mode="log_realized_volatility",
        rv_horizons=(5, 15),
        gk_horizons=(5,),
        semivariance_horizons=(15,),
        bv_horizons=(5, 15, 40),
        harq_horizons=(5, 40),
    )
    prepared = prepare_data(gapped, cfg)
    assert prepared.train.static_inputs is not None
    assert prepared.train.static_inputs.shape[1] == cfg.resolved_static_features

    # Exact parity against standalone baseline harq_bv_jump_features on train anchors.
    ms_part = multiscale_volatility_features(
        gapped,
        rv_horizons=cfg.rv_horizons,
        gk_horizons=cfg.gk_horizons,
        semivariance_horizons=cfg.semivariance_horizons,
        anchors=prepared.train.end_bar,
        interval_ns=prepared.expected_interval_ns,
    )
    harq_part = harq_bv_jump_features(
        gapped,
        horizons=cfg.bv_horizons,
        anchors=prepared.train.end_bar,
        interval_ns=prepared.expected_interval_ns,
        harq_horizons=cfg.harq_horizons,
        include_log_rv=False,
    )
    expected_train_static = np.hstack((ms_part, harq_part)).astype(np.float32)
    np.testing.assert_array_equal(prepared.train.static_inputs, expected_train_static)

    # latest_window tail trimming must match full-series computation at anchor = bars - 1.
    lw = latest_window(gapped, cfg, prepared.expected_interval_ns)
    expected_last_static = multiscale_volatility_features(
        gapped,
        rv_horizons=cfg.rv_horizons,
        gk_horizons=cfg.gk_horizons,
        semivariance_horizons=cfg.semivariance_horizons,
        bv_horizons=cfg.bv_horizons,
        harq_horizons=cfg.harq_horizons,
        anchors=np.array([gapped.bars - 1], dtype=np.int64),
        interval_ns=prepared.expected_interval_ns,
    )[0].astype(np.float32)
    np.testing.assert_array_equal(lw.static_inputs, expected_last_static)

    # Sequential vs parallel execution parity with bv_horizons and harq_horizons enabled.
    monkeypatch.setattr(mdata, "_PARALLEL_BARS_THRESHOLD", 100)
    monkeypatch.setattr(mdata, "_PARALLEL_ELEMS_THRESHOLD", 100)
    par_prepared = prepare_data(gapped, cfg)
    np.testing.assert_array_equal(prepared.train.static_inputs, par_prepared.train.static_inputs)
    np.testing.assert_array_equal(
        prepared.validation.static_inputs, par_prepared.validation.static_inputs
    )
    np.testing.assert_array_equal(prepared.test.static_inputs, par_prepared.test.static_inputs)


def test_read_parquet_lazy_filter_and_projection(tmp_path: Path) -> None:
    pl = pytest.importorskip("polars")
    market = _synthetic_market(40, seed=12)
    other = _synthetic_market(40, seed=99)

    # Shuffle rows, mix two symbols/exchanges, and add an unrelated column containing nulls.
    ts_all = np.concatenate((market.timestamp_ns, other.timestamp_ns))
    open_all = np.concatenate((market.open, other.open))
    high_all = np.concatenate((market.high, other.high))
    low_all = np.concatenate((market.low, other.low))
    close_all = np.concatenate((market.close, other.close))
    vol_all = np.concatenate((market.volume, other.volume))
    exchange_all = ["binance"] * 40 + ["coinbase"] * 40
    symbol_all = ["BTCUSDT"] * 40 + ["ETHUSD"] * 40
    timeframe_all = ["1m"] * 80
    unrelated_all = [None if i % 2 == 0 else f"extra_{i}" for i in range(80)]

    perm = np.random.default_rng(7).permutation(80)
    parquet_path = tmp_path / "bars.parquet"
    df = pl.DataFrame(
        {
            "timestamp_ns": ts_all[perm],
            "open": open_all[perm],
            "high": high_all[perm],
            "low": low_all[perm],
            "close": close_all[perm],
            "volume": vol_all[perm],
            "exchange": [exchange_all[i] for i in perm],
            "symbol": [symbol_all[i] for i in perm],
            "timeframe": [timeframe_all[i] for i in perm],
            "unrelated_notes": [unrelated_all[i] for i in perm],
        }
    )
    df.write_parquet(parquet_path)

    loaded = read_parquet(parquet_path, exchange="binance", symbol="BTCUSDT")
    np.testing.assert_array_equal(loaded.timestamp_ns, market.timestamp_ns)
    np.testing.assert_allclose(loaded.close, market.close)

    with pytest.raises(ValueError, match="multiple"):
        read_parquet(parquet_path)
    with pytest.raises(ValueError, match="no rows"):
        read_parquet(parquet_path, exchange="kraken", symbol="BTCUSDT")
    with pytest.raises(ValueError, match="exchange filter requested"):
        no_ex_path = tmp_path / "no_ex.parquet"
        df.drop("exchange").filter(pl.col("symbol") == "BTCUSDT").write_parquet(no_ex_path)
        read_parquet(no_ex_path, exchange="binance")
    with pytest.raises(ValueError, match="missing OHLCV"):
        bad_path = tmp_path / "missing_vol.parquet"
        df.drop("volume").write_parquet(bad_path)
        read_parquet(bad_path, exchange="binance", symbol="BTCUSDT")


def test_exogenous_series_validation_staleness_and_prepare_data() -> None:
    with pytest.raises(ValueError, match="empty"):
        ExogenousSeries(np.empty(0, dtype=np.int64), np.empty((0, 1)), ("a",))
    with pytest.raises(ValueError, match="strictly increasing"):
        ExogenousSeries(np.array([10, 10]), np.ones((2, 1)), ("a",))
    with pytest.raises(ValueError, match="strictly increasing"):
        ExogenousSeries(np.array([20, 10]), np.ones((2, 1)), ("a",))
    with pytest.raises(ValueError, match="non-finite"):
        ExogenousSeries(np.array([10, 20]), np.array([[1.0], [np.nan]]), ("a",))
    with pytest.raises(ValueError, match="unique"):
        ExogenousSeries(np.array([10, 20]), np.ones((2, 2)), ("dup", "dup"))
    with pytest.raises(ValueError, match="non-empty strings"):
        ExogenousSeries(np.array([10]), np.ones((1, 1)), ("  ",))

    exog = ExogenousSeries(
        timestamp_ns=np.array([100, 200, 500], dtype=np.int64),
        values=np.array([[1.0, 10.0], [2.0, 20.0], [5.0, 50.0]], dtype=np.float64),
        feature_names=("alpha", "beta"),
    )
    assert exog.timestamp_ns.dtype == np.int64 and exog.timestamp_ns.flags.c_contiguous
    assert exog.values.dtype == np.float32 and exog.values.flags.c_contiguous

    query_ts = np.array([50, 100, 150, 200, 250, 251, 500, 600], dtype=np.int64)
    aligned = align_exogenous_asof(
        query_ts,
        exog,
        max_staleness_ns=50,
        fill_value=-1.0,
    )
    assert aligned.dtype == np.float32 and aligned.flags.c_contiguous
    expected = np.array(
        [
            [-1.0, -1.0],  # 50 < 100 -> missing
            [1.0, 10.0],  # 100 == 100 -> age 0 <= 50
            [1.0, 10.0],  # 150 -> 100, age 50 <= 50
            [2.0, 20.0],  # 200 == 200 -> age 0 <= 50
            [2.0, 20.0],  # 250 -> 200, age 50 <= 50
            [-1.0, -1.0],  # 251 -> 200, age 51 > 50 -> stale
            [5.0, 50.0],  # 500 == 500 -> age 0 <= 50
            [-1.0, -1.0],  # 600 -> 500, age 100 > 50 -> stale
        ],
        dtype=np.float32,
    )
    np.testing.assert_array_equal(aligned, expected)

    # Integration with prepare_data and latest_window (both with and without multiscale static features).
    market = _synthetic_market(240, seed=19)
    exog_ts = market.timestamp_ns[::3]
    exog_vals = np.column_stack(
        (
            np.linspace(-1.0, 1.0, len(exog_ts), dtype=np.float32),
            np.sin(np.arange(len(exog_ts), dtype=np.float32)),
        )
    )
    exog_series = ExogenousSeries(exog_ts, exog_vals, ("signal_a", "signal_b"))

    cfg_no_ms = RunConfig(window_size=8, horizon=4)
    prep_no_ms = prepare_data(market, cfg_no_ms, exogenous=exog_series)
    assert prep_no_ms.train.static_inputs is not None
    assert prep_no_ms.train.static_inputs.shape == (len(prep_no_ms.train), 2)
    assert prep_no_ms.train.static_inputs.dtype == np.float32
    expected_tr = align_exogenous_asof(market.timestamp_ns[prep_no_ms.train.end_bar], exog_series)
    np.testing.assert_array_equal(prep_no_ms.train.static_inputs, expected_tr)

    lw_no_ms = latest_window(
        market, cfg_no_ms, prep_no_ms.expected_interval_ns, exogenous=exog_series
    )
    np.testing.assert_array_equal(
        lw_no_ms.static_inputs,
        align_exogenous_asof(market.timestamp_ns[-1:], exog_series)[0],
    )

    cfg_ms = RunConfig(window_size=8, horizon=4, rv_horizons=(5, 15))
    prep_ms = prepare_data(
        market,
        cfg_ms,
        exogenous=exog_series,
        exogenous_max_staleness_ns=120_000_000_000,
    )
    assert prep_ms.train.static_inputs is not None
    assert prep_ms.train.static_inputs.shape == (len(prep_ms.train), 4)
    lw_ms = latest_window(
        market,
        cfg_ms,
        prep_ms.expected_interval_ns,
        exogenous=exog_series,
        exogenous_max_staleness_ns=120_000_000_000,
    )
    assert lw_ms.static_inputs.shape == (4,)
    np.testing.assert_array_equal(
        lw_ms.static_inputs[2:],
        align_exogenous_asof(
            market.timestamp_ns[-1:],
            exog_series,
            max_staleness_ns=120_000_000_000,
        )[0],
    )
