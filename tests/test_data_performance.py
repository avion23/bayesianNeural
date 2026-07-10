import time

import numpy as np
import polars as pl
import pytest

from scripts.cma_optimize import _build_wf_folds_standalone, clear_fold_cache
from src.data_preparation import create_windows_from_features
from src.market_data import contiguous_target_mask, read_parquet_market_data
from src.preprocessing import BitcoinPreprocessor


def _bars(n):
    rng = np.random.default_rng(17)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.0005, n)))
    return pl.DataFrame({
        "timestamp": pl.datetime_range(
            pl.datetime(2024, 1, 1),
            pl.datetime(2024, 1, 1) + pl.duration(minutes=n - 1),
            interval="1m", eager=True,
        ).dt.replace_time_zone("UTC"),
        "open": close,
        "high": close * 1.001,
        "low": close * 0.999,
        "close": close * (1 + rng.normal(0, 0.0001, n)),
        "volume": np.exp(rng.normal(5, 0.2, n)),
        "exchange": ["binance"] * n,
        "symbol": ["BTC_USDT"] * n,
        "timeframe": ["1m"] * n,
    })


def test_fit_transform_matches_two_pass_pipeline():
    df = _bars(3000)
    legacy = BitcoinPreprocessor(horizon=15, target_mode="forward_return")
    legacy.fit_normalization_stats(df, 120)
    expected = legacy.preprocess_for_training(df, 120, fit_stats=False)

    fused = BitcoinPreprocessor(horizon=15, target_mode="forward_return")
    actual = fused.fit_preprocess_for_training(df, 120)

    np.testing.assert_array_equal(actual.features, expected.features)
    np.testing.assert_array_equal(actual.targets, expected.targets)
    for got, want in zip(fused.input_stats, legacy.input_stats):
        np.testing.assert_array_equal(got, want)
    np.testing.assert_array_equal(fused.target_stats, legacy.target_stats)
    np.testing.assert_array_equal(fused._return_clip_bounds, legacy._return_clip_bounds)


def test_lazy_tail_filters_market_before_row_limit(tmp_path):
    df = _bars(20)
    other = df.with_columns(
        pl.lit("kraken").alias("exchange"), pl.lit("BTC_USD").alias("symbol")
    )
    mixed = pl.concat([df, other]).sort("timestamp")
    path = tmp_path / "mixed.parquet"
    mixed.write_parquet(path, row_group_size=5)
    selected = read_parquet_market_data(
        path, tail_rows=5, exchange="binance", symbol="BTC_USDT"
    )
    assert len(selected) == 5
    assert selected["timestamp"].to_list() == df.tail(5)["timestamp"].to_list()


def test_bounded_tail_refuses_to_hide_unfiltered_market_streams(tmp_path):
    first = _bars(20)
    second = first.with_columns(
        pl.lit("kraken").alias("exchange"), pl.lit("BTC_USD").alias("symbol")
    )
    path = tmp_path / "mixed.parquet"
    # The final rows contain only Kraken, which previously made tail(5)
    # silently hide the Binance stream before validation.
    pl.concat([first, second]).write_parquet(path, row_group_size=5)
    with pytest.raises(ValueError, match="requires one market stream"):
        read_parquet_market_data(path, tail_rows=5)


def test_contiguous_mask_scales_linearly_for_large_horizon():
    df = _bars(200_000)
    started = time.perf_counter()
    mask = contiguous_target_mask(
        df, lookback=500, horizon=3000, target_count=196_500
    )
    elapsed = time.perf_counter() - started
    assert mask.all()
    # Deliberately loose: catches reintroduction of O(n * width) convolution
    # while tolerating heavily loaded CI hosts.
    assert elapsed < 1.0


def test_window_builder_keeps_zero_copy_view_when_no_rows_are_filtered():
    features = np.arange(20_000 * 6, dtype=np.float32).reshape(20_000, 6)
    targets = np.arange(19_800, dtype=np.float32)
    mask = np.ones(len(targets), dtype=bool)
    windows, _ = create_windows_from_features(features, targets, 120, 8, mask)
    assert np.shares_memory(windows, features)
    expected = windows[0].copy()
    del features
    np.testing.assert_array_equal(windows[0], expected)


def test_repeated_cma_fold_setup_reuses_exact_candidate_cache():
    df = _bars(20_000)
    config = {
        "gamma": 0.997, "horizon": 15, "window_size": 120,
        "target_mode": "forward_return", "target_price_col": "close",
        "batch_size": 256,
    }
    clear_fold_cache()
    first = _build_wf_folds_standalone(config, {"btc": df}, 3)
    started = time.perf_counter()
    second = _build_wf_folds_standalone(config, {"btc": df}, 3)
    elapsed = time.perf_counter() - started
    assert second is first
    assert elapsed < 0.01
