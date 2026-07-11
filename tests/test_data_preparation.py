import numpy as np
import polars as pl
import pytest

from src.data_preparation import (
    create_windows_from_features,
    evaluation_stride,
    prepare_tensors,
)
from src.preprocessing import (
    BitcoinPreprocessor,
    NormalizationStats,
    TargetNormalizationStats,
)
from src.market_data import (
    canonicalize_market_data,
    contiguous_target_mask,
    purged_chronological_split,
)
from src.training.core import score_metrics
from src.utils.general import compute_metrics, compute_threshold_sweep


def test_prepare_tensors_rejects_csv_production_input(tmp_path):
    csv = tmp_path / "btc_training.csv"
    csv.write_text("close\n1\n")
    with pytest.raises(ValueError, match="Parquet inputs only"):
        prepare_tensors(asset_files=[str(csv)], config={})


def test_target_uses_unclipped_observed_returns_while_features_are_clipped():
    prices = np.array([
        [100.0, 100.0, 100.0, 100.0, 10.0],
        [100.1, 100.1, 100.1, 100.1, 10.0],
        [100.2, 100.2, 100.2, 100.2, 10.0],
        [200.0, 200.0, 200.0, 200.0, 10.0],
        [200.2, 200.2, 200.2, 200.2, 10.0],
    ])
    preprocessor = BitcoinPreprocessor(
        horizon=1, gamma=1.0, target_mode="delayed_reward"
    )
    preprocessor._return_clip_bounds = (
        np.full(5, -0.01, dtype=np.float32),
        np.full(5, 0.01, dtype=np.float32),
    )
    preprocessor._norm_stats = (
        NormalizationStats.from_arrays(np.zeros(6), np.ones(6)),
        TargetNormalizationStats(0.0, 1.0),
    )

    result = preprocessor.preprocess_for_training(
        prices, window_size=2, fit_stats=False
    )

    assert result.targets[0] == pytest.approx(np.log(200.0 / 100.2))
    assert np.max(np.abs(result.features[:, :5])) <= 0.01


def test_preprocessing_cache_key_covers_close_target_and_semantics():
    frame = pl.DataFrame({
        "open": [100.0, 101.0], "high": [101.0, 102.0],
        "low": [99.0, 100.0], "close": [100.5, 101.5],
        "volume": [1.0, 2.0],
    })
    delayed = BitcoinPreprocessor(horizon=1, target_mode="delayed_reward")
    changed = frame.with_columns(pl.col("close") + 1.0)

    assert delayed._get_preprocessing_cache_key(frame, 1, True) != delayed._get_preprocessing_cache_key(changed, 1, True)
    forward = BitcoinPreprocessor(horizon=1, target_mode="forward_return")
    assert delayed._get_preprocessing_cache_key(frame, 1, True) != forward._get_preprocessing_cache_key(frame, 1, True)


def test_create_windows_targets_start_index():
    features = np.arange(30, dtype=np.float32).reshape(15, 2)
    targets = np.arange(15, dtype=np.float32) + 100

    win_x, win_y = create_windows_from_features(
        features, targets, window_size=3, stride=2
    )

    assert np.array_equal(win_x[0], features[0:3])
    assert np.array_equal(win_x[1], features[2:5])
    assert win_y.tolist()[:3] == [100.0, 102.0, 104.0]


def test_create_windows_keeps_last_causal_window():
    features = np.arange(10, dtype=np.float32).reshape(5, 2)
    targets = np.arange(3, dtype=np.float32)

    win_x, win_y = create_windows_from_features(
        features, targets, window_size=3, stride=1
    )

    assert win_x.shape == (3, 3, 2)
    assert win_y.tolist() == [0.0, 1.0, 2.0]
    assert np.array_equal(win_x[-1], features[2:5])


def test_create_windows_requires_enough_features():
    features = np.arange(4, dtype=np.float32).reshape(2, 2)
    targets = np.arange(2, dtype=np.float32)

    win_x, win_y = create_windows_from_features(
        features, targets, window_size=3, stride=1
    )

    assert win_x.shape == (0, 3, 2)
    assert win_y.shape == (0,)


def test_forward_return_target_mode_preserves_sign():
    preprocessor = BitcoinPreprocessor(horizon=2, target_mode="forward_return")
    returns = np.array([0.01, -0.02, 0.03, 0.04, -0.01], dtype=np.float32)

    targets = preprocessor.compute_targets(returns, window_size=2)

    # n_samples = len(returns) - window_size - horizon + 1 = 2
    # returns[window_size:] = [0.03, 0.04, -0.01], stride matrix sums pairs:
    #   [0.03, 0.04] -> 0.07,  [0.04, -0.01] -> 0.03
    assert np.allclose(targets, [0.07, 0.03])


def test_forward_return_normalization_keeps_zero_direction_boundary():
    preprocessor = BitcoinPreprocessor(horizon=1, target_mode="forward_return")
    targets = np.array([-0.02, 0.01, 0.03], dtype=np.float32)
    preprocessor.target_stats = (0.0, 0.02)

    normalized = preprocessor.normalize_targets(targets)

    assert np.sign(normalized).tolist() == [-1.0, 1.0, 1.0]


def test_delayed_reward_fitted_stats_keep_zero_direction_boundary():
    preprocessor = BitcoinPreprocessor(
        horizon=3, gamma=.9, target_mode="delayed_reward"
    )
    close = np.exp(np.linspace(0.0, .1, 80)) * 100.0
    ohlcv = np.column_stack((close, close, close, close, np.ones(80)))
    _input_stats, target_stats = preprocessor.fit_normalization_stats(
        ohlcv, window_size=5
    )
    assert target_stats.median == 0.0


def test_direction_metrics_do_not_count_zero_prediction_as_correct():
    predictions = np.array([0.0, -0.1, 0.2], dtype=np.float32)
    targets = np.array([0.01, 0.02, -0.03], dtype=np.float32)

    metrics = compute_metrics(predictions, targets)

    assert np.isclose(metrics["directional_accuracy"], 0.0)
    assert np.isclose(metrics["long_short_edge"], (-0.05 / 3), atol=1e-6)


def test_all_zero_predictions_have_zero_directional_accuracy_and_coverage():
    predictions = np.zeros(4, dtype=np.float32)
    targets = np.array([0.01, 0.02, -0.03, 0.04], dtype=np.float32)

    metrics = compute_metrics(predictions, targets)

    assert metrics["directional_accuracy"] == 0.0
    assert metrics["trade_coverage"] == 0.0


def test_fee_adjusted_metrics_use_denormalized_returns():
    predictions = np.array([1.0, -1.0, 0.5], dtype=np.float32)
    targets = np.array([1.0, 1.0, -1.0], dtype=np.float32)
    target_iqrs = np.array([0.01, 0.02, 0.03], dtype=np.float32)
    target_medians = np.zeros(3, dtype=np.float32)

    metrics = compute_metrics(
        predictions,
        targets,
        target_medians=target_medians,
        target_iqrs=target_iqrs,
        fee_bps=10.0,
    )

    assert np.isclose(metrics["long_short_edge"], (-0.04 / 3), atol=1e-6)
    assert np.isclose(metrics["strategy_gross_return"], (-0.04 / 3), atol=1e-6)
    assert np.isclose(metrics["strategy_fee_return"], (0.001 + 0.002 + 0.002) / 3, atol=1e-6)
    assert np.isclose(metrics["strategy_net_return"], (-0.045 / 3), atol=1e-6)


def test_threshold_sweep_selects_positive_threshold_when_no_trade_improves_net():
    predictions = np.array([0.01, -0.01, 0.01, -0.01], dtype=np.float32)
    targets = np.array([-0.001, 0.001, -0.001, 0.001], dtype=np.float32)

    sweep = compute_threshold_sweep(
        predictions,
        targets,
        thresholds=[0.0, 0.02],
        fee_bps=10.0,
    )

    assert sweep["best_threshold"] == 0.02
    assert sweep["best_metrics"]["net_return"] == 0.0
    assert sweep["best_metrics"]["coverage"] == 0.0
    assert sweep["thresholds"][0]["net_return"] < 0.0
    assert sweep["thresholds"][0]["coverage"] == 1.0
    assert sweep["thresholds"][0]["active_directional_accuracy"] == 0.0


def test_forward_return_score_prioritizes_post_fee_net_return():
    high_correlation_negative_net = {
        "directional_accuracy": 0.565,
        "main_correlation": 0.18,
        "strategy_net_return": -0.00010,
        "trade_coverage": 0.15,
        "active_directional_accuracy": 0.52,
        "val_loss": 1.35,
    }
    modest_correlation_positive_net = {
        "directional_accuracy": 0.523,
        "main_correlation": 0.008,
        "strategy_net_return": 0.00011,
        "trade_coverage": 0.20,
        "active_directional_accuracy": 0.53,
        "val_loss": 1.44,
    }

    assert score_metrics(
        modest_correlation_positive_net, "forward_return"
    ) > score_metrics(high_correlation_negative_net, "forward_return")


def test_forward_return_score_rewards_good_active_direction():
    base = {
        "strategy_net_return": 0.001,
        "trade_coverage": 0.20,
        "val_loss": 1.0,
    }

    random_dir = {**base, "active_directional_accuracy": 0.50}
    good_dir = {**base, "active_directional_accuracy": 0.75}
    perfect_dir = {**base, "active_directional_accuracy": 1.00}

    assert score_metrics(good_dir, "forward_return") > score_metrics(
        random_dir, "forward_return"
    )
    assert score_metrics(perfect_dir, "forward_return") >= score_metrics(
        good_dir, "forward_return"
    )


def test_delayed_reward_keeps_last_valid_window():
    preprocessor = BitcoinPreprocessor(
        gamma=1.0, horizon=2, target_mode="delayed_reward"
    )
    returns = np.arange(6, dtype=np.float32)

    targets = preprocessor.compute_targets(returns, window_size=2)

    assert targets.tolist() == [5.0, 7.0, 9.0]


def test_target_price_column_defaults_to_close():
    preprocessor = BitcoinPreprocessor(horizon=1, target_mode="forward_return")
    assert preprocessor.target_price_col == "close"
    assert preprocessor.target_price_idx == 3


def test_prepare_tensors_windows_each_asset_before_concat():
    def make_df(scale):
        n = 160
        base = np.linspace(100.0 * scale, 120.0 * scale, n)
        return pl.DataFrame(
            {
                "open": base,
                "high": base * 1.001,
                "low": base * 0.999,
                "close": base * 1.0005,
                "volume": np.linspace(1000.0, 2000.0, n),
                "timestamp": pl.datetime_range(
                    pl.datetime(2024, 1, 1),
                    pl.datetime(2024, 1, 1) + pl.duration(minutes=n - 1),
                    interval="1m", eager=True,
                ),
            }
        )

    config = {
        "window_size": 3,
        "batch_size": 8,
        "learning_rate": 0.001,
        "epochs": 1,
        "gamma": 1.0,
        "horizon": 1,
        "hidden_size": 8,
        "prior_std": 1.0,
        "likelihood": "gaussian",
        "activation": "npn",
        "target_mode": "forward_return",
        "beta_schedule": "linear",
    }

    train_tensors, val_tensors, asset_stats = prepare_tensors(
        preloaded_data={"a": make_df(1.0), "b": make_df(2.0)},
        config=config,
    )

    assert train_tensors[0].shape[0] == 30
    assert train_tensors[1].shape[0] == 30
    assert val_tensors[0].shape[0] == 20
    assert val_tensors[1].shape[0] == 20
    assert asset_stats["_val_target_medians"].shape[0] == val_tensors[1].shape[0]
    assert asset_stats["_val_target_iqrs"].shape[0] == val_tensors[1].shape[0]
    assert asset_stats["_window_shape"] == (config["window_size"], 6)


def _bars(timestamps):
    n = len(timestamps)
    close = np.linspace(100.0, 101.0, n)
    return pl.DataFrame({
        "timestamp": timestamps,
        "open": close,
        "high": close + 1.0,
        "low": close - 1.0,
        "close": close,
        "volume": np.ones(n),
        "exchange": ["binance"] * n,
        "symbol": ["BTC_USDT"] * n,
        "timeframe": ["1m"] * n,
    })


def test_market_data_rejects_mixed_markets_and_duplicates():
    times = pl.datetime_range(
        pl.datetime(2024, 1, 1), pl.datetime(2024, 1, 1, 0, 2),
        interval="1m", eager=True,
    )
    bars = _bars(times)
    mixed = pl.concat([bars, bars.with_columns(pl.lit("kraken").alias("exchange"))])
    with np.testing.assert_raises_regex(ValueError, "market streams"):
        canonicalize_market_data(mixed)
    with np.testing.assert_raises_regex(ValueError, "duplicate"):
        canonicalize_market_data(pl.concat([bars, bars.tail(1)]))


def test_timestamp_split_purges_full_lookback_and_horizon():
    times = pl.datetime_range(
        pl.datetime(2024, 1, 1), pl.datetime(2024, 1, 1, 1, 39),
        interval="1m", eager=True,
    )
    bars = _bars(times)
    train, val = purged_chronological_split(
        bars, train_fraction=0.8, lookback=10, horizon=5, embargo=2
    )
    assert len(train) == 63
    assert len(val) == 20
    assert (val["timestamp"].min() - train["timestamp"].max()).total_seconds() == 18 * 60


def test_gap_crossing_targets_are_excluded():
    minutes = [0, 1, 2, 3, 5, 6, 7, 8]
    from datetime import datetime, timedelta
    times = pl.Series([datetime(2024, 1, 1) + timedelta(minutes=i) for i in minutes])
    mask = contiguous_target_mask(
        _bars(times), lookback=2, horizon=1, target_count=5
    )
    assert mask.tolist() == [True, False, False, False, True]


def test_validation_clipping_uses_training_bounds_only():
    train = np.column_stack([np.exp(np.arange(20) * 0.001)] * 5)
    validation = train.copy()
    validation[-1] *= 1000
    p = BitcoinPreprocessor(horizon=1, target_mode="forward_return")
    p.compute_log_returns_ohlcv(train, fit_clip=True)
    bounds = tuple(x.copy() for x in p._return_clip_bounds)
    clipped = p.compute_log_returns_ohlcv(validation)
    assert np.array_equal(bounds[0], p._return_clip_bounds[0])
    assert np.array_equal(bounds[1], p._return_clip_bounds[1])
    assert np.all(clipped[-1] <= bounds[1])


def test_reversal_target_uses_future_after_feature_window():
    p = BitcoinPreprocessor(horizon=2, target_mode="reversal")
    returns = np.array([0.1, 0.2, -0.3, -0.4, 0.5], dtype=np.float32)
    # Current feature-end return is +0.2; future sum is -0.7.
    assert p.compute_reversal_targets(returns, window_size=2).tolist()[0] == 1.0


def test_cma_config_uses_actual_six_preprocessed_features():
    from scripts.cma_optimize import _params_to_config_standalone

    config = _params_to_config_standalone(None, "forward_return", "npn")
    assert config["num_features"] == 6


def test_repository_has_no_dropout_or_repeated_inference_guards():
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    forbidden = ["nn." + "Dropout", "F." + "dropout", "sample" + "=True", "mc_" + "means"]
    offenders = []
    for path in [*root.joinpath("src").rglob("*.py"), *root.joinpath("scripts").rglob("*.py")]:
        text = path.read_text()
        for token in forbidden:
            if token in text:
                offenders.append(f"{path.relative_to(root)}: {token}")
    assert not offenders, offenders


def test_direction_target_is_cumulative_configured_horizon():
    p = BitcoinPreprocessor(horizon=2, target_mode="direction")
    returns = np.array([0.0, 0.1, -0.2, 0.05, 0.2], dtype=np.float32)
    # Windows end at indices 1 and 2; following two-return sums are negative/positive.
    assert p.compute_direction_targets(returns, window_size=2).tolist() == [0.0, 1.0]


def test_volatility_target_includes_last_complete_horizon():
    p = BitcoinPreprocessor(horizon=2, target_mode="volatility")
    returns = np.array([1, 2, 3, 4, 5], dtype=np.float32)
    targets = p.compute_volatility_targets(returns, window_size=2)
    assert np.allclose(targets, [(3**2 + 4**2) / 2, (4**2 + 5**2) / 2])


def test_magnitude_reversal_target_is_future_not_feature_return():
    p = BitcoinPreprocessor(horizon=2, target_mode="magnitude_reversal")
    returns = np.array([0.1, 0.2, -0.3, -0.4, 0.5], dtype=np.float32)
    targets, _ = p.compute_magnitude_reversal_targets(returns, window_size=2)
    assert np.allclose(targets, [-0.7, 0.1])


def test_multiframe_path_fails_closed_instead_of_leaking_gap_or_clip_stats():
    with np.testing.assert_raises_regex(ValueError, "Multi-timeframe preprocessing is disabled"):
        prepare_tensors(asset_files=[], config={}, use_multiframe=True)


def test_cma_rejects_nonfinite_posterior_diagnostics():
    from scripts.cma_optimize import _metrics_rejected_standalone

    rejected, reason = _metrics_rejected_standalone(
        {
            "val_loss": 1.0,
            "strategy_net_return": 0.001,
            "avg_posterior_std": float("nan"),
            "trade_coverage": 1.0,
            "active_trade_count": 10,
            "active_directional_accuracy": 0.6,
        },
        "forward_return",
    )
    assert rejected
    assert reason.startswith("avg_posterior_std=")


def test_evaluation_stride_prevents_feature_and_target_overlap():
    assert evaluation_stride(window_size=61, horizon=549) == 549
    assert evaluation_stride(window_size=120, horizon=5) == 120
    with pytest.raises(ValueError, match="positive"):
        evaluation_stride(window_size=0, horizon=5)
