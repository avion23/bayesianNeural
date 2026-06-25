import numpy as np
import polars as pl

from src.data_preparation import (
    create_multibranch_windows,
    create_windows_from_features,
    prepare_tensors,
)
from src.preprocessing import BitcoinPreprocessor
from src.training.core import score_metrics
from src.utils.general import compute_metrics, compute_threshold_sweep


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


def test_multibranch_targets_start_index():
    features = np.random.default_rng(42).normal(size=(220, 18)).astype(np.float32)
    targets = np.arange(220, dtype=np.float32) + 1000

    w1m, w15m, w1h, win_y = create_multibranch_windows(
        features, targets, stride=46
    )

    assert w1m.shape[0] == win_y.shape[0]
    assert w15m.shape[0] == win_y.shape[0]
    assert w1h.shape[0] == win_y.shape[0]
    assert win_y[0] == targets[46]


def test_forward_return_target_mode_preserves_sign():
    preprocessor = BitcoinPreprocessor(horizon=2, target_mode="forward_return")
    returns = np.array([0.01, -0.02, 0.03, 0.04, -0.01], dtype=np.float32)

    targets = preprocessor.compute_targets(returns, window_size=2)

    # +1 offset avoids lookahead: features through bar t predict from open[t+1]
    # Only 1 valid target with 5 returns, window_size=2, horizon=2
    assert np.allclose(targets, [0.03])


def test_forward_return_normalization_keeps_zero_direction_boundary():
    preprocessor = BitcoinPreprocessor(horizon=1, target_mode="forward_return")
    targets = np.array([-0.02, 0.01, 0.03], dtype=np.float32)
    preprocessor.target_stats = (0.0, 0.02)

    normalized = preprocessor.normalize_targets(targets)

    assert np.sign(normalized).tolist() == [-1.0, 1.0, 1.0]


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

    assert train_tensors[0].shape[0] == 6
    assert train_tensors[1].shape[0] == 6
    # +1 lookahead offset reduces sample count by 1 per asset
    assert val_tensors[0].shape[0] == 18
    assert val_tensors[1].shape[0] == 18
    assert asset_stats["_val_target_medians"].shape[0] == val_tensors[1].shape[0]
    assert asset_stats["_val_target_iqrs"].shape[0] == val_tensors[1].shape[0]
