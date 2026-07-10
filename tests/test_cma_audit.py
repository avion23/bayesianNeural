import numpy as np
import polars as pl
import torch

from scripts.cma_optimize import (
    CMAOptimizer, _build_wf_folds_standalone, _paired_block_ci,
    _train_on_fold_standalone,
)
from src.training import get_default_config
from src.inference import BNNInference
from src.models import BNN
from src.utils.general import compute_metrics


def _bars(n=6000):
    timestamp = np.arange(
        np.datetime64("2024-01-01T00:00:00"),
        np.datetime64("2024-01-01T00:00:00") + np.timedelta64(n, "m"),
        dtype="datetime64[m]",
    ).astype("datetime64[ms]")
    close = 100.0 * np.exp(np.sin(np.arange(n) / 50.0) * 0.001)
    return pl.DataFrame({
        "timestamp": timestamp, "open": close, "high": close + 0.01,
        "low": close - 0.01, "close": close, "volume": np.ones(n),
    })


def _config():
    config = get_default_config()
    config.update({
        "window_size": 20, "horizon": 5, "hidden_size": 16,
        "batch_size": 128, "learning_rate": 1e-3, "epochs": 1,
        "patience": 1, "min_epochs": 1, "target_mode": "forward_return",
        "activation": "npn", "likelihood": "gaussian", "prior_std": 0.1,
        "rho_init": -3.0, "gamma": 1.0, "threshold_sweep": [0.0],
        "fee_bps": 4.0, "eval_interval": 1, "beta_warmup_epochs": 1,
    })
    return config


def test_walk_forward_uses_actual_six_feature_shape_and_trains():
    config = _config()
    folds = _build_wf_folds_standalone(config, {"btc": _bars()}, n_folds=1)
    assert len(folds) == 1
    train, val, stats = folds[0]
    assert stats["_window_shape"] == (20, 6)
    metrics, model = _train_on_fold_standalone(
        config, train, val, stats, "cpu", None, seed=7,
    )
    assert model.num_features == 6
    assert np.isfinite(metrics["val_loss"])


def test_parquet_market_selection_is_single_stream_and_chronological(tmp_path):
    a = _bars(4000).with_columns(
        pl.lit("binance").alias("exchange"), pl.lit("BTC_USDT").alias("symbol"),
        pl.lit("1m").alias("timeframe"),
    )
    b = _bars(4000).with_columns(
        pl.lit("kraken").alias("exchange"), pl.lit("BTC_USD").alias("symbol"),
        pl.lit("1m").alias("timeframe"),
    )
    path = tmp_path / "mixed.parquet"
    pl.concat([b, a]).write_parquet(path)
    opt = CMAOptimizer(
        [str(path)], generations=1, population=4, n_folds=1,
        target_mode="forward_return",
        exchange="binance", symbol="BTC_USDT", max_rows=3000,
        held_out_frac=0.1, candidate_epochs=1,
    )
    combined = pl.concat([opt.preloaded_data["asset_0"], opt.held_out_data["asset_0"]])
    assert combined["exchange"].unique().to_list() == ["binance"]
    assert combined["symbol"].unique().to_list() == ["BTC_USDT"]
    assert combined["timestamp"].is_sorted()


def test_fixed_threshold_metrics_retain_active_trade_count():
    result = compute_metrics(
        np.array([0.2, -0.2]), np.array([0.1, -0.1]), trade_threshold=0.05,
    )
    assert result["active_trade_count"] == 2
    assert result["active_directional_accuracy"] == 1.0


def test_paired_block_ci_is_deterministic():
    values = np.linspace(-1, 1, 100)
    assert _paired_block_ci(values, 10, reps=50, seed=3) == _paired_block_ci(
        values, 10, reps=50, seed=3,
    )


def test_checkpoint_inference_matches_pytorch_pfp(tmp_path):
    torch.manual_seed(11)
    model = BNN(
        window_size=4, bnn_sizes=[6, 3, 2], prior_std=0.1,
        likelihood="gaussian", num_features=6, activation="npn",
    )
    config = {
        "window_size": 4, "hidden_size": 6, "prior_std": 0.1,
        "likelihood": "gaussian", "num_features": 6, "activation": "npn",
        "rho_init": -3.0, "gamma": 1.0, "horizon": 5,
        "target_mode": "forward_return",
    }
    path = tmp_path / "checkpoint.pt"
    torch.save({
        "config": config, "asset_stats": {},
        "model_state_dict": model.state_dict(),
    }, path)
    loaded = BNNInference.from_checkpoint(path)
    x = torch.randn(1, 4, 6)
    with torch.inference_mode():
        expected = model.predict_with_pfp(x)
        actual = loaded.model.predict_with_pfp(x)
    torch.testing.assert_close(actual["mean"], expected["mean"])
    torch.testing.assert_close(actual["total_std"], expected["total_std"])
