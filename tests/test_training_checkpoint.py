import math

import numpy as np
import torch

from bayesian_neural.checkpoint import load_checkpoint, save_checkpoint
from bayesian_neural.config import RunConfig
from bayesian_neural.data import MarketSeries, prepare_data
from bayesian_neural.training import train_model


def synthetic_market(seed=0, bars=340):
    rng = np.random.default_rng(seed)
    returns = np.empty(bars - 1, dtype=np.float64)
    returns[0] = rng.normal(0.0, 0.002)
    for index in range(1, len(returns)):
        returns[index] = 0.45 * returns[index - 1] + rng.normal(0.0, 0.0015)
    close = 100.0 * np.exp(np.concatenate(([0.0], np.cumsum(returns))))
    open_ = close.copy()
    open_[1:] = close[:-1]
    high = np.maximum(open_, close) * 1.001
    low = np.minimum(open_, close) * 0.999
    volume = np.exp(rng.normal(5.0, 0.2, bars))
    timestamp = np.arange(bars, dtype=np.int64) * 60_000_000_000
    return MarketSeries(timestamp, open_, high, low, close, volume)


def small_config():
    return RunConfig(
        window_size=8,
        horizon=2,
        hidden_sizes=(12, 6),
        prior_std=0.2,
        posterior_std_init=0.2,
        train_fraction=0.65,
        validation_fraction=0.17,
        batch_size=32,
        learning_rate=0.003,
        epochs=3,
        beta_warmup_epochs=2,
        patience=3,
        minimum_epochs=2,
        gradient_clip=1.0,
        seed=17,
        device="cpu",
        threshold_sweep=(0.0, 0.001),
    )


def test_training_is_deterministic_and_test_period_is_separate():
    market = synthetic_market()
    config = small_config()
    data = prepare_data(market, config)
    first = train_model(config, data)
    second = train_model(config, data)

    for name, value in first.model.state_dict().items():
        torch.testing.assert_close(
            value, second.model.state_dict()[name], rtol=0, atol=0
        )
    assert first.best_epoch == second.best_epoch
    assert first.test.metrics == second.test.metrics
    assert first.validation.metrics == second.validation.metrics
    assert first.data.validation.target_end_bar.max() < first.data.test.start_bar.min()
    assert math.isfinite(first.test.metrics["predictive_nll_normalized"])
    assert "nll_improvement_vs_unconditional" in first.test.metrics
    assert "diagnostic_threshold_sweep" in first.validation.metrics
    assert "diagnostic_threshold_sweep" not in first.test.metrics


def test_checkpoint_round_trip_preserves_one_pass_prediction(tmp_path):
    market = synthetic_market(seed=3)
    config = small_config()
    result = train_model(config, prepare_data(market, config))
    path = tmp_path / "model.pt"
    save_checkpoint(path, result)
    loaded = load_checkpoint(path)

    first = loaded.predict(market)
    second = loaded.predict(market)
    assert first == second
    assert first.probability_up + first.probability_down == 1.0
    assert first.interval_95_lower < first.interval_95_upper
    assert first.total_std > 0.0
