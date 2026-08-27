import numpy as np

from bayesian_neural.config import RunConfig
from bayesian_neural.data import (
    MarketSeries,
    Normalizer,
    build_examples,
    prepare_data,
)


def market_from_returns(returns, gap_at=None):
    returns = np.asarray(returns, dtype=np.float64)
    close = 100.0 * np.exp(np.concatenate(([0.0], np.cumsum(returns))))
    open_ = close.copy()
    open_[1:] = close[:-1]
    high = np.maximum(open_, close) * 1.001
    low = np.minimum(open_, close) * 0.999
    volume = np.linspace(100.0, 200.0, len(close))
    timestamp = np.arange(len(close), dtype=np.int64) * 60_000_000_000
    if gap_at is not None:
        timestamp[gap_at:] += 60_000_000_000
    return MarketSeries(timestamp, open_, high, low, close, volume)


def test_window_target_alignment_is_exact():
    returns = np.linspace(-0.01, 0.02, 80)
    market = market_from_returns(returns)
    config = RunConfig(
        window_size=4,
        horizon=3,
        train_fraction=0.6,
        validation_fraction=0.2,
        epochs=2,
        beta_warmup_epochs=1,
        minimum_epochs=1,
    )
    examples, _ = build_examples(market, config)
    first_end = examples.end_bar[0]
    first_target_end = examples.target_end_bar[0]
    expected = np.log(market.close[first_target_end] / market.close[first_end])
    assert first_end == config.window_size
    assert first_target_end == config.window_size + config.horizon
    assert examples.targets[0] == np.float32(expected)


def test_examples_crossing_a_timestamp_gap_are_removed():
    market = market_from_returns(np.zeros(100), gap_at=40)
    config = RunConfig(
        window_size=8,
        horizon=4,
        train_fraction=0.6,
        validation_fraction=0.2,
        epochs=2,
        beta_warmup_epochs=1,
        minimum_epochs=1,
    )
    examples, _ = build_examples(market, config)
    # The broken delta is between bars 39 and 40.
    crossing = (examples.start_bar <= 39) & (examples.target_end_bar >= 40)
    assert not np.any(crossing)


def test_split_is_purged_and_target_normalization_preserves_zero():
    rng = np.random.default_rng(7)
    market = market_from_returns(rng.normal(0.0, 0.002, 500))
    config = RunConfig(
        window_size=12,
        horizon=5,
        train_fraction=0.6,
        validation_fraction=0.2,
        epochs=2,
        beta_warmup_epochs=1,
        minimum_epochs=1,
    )
    data = prepare_data(market, config)
    assert data.train.target_end_bar.max() < data.validation.start_bar.min()
    assert data.validation.target_end_bar.max() < data.test.start_bar.min()

    values = np.array([-0.02, 0.0, 0.03], dtype=np.float32)
    normalized = data.normalizer.normalize_targets(values)
    assert np.sign(normalized).tolist() == [-1.0, 0.0, 1.0]
    np.testing.assert_allclose(
        data.normalizer.denormalize_targets(normalized), values, rtol=1e-6
    )


def test_normalizer_uses_train_values_only():
    train_x = np.zeros((10, 3, 5), dtype=np.float32)
    train_y = np.linspace(-1.0, 1.0, 10, dtype=np.float32)
    normalizer = Normalizer.fit(train_x, train_y)
    assert np.all(normalizer.feature_center == 0.0)
    assert np.all(normalizer.feature_scale > 0.0)
    assert normalizer.target_scale > 0.0
