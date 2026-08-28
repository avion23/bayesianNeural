from datetime import datetime, timedelta

import numpy as np

from bayesian_neural.config import RunConfig
from bayesian_neural.data import MarketSeries, build_examples, prepare_data


def _market(bars=200, gap_index=None):
    rng = np.random.default_rng(5)
    returns = rng.normal(0.0, 0.001, bars - 1)
    close = 100.0 * np.exp(np.concatenate(([0.0], np.cumsum(returns))))
    open_ = close.copy()
    open_[1:] = close[:-1]
    high = np.maximum(open_, close) * 1.001
    low = np.minimum(open_, close) * 0.999
    volume = np.exp(rng.normal(5.0, 0.1, bars))
    timestamp = np.arange(bars, dtype=np.int64) * 60_000_000_000
    if gap_index is not None:
        timestamp[gap_index:] += 60_000_000_000
    return MarketSeries(timestamp, open_, high, low, close, volume)


def test_prepare_data_is_purged_and_zero_target_stays_zero():
    config = RunConfig(
        window_size=8,
        horizon=3,
        train_fraction=0.6,
        validation_fraction=0.2,
        epochs=1,
        minimum_epochs=1,
    )
    data = prepare_data(_market(), config)
    assert data.train.target_end_bar.max() < data.validation.start_bar.min()
    assert data.validation.target_end_bar.max() < data.test.start_bar.min()
    normalized = data.normalizer.normalize_targets(np.array([-0.1, 0.0, 0.2]))
    assert normalized[1] == 0.0
    assert np.sign(normalized).tolist() == [-1.0, 0.0, 1.0]


def test_windows_crossing_timestamp_gap_are_removed():
    config = RunConfig(
        window_size=6,
        horizon=2,
        epochs=1,
        minimum_epochs=1,
    )
    market = _market(gap_index=80)
    examples, _ = build_examples(market, config)
    crossing = (
        (examples.start_bar <= 80)
        & (examples.target_end_bar >= 80)
    )
    assert not crossing.any()
