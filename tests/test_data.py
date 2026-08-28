import numpy as np
import pytest

from bayesian_neural.config import RunConfig
from bayesian_neural.data import MarketSeries, prepare_data


def _market(count=240):
    timestamp = np.arange(count, dtype=np.int64) * 60_000_000_000
    trend = np.linspace(0.0, 0.05, count)
    close = 100.0 * np.exp(trend + 0.002 * np.sin(np.arange(count) / 7.0))
    open_ = np.concatenate(([close[0]], close[:-1]))
    high = np.maximum(open_, close) * 1.001
    low = np.minimum(open_, close) * 0.999
    volume = 1000.0 + 50.0 * np.cos(np.arange(count) / 11.0)
    return MarketSeries(timestamp, open_, high, low, close, volume)


def test_prepared_targets_are_non_overlapping_and_causal():
    config = RunConfig(window_size=8, horizon=3, train_stride=0, evaluation_stride=0)
    data = prepare_data(_market(), config)
    for split in (data.train, data.validation, data.test):
        assert np.all(split.end_bar[1:] >= split.target_end_bar[:-1])
        assert np.all(split.start_bar <= split.end_bar)
        assert np.all(split.end_bar < split.target_end_bar)
    assert data.normalizer.target_scale > 0.0


def test_overlapping_target_configuration_is_rejected():
    with pytest.raises(ValueError, match="overlapping targets"):
        RunConfig(horizon=5, train_stride=1)


def test_transition_steps_use_elapsed_wall_clock_across_source_gap():
    market = _market(300)
    timestamp = market.timestamp_ns.copy()
    # Insert a ten-bar wall-clock gap. Examples crossing it are removed, and
    # the first valid example after it must still evolve the state across the
    # missing interval rather than pretending one ordinary transition elapsed.
    timestamp[180:] += 10 * 60_000_000_000
    gapped = MarketSeries(
        timestamp,
        market.open,
        market.high,
        market.low,
        market.close,
        market.volume,
    )
    config = RunConfig(
        window_size=8,
        horizon=3,
        train_fraction=0.5,
        validation_fraction=0.25,
    )
    data = prepare_data(gapped, config)
    transitions = np.concatenate(
        (
            data.train.transition_steps,
            data.validation.transition_steps,
            data.test.transition_steps,
        )
    )
    assert transitions.max() > 1.0
    for split in (data.train, data.validation, data.test):
        assert np.all(np.diff(split.end_time_ns) > 0)
