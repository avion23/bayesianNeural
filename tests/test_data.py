import numpy as np
import pytest

from bayesian_neural.baseline import har_rv_features, multi_scale_log_rv_features
from bayesian_neural.config import RunConfig
from bayesian_neural.data import (
    FEATURE_NAMES,
    MarketSeries,
    PreparedData,
    compute_features,
    prepare_data,
)


def _market(count=180):
    timestamp = np.arange(count, dtype=np.int64) * 60_000_000_000
    x = np.arange(count, dtype=np.float64)
    close = 100.0 * np.exp(np.cumsum(0.002 * np.sin(x / 7.0)))
    open_ = np.concatenate(([close[0]], close[:-1]))
    high = np.maximum(open_, close) * 1.001
    low = np.minimum(open_, close) * 0.999
    volume = 1000.0 + 50.0 * np.cos(x / 11.0)
    volume[20] = 0.0
    return MarketSeries(timestamp, open_, high, low, close, volume)


def _config(**changes):
    values = dict(
        window_size=5,
        horizon=4,
        gamma=0.5,
        target_mode="delayed_return",
        train_fraction=0.50,
        validation_fraction=0.25,
    )
    values.update(changes)
    return RunConfig(**values)


def test_features_have_documented_causal_contract_and_safe_volume():
    market = _market()
    features = compute_features(market)
    assert FEATURE_NAMES == (
        "open_log_return",
        "high_log_return",
        "low_log_return",
        "close_log_return",
        "volume_log_return",
        "lag1_close_log_return",
    )
    assert features.shape == (market.bars - 1, 6)
    assert np.isfinite(features).all()
    np.testing.assert_allclose(features[1:, 5], features[:-1, 3])


def test_target_uses_only_future_raw_close_returns_and_discount_formula():
    market = _market()
    config = _config()
    data = prepare_data(market, config)
    anchor = int(data.train.end_bar[0])
    future = np.diff(np.log(market.close[anchor : anchor + config.horizon + 1]))
    expected = np.sum(config.gamma ** np.arange(config.horizon) * future)
    assert data.train.targets[0] == pytest.approx(expected)

    changed = market.close.copy()
    changed[anchor + config.horizon + 1 :] *= 3.0
    changed_open = np.concatenate(([changed[0]], changed[:-1]))
    changed_market = MarketSeries(
        market.timestamp_ns,
        changed_open,
        np.maximum(changed_open, changed) * 1.001,
        np.minimum(changed_open, changed) * 0.999,
        changed,
        market.volume,
    )
    changed_data = prepare_data(changed_market, config)
    assert changed_data.train.targets[0] == pytest.approx(data.train.targets[0])


def test_splits_are_chronological_purged_and_non_overlapping():
    config = _config()
    data = prepare_data(_market(), config)
    boundary = int(180 * config.train_fraction)
    validation_boundary = int(
        180 * (config.train_fraction + config.validation_fraction)
    )
    assert np.all(data.train.target_end_bar < boundary)
    assert np.all(data.validation.start_bar >= boundary)
    assert np.all(data.validation.target_end_bar < validation_boundary)
    assert np.all(data.test.start_bar >= validation_boundary)
    for split in (data.train, data.validation, data.test):
        assert np.all(split.end_bar[1:] >= split.target_end_bar[:-1])
        assert np.all(split.start_bar <= split.end_bar)
        assert np.all(split.end_bar < split.target_end_bar)


def test_normalizer_is_fitted_from_training_examples_only():
    data = prepare_data(_market(), _config())
    flattened = data.train.inputs.reshape(-1, len(FEATURE_NAMES))
    np.testing.assert_allclose(
        data.normalizer.feature_center,
        np.median(flattened, axis=0),
    )
    assert data.normalizer.target_scale > 0.0
    assert np.sign(
        data.normalizer.normalize_targets(np.array([-1.0, 0.0, 1.0]))
    ).tolist() == [
        -1.0,
        0.0,
        1.0,
    ]


def test_gap_crossing_examples_are_rejected():
    market = _market()
    timestamp = market.timestamp_ns.copy()
    timestamp[75:] += 10 * 60_000_000_000
    gapped = MarketSeries(
        timestamp, market.open, market.high, market.low, market.close, market.volume
    )
    data = prepare_data(gapped, _config())
    assert len(data.train) + len(data.validation) + len(data.test) < len(
        prepare_data(market, _config()).train
    ) + len(prepare_data(market, _config()).validation) + len(
        prepare_data(market, _config()).test
    )


def test_gap_dropped_examples_counts_per_split():
    market = _market()
    clean = prepare_data(market, _config())
    assert clean.gap_dropped_examples == {"train": 0, "validation": 0, "test": 0}

    # One timestamp gap at bar transition 74 (window 5, horizon 4): it
    # invalidates every example whose span [anchor - 5, anchor + 4) contains
    # transition 74, i.e. anchors 71..79.  All of those anchors are train
    # candidates (target_end_bar < 90), so validation and test lose none.
    timestamp = market.timestamp_ns.copy()
    timestamp[75:] += 10 * 60_000_000_000
    gapped = MarketSeries(
        timestamp, market.open, market.high, market.low, market.close, market.volume
    )
    data = prepare_data(gapped, _config())
    assert data.gap_dropped_examples == {"train": 9, "validation": 0, "test": 0}
    # Transition 74 invalidates every candidate whose half-open mask contains
    # it, including the left boundary start_bar == 74.
    assert 74 not in data.train.start_bar
    assert not np.any((data.train.start_bar <= 74) & (74 < data.train.target_end_bar))


def test_gap_immediately_before_start_is_admitted_in_lag1():
    market = _market()
    timestamp = market.timestamp_ns.copy()
    timestamp[5:] += 10 * 60_000_000_000  # Gap at transition 4.
    gapped = MarketSeries(
        timestamp, market.open, market.high, market.low, market.close, market.volume
    )
    data = prepare_data(gapped, _config())
    # Starts 0..4 are rejected and counted before striding.  The first valid
    # example starts at 5, but its lag1 still reads the gap-crossing return.
    assert data.gap_dropped_examples == {"train": 5, "validation": 0, "test": 0}
    assert data.train.start_bar[0] == 5
    expected = np.float32(np.log(market.close[5]) - np.log(market.close[4]))
    assert expected != 0.0
    assert data.train.inputs[0, 0, 5] == expected


def test_trailing_rv_features_include_gap_crossing_returns():
    timestamp = np.arange(30, dtype=np.int64) * 60_000_000_000
    timestamp[24:] += 10 * 60_000_000_000  # Gap at transition 23.
    close = np.ones(30)
    close[24:] = np.exp(2.0)
    market = MarketSeries(timestamp, close, close, close, close, np.ones(30))
    # At anchor 24 the only nonzero return is 2, across the timestamp gap.
    # The 1-, 5-, and 22-return means of squared returns are 4, 4/5, 4/22.
    expected = np.log(np.array([[4.0, 4.0 / 5, 4.0 / 22]]))
    anchors = np.array([24])
    np.testing.assert_array_equal(
        har_rv_features(market.close, horizon=1, anchors=anchors), expected
    )
    np.testing.assert_array_equal(
        multi_scale_log_rv_features(
            market.close, horizons_bars=(1, 5, 22), anchors=anchors
        ),
        expected,
    )


@pytest.mark.parametrize("spec", ("f9", "f12win"))
def test_phase8_augmentation_and_residual_conserve_gap_metadata(spec):
    from scripts.phase8_multiscale import DataBank

    market = _market()
    timestamp = market.timestamp_ns.copy()
    timestamp[75:] += 10 * 60_000_000_000
    gapped = MarketSeries(
        timestamp, market.open, market.high, market.low, market.close, market.volume
    )
    data = prepare_data(gapped, _config())
    bank = DataBank(gapped, data)
    augmented = bank.raw(spec)
    residual, _, _ = bank.residual_vs(spec, (1, 5, 22))
    assert data.gap_dropped_examples["train"] == 9
    for transformed in (augmented, residual):
        assert transformed.gap_dropped_examples == data.gap_dropped_examples
        for name in ("train", "validation", "test"):
            np.testing.assert_array_equal(
                getattr(transformed, name).start_bar, getattr(data, name).start_bar
            )


def test_prepared_data_defaults_and_validates_gap_drop_counts():
    data = prepare_data(_market(), _config())
    rebuilt = PreparedData(
        data.train,
        data.validation,
        data.test,
        data.normalizer,
        data.expected_interval_ns,
    )
    # The historical positional construction still works and defaults to
    # zero drops for hand-assembled splits.
    assert rebuilt.gap_dropped_examples == {"train": 0, "validation": 0, "test": 0}
    measured = PreparedData(
        data.train,
        data.validation,
        data.test,
        data.normalizer,
        data.expected_interval_ns,
        {"train": 2},
    )
    assert measured.gap_dropped_examples == {"train": 2, "validation": 0, "test": 0}
    with pytest.raises(ValueError, match="non-negative"):
        PreparedData(
            data.train,
            data.validation,
            data.test,
            data.normalizer,
            data.expected_interval_ns,
            {"train": -1},
        )


def test_overlapping_train_stride_allowed_while_overlapping_eval_stride_rejected():
    market = _market()
    dense_cfg = _config(horizon=4, train_stride=1)
    dense_data = prepare_data(market, dense_cfg)
    default_data = prepare_data(market, _config(horizon=4))
    assert len(dense_data.train) > len(default_data.train)
    # Validation and test splits remain strictly non-overlapping.
    for split in (dense_data.validation, dense_data.test):
        assert np.all(split.end_bar[1:] >= split.target_end_bar[:-1])
    with pytest.raises(ValueError, match="evaluation_stride"):
        RunConfig(horizon=5, evaluation_stride=1)


def test_volatility_normalizer_centers_targets_and_roundtrips():
    market = _market()
    vol_cfg = _config(
        target_mode="log_realized_volatility",
        rv_horizons=(4, 12),
        gk_horizons=(4, 12),
        semivariance_horizons=(4,),
    )
    data = prepare_data(market, vol_cfg)
    assert data.train.inputs.shape[-1] == 11
    norm_train_y = data.normalizer.normalize_targets(data.train.targets)
    assert norm_train_y.mean() == pytest.approx(0.0, abs=1e-5)
    assert data.normalizer.target_center < 0.0
    recovered = data.normalizer.denormalize_targets(norm_train_y)
    np.testing.assert_allclose(recovered, data.train.targets, rtol=1e-5)
    from bayesian_neural.data import latest_window

    lw = latest_window(market, vol_cfg, data.expected_interval_ns)
    assert lw.shape == (vol_cfg.window_size, 11)
    assert np.isfinite(lw).all()
