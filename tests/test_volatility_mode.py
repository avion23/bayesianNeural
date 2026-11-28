import dataclasses
import json

import numpy as np
import pytest

from bayesian_neural import config as config_module
from bayesian_neural.baseline import (
    HarRvOls,
    fit_har_rv,
    fit_unconditional_gaussian,
    har_rv_features,
)
from bayesian_neural.config import RunConfig
from bayesian_neural.data import (
    FEATURE_NAMES,
    ExampleSplit,
    MarketSeries,
    Normalizer,
    PreparedData,
    prepare_data,
    realized_vol_targets,
)
from bayesian_neural.training import build_model, train_model


def _market(count=400):
    timestamp = np.arange(count, dtype=np.int64) * 60_000_000_000
    x = np.arange(count, dtype=np.float64)
    close = 100.0 * np.exp(np.cumsum(0.001 * np.sin(x / 9.0)))
    open_ = np.concatenate(([close[0]], close[:-1]))
    high = np.maximum(open_, close) * 1.001
    low = np.minimum(open_, close) * 0.999
    volume = 1000.0 + 50.0 * np.cos(x / 11.0)
    return MarketSeries(timestamp, open_, high, low, close, volume)


def _vol_config(**changes):
    values = dict(
        window_size=10,
        horizon=6,
        train_fraction=0.50,
        validation_fraction=0.25,
        target_mode="log_realized_volatility",
    )
    values.update(changes)
    return RunConfig(**values)


def test_realized_vol_targets_match_hand_computation():
    close = np.array([100.0, 101.0, 100.5, 102.0, 101.5])
    targets = realized_vol_targets(close, horizon=2)
    returns = np.diff(np.log(close))
    expected = np.log(
        np.array(
            [
                np.mean(returns[0:2] ** 2),
                np.mean(returns[1:3] ** 2),
                np.mean(returns[2:4] ** 2),
            ]
        )
    )
    assert len(targets) == len(close) - 2
    assert targets.dtype == np.float32
    np.testing.assert_allclose(targets, expected, rtol=1e-6)


def test_realized_vol_targets_never_look_past_their_horizon():
    close = 100.0 * np.exp(np.cumsum(0.001 * np.sin(np.arange(50.0) / 4.0)))
    horizon = 5
    baseline = realized_vol_targets(close, horizon=horizon)
    for anchor in (0, 7, 20):
        changed_after = close.copy()
        changed_after[anchor + horizon + 1 :] *= 3.0
        assert realized_vol_targets(changed_after, horizon=horizon)[anchor] == (
            pytest.approx(baseline[anchor])
        )
        changed_within = close.copy()
        changed_within[anchor + horizon] *= 1.5
        assert realized_vol_targets(changed_within, horizon=horizon)[anchor] != (
            pytest.approx(baseline[anchor])
        )


def test_realized_vol_targets_floor_flat_prices_and_reject_invalid_inputs():
    np.testing.assert_allclose(
        realized_vol_targets(np.full(10, 50.0), horizon=3),
        np.log(1e-24),
    )
    close = np.array([100.0, 101.0, 102.0])
    with pytest.raises(ValueError, match="horizon"):
        realized_vol_targets(close, horizon=0)
    with pytest.raises(ValueError, match="span the horizon"):
        realized_vol_targets(close, horizon=3)
    with pytest.raises(ValueError):
        realized_vol_targets(np.array([100.0, -1.0, 3.0]), horizon=1)
    with pytest.raises(ValueError):
        realized_vol_targets(np.array([100.0, np.nan, 3.0]), horizon=1)


def test_prepare_data_vol_mode_keeps_split_and_target_contracts():
    market = _market(400)
    config = _vol_config()
    data = prepare_data(market, config)
    targets = realized_vol_targets(market.close, horizon=config.horizon)
    for split in (data.train, data.validation, data.test):
        np.testing.assert_allclose(split.targets, targets[split.end_bar], rtol=1e-6)
        assert np.all(split.end_bar[1:] >= split.target_end_bar[:-1])
        assert np.all(split.start_bar <= split.end_bar)
        assert np.all(split.end_bar < split.target_end_bar)
    boundary = int(400 * config.train_fraction)
    validation_boundary = int(
        400 * (config.train_fraction + config.validation_fraction)
    )
    assert np.all(data.train.target_end_bar < boundary)
    assert np.all(data.validation.start_bar >= boundary)
    assert np.all(data.validation.target_end_bar < validation_boundary)
    assert np.all(data.test.start_bar >= validation_boundary)


def test_prepare_data_vol_mode_fits_normalizer_on_train_only():
    data = prepare_data(_market(400), _vol_config())
    flattened = data.train.inputs.reshape(-1, len(FEATURE_NAMES))
    np.testing.assert_allclose(
        data.normalizer.feature_center,
        np.median(flattened, axis=0),
    )
    assert data.normalizer.target_scale > 0.0


def test_vol_mode_ignores_gamma_for_target_construction():
    market = _market(400)
    config = _vol_config(gamma=1.0)
    other = dataclasses.replace(config, gamma=0.5)
    left = prepare_data(market, config)
    right = prepare_data(market, other)
    np.testing.assert_array_equal(left.train.targets, right.train.targets)


def test_target_mode_is_validated_and_round_trips():
    assert RunConfig().target_mode == "log_realized_volatility"
    assert RunConfig(target_mode="delayed_return").target_mode == "delayed_return"
    assert _vol_config().target_mode == "log_realized_volatility"
    with pytest.raises(ValueError, match="target_mode"):
        RunConfig(target_mode="log_realized_volability")
    with pytest.raises(ValueError, match="target_mode"):
        RunConfig.from_dict({**RunConfig().to_dict(), "target_mode": "momentum"})
    # gamma stays validated even though the vol mode ignores it for targets.
    with pytest.raises(ValueError, match="gamma"):
        _vol_config(gamma=0.0)
    restored = RunConfig.from_dict(_vol_config().to_dict())
    assert restored.target_mode == "log_realized_volatility"


def test_har_features_are_causal_and_average_partial_history():
    close = 100.0 * np.exp(np.cumsum(0.001 * np.sin(np.arange(600.0) / 5.0)))
    horizon = 4
    returns = np.diff(np.log(close))
    features = har_rv_features(close, horizon=horizon, anchors=np.array([300, 599]))
    np.testing.assert_allclose(
        features[0, 2],
        np.log(np.mean(returns[300 - 22 * horizon : 300] ** 2)),
        rtol=1e-6,
    )
    np.testing.assert_allclose(
        features[1, 0],
        np.log(np.mean(returns[599 - horizon : 599] ** 2)),
        rtol=1e-6,
    )
    # Anchor 1 lacks a full 22h window and averages the one available return.
    early = har_rv_features(close, horizon=horizon, anchors=np.array([1]))
    np.testing.assert_allclose(early[0, 0], np.log(returns[0] ** 2), rtol=1e-6)
    with pytest.raises(ValueError, match="anchors"):
        har_rv_features(close, horizon=horizon, anchors=np.array([600]))
    with pytest.raises(ValueError, match="anchors"):
        har_rv_features(close, horizon=horizon, anchors=np.array([], dtype=np.int64))


def test_har_rv_ols_recovers_predictable_volatility_and_beats_unconditional():
    rng = np.random.default_rng(0)
    count = 4000
    state = 0.4 + 0.3 * np.sin(np.arange(count, dtype=np.float64) / 200.0)
    close = 100.0 * np.exp(np.cumsum(np.exp(state) * rng.standard_normal(count)))
    horizon = 8
    anchors = np.arange(22 * horizon, count - horizon)
    targets = realized_vol_targets(close, horizon=horizon)[anchors]
    split = int(len(anchors) * 0.7)
    model = fit_har_rv(
        close,
        horizon=horizon,
        anchors=anchors[:split],
        targets=targets[:split],
    )
    assert isinstance(model, HarRvOls)
    assert len(model.coefficients) == 4
    assert model.residual_variance > 0.0
    actual = targets[split:]
    prediction = model.predict(close, anchors[split:])
    correlation = float(np.corrcoef(prediction, actual)[0, 1])
    assert correlation > 0.5
    model_nll = model.nll(close, anchors[split:], actual)
    assert np.isfinite(model_nll)
    assert model.crps(close, anchors[split:], actual) > 0.0
    unconditional = fit_unconditional_gaussian(targets[:split])
    assert model_nll < unconditional.nll(actual)


def test_vol_mode_training_wires_har_baseline_and_sign_guard():
    market = _market(400)
    config = _vol_config(
        window_size=5,
        batch_size=16,
        epochs=2,
        patience=2,
        min_epochs=1,
        num_threads=1,
        seed=3,
    )
    prepared = prepare_data(market, config)
    with pytest.raises(ValueError, match="HAR-RV"):
        train_model(config, prepared)
    result = train_model(config, prepared, close=market.close)
    summary = result.summary()
    assert summary["target_mode"] == "log_realized_volatility"
    har = summary["har_baseline"]
    assert har is not None
    assert har["target_sign_degenerate"] is True
    assert har["directional_accuracy"] is None
    assert np.isfinite(har["predictive_nll_normalized"])
    assert np.isfinite(har["correlation"])
    assert np.isfinite(summary["unconditional_baseline"]["variance"])
    # The HAR metrics must live in the same normalized units as the model's
    # scores: refitting on the train anchors must reproduce the reported
    # test NLL element-for-element.
    normalizer = prepared.normalizer
    har_fit = fit_har_rv(
        market.close,
        horizon=config.horizon,
        anchors=prepared.train.end_bar,
        targets=normalizer.normalize_targets(prepared.train.targets),
    )
    expected_nll = har_fit.nll(
        market.close,
        prepared.test.end_bar,
        normalizer.normalize_targets(prepared.test.targets),
    )
    assert har["predictive_nll_normalized"] == pytest.approx(expected_nll)
    # The vol target is single-sign, so the evaluation guards must fire for
    # the model too; strategy metrics stay gated out.
    test_metrics = result.test.metrics
    assert test_metrics["target_sign_degenerate"] is True
    assert test_metrics["directional_accuracy"] is None
    assert "strategy_gross_return" not in test_metrics
    assert "nll_improvement_vs_unconditional" in test_metrics
    json.dumps(summary, allow_nan=False)


def test_default_input_features_match_the_feature_contract():
    # Drift guard: config.py cannot import data.py (circular), so it pins the
    # default input width as a literal that must track len(FEATURE_NAMES).
    assert len(FEATURE_NAMES) == config_module._DEFAULT_INPUT_FEATURES
    assert RunConfig().input_features == 0
    assert RunConfig().resolved_input_features == len(FEATURE_NAMES)
    assert RunConfig(input_features=9).resolved_input_features == 9
    with pytest.raises(ValueError, match="input_features"):
        RunConfig(input_features=-1)
    # The default model path is unchanged: 61 x 6 -> 128 -> 64 -> 2.
    model = build_model(RunConfig())
    assert model.num_features == len(FEATURE_NAMES)
    assert model.diagnostics()["input_width"] == 61 * len(FEATURE_NAMES)
    extended = build_model(RunConfig(input_features=9))
    assert extended.num_features == 9
    assert extended.diagnostics()["input_width"] == 61 * 9


def test_prepared_data_normalizer_width_must_match_inputs():
    market = _market(400)
    config = _vol_config()
    prepared = prepare_data(market, config)
    mismatched = Normalizer(
        feature_center=np.zeros(9, dtype=np.float32),
        feature_scale=np.ones(9, dtype=np.float32),
        target_scale=1.0,
    )
    with pytest.raises(ValueError, match="normalizer does not match"):
        PreparedData(
            prepared.train,
            prepared.validation,
            prepared.test,
            mismatched,
            prepared.expected_interval_ns,
        )


def test_extended_input_features_train_end_to_end():
    market = _market(600)
    config = _vol_config(
        window_size=5,
        batch_size=16,
        epochs=2,
        patience=2,
        min_epochs=1,
        num_threads=1,
        seed=3,
        input_features=9,
    )
    prepared = prepare_data(market, config)

    def widened(split):
        extra = np.zeros((len(split), split.inputs.shape[1], 3), dtype=np.float32)
        return ExampleSplit(
            np.concatenate((split.inputs, extra), axis=2),
            split.targets,
            split.start_bar,
            split.end_bar,
            split.target_end_bar,
            split.end_time_ns,
        )

    train, validation, test = (
        widened(prepared.train),
        widened(prepared.validation),
        widened(prepared.test),
    )
    normalizer = Normalizer.fit(train.inputs, train.targets)
    extended = PreparedData(
        train, validation, test, normalizer, prepared.expected_interval_ns
    )
    assert extended.train.inputs.shape[-1] == 9
    result = train_model(config, extended, close=market.close)
    model = result.model
    assert model.num_features == 9
    assert model.bnn_layers[0].in_features == 5 * 9
    assert np.isfinite(result.test.metrics["correlation"])
    # Round-trips through the config schema for reproducibility.
    restored = RunConfig.from_dict(config.to_dict())
    assert restored.input_features == 9
    assert restored.resolved_input_features == 9
