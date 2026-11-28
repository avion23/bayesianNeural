"""Synthetic-only wiring tests for the published residual-RV6 composition."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from bayesian_neural.calibration import calibrate_intervals
from bayesian_neural.config import RunConfig
from bayesian_neural.data import MarketSeries, Normalizer, prepare_data
from bayesian_neural.recipe import (
    RV6_HORIZONS,
    fit_rv6_residualizer,
    make_residual_data,
    train_residual_recipe,
)
from bayesian_neural.training import _normalized_tensors, predict_split, train_model


@pytest.fixture(scope="module")
def synthetic():
    rng = np.random.default_rng(42)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 1200)))
    market = MarketSeries(
        np.arange(len(close), dtype=np.int64) * 60_000_000_000,
        close, close * 1.01, close * 0.99, close,
        rng.uniform(1, 100, len(close)),
    )
    config = RunConfig(
        target_mode="log_realized_volatility", input_features=10,
        window_size=7, horizon=5, hidden_sizes=(8, 4),
        epochs=3, min_epochs=1, patience=3, batch_size=64,
    )
    return market, config, prepare_data(market, config)


def test_residual_targets_exact_and_metadata_preserved(synthetic):
    market, config, data = synthetic
    residual, ols = make_residual_data(data, config, market.close)
    assert ols.horizons_bars == RV6_HORIZONS
    fitted = fit_rv6_residualizer(
        market.close, data.train.end_bar,
        data.normalizer.normalize_targets(data.train.targets),
    )
    np.testing.assert_array_equal(ols.coefficients, fitted.coefficients)
    for name in ("train", "validation", "test"):
        original, actual = getattr(data, name), getattr(residual, name)
        expected = (
            original.targets
            - data.normalizer.denormalize_targets(
                ols.predict(market.close, original.end_bar)
            )
        ).astype(np.float32)
        np.testing.assert_array_equal(actual.targets, expected)
        for field in ("inputs", "start_bar", "end_bar", "target_end_bar", "end_time_ns"):
            np.testing.assert_array_equal(getattr(actual, field), getattr(original, field))
    assert residual.gap_dropped_examples == data.gap_dropped_examples
    assert residual.expected_interval_ns == data.expected_interval_ns
    normalizer = Normalizer.fit(
        residual.train.inputs, residual.train.targets, center_targets=False
    )
    assert residual.normalizer.target_scale == normalizer.target_scale
    changed = replace(data, validation=replace(data.validation, targets=data.validation.targets + 100))
    _, refitted = make_residual_data(changed, config, market.close)
    np.testing.assert_array_equal(ols.coefficients, refitted.coefficients)


@pytest.fixture(scope="module")
def fitted(synthetic):
    market, config, _ = synthetic
    return train_residual_recipe(config, market)


def test_recipe_trains_and_addback_restores_original_predictions(synthetic, fitted):
    market, config, _ = synthetic
    assert fitted.model is fitted.train_result.model
    assert fitted.config == config
    assert fitted.data.train.inputs.shape[-1] == 10
    assert 1 <= fitted.train_result.best_epoch <= 3
    residual = fitted.train_result.data
    inputs, target = _normalized_tensors(residual.test, residual)
    prediction = predict_split(fitted.model, inputs, target, config.batch_size, torch.device("cpu"))
    mapped = fitted.predict(market.close)
    ratio = residual.normalizer.target_scale / fitted.data.normalizer.target_scale
    np.testing.assert_array_equal(
        mapped.location,
        fitted.rv_ols.predict(market.close, fitted.data.test.end_bar) + prediction.location * ratio,
    )
    np.testing.assert_array_equal(mapped.total_variance, prediction.total_variance * ratio**2)
    np.testing.assert_array_equal(
        mapped.target, fitted.data.normalizer.normalize_targets(fitted.data.test.targets).astype(np.float64),
    )


def test_recipe_calibration_uses_mapped_validation_only(synthetic, fitted):
    market, _, _ = synthetic
    validation, test = fitted.predict(market.close, "validation"), fitted.predict(market.close)
    z = (validation.target - validation.location) / np.sqrt(validation.total_variance)
    expected = calibrate_intervals(test.location, np.sqrt(test.total_variance), z, tail_fraction=0.5)
    actual = fitted.calibration
    assert actual is not None
    assert actual.scale == expected.scale
    assert actual.multipliers == expected.multipliers
    np.testing.assert_array_equal(actual.mu, expected.mu)
    np.testing.assert_array_equal(actual.sigma, expected.sigma)


def test_recipe_matches_production_residual_selection_bitwise(synthetic, fitted):
    market, config, data = synthetic
    # No new selection parameter: the published path is ordinary train_model.
    direct = train_model(config, fitted.train_result.data, close=market.close)
    assert direct.best_epoch == fitted.train_result.best_epoch
    assert direct.history == fitted.train_result.history
    for key, value in fitted.model.state_dict().items():
        assert torch.equal(value, direct.model.state_dict()[key])
    uncalibrated = train_residual_recipe(
        config, market.close, data=data, calibrate_tail_fraction=None,
    )
    assert uncalibrated.calibration is None
    np.testing.assert_array_equal(uncalibrated.predict(market.close).location, fitted.predict(market.close).location)


def test_recipe_rejects_ambiguous_inputs(synthetic):
    market, config, data = synthetic
    with pytest.raises(ValueError, match="require data="):
        train_residual_recipe(config, market.close)
    with pytest.raises(ValueError, match="input_features=10"):
        train_residual_recipe(replace(config, input_features=6), market)
    with pytest.raises(ValueError, match="log_realized_volatility"):
        make_residual_data(data, replace(config, target_mode="delayed_return"), market.close)
