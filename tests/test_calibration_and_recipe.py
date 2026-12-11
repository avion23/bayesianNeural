"""Split-conformal calibration and residual-RV6 recipe invariants."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
import torch

from bayesian_neural.core import RunConfig
from bayesian_neural.engine import (
    calibrate_intervals,
    conformal_multipliers,
    fit_dispersion_scale,
    make_residual_data,
    predict_split,
    train_model,
    train_residual_recipe,
)
from bayesian_neural.engine.training import _normalized_tensors
from bayesian_neural.market import MarketSeries, prepare_data


def test_calibration_scale_and_finite_sample_conformal_bounds():
    z = np.linspace(-2.0, 2.0, 40)
    scale = fit_dispersion_scale(z, tail_fraction=0.5)
    assert scale > 0.0

    mults = conformal_multipliers(z / np.sqrt(scale), levels=(0.5, 0.8, 0.95))
    assert mults[0.5] <= mults[0.8] <= mults[0.95]

    # n=17 cannot satisfy 95% finite-sample conformal guarantee (rank 18 > 17).
    with pytest.raises(ValueError, match="requires rank"):
        conformal_multipliers(np.ones(17), levels=(0.95,))

    cal = calibrate_intervals(np.zeros(5), np.ones(5), z, tail_fraction=0.5)
    np.testing.assert_allclose(cal.sigma, np.full(5, np.sqrt(scale)))


def test_residual_recipe_addback_and_disjoint_validation_calibration():
    rng = np.random.default_rng(42)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, 1500)))
    market = MarketSeries(
        np.arange(len(close), dtype=np.int64) * 60_000_000_000,
        close,
        close * 1.01,
        close * 0.99,
        close,
        rng.uniform(1.0, 100.0, len(close)),
    )
    config = RunConfig(
        target_mode="log_realized_volatility",
        input_features=10,
        window_size=7,
        horizon=5,
        hidden_sizes=(8, 4),
        epochs=3,
        min_epochs=1,
        patience=3,
        batch_size=64,
    )
    data = prepare_data(market, config)

    # Train-only OLS residualization ignores validation target perturbations.
    _, ols_a = make_residual_data(data, config, market.close)
    perturbed = replace(
        data, validation=replace(data.validation, targets=data.validation.targets + 100.0)
    )
    _, ols_b = make_residual_data(perturbed, config, market.close)
    np.testing.assert_array_equal(ols_a.coefficients, ols_b.coefficients)

    # Calibrated recipe uses disjoint validation prefix for selection and suffix for conformal.
    fitted = train_residual_recipe(config, market, calibrate_tail_fraction=0.5)
    assert fitted.calibration is not None
    validation = fitted.predict(market.close, "validation")
    test = fitted.predict(market.close, "test")
    sel_count = fitted.train_result.validation.metrics["sample_count"]
    assert 0 < sel_count < len(validation.target)
    z = (validation.target - validation.location) / np.sqrt(validation.total_variance)
    expected_cal = calibrate_intervals(
        test.location, np.sqrt(test.total_variance), z[sel_count:], tail_fraction=1.0
    )
    assert fitted.calibration.scale == expected_cal.scale
    assert fitted.calibration.multipliers == expected_cal.multipliers

    # Add-back recovers original normalized target units exactly.
    residual = fitted.train_result.data
    inputs, static_inputs, target = _normalized_tensors(residual.test, residual)
    raw_pred = predict_split(
        fitted.model,
        inputs,
        target,
        config.batch_size,
        torch.device("cpu"),
        static_inputs=static_inputs,
    )
    ratio = residual.normalizer.target_scale / fitted.data.normalizer.target_scale
    np.testing.assert_array_equal(
        test.location,
        fitted.rv_ols.predict(market.close, fitted.data.test.end_bar)
        + raw_pred.location * ratio,
    )

    # Uncalibrated recipe matches direct train_model bitwise.
    uncal = train_residual_recipe(
        config, market.close, data=data, calibrate_tail_fraction=None
    )
    direct = train_model(config, uncal.train_result.data, close=market.close)
    assert uncal.calibration is None
    assert direct.best_epoch == uncal.train_result.best_epoch
    for k, v in uncal.model.state_dict().items():
        assert torch.equal(v, direct.model.state_dict()[k])
