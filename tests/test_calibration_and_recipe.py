"""Split-conformal calibration invariants."""

from __future__ import annotations

import math

import numpy as np
import pytest

from bayesian_neural.engine import (
    LogVarianceCalibrator,
    apply_log_variance_calibrator,
    calibrate_intervals,
    conformal_multipliers,
    evaluate_variance_calibration,
    fit_dispersion_scale,
    fit_log_variance_calibrator,
)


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


def test_log_variance_calibrator_recovers_misscaled_variance_out_of_sample() -> None:
    rng = np.random.default_rng(2026)
    n_train, n_test = 4_000, 3_000

    def _draw(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        pred_mean = rng.normal(0.0, 0.01, size=n)
        pred_var = np.exp(rng.uniform(-9.0, -5.0, size=n))
        true_var = np.exp(0.8 + 1.55 * np.log(pred_var))
        target = pred_mean + np.sqrt(true_var) * rng.normal(0.0, 1.0, size=n)
        return pred_mean, pred_var, target, true_var

    tr_mu, tr_var, tr_y, _ = _draw(n_train)
    te_mu, te_var, te_y, te_true_var = _draw(n_test)

    cal = fit_log_variance_calibrator(tr_mu, tr_var, tr_y)
    assert isinstance(cal, LogVarianceCalibrator)
    assert cal.intercept == pytest.approx(0.8, abs=0.25)
    assert cal.slope == pytest.approx(1.55, abs=0.05)
    assert cal.scale == 1.0

    cal_var = apply_log_variance_calibrator(te_var, cal)
    assert np.all(np.isfinite(cal_var)) and np.all(cal_var > 0.0)
    assert np.corrcoef(np.log(cal_var), np.log(te_true_var))[0, 1] > 0.999

    raw_nll = float(0.5 * np.mean(np.log(te_var) + ((te_y - te_mu) ** 2) / te_var))
    cal_nll = float(0.5 * np.mean(np.log(cal_var) + ((te_y - te_mu) ** 2) / cal_var))
    assert cal_nll < raw_nll - 0.1

    raw_eval = evaluate_variance_calibration(te_mu, te_var, te_y)
    cal_eval = evaluate_variance_calibration(te_mu, cal_var, te_y)
    assert cal_eval["ence"] < 0.05
    assert cal_eval["ence"] < raw_eval["ence"]
    assert cal_eval["homoscedastic_oracle_delta_nll"] == pytest.approx(
        cal_eval["homoscedastic_delta_nll"]
    )
    assert cal_eval["homoscedastic_oracle_delta_nll"] < 0.0

    scaled = apply_log_variance_calibrator(te_var, LogVarianceCalibrator(0.0, 1.0, scale=2.5))
    np.testing.assert_allclose(scaled, 2.5 * te_var)

    with pytest.raises(ValueError, match="slope"):
        LogVarianceCalibrator(0.0, 0.0)
    with pytest.raises(ValueError, match="intercept"):
        LogVarianceCalibrator(float("nan"), 1.0)
    with pytest.raises(ValueError, match="non-negative"):
        fit_log_variance_calibrator(np.zeros(4), np.array([1.0, -0.1, 1.0, 1.0]), np.zeros(4))
    with pytest.raises(ValueError, match="equal lengths"):
        fit_log_variance_calibrator(np.zeros(3), np.ones(4), np.zeros(3))


def test_ence_uses_root_mean_variance_rmv() -> None:
    # Single bin with two variances (1.0, 9.0): mean(var)=5 -> RMV=sqrt(5), mean(std)=2.
    # Choose errors with MSE = 5.0 so RMSE = sqrt(5) == RMV -> exact ENCE == 0.0.
    mu = np.zeros(2)
    var = np.array([1.0, 9.0])
    y = np.array([math.sqrt(5.0), -math.sqrt(5.0)])
    metrics = evaluate_variance_calibration(mu, var, y, bins=1)
    assert metrics["ence"] == pytest.approx(0.0, abs=1e-12)
    assert metrics["homoscedastic_oracle_delta_nll"] == pytest.approx(
        metrics["homoscedastic_delta_nll"]
    )
