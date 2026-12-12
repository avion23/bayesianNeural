"""Split-conformal calibration invariants."""

from __future__ import annotations

import numpy as np
import pytest

from bayesian_neural.engine import (
    calibrate_intervals,
    conformal_multipliers,
    fit_dispersion_scale,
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
