import numpy as np
import torch
from scipy.special import roots_hermite
from scipy.stats import t

from bayesian_neural.probability import (
    student_t_cdf,
    student_t_expected_nll_upper_bound,
    student_t_nll,
)


def test_student_t_bound_equals_nll_without_epistemic_variance():
    location = torch.tensor([-0.4, 0.2, 1.1], dtype=torch.float64)
    scale = torch.tensor([0.3, 0.8, 1.4], dtype=torch.float64)
    target = torch.tensor([0.1, -0.5, 0.7], dtype=torch.float64)
    df = 4.5
    expected = student_t_nll(location, scale, df, target)
    actual = student_t_expected_nll_upper_bound(
        location, scale, df, target, torch.zeros_like(location)
    )
    torch.testing.assert_close(actual, expected, rtol=1e-15, atol=1e-15)


def test_student_t_bound_dominates_deterministic_gauss_hermite_reference():
    nodes, weights = roots_hermite(128)
    location = np.array([0.2, -0.4])
    variance = np.array([0.3, 1.2])
    scale = np.array([0.7, 0.35])
    target = np.array([1.0, -1.7])
    df = 3.7

    latent = location[:, None] + np.sqrt(2.0 * variance[:, None]) * nodes
    expected = -t.logpdf(
        target[:, None],
        df=df,
        loc=latent,
        scale=scale[:, None],
    )
    quadrature = (expected * weights).sum(axis=1) / np.sqrt(np.pi)
    bound = student_t_expected_nll_upper_bound(
        torch.tensor(location, dtype=torch.float64),
        torch.tensor(scale, dtype=torch.float64),
        df,
        torch.tensor(target, dtype=torch.float64),
        torch.tensor(variance, dtype=torch.float64),
    )
    assert float(bound) >= float(quadrature.mean()) - 1e-12


def test_student_t_cdf_matches_scipy_and_is_monotone():
    values = torch.linspace(-8.0, 8.0, 81, dtype=torch.float64)
    for df in (2.1, 3.0, 5.0, 30.0, 1001.0):
        actual = student_t_cdf(values, df).numpy()
        expected = t.cdf(values.numpy(), df=df)
        np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=3e-7)
        assert np.all(np.diff(actual) >= 0.0)
        assert actual[40] == np.float64(0.5) or np.isclose(actual[40], 0.5)


def test_unconditional_baseline_is_train_fitted_and_finite():
    from bayesian_neural.baseline import fit_unconditional_student_t

    rng = np.random.default_rng(21)
    target = rng.standard_t(df=5.0, size=500) * 0.7 + 0.2
    baseline = fit_unconditional_student_t(target, 5.0)
    assert np.isfinite(baseline.nll(target))
    assert baseline.scale > 0.0
    assert 0.0 < baseline.probability_up() < 1.0
