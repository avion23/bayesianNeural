import numpy as np
import torch
from scipy.stats import multivariate_t, t

from bayesian_neural.probability import (
    normal_inverse_gamma_negative_log_evidence,
    probability_positive,
    solve_normal_inverse_gamma_posterior,
    student_t_cdf,
    student_t_crps_numpy,
    student_t_predictive_parameters,
)


def _statistics(design, relative_noise, target, alpha):
    inverse_variance = relative_noise.square().reciprocal()
    gram = design.T @ (inverse_variance[:, None] * design)
    information = design.T @ (inverse_variance * target)
    target_square = torch.sum(inverse_variance * target.square())
    logdet = torch.log(relative_noise.square()).sum()
    precision = gram + torch.diag(alpha)
    return precision, information, target_square, logdet


def test_exact_evidence_matches_multivariate_student_t():
    torch.manual_seed(2)
    design = torch.randn(7, 4, dtype=torch.float64)
    relative_noise = torch.exp(torch.randn(7, dtype=torch.float64) * 0.15)
    target = torch.randn(7, dtype=torch.float64)
    alpha = torch.tensor([1.2, 1.7, 2.1, 3.0], dtype=torch.float64)
    a0 = 2.7
    b0 = 1.4
    precision, information, target_square, logdet = _statistics(
        design, relative_noise, target, alpha
    )
    actual = normal_inverse_gamma_negative_log_evidence(
        precision,
        information,
        target_square,
        logdet,
        alpha,
        a0,
        b0,
        len(target),
    )

    covariance_factor = (
        torch.diag(relative_noise.square())
        + design @ torch.diag(alpha.reciprocal()) @ design.T
    ).numpy()
    shape = (b0 / a0) * covariance_factor
    expected = -multivariate_t.logpdf(
        target.numpy(),
        loc=np.zeros(len(target)),
        shape=shape,
        df=2.0 * a0,
    )
    assert float(actual) == pytest_approx(expected, rel=2e-10, abs=2e-10)


def pytest_approx(value, *, rel=1e-12, abs=1e-12):
    import pytest

    return pytest.approx(value, rel=rel, abs=abs)


def test_posterior_and_predictive_match_direct_matrix_algebra():
    torch.manual_seed(3)
    design = torch.randn(12, 5, dtype=torch.float64)
    relative_noise = torch.exp(torch.randn(12, dtype=torch.float64) * 0.1)
    target = torch.randn(12, dtype=torch.float64)
    alpha = torch.tensor([1.1, 1.3, 1.7, 2.3, 3.1], dtype=torch.float64)
    a0 = 2.5
    b0 = 1.5
    precision, information, target_square, logdet = _statistics(
        design, relative_noise, target, alpha
    )
    posterior = solve_normal_inverse_gamma_posterior(
        precision,
        information,
        target_square,
        logdet,
        alpha,
        a0,
        b0,
        len(target),
    )
    expected_covariance_scale = torch.linalg.inv(precision)
    expected_mean = expected_covariance_scale @ information
    expected_shape = torch.tensor(a0 + len(target) / 2.0, dtype=torch.float64)
    expected_scale = torch.tensor(b0, dtype=torch.float64) + 0.5 * (
        target_square - information @ expected_mean
    )
    torch.testing.assert_close(posterior.mean, expected_mean)
    torch.testing.assert_close(posterior.variance_shape, expected_shape)
    torch.testing.assert_close(posterior.variance_scale, expected_scale)

    test_design = torch.randn(7, 5, dtype=torch.float64)
    test_noise = torch.exp(torch.randn(7, dtype=torch.float64) * 0.1)
    (
        location,
        predictive_scale,
        degrees_of_freedom,
        epistemic,
        aleatoric,
        total,
        leverage,
    ) = student_t_predictive_parameters(
        test_design,
        test_noise,
        posterior.mean,
        posterior.precision_cholesky,
        posterior.variance_shape,
        posterior.variance_scale,
    )
    expected_leverage = torch.sum(
        (test_design @ expected_covariance_scale) * test_design,
        dim=1,
    )
    expected_global_variance = expected_scale / (expected_shape - 1.0)
    torch.testing.assert_close(location, test_design @ expected_mean)
    torch.testing.assert_close(leverage, expected_leverage)
    torch.testing.assert_close(
        predictive_scale.square(),
        (expected_scale / expected_shape)
        * (test_noise.square() + expected_leverage),
    )
    torch.testing.assert_close(
        epistemic, expected_global_variance * expected_leverage
    )
    torch.testing.assert_close(
        aleatoric, expected_global_variance * test_noise.square()
    )
    torch.testing.assert_close(total, epistemic + aleatoric)
    torch.testing.assert_close(degrees_of_freedom, 2.0 * expected_shape)


def test_student_t_cdf_matches_scipy_and_probability_is_complementary():
    values = torch.linspace(-8.0, 8.0, 81, dtype=torch.float64)
    for df in (2.1, 3.0, 5.0, 30.0, 1001.0):
        actual = student_t_cdf(values, df).numpy()
        expected = t.cdf(values.numpy(), df=df)
        np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=3e-7)
        assert np.all(np.diff(actual) >= 0.0)
    location = torch.tensor([-1.0, 0.0, 1.0], dtype=torch.float64)
    scale = torch.tensor([0.5, 1.0, 2.0], dtype=torch.float64)
    probability = probability_positive(location, scale, 5.0)
    assert torch.all(probability[1:] > probability[:-1])
    assert probability[1].item() == 0.5


def test_student_t_crps_is_finite_and_nonnegative():
    value = student_t_crps_numpy(
        np.array([-1.0, 0.0, 1.0]),
        np.array([0.5, 1.0, 2.0]),
        5.0,
        np.zeros(3),
    )
    assert np.isfinite(value).all()
    assert (value >= 0.0).all()
