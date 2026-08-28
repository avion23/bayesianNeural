import numpy as np
import pytest
import torch
from scipy.stats import t

from bayesian_neural.probability import (
    filter_sequence,
    initial_dynamic_state,
    normal_inverse_gamma_negative_log_evidence,
    solve_static_posterior,
    student_t_cdf,
)


def test_static_evidence_equals_zero_process_prequential_product():
    torch.manual_seed(4)
    design = torch.randn(12, 4, dtype=torch.float64)
    target = torch.randn(12, dtype=torch.float64)
    relative_std = torch.exp(0.2 * torch.randn(12, dtype=torch.float64))
    prior = torch.full((4,), 3.0, dtype=torch.float64)
    inverse_variance = relative_std.square().reciprocal()
    gram = design.T @ (inverse_variance[:, None] * design)
    information = design.T @ (inverse_variance * target)
    target_square = torch.sum(inverse_variance * target.square())
    logdet = 2.0 * torch.log(relative_std).sum()
    posterior = solve_static_posterior(
        gram + torch.diag(prior),
        information,
        target_square,
        logdet,
        prior,
        2.5,
        1.5,
        len(target),
    )
    initial = initial_dynamic_state(
        4,
        prior,
        2.5,
        1.5,
        dtype=torch.float64,
        device=torch.device("cpu"),
    )
    _, final, prequential_nll = filter_sequence(
        design,
        relative_std,
        target,
        initial,
        process_variance=0.0,
        covariance_jitter=0.0,
    )
    torch.testing.assert_close(
        prequential_nll,
        posterior.negative_log_evidence,
        rtol=2e-10,
        atol=2e-10,
    )
    expected_covariance = torch.cholesky_inverse(posterior.precision_cholesky)
    torch.testing.assert_close(final.mean, posterior.mean, rtol=2e-10, atol=2e-10)
    torch.testing.assert_close(
        final.covariance_scale, expected_covariance, rtol=2e-10, atol=2e-10
    )
    torch.testing.assert_close(final.variance_shape, posterior.variance_shape)
    torch.testing.assert_close(final.variance_scale, posterior.variance_scale)


def test_process_noise_improves_adaptation_after_regime_shift():
    design = torch.ones(80, 1, dtype=torch.float64)
    target = torch.cat(
        (
            torch.ones(40, dtype=torch.float64),
            -torch.ones(40, dtype=torch.float64),
        )
    )
    relative_std = torch.full((80,), 0.15, dtype=torch.float64)
    initial = initial_dynamic_state(
        1,
        1.0,
        3.0,
        0.05,
        dtype=torch.float64,
        device=torch.device("cpu"),
    )
    static_prediction, _, _ = filter_sequence(
        design, relative_std, target, initial, 0.0, 0.0
    )
    dynamic_prediction, _, _ = filter_sequence(
        design, relative_std, target, initial, 0.05, 0.0
    )
    static_error = torch.abs(static_prediction.location[45:] - target[45:]).mean()
    dynamic_error = torch.abs(dynamic_prediction.location[45:] - target[45:]).mean()
    assert dynamic_error < static_error


def test_student_t_cdf_matches_scipy_across_heavy_and_gaussian_limits():
    values = torch.linspace(-10.0, 10.0, 401, dtype=torch.float64)
    for df in (2.0001, 2.5, 4.0, 20.0, 1001.0, 10_000.0, 100_000.0):
        actual = student_t_cdf(values, df).numpy()
        expected = t.cdf(values.numpy(), df=df)
        np.testing.assert_allclose(actual, expected, rtol=2e-9, atol=2e-10)
        assert np.all(np.diff(actual) >= 0.0)


def test_student_t_cdf_gradients_are_finite_in_center_and_tails():
    values = torch.tensor(
        [-1e20, -8.0, -0.1, 0.0, 0.1, 8.0, 1e20],
        dtype=torch.float64,
        requires_grad=True,
    )
    degrees_of_freedom = torch.tensor(100_000.0, dtype=torch.float64, requires_grad=True)
    probabilities = student_t_cdf(values, degrees_of_freedom)
    probabilities.sum().backward()
    assert torch.isfinite(probabilities).all()
    assert torch.isfinite(values.grad).all()
    assert torch.isfinite(degrees_of_freedom.grad)
    assert torch.all(probabilities[1:] >= probabilities[:-1])


def test_transition_steps_scale_process_uncertainty():
    design = torch.tensor([1.0, -0.5], dtype=torch.float64)
    relative_std = torch.tensor(0.2, dtype=torch.float64)
    state = initial_dynamic_state(
        2,
        4.0,
        3.0,
        0.5,
        dtype=torch.float64,
        device=torch.device("cpu"),
    )
    from bayesian_neural.probability import dynamic_predict

    ordinary, _ = dynamic_predict(
        design,
        relative_std,
        state,
        process_variance=0.04,
        transition_steps=1.0,
    )
    gap, _ = dynamic_predict(
        design,
        relative_std,
        state,
        process_variance=0.04,
        transition_steps=5.0,
    )
    assert gap.epistemic_variance > ordinary.epistemic_variance
    assert gap.scale > ordinary.scale


def test_joseph_update_preserves_covariance_psd_over_long_sequence():
    torch.manual_seed(31)
    dimension = 8
    design = torch.randn(500, dimension, dtype=torch.float64)
    target = torch.randn(500, dtype=torch.float64)
    relative_std = torch.exp(0.4 * torch.randn(500, dtype=torch.float64))
    transition = torch.linspace(1.0, 3.0, 500, dtype=torch.float64)
    state = initial_dynamic_state(
        dimension,
        3.0,
        3.0,
        0.5,
        dtype=torch.float64,
        device=torch.device("cpu"),
    )
    _, final, nll = filter_sequence(
        design,
        relative_std,
        target,
        state,
        process_variance=0.02,
        covariance_jitter=1e-12,
        transition_steps=transition,
    )
    covariance = 0.5 * (
        final.covariance_scale + final.covariance_scale.T
    )
    assert torch.isfinite(nll)
    assert torch.linalg.eigvalsh(covariance).min() >= -1e-11
    torch.testing.assert_close(
        final.covariance_scale,
        final.covariance_scale.T,
        rtol=0,
        atol=1e-12,
    )


def test_dynamic_state_rejects_indefinite_covariance_at_boundary():
    from bayesian_neural.probability import DynamicState

    state = DynamicState(
        mean=torch.zeros(2, dtype=torch.float64),
        covariance_scale=torch.tensor(
            [[1.0, 2.0], [2.0, 1.0]], dtype=torch.float64
        ),
        variance_shape=torch.tensor(3.0, dtype=torch.float64),
        variance_scale=torch.tensor(1.0, dtype=torch.float64),
    )
    try:
        state.validate(check_psd=True)
    except ValueError as error:
        assert "positive semidefinite" in str(error)
    else:
        raise AssertionError("indefinite dynamic covariance was accepted")


def test_beta_gamma_discount_keeps_tail_degrees_of_freedom_finite():
    discount = 0.95
    # Posterior-shape fixed point is 0.5 / (1-discount) = 10, so each
    # one-step prior has df = 2 * discount * 10 = 19.
    initial = initial_dynamic_state(
        1,
        2.0,
        10.0,
        2.0,
        dtype=torch.float64,
        device=torch.device("cpu"),
    )
    prediction, final, _ = filter_sequence(
        torch.ones(400, 1, dtype=torch.float64),
        torch.ones(400, dtype=torch.float64),
        torch.zeros(400, dtype=torch.float64),
        initial,
        process_variance=0.0,
        variance_discount=discount,
    )
    torch.testing.assert_close(
        prediction.degrees_of_freedom,
        torch.full((400,), 19.0, dtype=torch.float64),
        rtol=2e-14,
        atol=2e-14,
    )
    torch.testing.assert_close(
        final.variance_shape, torch.tensor(10.0, dtype=torch.float64)
    )


def test_beta_gamma_discount_adapts_predictive_scale_after_volatility_shock():
    initial = initial_dynamic_state(
        1,
        4.0,
        10.0,
        0.1,
        dtype=torch.float64,
        device=torch.device("cpu"),
    )
    target = torch.zeros(60, dtype=torch.float64)
    target[30] = 8.0
    prediction, _, _ = filter_sequence(
        torch.ones(60, 1, dtype=torch.float64),
        torch.ones(60, dtype=torch.float64),
        target,
        initial,
        process_variance=0.0,
        variance_discount=0.95,
    )
    assert prediction.scale[31] > 5.0 * prediction.scale[29]
    assert prediction.scale[40] > prediction.scale[29]


def test_conjugate_evidence_rejects_material_negative_schur_complement():
    with pytest.raises(FloatingPointError, match="negative conjugate residual"):
        normal_inverse_gamma_negative_log_evidence(
            posterior_precision=torch.eye(1, dtype=torch.float64),
            information=torch.tensor([10.0], dtype=torch.float64),
            weighted_target_square=torch.tensor(0.0, dtype=torch.float64),
            log_relative_variance_determinant=torch.tensor(0.0, dtype=torch.float64),
            prior_precision=torch.ones(1, dtype=torch.float64),
            variance_shape_prior=2.5,
            variance_scale_prior=1.5,
            sample_count=1,
        )


def test_student_t_cdf_supports_per_observation_degrees_of_freedom():
    values = torch.linspace(-7.0, 7.0, 257, dtype=torch.float64)
    degrees = torch.logspace(
        np.log10(2.05), np.log10(100_000.0), 257, dtype=torch.float64
    )
    actual = student_t_cdf(values, degrees).numpy()
    expected = t.cdf(values.numpy(), df=degrees.numpy())
    np.testing.assert_allclose(actual, expected, rtol=3e-9, atol=3e-10)


def test_prequential_density_trains_process_and_variance_discount_directly():
    torch.manual_seed(41)
    design = torch.randn(40, 3, dtype=torch.float64)
    target = torch.cat(
        (0.1 * torch.randn(20, dtype=torch.float64),
         1.5 * torch.randn(20, dtype=torch.float64))
    )
    relative_std = torch.ones(40, dtype=torch.float64)
    state = initial_dynamic_state(
        3,
        5.0,
        3.0,
        0.5,
        dtype=torch.float64,
        device=torch.device("cpu"),
    )
    process_variance = torch.tensor(0.01, dtype=torch.float64, requires_grad=True)
    discount = torch.tensor(0.95, dtype=torch.float64, requires_grad=True)
    from bayesian_neural.probability import filter_nll

    _, nll = filter_nll(
        design,
        relative_std,
        target,
        state,
        process_variance,
        variance_discount=discount,
    )
    nll.backward()
    assert torch.isfinite(process_variance.grad)
    assert torch.isfinite(discount.grad)
    assert process_variance.grad.abs() > 0.0
    assert discount.grad.abs() > 0.0
