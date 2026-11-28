import math

import torch

from bayesian_neural.model import (
    LOG_VARIANCE_MIN,
    LOG_VARIANCE_RANGE,
    BayesianLinear,
    BayesianReturnModel,
    NPNActivation,
)
from bayesian_neural.probability import (
    elbo_gaussian_nll,
    gaussian_crps,
    gaussian_nll,
    inverse_softplus,
    lognormal_aleatoric_moments,
    npn_moments,
    npn_offdiag_covariance,
)


def test_bayesian_linear_moments_match_factorized_formula():
    layer = BayesianLinear(2, 1, prior_std=1.0, rho_init=-3.0, std_floor=1e-6)
    with torch.no_grad():
        layer.weight_mu[:] = torch.tensor([[2.0, -1.0]])
        layer.bias_mu.zero_()
        layer.weight_rho[:] = inverse_softplus(0.2 - 1e-6)
        layer.bias_rho[:] = inverse_softplus(0.1 - 1e-6)
    mean, variance = layer.forward_moments(
        torch.tensor([[3.0, 4.0]]), torch.tensor([[0.5, 0.25]])
    )
    expected_variance = (
        0.5 * (2.0**2 + 0.2**2)
        + 0.25 * (1.0 + 0.2**2)
        + 3.0**2 * 0.2**2
        + 4.0**2 * 0.2**2
        + 0.1**2
    )
    assert mean.item() == 2.0
    assert variance.item() == torch.tensor(expected_variance).item()


def test_npn_moments_and_model_uncertainty_decomposition():
    mean = torch.tensor([-0.7, 0.0, 1.3])
    variance = torch.tensor([0.02, 0.4, 2.0])
    actual = npn_moments(mean, variance)
    expected = NPNActivation()(mean)
    assert torch.isfinite(actual[0]).all() and torch.isfinite(actual[1]).all()
    deterministic_mean, deterministic_variance = npn_moments(
        mean, torch.zeros_like(mean)
    )
    torch.testing.assert_close(deterministic_mean, expected)
    torch.testing.assert_close(deterministic_variance, torch.zeros_like(mean))
    assert expected.shape == actual[0].shape

    model = BayesianReturnModel(window_size=3, num_features=6)
    inputs = torch.randn(4, 3, 6)
    output = model(inputs)
    output_mean, output_variance = model._moments(inputs)
    expected_aleatoric, var_log_var = lognormal_aleatoric_moments(
        output_mean[:, 1],
        output_variance[:, 1],
        log_min=LOG_VARIANCE_MIN,
        log_range=LOG_VARIANCE_RANGE,
        variance_floor=model.variance_floor,
    )
    assert torch.all(var_log_var >= 0.0)
    torch.testing.assert_close(output.aleatoric_variance, expected_aleatoric)
    # Exact bivariate Weierstrass off-diagonal covariance vanishes at zero input cov
    # and matches Monte Carlo covariance on correlated inputs.
    z_mu = torch.tensor([[0.6, -0.4]])
    z_var = torch.tensor([[0.5, 0.8]])
    zero_cov = torch.zeros((1, 2, 2), dtype=torch.float32)
    assert float(
        npn_offdiag_covariance(z_mu, z_var, zero_cov).abs().max()
    ) == 0.0
    corr_cov = torch.tensor([[[0.5, 0.35], [0.35, 0.8]]])
    exact_cov = npn_offdiag_covariance(z_mu, z_var, corr_cov)[0, 0, 1]
    gen = torch.Generator().manual_seed(7)
    chol = torch.linalg.cholesky(corr_cov[0])
    draws = z_mu + torch.randn((50_000, 2), generator=gen) @ chol.T
    acts = NPNActivation()(draws)
    mc_cov = ((acts[:, 0] - acts[:, 0].mean()) * (acts[:, 1] - acts[:, 1].mean())).mean()
    torch.testing.assert_close(exact_cov, mc_cov, rtol=0.03, atol=0.01)
    torch.testing.assert_close(
        output.total_variance,
        output.aleatoric_variance + output.epistemic_variance,
    )
    assert torch.all(output.aleatoric_variance > 0.0)
    assert torch.all(output.epistemic_variance >= 0.0)
    # Zero epistemic variance makes elbo_gaussian_nll equal gaussian_nll.
    y = torch.randn(4)
    torch.testing.assert_close(
        elbo_gaussian_nll(output.mean, output.aleatoric_variance, torch.zeros(4), y),
        gaussian_nll(output.mean, output.aleatoric_variance, y),
    )


def test_analytical_nll_crps_and_kl_reach_all_posterior_scales():
    torch.manual_seed(3)
    model = BayesianReturnModel(window_size=3, num_features=6)
    output = model(torch.randn(8, 3, 6))
    target = torch.randn(8)
    loss = gaussian_nll(output.mean, output.total_variance, target)
    loss = loss + 1e-3 * model.kl_divergence()
    loss.backward()
    rho_gradients = [
        parameter.grad for name, parameter in model.named_parameters() if "rho" in name
    ]
    assert rho_gradients and all(value is not None for value in rho_gradients)
    assert all(
        torch.isfinite(value).all() and value.abs().sum() > 0 for value in rho_gradients
    )
    assert torch.isfinite(gaussian_crps(output.mean, output.total_std, target)).all()


def test_likelihood_reaches_log_variance_head_scales():
    torch.manual_seed(13)
    model = BayesianReturnModel(window_size=3, num_features=6)
    inputs = torch.randn(8, 3, 6)
    output = model(inputs)
    gaussian_nll(output.mean, output.total_variance, torch.full((8,), 2.0)).backward()
    variance_head = model.bnn_layers[-1]
    assert variance_head.weight_rho.grad[1].abs().sum() > 0.0
    assert variance_head.bias_rho.grad[1].abs() > 0.0


def test_gaussian_nll_matches_scalar_formula():
    actual = gaussian_nll(
        torch.tensor([0.5], dtype=torch.float64),
        torch.tensor([2.0], dtype=torch.float64),
        torch.tensor([1.5], dtype=torch.float64),
    )
    expected = 0.5 * (math.log(2.0 * math.pi * 2.0) + 1.0 / 2.0)
    assert actual.item() == expected
