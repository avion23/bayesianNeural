import torch

from bayesian_neural.model import (
    BayesianReturnModel,
    FullCovarianceGaussianHead,
)
from bayesian_neural.probability import student_t_expected_nll_upper_bound


def test_full_covariance_head_matches_matrix_algebra_and_torch_kl():
    torch.manual_seed(4)
    head = FullCovarianceGaussianHead(
        3, prior_std=0.7, posterior_std_init=0.4
    ).double()
    with torch.no_grad():
        head.mean.copy_(torch.randn_like(head.mean) * 0.2)
        head.raw_scale_tril.add_(torch.randn_like(head.raw_scale_tril) * 0.05)
    features = torch.randn(7, 3, dtype=torch.float64)
    mean, variance = head.moments(features)
    augmented = torch.cat((features, torch.ones(7, 1, dtype=torch.float64)), 1)
    scale_tril = head.scale_tril()
    expected_mean = augmented @ head.mean
    expected_variance = (augmented @ scale_tril).square().sum(1)
    torch.testing.assert_close(mean, expected_mean)
    torch.testing.assert_close(variance, expected_variance)

    posterior = torch.distributions.MultivariateNormal(
        head.mean, scale_tril=scale_tril
    )
    prior = torch.distributions.MultivariateNormal(
        torch.zeros_like(head.mean),
        covariance_matrix=torch.eye(head.dimension, dtype=torch.float64) * 0.7**2,
    )
    expected_kl = torch.distributions.kl_divergence(posterior, prior)
    torch.testing.assert_close(head.kl_divergence(), expected_kl)


def _model():
    return BayesianReturnModel(
        window_size=3,
        num_features=5,
        hidden_sizes=(10, 6),
        activation="silu",
        prior_std=0.2,
        posterior_std_init=0.2,
        student_t_df=5.0,
        minimum_scale=1e-4,
    )


def test_likelihood_and_kl_reach_every_posterior_parameter():
    torch.manual_seed(11)
    model = _model()
    inputs = torch.randn(17, 3, 5)
    target = torch.randn(17)
    output = model(inputs)
    loss = student_t_expected_nll_upper_bound(
        output.location,
        output.conditional_scale,
        output.degrees_of_freedom,
        target,
        output.location_variance,
    ) + output.kl_divergence / len(target)
    loss.backward()
    for name, parameter in model.location_head.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name
        assert parameter.grad.abs().sum() > 0.0, name


def test_prediction_is_deterministic_and_variances_are_consistent():
    torch.manual_seed(12)
    model = _model()
    inputs = torch.randn(9, 3, 5)
    first = model.predict(inputs)
    second = model.predict(inputs)
    for field in first.__dataclass_fields__:
        torch.testing.assert_close(
            getattr(first, field), getattr(second, field), rtol=0, atol=0
        )
    torch.testing.assert_close(
        first.total_variance,
        first.aleatoric_variance + first.location_variance,
    )
    assert (first.conditional_scale > 0.0).all()
