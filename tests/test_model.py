from pathlib import Path

import torch

from bayesian_neural.model import BayesianReturnModel
from bayesian_neural.probability import (
    solve_normal_inverse_gamma_posterior,
)


def _model():
    return BayesianReturnModel(
        window_size=4,
        num_features=5,
        hidden_sizes=(12, 6),
        activation="silu",
        prior_precision_init=3.0,
        minimum_relative_noise_std=0.05,
    )


def test_prediction_matches_exact_conditioning_and_is_deterministic():
    torch.manual_seed(10)
    model = _model().double()
    train = torch.randn(20, 4, 5, dtype=torch.float64)
    target = torch.randn(20, dtype=torch.float64)
    design, relative_noise, _ = model.design_and_noise(train)
    inverse = relative_noise.square().reciprocal()
    alpha = model.prior_precision()
    precision = torch.diag(alpha) + design.T @ (inverse[:, None] * design)
    information = design.T @ (inverse * target)
    posterior = solve_normal_inverse_gamma_posterior(
        precision,
        information,
        torch.sum(inverse * target.square()),
        torch.log(relative_noise.square()).sum(),
        alpha,
        2.5,
        1.5,
        len(target),
    )
    model.set_posterior(
        posterior.mean,
        posterior.precision_cholesky,
        posterior.variance_shape,
        posterior.variance_scale,
    )
    test = torch.randn(7, 4, 5, dtype=torch.float64)
    first = model.predict(test)
    second = model.predict(test)
    for field in first.__dataclass_fields__:
        torch.testing.assert_close(
            getattr(first, field), getattr(second, field), rtol=0, atol=0
        )
    torch.testing.assert_close(
        first.total_variance,
        first.epistemic_variance + first.aleatoric_variance,
    )
    torch.testing.assert_close(
        first.total_variance,
        first.predictive_scale.square()
        * first.degrees_of_freedom
        / (first.degrees_of_freedom - 2.0),
    )
    assert (first.total_std > 0.0).all()
    assert first.degrees_of_freedom > 2.0


def test_feature_scale_is_fixed_without_zero_center_projection():
    torch.manual_seed(4)
    model = _model()
    features = model.features(torch.randn(11, 4, 5))
    rms = torch.sqrt(features.square().mean(dim=1))
    torch.testing.assert_close(rms, torch.ones_like(rms), rtol=2e-6, atol=2e-6)
    assert torch.any(features.sum(dim=1).abs() > 1e-4)


def test_ard_prior_is_positive_and_covers_bias():
    model = _model()
    precision = model.prior_precision()
    assert precision.shape == (model.feature_width + 1,)
    assert torch.all(precision > 0.0)


def test_repository_contains_no_sampling_inference_path():
    root = Path(__file__).resolve().parents[1] / "bayesian_neural"
    forbidden = (
        "monte_carlo",
        "mc_dropout",
        ".sample(",
        ".rsample(",
    )
    violations = []
    for path in root.glob("*.py"):
        source = path.read_text(encoding="utf-8").lower()
        for token in forbidden:
            if token.lower() in source:
                violations.append(f"{path.name}: {token}")
    assert not violations, "\n".join(violations)
