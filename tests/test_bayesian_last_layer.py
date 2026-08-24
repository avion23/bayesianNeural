import copy

import numpy as np
import torch
from scipy.special import roots_hermite

from src.bayesian_last_layer import BayesianReturnModel
from src.probabilistic import student_t_nll, student_t_variational_nll_bound
from src.utils import compute_loss
from src.target_distribution import (
    denormalize_predictive_distribution,
    denormalize_target,
)


def test_variational_bound_equals_nll_at_zero_epistemic_variance():
    location = torch.tensor([-0.2, 0.5, 1.1], dtype=torch.float64)
    scale = torch.tensor([0.4, 0.8, 1.2], dtype=torch.float64)
    target = torch.tensor([0.1, -0.4, 0.9], dtype=torch.float64)
    df = torch.tensor(4.5, dtype=torch.float64)
    expected = student_t_nll(location, scale, df, target)
    actual = student_t_variational_nll_bound(
        location, scale, df, target, torch.zeros_like(location)
    )
    torch.testing.assert_close(actual, expected, rtol=1e-15, atol=1e-15)


def test_variational_bound_dominates_deterministic_quadrature():
    nodes, weights = roots_hermite(128)
    location = torch.tensor([0.2, -0.4], dtype=torch.float64)
    variance = torch.tensor([0.3, 1.2], dtype=torch.float64)
    scale = torch.tensor([0.7, 0.35], dtype=torch.float64)
    target = torch.tensor([1.0, -1.7], dtype=torch.float64)
    df = torch.tensor(3.7, dtype=torch.float64)

    points = (
        location.numpy()[:, None]
        + np.sqrt(2.0 * variance.numpy()[:, None]) * nodes[None, :]
    )
    targets = target.numpy()[:, None]
    scales = scale.numpy()[:, None]
    nu = float(df)
    per_point_nll = (
        torch.lgamma(df / 2.0).item()
        - torch.lgamma((df + 1.0) / 2.0).item()
        + 0.5 * np.log(nu * np.pi)
        + np.log(scales)
        + 0.5 * (nu + 1.0)
        * np.log1p(((targets - points) / scales) ** 2 / nu)
    )
    expected_nll = (per_point_nll * weights).sum(axis=1) / np.sqrt(np.pi)
    bound = student_t_variational_nll_bound(
        location, scale, df, target, variance
    )
    assert float(bound) >= float(expected_nll.mean()) - 1e-12


def test_target_affine_transform_preserves_distribution_and_zero_event():
    normalized = {
        "location": torch.tensor([[0.0]]),
        "mean": torch.tensor([[0.0]]),
        "student_t_scale": torch.tensor([[0.5]]),
        "total_std": torch.tensor([[0.7]]),
        "aleatoric_var": torch.tensor([[0.2]]),
        "epistemic_var": torch.tensor([[0.3]]),
        "total_var": torch.tensor([[0.5]]),
        "student_t_df": torch.tensor(4.0),
        "pred_interval_95": {
            "lower": torch.tensor([[-1.0]]),
            "upper": torch.tensor([[1.0]]),
        },
    }
    raw = denormalize_predictive_distribution(normalized, 0.1, 0.2)
    torch.testing.assert_close(raw["mean"], torch.tensor([[0.1]]))
    torch.testing.assert_close(raw["student_t_scale"], torch.tensor([[0.1]]))
    torch.testing.assert_close(raw["total_var"], torch.tensor([[0.02]]))
    torch.testing.assert_close(
        raw["pred_interval_95"]["lower"], torch.tensor([[-0.1]])
    )
    torch.testing.assert_close(
        raw["pred_interval_95"]["upper"], torch.tensor([[0.3]])
    )
    assert raw["p_up"].item() > 0.5
    torch.testing.assert_close(
        raw["p_up"] + raw["p_down"], torch.ones_like(raw["p_up"])
    )
    target = denormalize_target(torch.tensor([0.5]), 0.1, 0.2)
    torch.testing.assert_close(target, torch.tensor([0.2]))


def test_full_covariance_head_moments_match_closed_form():
    model = BayesianReturnModel(
        window_size=2,
        hidden_sizes=[3, 2],
        num_features=2,
        activation="tanh",
        prior_std=0.7,
    )
    x = torch.randn(5, 2, 2)
    features = model._features(x)
    mean, variance = model.location_head.forward_probabilistic_deterministic(features)
    augmented = torch.cat((features, torch.ones_like(features[:, :1])), dim=1)
    scale_tril = model.location_head.scale_tril()
    expected_mean = augmented @ model.location_head.mean
    expected_variance = (augmented @ scale_tril).square().sum(dim=1)
    torch.testing.assert_close(mean.squeeze(1), expected_mean)
    torch.testing.assert_close(variance.squeeze(1), expected_variance)
    assert model.location_head.raw_scale_tril.numel() > model.location_head.dimension


def test_training_objective_reaches_every_bayesian_parameter():
    model = BayesianReturnModel(
        window_size=3, hidden_sizes=[7, 4, 2], num_features=2, activation="silu"
    )
    output = model.forward_pfp_train(torch.randn(11, 3, 2))
    target = torch.randn(11)
    loss = student_t_variational_nll_bound(
        output["location"].squeeze(-1),
        output["conditional_student_t_scale"].squeeze(-1),
        output["student_t_df"],
        target,
        output["epistemic_var"].squeeze(-1),
    ) + output["kl"] / 11
    loss.backward()

    for name, parameter in model.location_head.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name
        assert parameter.grad.abs().sum() > 0, name


def test_prediction_is_single_pass_deterministic_and_complementary():
    model = BayesianReturnModel(
        window_size=3, hidden_sizes=[8, 4, 2], num_features=2, activation="relu"
    )
    x = torch.randn(6, 3, 2)
    first = model.predict_with_pfp(x, include_intervals=False)
    second = model.predict_with_pfp(x, include_intervals=False)
    assert first.keys() == second.keys()
    for key in first:
        torch.testing.assert_close(first[key], second[key], rtol=0, atol=0)
    raw = denormalize_predictive_distribution(first, 0.0, 1.0)
    torch.testing.assert_close(
        raw["p_up"] + raw["p_down"], torch.ones_like(raw["p_up"])
    )
    assert (first["epistemic_var"] >= 0).all()
    assert (first["aleatoric_var"] > 0).all()
    torch.testing.assert_close(
        first["total_var"],
        first["epistemic_var"] + first["aleatoric_var"],
    )


def test_posthoc_calibration_does_not_change_training_objective():
    torch.manual_seed(19)
    model = BayesianReturnModel(
        window_size=2, hidden_sizes=[5, 3], num_features=2, activation="silu"
    )
    x = torch.randn(9, 2, 2)
    target = torch.randn(9)
    before, _ = compute_loss(model.forward_pfp_train(x), target)
    model.uncertainty_scale.fill_(4.0)
    after, _ = compute_loss(model.forward_pfp_train(x), target)
    torch.testing.assert_close(before, after, rtol=0, atol=0)


def test_eval_prediction_does_not_change_training_gradients():
    torch.manual_seed(13)
    first = BayesianReturnModel(
        window_size=2, hidden_sizes=[5, 2], num_features=2, activation="silu"
    )
    second = copy.deepcopy(first)
    x = torch.randn(7, 2, 2)
    target = torch.randn(7)
    second.predict_with_pfp(x, include_intervals=False)

    for model in (first, second):
        output = model.forward_pfp_train(x)
        loss = student_t_variational_nll_bound(
            output["location"].squeeze(-1),
            output["conditional_student_t_scale"].squeeze(-1),
            output["student_t_df"],
            target,
            output["epistemic_var"].squeeze(-1),
        ) + output["kl"] / len(target)
        loss.backward()

    for (name_a, parameter_a), (name_b, parameter_b) in zip(
        first.named_parameters(), second.named_parameters()
    ):
        assert name_a == name_b
        torch.testing.assert_close(parameter_a.grad, parameter_b.grad, rtol=0, atol=0)
