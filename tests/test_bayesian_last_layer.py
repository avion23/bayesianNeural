import copy

import numpy as np
import torch
from scipy.special import roots_hermite

from src.bayesian_last_layer import BayesianReturnModel
from src.probabilistic import student_t_nll, student_t_variational_nll_bound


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

    samples = (
        location.numpy()[:, None]
        + np.sqrt(2.0 * variance.numpy()[:, None]) * nodes[None, :]
    )
    targets = target.numpy()[:, None]
    scales = scale.numpy()[:, None]
    nu = float(df)
    per_sample_nll = (
        torch.lgamma(df / 2.0).item()
        - torch.lgamma((df + 1.0) / 2.0).item()
        + 0.5 * np.log(nu * np.pi)
        + np.log(scales)
        + 0.5 * (nu + 1.0)
        * np.log1p(((targets - samples) / scales) ** 2 / nu)
    )
    expected_nll = (per_sample_nll * weights).sum(axis=1) / np.sqrt(np.pi)
    bound = student_t_variational_nll_bound(
        location, scale, df, target, variance
    )
    assert float(bound) >= float(expected_nll.mean()) - 1e-12


def test_bayesian_last_layer_moments_match_closed_form():
    model = BayesianReturnModel(
        window_size=2,
        bnn_sizes=[3, 2],
        num_features=2,
        activation="tanh",
        prior_std=0.7,
    )
    x = torch.randn(5, 2, 2)
    features = model._features(x)
    mean, variance = model.location_head.forward_probabilistic_deterministic(features)
    layer = model.location_head
    weight_var = (layer.std_floor + torch.nn.functional.softplus(layer.weight_rho)).square()
    bias_var = (layer.std_floor + torch.nn.functional.softplus(layer.bias_rho)).square()
    expected_mean = features @ layer.weight_mu.T + layer.bias_mu
    expected_variance = features.square() @ weight_var.T + bias_var
    torch.testing.assert_close(mean, expected_mean)
    torch.testing.assert_close(variance, expected_variance)


def test_training_objective_reaches_every_bayesian_parameter():
    model = BayesianReturnModel(
        window_size=3, bnn_sizes=[7, 4, 2], num_features=2, activation="silu"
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
        window_size=3, bnn_sizes=[8, 4, 2], num_features=2, activation="relu"
    )
    x = torch.randn(6, 3, 2)
    first = model.predict_with_pfp(x, include_intervals=False)
    second = model.predict_with_pfp(x, include_intervals=False)
    assert first.keys() == second.keys()
    for key in first:
        torch.testing.assert_close(first[key], second[key], rtol=0, atol=0)
    torch.testing.assert_close(first["p_up"] + first["p_down"], torch.ones_like(first["p_up"]))
    assert (first["epistemic_var"] >= 0).all()
    assert (first["aleatoric_var"] > 0).all()


def test_eval_prediction_does_not_change_training_gradients():
    torch.manual_seed(13)
    first = BayesianReturnModel(
        window_size=2, bnn_sizes=[5, 2], num_features=2, activation="silu"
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
