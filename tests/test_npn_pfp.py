import ast
import copy
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.models import BNN, NPNActivation, VariationalLayer, npn_moments
import src.models as models_module
from src.probabilistic import student_t_nll
from src.training.core import _batch_train_step, calibrate_uncertainty
from src.utils.general import sample_predictions


def test_npn_activation_shape_and_symmetry():
    act = NPNActivation()
    x = torch.randn(8, 16)

    assert act(x).shape == x.shape
    assert torch.allclose(act(x), act(-x))


def test_npn_moments_match_zero_variance_activation():
    mu = torch.tensor([0.0, 0.5, -1.0, 2.0])
    var = torch.zeros_like(mu)
    act = NPNActivation()

    mean, out_var = npn_moments(mu, var)

    assert torch.allclose(mean, act(mu), atol=1e-6)
    assert torch.allclose(out_var, torch.zeros_like(out_var), atol=1e-6)


def test_npn_moments_match_deterministic_gauss_hermite_quadrature():
    nodes, weights = np.polynomial.hermite.hermgauss(96)
    mu = torch.tensor([-2.0, -0.25, 0.0, 1.5], dtype=torch.float64)
    var = torch.tensor([1e-8, 0.05, 1.0, 4.0], dtype=torch.float64)
    mean, out_var = npn_moments(mu, var)

    x = mu.numpy()[:, None] + np.sqrt(2.0 * var.numpy()[:, None]) * nodes
    values = 1.0 - 2.0 * np.exp(-0.5 * x**2)
    reference_mean = (values * weights).sum(axis=1) / np.sqrt(np.pi)
    reference_second = (values**2 * weights).sum(axis=1) / np.sqrt(np.pi)

    np.testing.assert_allclose(mean.numpy(), reference_mean, rtol=2e-11, atol=2e-11)
    np.testing.assert_allclose(
        out_var.numpy(), reference_second - reference_mean**2,
        rtol=2e-7, atol=2e-12,
    )


def test_npn_variance_gradient_survives_near_deterministic_limit():
    mu = torch.tensor([0.7], dtype=torch.float64)
    var = torch.tensor([1e-9], dtype=torch.float64, requires_grad=True)
    _, out_var = npn_moments(mu, var)
    out_var.backward()
    assert torch.isfinite(var.grad).all()
    assert var.grad.abs().item() > 1e-3


def test_npn_float32_tiny_variance_retains_value_and_gradient():
    mu = torch.tensor([0.3, 0.7, 1.5], dtype=torch.float32)
    var = torch.full_like(mu, 1e-8, requires_grad=True)

    _, out_var = npn_moments(mu, var)
    out_var.sum().backward()

    mu64 = mu.double()
    var64 = var.detach().double().requires_grad_(True)
    _, reference = npn_moments(mu64, var64)
    reference.sum().backward()
    torch.testing.assert_close(out_var.double(), reference, rtol=2e-5, atol=1e-12)
    torch.testing.assert_close(var.grad.double(), var64.grad, rtol=2e-5, atol=2e-6)
    assert torch.all(out_var > 0)
    assert torch.isfinite(var.grad).all()


def test_npn_moments_are_finite_when_activation_is_saturated():
    mu = torch.tensor([-1e10, -1e3, 1e3, 1e10], requires_grad=True)
    var = torch.tensor([0.1, 1.0, 10.0, 100.0], requires_grad=True)

    mean, out_var = npn_moments(mu, var)
    (mean + out_var).sum().backward()

    assert torch.isfinite(mean).all()
    assert torch.isfinite(out_var).all()
    assert torch.isfinite(mu.grad).all()
    assert torch.isfinite(var.grad).all()
    assert torch.equal(mean, torch.ones_like(mean))
    assert torch.equal(out_var, torch.zeros_like(out_var))


def test_npn_moments_extreme_finite_inputs_have_finite_gradients():
    mu = torch.tensor([-1e30, 1e30], requires_grad=True)
    var = torch.tensor([0.1, 1e20], requires_grad=True)

    mean, out_var = npn_moments(mu, var)
    (mean + out_var).sum().backward()

    assert torch.isfinite(mean).all()
    assert torch.isfinite(out_var).all()
    assert torch.isfinite(mu.grad).all()
    assert torch.isfinite(var.grad).all()


def test_variational_layer_probabilistic_shapes():
    layer = VariationalLayer(10, 4)
    mean = torch.randn(6, 10)
    var = torch.rand(6, 10)

    out_mean, out_var = layer.forward_probabilistic(mean, var)

    assert out_mean.shape == (6, 4)
    assert out_var.shape == (6, 4)
    assert (out_var >= 0).all()


def test_deterministic_linear_specialization_matches_outputs_and_gradients():
    torch.manual_seed(19)
    fast = VariationalLayer(4, 3, rho_init=-2.0)
    general = copy.deepcopy(fast)
    x_fast = torch.randn(7, 4, requires_grad=True)
    x_general = x_fast.detach().clone().requires_grad_(True)

    fast_mean, fast_var = fast.forward_probabilistic_deterministic(x_fast)
    general_mean, general_var = general.forward_probabilistic(
        x_general, torch.zeros_like(x_general)
    )
    assert torch.equal(fast_mean, general_mean)
    assert torch.equal(fast_var, general_var)

    (fast_mean.sum() + fast_var.sum()).backward()
    (general_mean.sum() + general_var.sum()).backward()
    assert torch.equal(x_fast.grad, x_general.grad)
    for fast_param, general_param in zip(fast.parameters(), general.parameters()):
        assert torch.equal(fast_param.grad, general_param.grad)


def test_variational_linear_moments_match_closed_form_reference():
    layer = VariationalLayer(2, 1, std_floor=0.0)
    with torch.no_grad():
        layer.weight_mu.copy_(torch.tensor([[1.5, -0.5]]))
        layer.bias_mu.copy_(torch.tensor([0.25]))
        layer.weight_rho.copy_(torch.tensor([[-1.0, -0.25]]))
        layer.bias_rho.copy_(torch.tensor([-0.75]))
    mean = torch.tensor([[2.0, -1.0]])
    var = torch.tensor([[0.3, 0.7]])
    out_mean, out_var = layer.forward_probabilistic(mean, var)
    w_var = torch.nn.functional.softplus(layer.weight_rho).square()
    b_var = torch.nn.functional.softplus(layer.bias_rho).square()
    expected_mean = mean @ layer.weight_mu.T + layer.bias_mu
    expected_var = (
        var @ (w_var + layer.weight_mu.square()).T
        + mean.square() @ w_var.T + b_var
    )
    assert torch.allclose(out_mean, expected_mean)
    assert torch.allclose(out_var, expected_var)


def test_variational_layer_forward_returns_zero_kl():
    layer = VariationalLayer(10, 4)
    x = torch.randn(6, 10)

    _, forward_kl = layer(x)
    posterior_kl = layer.kl_divergence()

    # forward() returns _zero_kl (MC sampling removed, deterministic only)
    assert forward_kl.item() == 0.0
    # kl_divergence() returns actual analytical KL
    assert posterior_kl.item() > 0.0


def test_bnn_add_kl_grads_populates_rho_gradients():
    model = BNN(window_size=5, bnn_sizes=[8, 4, 2], activation="npn")
    x = torch.randn(3, 5, 5)
    target = torch.randn(3)

    outputs = model(x)
    loss = torch.nn.functional.mse_loss(outputs["mean"].squeeze(-1), target)
    loss.backward()
    model.add_kl_grads(1e-3)

    rho_grads = [
        p.grad for name, p in model.named_parameters()
        if "rho" in name
    ]
    assert all(grad is not None for grad in rho_grads)
    assert any(torch.any(grad != 0) for grad in rho_grads)


def test_predictive_likelihood_reaches_every_posterior_variance_parameter():
    torch.manual_seed(7)
    model = BNN(window_size=3, bnn_sizes=[6, 4, 2], num_features=2)
    x = torch.randn(8, 3, 2)
    target = torch.randn(8)
    outputs = model.forward_pfp_train(x)
    # Exclude KL to prove that the data likelihood itself trains every rho.
    loss = torch.nn.functional.gaussian_nll_loss(
        outputs["mean"].squeeze(-1), target,
        outputs["log_var"].squeeze(-1).exp(),
    )
    loss.backward()
    rho_grads = {
        name: parameter.grad for name, parameter in model.named_parameters()
        if "rho" in name
    }
    assert rho_grads
    assert all(gradient is not None for gradient in rho_grads.values())
    assert all(torch.isfinite(gradient).all() for gradient in rho_grads.values())
    assert all(gradient.abs().sum() > 0 for gradient in rho_grads.values())


def test_gaussian_kl_matches_torch_distribution_reference():
    layer = VariationalLayer(3, 2, prior_std=0.7)
    actual = layer.kl_divergence()
    w_std = layer.std_floor + torch.nn.functional.softplus(layer.weight_rho)
    b_std = layer.std_floor + torch.nn.functional.softplus(layer.bias_rho)
    q = torch.distributions.Normal(
        torch.cat((layer.weight_mu.flatten(), layer.bias_mu)),
        torch.cat((w_std.flatten(), b_std)),
    )
    p = torch.distributions.Normal(torch.zeros_like(q.loc), torch.full_like(q.scale, 0.7))
    expected = torch.distributions.kl_divergence(q, p).sum()
    assert torch.allclose(actual, expected, rtol=2e-6, atol=2e-6)


def test_bnn_pfp_output_contract():
    model = BNN(
        window_size=5,
        bnn_sizes=[8, 4, 2],
        prior_std=0.5,
        likelihood="gaussian",
        num_features=5,
        activation="npn",
    )
    x = torch.randn(3, 5, 5)

    result = model.predict_with_pfp(x)

    assert set(result) == {
        "mean",
        "epistemic_var",
        "aleatoric_var",
        "uncalibrated_total_var",
        "total_var",
        "total_std",
        "pred_interval_95",
        "pred_interval_80",
        "location",
        "student_t_df",
        "student_t_scale",
        "p_up",
        "p_down",
    }
    assert result["mean"].shape == (3, 1)
    assert result["total_std"].shape == (3, 1)
    assert (result["epistemic_var"] >= 0).all()
    assert (result["aleatoric_var"] >= 0).all()


def test_calibrated_total_variance_and_standard_deviation_are_consistent():
    model = BNN(window_size=2, bnn_sizes=[4, 2], num_features=2)
    model.uncertainty_scale.fill_(2.5)
    result = model.predict_with_pfp(torch.randn(3, 2, 2))
    assert torch.allclose(result["total_std"].square(), result["total_var"])
    assert torch.allclose(
        result["total_var"], result["uncalibrated_total_var"] * 2.5**2
    )


def test_calibration_restores_training_mode_when_data_are_insufficient():
    model = BNN(window_size=2, bnn_sizes=[4, 2], num_features=2).train()
    loader = DataLoader(
        TensorDataset(torch.randn(4, 2, 2), torch.randn(4)), batch_size=2
    )
    scale, score = calibrate_uncertainty(model, loader, "cpu")
    assert (scale, score) == (1.0, float("inf"))
    assert model.training


def test_sample_predictions_uses_pfp_for_npn():
    model = BNN(
        window_size=5,
        bnn_sizes=[8, 4, 2],
        prior_std=0.5,
        likelihood="gaussian",
        num_features=5,
        activation="npn",
    )
    x = torch.randn(2, 5, 5)

    with pytest.warns(DeprecationWarning, match="exactly one deterministic pass"):
        result = sample_predictions(model, x, n_samples=3)

    assert result["mean"].shape == (2, 1)
    assert "samples" not in result


def test_repository_forbids_dropout_and_repeated_model_inference():
    root = Path(__file__).resolve().parents[1]
    python_files = list((root / "src").rglob("*.py")) + list((root / "scripts").rglob("*.py"))
    forbidden_text = ("nn.Dropout", "F.dropout", "MC-dropout", "MC sampling")
    violations = []
    for path in python_files:
        source = path.read_text(encoding="utf-8")
        for token in forbidden_text:
            if token in source:
                violations.append(f"{path.relative_to(root)}: {token}")
        # The former stochastic inference implementations used this loop form.
        if "for _ in range(n_samples)" in source or "mc_means.append" in source:
            violations.append(f"{path.relative_to(root)}: repeated model inference")
        tree = ast.parse(source, filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, (ast.For, ast.AsyncFor)):
                continue
            if not isinstance(node.target, ast.Name) or node.target.id != "_":
                continue
            for nested in ast.walk(node):
                if isinstance(nested, ast.Call) and isinstance(nested.func, ast.Name):
                    if nested.func.id == "model":
                        violations.append(
                            f"{path.relative_to(root)}: model call in anonymous repetition loop"
                        )
    assert not violations, "\n".join(violations)


def test_batch_step_fails_fast_with_nonfinite_diagnostics():
    model = BNN(window_size=2, bnn_sizes=[4, 2], num_features=2)
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)
    x = torch.randn(3, 2, 2)
    target = torch.tensor([0.0, float("nan"), 1.0])
    with np.testing.assert_raises_regex(FloatingPointError, "likelihood=.*kl=.*beta"):
        _batch_train_step(
            model, optimizer, x, target, dataset_size=3, beta=0.25,
        )


def test_batch_step_names_nonfinite_gradient_parameter():
    model = BNN(window_size=2, bnn_sizes=[4, 2], num_features=2)
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)
    parameter = model.bnn_layers[0].weight_mu
    handle = parameter.register_hook(lambda gradient: gradient * float("nan"))
    try:
        with np.testing.assert_raises_regex(
            FloatingPointError, "bnn_layers.0.weight_mu"
        ):
            _batch_train_step(
                model, optimizer, torch.randn(3, 2, 2), torch.randn(3),
                dataset_size=3, beta=0.25,
            )
    finally:
        handle.remove()


def test_batch_step_rejects_nonfinite_gradient_during_fused_clipping():
    model = BNN(window_size=2, bnn_sizes=[4, 2], num_features=2)
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)
    parameter = model.bnn_layers[0].weight_mu
    handle = parameter.register_hook(lambda gradient: gradient * float("nan"))
    try:
        with np.testing.assert_raises_regex(
            FloatingPointError, "bnn_layers.0.weight_mu"
        ):
            _batch_train_step(
                model, optimizer, torch.randn(3, 2, 2), torch.randn(3),
                dataset_size=3, beta=0.25, config={"grad_clip": 1.0},
            )
    finally:
        handle.remove()


def test_training_forward_skips_unused_student_t_cdf(monkeypatch):
    model = BNN(window_size=2, bnn_sizes=[4, 2], num_features=2)

    def unexpected_cdf(*_args, **_kwargs):
        raise AssertionError("training density loss must not evaluate the CDF")

    monkeypatch.setattr(models_module, "_student_t_cdf_general", unexpected_cdf)
    output = model.forward_pfp_train(torch.randn(8, 2, 2))
    assert "p_up" not in output
    assert torch.isfinite(output["student_t_scale"]).all()


def test_probability_free_distribution_preserves_density_and_gradients():
    model = BNN(window_size=1, bnn_sizes=[2], num_features=1)
    target = torch.tensor([-0.2, 0.3])

    def density(include_probabilities):
        mean = torch.tensor([[-0.1], [0.2]], requires_grad=True)
        mean_var = torch.tensor([[0.02], [0.03]], requires_grad=True)
        raw_var = torch.tensor([[0.4], [-0.5]], requires_grad=True)
        result = model._return_distribution(
            mean, mean_var, raw_var,
            include_probabilities=include_probabilities,
        )
        loss = student_t_nll(
            result["location"].squeeze(-1),
            result["student_t_scale"].squeeze(-1),
            result["student_t_df"], target,
        )
        return result, torch.autograd.grad(loss, (mean, mean_var, raw_var))

    full, full_grads = density(True)
    fast, fast_grads = density(False)
    for key in (
        "location", "student_t_scale", "aleatoric_var", "epistemic_var",
        "total_var", "total_std",
    ):
        torch.testing.assert_close(fast[key], full[key], rtol=0.0, atol=0.0)
    for fast_grad, full_grad in zip(fast_grads, full_grads):
        torch.testing.assert_close(fast_grad, full_grad, rtol=0.0, atol=0.0)
