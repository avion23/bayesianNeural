import torch

from src.models import BNN, NPNActivation, VariationalLayer, npn_moments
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


def test_variational_layer_probabilistic_shapes():
    layer = VariationalLayer(10, 4)
    mean = torch.randn(6, 10)
    var = torch.rand(6, 10)

    out_mean, out_var = layer.forward_probabilistic(mean, var)

    assert out_mean.shape == (6, 4)
    assert out_var.shape == (6, 4)
    assert (out_var >= 0).all()


def test_variational_layer_forward_returns_actual_kl():
    layer = VariationalLayer(10, 4)
    x = torch.randn(6, 10)

    _, forward_kl = layer(x, sample=True)
    posterior_kl = layer.kl_divergence()

    # forward() now returns actual KL for proper backpropagation
    assert forward_kl.item() > 0.0
    assert posterior_kl.item() > 0.0
    # They should be the same value
    assert abs(forward_kl.item() - posterior_kl.item()) < 1e-5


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
        "total_var",
        "total_std",
        "pred_interval_95",
        "pred_interval_80",
    }
    assert result["mean"].shape == (3, 1)
    assert result["total_std"].shape == (3, 1)
    assert (result["epistemic_var"] >= 0).all()
    assert (result["aleatoric_var"] >= 0).all()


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

    result = sample_predictions(model, x, n_samples=3)

    assert result["mean"].shape == (2, 1)
    assert "samples" not in result
