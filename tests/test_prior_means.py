"""Informative weight-prior means ("concept units"): mechanism and guards."""

import math

import numpy as np
import pytest
import torch

from bayesian_neural.config import RunConfig
from bayesian_neural.data import (
    ExampleSplit,
    MarketSeries,
    Normalizer,
    PreparedData,
    prepare_data,
)
from bayesian_neural.model import BayesianLinear, BayesianReturnModel
from bayesian_neural.training import build_model, train_model


def _tiny_layer(**kwargs) -> BayesianLinear:
    layer = BayesianLinear(
        3,
        2,
        prior_std=0.5,
        rho_init=-3.0,
        std_floor=1e-6,
        **kwargs,
    )
    with torch.no_grad():
        layer.weight_mu.copy_(torch.tensor([[0.1, -0.4, 0.8], [0.0, 0.3, -0.2]]))
        layer.bias_mu.copy_(torch.tensor([0.25, -0.1]))
        layer.weight_rho.fill_(-3.0)
        layer.bias_rho.fill_(-3.0)
    return layer


def _closed_form_kl(
    weight_mu: torch.Tensor,
    bias_mu: torch.Tensor,
    posterior_variance: torch.Tensor,
    weight_prior_variance: torch.Tensor,
    bias_prior_variance: torch.Tensor,
    weight_prior_mean: torch.Tensor | None,
) -> float:
    weight_shift = (
        weight_mu if weight_prior_mean is None else weight_mu - weight_prior_mean
    )
    weight_term = (
        0.5
        * (
            torch.log(weight_prior_variance / posterior_variance)
            + (posterior_variance + weight_shift.square()) / weight_prior_variance
            - 1.0
        ).sum()
    )
    bias_term = (
        0.5
        * (
            torch.log(bias_prior_variance / posterior_variance)
            + (posterior_variance + bias_mu.square()) / bias_prior_variance
            - 1.0
        ).sum()
    )
    return float(weight_term.detach() + bias_term.detach())


def test_default_path_state_dict_and_kl_are_unchanged():
    layer = _tiny_layer()
    # The historical state_dict schema must not gain keys on the default path
    # so existing checkpoints keep loading with strict=True.
    assert sorted(layer.state_dict()) == [
        "bias_mu",
        "bias_rho",
        "prior_std",
        "weight_mu",
        "weight_rho",
    ]
    assert layer.weight_prior_mean is None
    assert layer.weight_prior_std_map is None

    std = 1e-6 + torch.nn.functional.softplus(torch.tensor(-3.0))
    variance = std.square()
    prior_variance = torch.tensor(0.25)
    expected = _closed_form_kl(
        layer.weight_mu.detach(),
        layer.bias_mu.detach(),
        variance,
        prior_variance,
        prior_variance,
        None,
    )
    assert float(layer.kl_divergence().detach()) == pytest.approx(expected, rel=1e-6)


def test_explicit_zero_prior_maps_reduce_to_the_default_path_exactly():
    default = _tiny_layer()
    zeroed = _tiny_layer(
        prior_mean=torch.zeros(2, 3),
        prior_std_map=torch.full((2, 3), 0.5),
    )
    zeroed.load_state_dict(default.state_dict(), strict=False)
    # Same parameters, same (zero-mean, scalar) prior: bit-identical KL.
    assert torch.equal(default.kl_divergence(), zeroed.kl_divergence())


def test_kl_with_nonzero_prior_mean_matches_closed_form():
    mean = torch.tensor([[0.3, -0.7, 0.0], [1.0, 0.0, 0.5]])
    layer = _tiny_layer(prior_mean=mean)
    std = 1e-6 + torch.nn.functional.softplus(torch.tensor(-3.0))
    variance = std.square()
    prior_variance = torch.tensor(0.25)
    expected = _closed_form_kl(
        layer.weight_mu.detach(),
        layer.bias_mu.detach(),
        variance,
        prior_variance,
        prior_variance,
        mean,
    )
    assert float(layer.kl_divergence().detach()) == pytest.approx(expected, rel=1e-6)
    # Weights sitting exactly on the prior mean must contribute strictly less
    # KL than the same weights under the zero-mean prior.
    on_mean = torch.tensor([[0.3, -0.7, 0.0], [1.0, 0.0, 0.5]])
    base = _tiny_layer(prior_mean=on_mean)
    with torch.no_grad():
        base.weight_mu.copy_(on_mean)
    shifted_kl = float(base.kl_divergence().detach())
    with torch.no_grad():
        base.weight_prior_mean.zero_()
    zero_mean_kl = float(base.kl_divergence().detach())
    assert shifted_kl < zero_mean_kl


def test_elementwise_prior_std_map_matches_closed_form():
    std_map = torch.tensor([[0.01, 0.05, 0.2], [0.01, 0.01, 0.05]])
    layer = _tiny_layer(prior_std_map=std_map)
    std = 1e-6 + torch.nn.functional.softplus(torch.tensor(-3.0))
    variance = std.square()
    expected = _closed_form_kl(
        layer.weight_mu.detach(),
        layer.bias_mu.detach(),
        variance,
        std_map.square(),
        torch.tensor(0.25),
        None,
    )
    assert float(layer.kl_divergence().detach()) == pytest.approx(expected, rel=1e-6)


def test_layer_prior_map_validation_rejects_bad_shapes_and_scales():
    with pytest.raises(ValueError, match="prior_mean must have shape"):
        BayesianLinear(
            3,
            2,
            prior_std=0.05,
            rho_init=-3.0,
            std_floor=1e-6,
            prior_mean=torch.zeros(2, 4),
        )
    with pytest.raises(ValueError, match="prior_std_map must have shape"):
        BayesianLinear(
            3,
            2,
            prior_std=0.05,
            rho_init=-3.0,
            std_floor=1e-6,
            prior_std_map=torch.zeros(3, 3),
        )
    with pytest.raises(ValueError, match="positive and finite"):
        BayesianLinear(
            3,
            2,
            prior_std=0.05,
            rho_init=-3.0,
            std_floor=1e-6,
            prior_std_map=torch.tensor([[0.01, 0.0, 0.05], [0.05, 0.05, 0.05]]),
        )
    with pytest.raises(ValueError, match="positive and finite"):
        BayesianLinear(
            3,
            2,
            prior_std=0.05,
            rho_init=-3.0,
            std_floor=1e-6,
            prior_std_map=torch.full((2, 3), float("nan")),
        )


def test_model_concept_priors_are_validated():
    torch.manual_seed(0)
    mean = torch.zeros(64, 12)
    std_map = torch.full((64, 12), 0.01)
    with pytest.raises(ValueError, match="layer index"):
        BayesianReturnModel(2, 6, concept_priors={5: mean})
    with pytest.raises(ValueError, match="layer index"):
        BayesianReturnModel(2, 6, concept_prior_stds={-1: std_map})
    # Shapes are checked against the layer they target.
    with pytest.raises(ValueError, match=r"concept_priors\[0\] must have shape"):
        BayesianReturnModel(2, 6, concept_priors={0: torch.zeros(64, 11)})
    with pytest.raises(ValueError, match=r"concept_prior_stds\[1\] must have shape"):
        BayesianReturnModel(2, 6, concept_prior_stds={1: torch.zeros(32, 63)})
    # Non-integer keys are rejected outright.
    with pytest.raises(ValueError, match="layer index"):
        BayesianReturnModel(2, 6, concept_priors={"0": mean})
    # Output head (index 2) is also supported when shapes match.
    out_model = BayesianReturnModel(2, 6, concept_priors={2: torch.zeros(2, 32)})
    assert out_model.bnn_layers[2].weight_prior_mean is not None
    # A valid spec builds buffers on the targeted layer only.
    model = BayesianReturnModel(
        2, 6, concept_priors={0: mean}, concept_prior_stds={0: std_map}
    )
    assert model.bnn_layers[0].weight_prior_mean is not None
    assert model.bnn_layers[1].weight_prior_mean is None
    assert model.bnn_layers[2].weight_prior_mean is None
    model.validate()


def test_concept_priors_change_kl_but_never_the_forward_pass():
    torch.manual_seed(1)
    default = BayesianReturnModel(window_size=3, num_features=4)
    mean = torch.zeros(64, 12)
    mean[:, ::3] = 1.0
    std_map = torch.full((64, 12), 0.01)
    concept = BayesianReturnModel(
        window_size=3,
        num_features=4,
        concept_priors={0: mean},
        concept_prior_stds={0: std_map},
    )
    concept.load_state_dict(default.state_dict(), strict=False)
    inputs = torch.randn(5, 3, 4)
    left, right = default.predict(inputs), concept.predict(inputs)
    # Priors are inference-invariant: identical parameters, identical moments.
    assert torch.equal(left.mean, right.mean)
    assert torch.equal(left.total_variance, right.total_variance)
    assert not torch.isclose(default.kl_divergence(), concept.kl_divergence())


def test_empirical_bayes_updates_layer_prior_scale():
    layer = _tiny_layer()
    before = float(layer.prior_std)
    updated = layer.eb_update(beta=1.0)
    assert math.isfinite(updated) and updated > 0.0
    assert updated != before
    assert float(layer.prior_std) == pytest.approx(updated)


def test_build_and_train_accept_concept_priors_end_to_end():
    count = 400
    timestamp = np.arange(count, dtype=np.int64) * 60_000_000_000
    x = np.arange(count, dtype=np.float64)
    close = 100.0 * np.exp(np.cumsum(0.001 * np.sin(x / 9.0)))
    open_ = np.concatenate(([close[0]], close[:-1]))
    market = MarketSeries(
        timestamp,
        open_,
        np.maximum(open_, close) * 1.001,
        np.minimum(open_, close) * 0.999,
        close,
        1000.0 + 50.0 * np.cos(x / 11.0),
    )
    config = RunConfig(
        window_size=5,
        horizon=6,
        train_fraction=0.50,
        validation_fraction=0.25,
        target_mode="log_realized_volatility",
        input_features=9,
        batch_size=16,
        epochs=2,
        patience=2,
        min_epochs=1,
        num_threads=1,
        seed=3,
    )
    prepared = prepare_data(market, config)

    def widen(split):
        extra = np.zeros((len(split), split.inputs.shape[1], 3), dtype=np.float32)
        return ExampleSplit(
            np.concatenate((split.inputs, extra), axis=2),
            split.targets,
            split.start_bar,
            split.end_bar,
            split.target_end_bar,
            split.end_time_ns,
        )

    train = widen(prepared.train)
    widened = PreparedData(
        train,
        widen(prepared.validation),
        widen(prepared.test),
        Normalizer.fit(train.inputs, train.targets),
        prepared.expected_interval_ns,
    )
    # window 5 x 9 features -> input width 45; layer 0 weights are [64, 45].
    mean = torch.zeros(64, 45)
    indices = torch.tensor(
        [row * 9 + channel for row in range(5) for channel in (1, 2, 3)]
    )
    mean[:, indices] = 1.0
    std_map = torch.full((64, 45), 0.05)
    std_map[:, indices] = 0.01
    result = train_model(
        config,
        widened,
        close=close,
        concept_priors={0: mean},
        concept_prior_stds={0: std_map},
    )
    layer = result.model.bnn_layers[0]
    assert layer.weight_prior_mean is not None
    assert torch.equal(layer.weight_prior_mean[:, indices], torch.ones(64, 15))
    assert torch.allclose(
        layer.weight_prior_std_map[:, indices], torch.full((64, 15), 0.01)
    )
    assert np.isfinite(result.test.metrics["correlation"])
    assert result.model.diagnostics()["kl_divergence"] > 0.0
    assert build_model(config).bnn_layers[0].weight_prior_mean is None
    built = build_model(
        config,
        concept_priors={0: torch.zeros(64, 45)},
        concept_prior_stds={0: torch.full((64, 45), 0.05)},
    )
    assert built.bnn_layers[0].weight_prior_mean is not None
    assert built.bnn_layers[0].weight_prior_std_map is not None
