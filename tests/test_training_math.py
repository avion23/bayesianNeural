from dataclasses import replace

import pytest
import torch

from bayesian_neural.config import RunConfig
from bayesian_neural.probability import normal_inverse_gamma_negative_log_evidence
from bayesian_neural.training import (
    _fixed_prior,
    _replay_static_gradients,
    _static_objective_gradients,
    build_model,
    collect_static_statistics,
    dynamic_objective,
)


def _config(**changes):
    base = RunConfig(
        window_size=6,
        horizon=2,
        encoder_channels=3,
        encoder_blocks=3,
        kernel_size=2,
        static_epochs=1,
        dynamic_epochs=1,
        minimum_dynamic_epochs=1,
        patience=1,
        rich_anchors=14,
        evidence_batch_size=5,
        filter_chunk_size=4,
        device="cpu",
        seed=4,
    )
    return replace(base, **changes)


def _direct_static_objective(model, inputs, target, config):
    design, relative_std, log_std, features = model.design_and_noise(inputs)
    target = target.double()
    inverse_variance = relative_std.square().reciprocal()
    gram = design.T @ (inverse_variance[:, None] * design)
    information = design.T @ (inverse_variance * target)
    target_square = torch.sum(inverse_variance * target.square())
    logdet = 2.0 * torch.log(relative_std).sum()
    prior = _fixed_prior(model, gram)
    objective = normal_inverse_gamma_negative_log_evidence(
        gram + torch.diag(prior),
        information,
        target_square,
        logdet,
        prior,
        config.variance_shape_prior,
        config.variance_scale_prior,
        len(target),
    ) / len(target)
    return objective + (
        config.noise_log_regularization * log_std.double().square().sum() / len(target)
        + config.feature_energy_regularization
        * features.double().square().sum()
        / (len(target) * model.feature_width)
    )


def test_streamed_static_vjp_matches_direct_evidence_gradient():
    torch.manual_seed(8)
    config = _config()
    direct = build_model(config)
    replay = build_model(config)
    replay.load_state_dict(direct.state_dict(), strict=True)
    inputs = torch.randn(13, config.window_size, 5)
    target = torch.randn(13)

    direct.zero_grad(set_to_none=True)
    direct_objective = _direct_static_objective(direct, inputs, target, config)
    direct_objective.backward()

    statistics = collect_static_statistics(
        replay,
        inputs,
        target,
        config.evidence_batch_size,
        torch.device("cpu"),
    )
    replay_objective, statistic_gradients = _static_objective_gradients(
        replay,
        statistics,
        config,
    )
    replay.zero_grad(set_to_none=True)
    _replay_static_gradients(
        replay,
        inputs,
        target,
        config.evidence_batch_size,
        torch.device("cpu"),
        statistic_gradients,
    )

    torch.testing.assert_close(
        torch.tensor(replay_objective, dtype=torch.float64),
        direct_objective.detach(),
        rtol=2e-11,
        atol=2e-11,
    )
    for (direct_name, direct_parameter), (replay_name, replay_parameter) in zip(
        direct.named_parameters(), replay.named_parameters(), strict=True
    ):
        assert direct_name == replay_name
        if direct_parameter.grad is None:
            assert replay_parameter.grad is None
            continue
        torch.testing.assert_close(
            replay_parameter.grad,
            direct_parameter.grad,
            rtol=2e-5,
            atol=2e-7,
        )


def test_dynamic_objective_is_invariant_to_checkpoint_chunk_size():
    torch.manual_seed(12)
    small_config = _config(filter_chunk_size=3)
    large_config = replace(small_config, filter_chunk_size=64)
    small = build_model(small_config)
    large = build_model(large_config)
    large.load_state_dict(small.state_dict(), strict=True)
    inputs = torch.randn(17, small_config.window_size, 5)
    target = torch.randn(17)
    transition = torch.linspace(1.0, 2.0, 17, dtype=torch.float64)

    small_objective, small_state = dynamic_objective(
        small,
        inputs,
        target,
        transition,
        small_config,
        torch.device("cpu"),
    )
    large_objective, large_state = dynamic_objective(
        large,
        inputs,
        target,
        transition,
        large_config,
        torch.device("cpu"),
    )
    torch.testing.assert_close(small_objective, large_objective, rtol=5e-7, atol=5e-9)
    torch.testing.assert_close(small_state.mean, large_state.mean, rtol=5e-7, atol=5e-9)
    # The float32 encoder is not bitwise invariant to batch grouping, so its
    # design vectors carry ~1e-7 relative noise into the float64 recursion.
    # Chunk-invariance can therefore only be asserted down to that noise floor;
    # genuine state-passing bugs produce errors orders of magnitude larger.
    torch.testing.assert_close(
        small_state.covariance_scale,
        large_state.covariance_scale,
        rtol=5e-7,
        atol=5e-9,
    )
    torch.testing.assert_close(
        small_state.variance_shape,
        large_state.variance_shape,
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        small_state.variance_scale,
        large_state.variance_scale,
        rtol=5e-7,
        atol=5e-9,
    )


def test_variance_discount_configuration_preserves_finite_variance():
    with pytest.raises(ValueError, match="variance discounts"):
        RunConfig(variance_discount_init=1.0)
    with pytest.raises(ValueError, match="finite predictive variance"):
        RunConfig(
            variance_shape_prior=1.1,
            minimum_variance_discount=0.70,
            variance_discount_init=0.90,
            maximum_variance_discount=0.99,
        )
