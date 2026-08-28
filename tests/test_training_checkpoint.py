import copy
import math

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from bayesian_neural.checkpoint import load_checkpoint, save_checkpoint
from bayesian_neural.config import RunConfig
from bayesian_neural.data import MarketSeries, prepare_data
from bayesian_neural.probability import normal_inverse_gamma_negative_log_evidence
from bayesian_neural.training import (
    _backpropagate_statistic_gradients,
    _effective_prior_precision,
    _evidence_statistic_gradients,
    build_model,
    collect_sufficient_statistics,
    train_model,
)


def synthetic_market(seed=0, bars=340):
    rng = np.random.default_rng(seed)
    returns = np.empty(bars - 1, dtype=np.float64)
    returns[0] = rng.normal(0.0, 0.002)
    for index in range(1, len(returns)):
        returns[index] = 0.45 * returns[index - 1] + rng.normal(0.0, 0.0015)
    close = 100.0 * np.exp(np.concatenate(([0.0], np.cumsum(returns))))
    open_ = close.copy()
    open_[1:] = close[:-1]
    high = np.maximum(open_, close) * 1.001
    low = np.minimum(open_, close) * 0.999
    volume = np.exp(rng.normal(5.0, 0.2, bars))
    timestamp = np.arange(bars, dtype=np.int64) * 60_000_000_000
    return MarketSeries(timestamp, open_, high, low, close, volume)


def small_config():
    return RunConfig(
        window_size=8,
        horizon=2,
        hidden_sizes=(12, 6),
        prior_precision_init=3.0,
        variance_shape_prior=2.5,
        variance_scale_prior=1.5,
        train_fraction=0.65,
        validation_fraction=0.17,
        evidence_batch_size=64,
        learning_rate=0.002,
        weight_decay=0.0,
        epochs=3,
        patience=3,
        minimum_epochs=2,
        gradient_clip=1.0,
        seed=17,
        device="cpu",
        threshold_sweep=(0.0, 0.001),
    )


def _full_evidence_objective(model, inputs, target, config):
    design, relative_noise, _ = model.design_and_noise(inputs)
    inverse = relative_noise.square().reciprocal()
    gram = design.T @ (inverse[:, None] * design)
    information = design.T @ (inverse * target)
    target_square = torch.sum(inverse * target.square())
    logdet = torch.log(relative_noise.square()).sum()
    alpha = _effective_prior_precision(model, config).to(design.dtype)
    precision = gram + torch.diag(alpha)
    objective = normal_inverse_gamma_negative_log_evidence(
        precision,
        information,
        target_square,
        logdet,
        alpha,
        config.variance_shape_prior,
        config.variance_scale_prior,
        len(target),
    ) / len(target)
    if config.noise_log_regularization:
        objective = objective + config.noise_log_regularization * (
            torch.log(relative_noise).square().mean()
        )
    if config.prior_log_regularization:
        reference = alpha.new_tensor(math.log(config.prior_precision_init))
        objective = objective + config.prior_log_regularization * (
            (torch.log(alpha) - reference).square().mean()
        )
    return objective


def test_two_pass_bounded_memory_gradient_equals_full_evidence_gradient():
    torch.manual_seed(23)
    config = RunConfig(
        window_size=3,
        horizon=1,
        hidden_sizes=(7, 4),
        prior_precision_init=2.0,
        variance_shape_prior=2.4,
        variance_scale_prior=1.3,
        evidence_batch_size=4,
        epochs=1,
        minimum_epochs=1,
        weight_decay=0.0,
        device="cpu",
    )
    inputs = torch.randn(13, 3, 5, dtype=torch.float64)
    target = torch.randn(13, dtype=torch.float64)
    loader = DataLoader(
        TensorDataset(inputs, target), batch_size=4, shuffle=False
    )
    full = build_model(config).double()
    replay = copy.deepcopy(full)

    _full_evidence_objective(full, inputs, target, config).backward()
    statistics = collect_sufficient_statistics(replay, loader, torch.device("cpu"))
    _objective, gradients, prior_gradient = _evidence_statistic_gradients(
        replay, statistics, config
    )
    replay.zero_grad(set_to_none=True)
    _backpropagate_statistic_gradients(
        replay,
        loader,
        torch.device("cpu"),
        gradients,
        prior_gradient,
        torch.float64,
    )

    for (name_a, parameter_a), (name_b, parameter_b) in zip(
        full.named_parameters(), replay.named_parameters()
    ):
        assert name_a == name_b
        assert parameter_a.grad is not None, name_a
        assert parameter_b.grad is not None, name_b
        torch.testing.assert_close(
            parameter_a.grad,
            parameter_b.grad,
            rtol=3e-9,
            atol=3e-10,
        )


def test_training_is_deterministic_and_test_period_is_separate():
    market = synthetic_market()
    config = small_config()
    data = prepare_data(market, config)
    first = train_model(config, data)
    second = train_model(config, data)

    for name, value in first.model.state_dict().items():
        torch.testing.assert_close(
            value,
            second.model.state_dict()[name],
            rtol=0,
            atol=0,
        )
    assert first.best_epoch == second.best_epoch
    assert first.test.metrics == second.test.metrics
    assert first.validation.metrics == second.validation.metrics
    assert first.data.validation.target_end_bar.max() < first.data.test.start_bar.min()
    assert math.isfinite(first.test.metrics["predictive_nll_normalized"])
    assert "nll_improvement_vs_unconditional" in first.test.metrics
    assert "diagnostic_threshold_sweep" in first.validation.metrics
    assert "diagnostic_threshold_sweep" not in first.test.metrics
    assert first.model.posterior_fitted


def test_checkpoint_round_trip_preserves_exact_prediction(tmp_path):
    market = synthetic_market(seed=3)
    config = small_config()
    result = train_model(config, prepare_data(market, config))
    path = tmp_path / "model.pt"
    save_checkpoint(path, result)
    loaded = load_checkpoint(path)

    first = loaded.predict(market)
    second = loaded.predict(market)
    assert first == second
    assert first.probability_up + first.probability_down == 1.0
    assert first.interval_95_lower < first.interval_95_upper
    assert first.total_std > 0.0
    assert first.predictive_scale > 0.0
    assert first.degrees_of_freedom > 2.0
