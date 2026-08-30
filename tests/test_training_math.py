from dataclasses import replace

import torch

from bayesian_neural.config import RunConfig
from bayesian_neural.model import BayesianReturnModel
from bayesian_neural.training import kl_weight_for_epoch, train_epoch


def test_kl_schedule_is_scaled_and_warmed_up():
    config = RunConfig(kl_weight=0.2, kl_warmup_epochs=4)
    assert kl_weight_for_epoch(config, 1) == 0.05
    assert kl_weight_for_epoch(config, 4) == 0.2
    assert kl_weight_for_epoch(config, 50) == 0.2
    assert kl_weight_for_epoch(replace(config, kl_warmup_epochs=0), 1) == 0.2


def test_epoch_uses_gaussian_total_variance_and_updates_model():
    torch.manual_seed(5)
    config = RunConfig(
        window_size=3,
        batch_size=4,
        epochs=1,
        min_epochs=1,
        horizon=2,
        train_fraction=0.5,
        validation_fraction=0.25,
        device="cpu",
    )
    model = BayesianReturnModel(window_size=3, num_features=6)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    inputs = torch.randn(9, 3, 6)
    target = torch.randn(9)
    before = {name: value.detach().clone() for name, value in model.named_parameters()}
    nll, kl, objective = train_epoch(
        model, inputs, target, optimizer, config, 1, torch.device("cpu")
    )
    assert nll > 0.0 and kl >= 0.0 and objective > 0.0
    assert any(
        not torch.equal(before[name], value) for name, value in model.named_parameters()
    )
