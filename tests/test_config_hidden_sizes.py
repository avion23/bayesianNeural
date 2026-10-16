"""Drift guards for the ``hidden_sizes`` RunConfig option.

The historical architecture is hardcoded ``(128, 64)``; the config field
defaults to exactly that and the default build path must stay bit-identical
to the pre-option model construction (same init sequence, same state_dict
schema, same widths).
"""

import json

import pytest
import torch

from bayesian_neural.config import RunConfig, override_config
from bayesian_neural.model import BayesianReturnModel
from bayesian_neural.training import build_model


def test_default_hidden_sizes_match_historical_architecture():
    config = RunConfig()
    assert config.hidden_sizes == (128, 64)
    model = build_model(config)
    assert tuple(model.hidden_sizes) == (128, 64)
    widths = [
        (layer.in_features, layer.out_features)
        for layer in model.bnn_layers
    ]
    assert widths == [(366, 128), (128, 64), (64, 2)]
    model.validate()
    diagnostics = model.diagnostics()
    assert diagnostics["hidden_width_1"] == 128
    assert diagnostics["hidden_width_2"] == 64


def test_default_build_is_bitwise_identical_to_direct_construction():
    torch.manual_seed(0)
    via_config = build_model(RunConfig(window_size=61))
    torch.manual_seed(0)
    direct = BayesianReturnModel(window_size=61, num_features=6)
    assert set(via_config.state_dict()) == set(direct.state_dict())
    for name in via_config.state_dict():
        assert torch.equal(via_config.state_dict()[name], direct.state_dict()[name])


def test_default_forward_pass_is_bitwise_identical_to_direct_construction():
    torch.manual_seed(3)
    via_config = build_model(RunConfig(window_size=5))
    torch.manual_seed(3)
    direct = BayesianReturnModel(window_size=5, num_features=6)
    inputs = torch.randn(7, 5, 6)
    with torch.no_grad():
        first = via_config(inputs)
        second = direct(inputs)
    for attribute in ("mean", "aleatoric_variance", "epistemic_variance", "total_variance"):
        assert torch.equal(getattr(first, attribute), getattr(second, attribute))


def test_custom_hidden_sizes_change_architecture_and_still_validate():
    model = build_model(RunConfig(hidden_sizes=(128, 32)))
    widths = [
        (layer.in_features, layer.out_features)
        for layer in model.bnn_layers
    ]
    assert widths == [(366, 128), (128, 32), (32, 2)]
    model.validate()
    assert model.diagnostics()["hidden_width_2"] == 32
    narrow = build_model(RunConfig(hidden_sizes=(64, 32)))
    assert narrow.bnn_layers[2].in_features == 32


def test_json_round_trip_accepts_lists_and_preserves_tuples():
    payload = json.loads(json.dumps(RunConfig(hidden_sizes=(16, 8)).to_dict()))
    assert payload["hidden_sizes"] == [16, 8]
    restored = RunConfig.from_dict(payload)
    assert restored.hidden_sizes == (16, 8)
    legacy = RunConfig.from_dict({key: value for key, value in payload.items() if key != "hidden_sizes"})
    assert legacy.hidden_sizes == (128, 64)


def test_invalid_hidden_sizes_are_rejected():
    for bad in ((0, 8), (8, 0), (-1, 8), (8,), (8, 4, 2), (8.0, 4), (True, 4)):
        with pytest.raises(ValueError):
            RunConfig(hidden_sizes=bad)
    with pytest.raises(ValueError):
        BayesianReturnModel(window_size=5, num_features=6, hidden_sizes=(0, 8))


def test_override_config_updates_hidden_sizes_without_mutating_base():
    base = RunConfig()
    updated = override_config(base, hidden_sizes=(64, 16))
    assert updated.hidden_sizes == (64, 16)
    assert base.hidden_sizes == (128, 64)
