"""Variance-skip tests: drift guards for the off path, exactness for the on path.

The phase-10 variance skip (``BayesianReturnModel(variance_skip=...)``) adds a
deterministic, zero-initialized linear read ``w @ s`` of selected input
channels to the log-variance output coordinate only.  Off path (the default)
the model must be indistinguishable from the historical one.  On path the ADF
moment algebra is exact: the skip shifts ``E[log var]`` and leaves
``Var[log var]``, the mean path, and the epistemic moments untouched (see the
model docstring for the derivation).
"""

from __future__ import annotations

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
from bayesian_neural.model import (
    LOG_VARIANCE_MIN,
    LOG_VARIANCE_RANGE,
    BayesianReturnModel,
)
from bayesian_neural.probability import lognormal_aleatoric_moments
from bayesian_neural.training import build_model, train_epoch, train_model

_SKIP_CHANNELS = (6, 7)


def _historical_state_dict_keys(summary_skip: bool = True) -> list[str]:
    keys = [
        "architecture_version",
        "bnn_layers.0.bias_mu",
        "bnn_layers.0.bias_rho",
        "bnn_layers.0.prior_std",
        "bnn_layers.0.weight_mu",
        "bnn_layers.0.weight_rho",
        "bnn_layers.1.bias_mu",
        "bnn_layers.1.bias_rho",
        "bnn_layers.1.prior_std",
        "bnn_layers.1.weight_mu",
        "bnn_layers.1.weight_rho",
        "bnn_layers.2.bias_mu",
        "bnn_layers.2.bias_rho",
        "bnn_layers.2.prior_std",
        "bnn_layers.2.weight_mu",
        "bnn_layers.2.weight_rho",
    ]
    if summary_skip:
        keys.extend(
            [
                "summary_mean",
                "summary_skip.bias_mu",
                "summary_skip.bias_rho",
                "summary_skip.prior_std",
                "summary_skip.weight_mu",
                "summary_skip.weight_rho",
                "summary_whiten",
                "vov_head.bias_mu",
                "vov_head.bias_rho",
                "vov_head.prior_std",
                "vov_head.weight_mu",
                "vov_head.weight_rho",
            ]
        )
    return sorted(keys)


# --------------------------------------------------------------------------- #
# Drift guards: the default (skip off) path
# --------------------------------------------------------------------------- #
def test_default_config_skips_nothing_and_round_trips():
    config = RunConfig()
    assert config.variance_skip_channels == ()
    restored = RunConfig.from_dict(config.to_dict())
    assert restored.variance_skip_channels == ()
    listed = RunConfig.from_dict({**config.to_dict(), "variance_skip_channels": [1, 4]})
    assert listed.variance_skip_channels == (1, 4)
    with pytest.raises(ValueError, match="unknown configuration keys"):
        RunConfig.from_dict({**config.to_dict(), "variance_skip": (6,)})


def test_default_model_has_no_skip_state():
    torch.manual_seed(0)
    model = BayesianReturnModel(window_size=3, num_features=8)
    assert model.variance_skip_channels == ()
    assert not hasattr(model, "variance_skip_weight")
    assert sorted(model.state_dict()) == _historical_state_dict_keys()
    built = build_model(RunConfig(window_size=3, input_features=8))
    assert built.variance_skip_channels == ()
    assert not hasattr(built, "variance_skip_weight")


def test_empty_skip_argument_is_the_default_path_exactly():
    torch.manual_seed(1)
    plain = BayesianReturnModel(window_size=2, num_features=6)
    explicit = BayesianReturnModel(window_size=2, num_features=6, variance_skip=())
    explicit.load_state_dict(plain.state_dict(), strict=True)
    inputs = torch.randn(7, 2, 6)
    left, right = plain.predict(inputs), explicit.predict(inputs)
    assert torch.equal(left.mean, right.mean)
    assert torch.equal(left.total_variance, right.total_variance)


def test_zero_initialized_skip_is_bitwise_identical_to_the_base_model():
    torch.manual_seed(2)
    base = BayesianReturnModel(window_size=2, num_features=8)
    skip_model = BayesianReturnModel(
        window_size=2, num_features=8, variance_skip=_SKIP_CHANNELS
    )
    skip_model.load_state_dict(base.state_dict(), strict=False)
    assert "variance_skip_weight" in sorted(skip_model.state_dict())
    assert skip_model.variance_skip_weight.shape == (len(_SKIP_CHANNELS),)
    assert float(skip_model.variance_skip_weight.detach().abs().sum()) == 0.0
    inputs = torch.randn(11, 2, 8)
    base_out, skip_out = base.predict(inputs), skip_model.predict(inputs)
    assert torch.equal(base_out.mean, skip_out.mean)
    assert torch.equal(base_out.aleatoric_variance, skip_out.aleatoric_variance)
    assert torch.equal(base_out.epistemic_variance, skip_out.epistemic_variance)
    assert torch.equal(base_out.total_variance, skip_out.total_variance)


# --------------------------------------------------------------------------- #
# On-path exactness: moments against manual computation
# --------------------------------------------------------------------------- #
def test_skip_shifts_only_the_log_variance_mean():
    torch.manual_seed(3)
    base = BayesianReturnModel(window_size=2, num_features=8)
    skip_model = BayesianReturnModel(
        window_size=2, num_features=8, variance_skip=_SKIP_CHANNELS
    )
    skip_model.load_state_dict(base.state_dict(), strict=False)
    with torch.no_grad():
        skip_model.variance_skip_weight.copy_(torch.tensor([0.7, -1.3]))
    inputs = torch.randn(9, 2, 8)
    base_mean, base_variance = base._moments(inputs)
    output = skip_model.predict(inputs)
    skip_values = inputs[:, -1, list(_SKIP_CHANNELS)]
    shift = skip_values @ skip_model.variance_skip_weight
    assert torch.equal(output.mean, base_mean[:, 0])
    assert torch.equal(output.epistemic_variance, base_variance[:, 0])
    expected, _ = lognormal_aleatoric_moments(
        base_mean[:, 1] + shift,
        base_variance[:, 1],
        log_min=LOG_VARIANCE_MIN,
        log_range=LOG_VARIANCE_RANGE,
        variance_floor=base.variance_floor,
    )
    assert torch.equal(output.aleatoric_variance, expected)
    assert torch.equal(output.total_variance, expected + base_variance[:, 0])
    assert not torch.equal(shift, torch.full_like(shift, shift[0].item()))


def test_model_rejects_invalid_skip_channels():
    with pytest.raises(ValueError, match="must be in"):
        BayesianReturnModel(2, 6, variance_skip=(2, 6))
    with pytest.raises(ValueError, match="must be in"):
        BayesianReturnModel(2, 6, variance_skip=(-1,))
    with pytest.raises(ValueError, match="unique"):
        BayesianReturnModel(2, 6, variance_skip=(1, 1))
    model = BayesianReturnModel(2, 6, variance_skip=(0, 5))
    assert model.variance_skip_channels == (0, 5)
    model.validate()


def test_config_rejects_invalid_skip_channels():
    for bad in ([6], [-1], [0, 0], [2, 7], [1.5]):
        with pytest.raises(ValueError):
            RunConfig(input_features=6, variance_skip_channels=bad)
    ok = RunConfig(input_features=10, variance_skip_channels=(6, 7, 8, 9))
    assert ok.variance_skip_channels == (6, 7, 8, 9)


def test_build_model_passes_skip_channels_through():
    config = RunConfig(window_size=3, input_features=10, variance_skip_channels=(6, 9))
    model = build_model(config)
    assert model.variance_skip_channels == (6, 9)
    assert model.variance_skip_weight.shape == (2,)
    # Checkpoints round-trip: the config alone rebuilds a strictly loadable model.
    clone = build_model(RunConfig.from_dict(config.to_dict()))
    clone.load_state_dict(model.state_dict(), strict=True)


def test_skip_weight_receives_nll_gradient():
    torch.manual_seed(4)
    model = BayesianReturnModel(window_size=2, num_features=8, variance_skip=(6,))
    config = RunConfig(window_size=2, horizon=2, batch_size=8)
    inputs = torch.randn(8, 2, 8)
    inputs[:, :, 6] = torch.randn(8, 2)  # skip channel carries signal
    target = torch.randn(8)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    train_epoch(model, inputs, target, optimizer, config, 1, torch.device("cpu"))
    assert model.variance_skip_weight.grad is not None
    assert float(model.variance_skip_weight.grad.abs().sum()) > 0.0
    assert float(model.variance_skip_weight.detach().abs().sum()) > 0.0


def test_trained_skip_opens_the_variance_on_heteroskedastic_data():
    # Slow vol cycles: the extra channel tracks the local scale of the future
    # log-RV target, so a live variance head can use it.
    count = 900
    timestamp = np.arange(count, dtype=np.int64) * 60_000_000_000
    x = np.arange(count, dtype=np.float64)
    scale = 0.0005 + 0.004 * (0.5 + 0.5 * np.sin(x / 40.0))
    steps = scale * np.sin(0.1 * x)  # deterministic, sign-alternating
    close = 100.0 * np.exp(np.cumsum(steps))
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
        train_fraction=0.60,
        validation_fraction=0.20,
        target_mode="log_realized_volatility",
        input_features=8,
        variance_skip_channels=_SKIP_CHANNELS,
        batch_size=32,
        epochs=8,
        patience=8,
        min_epochs=1,
        kl_weight=0.1,
        kl_warmup_epochs=0,
        num_threads=1,
        seed=5,
    )
    prepared = prepare_data(market, config)

    def widen(split: ExampleSplit) -> ExampleSplit:
        bars = split.inputs.shape[1]
        extra = np.zeros((len(split), bars, 2), dtype=np.float32)
        local = np.sqrt(np.mean(steps[: split.end_bar[-1]] ** 2))
        extra[:, :, 0] = np.log(np.maximum(local * local, 1e-12))
        extra[:, :, 1] = np.sin(np.arange(len(split)) / 7.0)[:, None]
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
    result = train_model(config, widened, close=close)
    weight = result.model.variance_skip_weight.detach()
    assert torch.isfinite(weight).all() and float(weight.abs().sum()) > 0.0
    assert np.isfinite(result.test.metrics["gaussian_nll_normalized"])
    assert result.model.diagnostics()["variance_skip"] == "6,7"
    # The variance head must be live, not a constant: sigma varies across the
    # test split once the skip is trained.
    sigma = result.test.predictions.total_variance
    assert float(np.std(sigma) / np.mean(sigma)) > 0.0
