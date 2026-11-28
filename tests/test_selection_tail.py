"""Phase 12: validation-tail best-epoch selection (``selection_val_tail_fraction``).

Covers three properties:

(a) the default path (fraction unset vs an explicit 1.0) is bitwise
    identical -- same best epoch, history, state dict, and reported metrics;
(b) when the fraction is below 1.0 the selection metric really is the
    Gaussian NLL over the chronological validation tail, and a constructed
    volatility-regime shift exists where the tail selects a different best
    epoch than the full split;
(c) fractions outside (0, 1] are rejected at config validation.
"""

from __future__ import annotations

import math
import random

import numpy as np
import pytest
import torch

from bayesian_neural.config import RunConfig
from bayesian_neural.data import MarketSeries, prepare_data
from bayesian_neural.evaluation import predictive_nll
from bayesian_neural.training import (
    _EB_BURNIN_EPOCHS,
    _normalized_tensors,
    _optimizer,
    build_model,
    kl_weight_for_epoch,
    lr_for_epoch,
    predict_split,
    train_epoch,
    train_model,
)

TAIL_FRACTIONS = (1.0, 0.25)


def _market(count: int = 240, seed: int = 0, vol_ramp: float = 4.0) -> MarketSeries:
    """Synthetic OHLCV whose per-bar volatility ramps toward the present.

    The ramp puts the validation tail in a visibly higher-volatility regime
    than the validation head, which is the phase-12 selection defect's
    precondition (full-split statistics dominated by a different regime).
    """
    rng = np.random.default_rng(seed)
    steps = rng.normal(0.0, 1.0, count)
    scale = 1.0 + vol_ramp * np.arange(count) / count
    close = 100.0 * np.exp(np.cumsum(0.0008 * scale * steps))
    open_ = np.concatenate(([close[0]], close[:-1]))
    high = np.maximum(open_, close) * (1.0 + 0.0008 * scale)
    low = np.minimum(open_, close) * (1.0 - 0.0008 * scale)
    volume = 1000.0 + 100.0 * np.sin(np.arange(count) / 9.0) ** 2
    timestamp = np.arange(count, dtype=np.int64) * 60_000_000_000
    return MarketSeries(timestamp, open_, high, low, close, volume)


def _config(seed: int = 7, **overrides: object) -> RunConfig:
    values: dict[str, object] = dict(
        window_size=5,
        horizon=3,
        target_mode="delayed_return",
        train_fraction=0.5,
        validation_fraction=0.25,
        batch_size=8,
        epochs=3,
        patience=2,
        min_epochs=1,
        learning_rate=2e-3,
        seed=seed,
        device="cpu",
    )
    values.update(overrides)
    return RunConfig(**values)


def _trace_selection_nlls(config: RunConfig, data) -> tuple[dict[int, float], ...]:
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    previous_determinism = torch.are_deterministic_algorithms_enabled()
    previous_threads = torch.get_num_threads()
    torch.use_deterministic_algorithms(True)
    if config.num_threads > 0 and previous_threads != config.num_threads:
        torch.set_num_threads(config.num_threads)
    try:
        device = torch.device(config.device)
        train_inputs, train_target = _normalized_tensors(data.train, data)
        validation_inputs, validation_target = _normalized_tensors(
            data.validation, data
        )
        selection = []
        for fraction in TAIL_FRACTIONS:
            count = len(validation_target)
            kept = count if fraction >= 1.0 else int(math.ceil(fraction * count))
            selection.append(
                (
                    validation_inputs[count - kept :],
                    validation_target[count - kept :],
                )
            )
        model = build_model(config).to(device)
        model.fit_summary_whitening(train_inputs)
        optimizer = _optimizer(model, config)
        traces: tuple[dict[int, float], ...] = tuple({} for _ in TAIL_FRACTIONS)
        for epoch in range(1, config.epochs + 1):
            epoch_lr = lr_for_epoch(config, epoch)
            for group in optimizer.param_groups:
                group["lr"] = epoch_lr * float(group.get("lr_scale", 1.0))
            train_epoch(
                model,
                train_inputs,
                train_target,
                optimizer,
                config,
                epoch,
                device,
                shuffle=True,
            )
            beta = kl_weight_for_epoch(config, epoch)
            if config.eb_enabled and epoch >= _EB_BURNIN_EPOCHS:
                model.eb_update(max(beta, 0.05))
            model.reset_clamp_stats()
            for index, (inputs, target) in enumerate(selection):
                predictions = predict_split(
                    model, inputs, target, config.batch_size, device
                )
                traces[index][epoch] = predictive_nll(predictions)
        return traces
    finally:
        if torch.get_num_threads() != previous_threads:
            torch.set_num_threads(previous_threads)
        torch.use_deterministic_algorithms(previous_determinism)


def _argmin_epoch(values: dict[int, float]) -> int:
    return min(values, key=lambda epoch: (values[epoch], epoch))


# --------------------------------------------------------------------------- #
# (a) default bit-identity
# --------------------------------------------------------------------------- #
def test_default_fraction_is_bitwise_identical_to_explicit_full_split():
    default_config = _config()
    assert default_config.selection_val_tail_fraction == 1.0
    explicit_config = RunConfig(
        **{**default_config.to_dict(), "selection_val_tail_fraction": 1.0}
    )
    data = prepare_data(_market(), default_config)

    unset = train_model(default_config, data)
    explicit = train_model(explicit_config, data)

    assert unset.best_epoch == explicit.best_epoch
    assert unset.history == explicit.history
    assert (
        unset.validation.metrics["sample_count"]
        == explicit.validation.metrics["sample_count"]
    )
    for key in ("correlation", "gaussian_nll_normalized", "mean_total_std_raw"):
        assert unset.validation.metrics[key] == explicit.validation.metrics[key]
        assert unset.test.metrics[key] == explicit.test.metrics[key]
    for (name_a, tensor_a), (name_b, tensor_b) in zip(
        unset.model.state_dict().items(), explicit.model.state_dict().items()
    ):
        assert name_a == name_b
        assert torch.equal(tensor_a, tensor_b)


# --------------------------------------------------------------------------- #
# (b) behavior: the selection metric is the chronological tail NLL, and it
#     can pick a different epoch than the full split under a regime shift
# --------------------------------------------------------------------------- #
def _divergent_case():
    """Deterministically search the synthetic seeds for a case where the
    full-split argmin epoch differs from the tail argmin epoch."""
    for seed in range(16):
        config = _config(seed=seed)
        data = prepare_data(_market(seed=seed), config)
        full_trace, tail_trace = _trace_selection_nlls(config, data)
        if _argmin_epoch(full_trace) != _argmin_epoch(tail_trace):
            return config, data, full_trace, tail_trace
    raise AssertionError("no constructed case diverged; strengthen the regime shift")


def test_tail_fraction_selects_on_the_chronological_validation_tail():
    config, data, full_trace, tail_trace = _divergent_case()
    tail_config = RunConfig(**{**config.to_dict(), "selection_val_tail_fraction": 0.25})

    full_run = train_model(config, data)
    tail_run = train_model(tail_config, data)

    # The per-epoch selection metric recorded in the history is bitwise the
    # NLL over the tail tensors (the run shares the traced trajectory).
    for epoch, row in enumerate(tail_run.history, start=1):
        assert row["validation_nll"] == pytest.approx(
            tail_trace[epoch], rel=0.0, abs=0.0
        )
    for epoch, row in enumerate(full_run.history, start=1):
        assert row["validation_nll"] == pytest.approx(
            full_trace[epoch], rel=0.0, abs=0.0
        )
    # The two metrics are genuinely different statistics on the same models.
    assert any(full_trace[epoch] != tail_trace[epoch] for epoch in full_trace)
    # And the constructed case makes the argmin decisions diverge.
    assert full_run.best_epoch == _argmin_epoch(full_trace)
    assert tail_run.best_epoch == _argmin_epoch(tail_trace)
    assert full_run.best_epoch != tail_run.best_epoch

    # Reported final validation metrics always cover the FULL split.
    assert tail_run.validation.metrics["sample_count"] == len(data.validation)
    assert full_run.validation.metrics["sample_count"] == len(data.validation)


# --------------------------------------------------------------------------- #
# (c) validation errors outside (0, 1]
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("value", [0.0, -0.25, 1.5, 100.0, float("nan"), float("inf")])
def test_fraction_outside_unit_interval_is_rejected(value: float):
    with pytest.raises(ValueError):
        _config(selection_val_tail_fraction=value)


def test_fraction_boundary_values_and_roundtrip():
    assert _config(selection_val_tail_fraction=1.0).selection_val_tail_fraction == 1.0
    tiny = _config(selection_val_tail_fraction=1e-9)
    assert 0.0 < tiny.selection_val_tail_fraction <= 1.0
    roundtrip = RunConfig.from_dict(tiny.to_dict())
    assert roundtrip.selection_val_tail_fraction == tiny.selection_val_tail_fraction
    # A plain integer 1 in a JSON dict resolves to the same validated config.
    assert (
        RunConfig.from_dict(
            {**tiny.to_dict(), "selection_val_tail_fraction": 1}
        ).selection_val_tail_fraction
        == 1.0
    )
