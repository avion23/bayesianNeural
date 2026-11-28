import json
import math
from typing import cast

import numpy as np
import pytest
import torch

from bayesian_neural.config import RunConfig
from bayesian_neural.data import MarketSeries, Normalizer, prepare_data
from bayesian_neural.evaluation import PredictionArrays, evaluate_predictions
from bayesian_neural.model import LOG_VARIANCE_MAX, BayesianLinear, BayesianReturnModel
from bayesian_neural.probability import npn_moments, npn_moments_diagnostic
from bayesian_neural.training import train_model


def _normalizer() -> Normalizer:
    return Normalizer(
        feature_center=np.zeros(1, dtype=np.float32),
        feature_scale=np.ones(1, dtype=np.float32),
        target_scale=1.0,
    )


def _arrays(location: np.ndarray, target: np.ndarray) -> PredictionArrays:
    count = len(target)
    aleatoric = 0.5 + 0.01 * np.arange(count, dtype=np.float64)
    return PredictionArrays(
        location=np.asarray(location, dtype=np.float64),
        aleatoric_variance=aleatoric,
        epistemic_variance=np.full(count, 0.25),
        total_variance=aleatoric + 0.25,
        target=np.asarray(target, dtype=np.float64),
    )


def test_single_sign_target_invalidates_directional_metrics():
    target = np.full(8, 0.5)
    location = np.linspace(-1.0, 1.0, 8)
    metrics = evaluate_predictions(
        _arrays(location, target), _normalizer(), RunConfig()
    ).metrics
    assert metrics["target_positive_rate"] == 1.0
    assert metrics["target_sign_degenerate"] is True
    assert metrics["directional_metrics_valid"] is False
    assert metrics["directional_accuracy"] is None
    assert metrics["directional_accuracy_note"] == "undefined: target has a single sign"
    assert metrics["strategy_metrics_note"] == "undefined: target has a single sign"
    for key in (
        "strategy_gross_return",
        "strategy_net_return",
        "trade_coverage",
        "active_directional_accuracy",
        "diagnostic_threshold_sweep",
    ):
        assert key not in metrics
    # The sign metric and the probabilistic directional scores conditioned
    # on the same degenerate sign event are all suppressed as JSON null and
    # covered by the shared note.
    assert metrics["directional_log_loss"] is None
    assert metrics["brier_score"] is None
    assert metrics["direction_calibration_ece"] is None
    assert metrics["directional_accuracy_note"] == "undefined: target has a single sign"
    # The metrics must serialize as strict JSON (no NaN tokens).
    json.dumps(metrics, allow_nan=False)


def test_negative_single_sign_target_is_also_degenerate():
    target = np.full(8, -0.5)
    location = np.linspace(-1.0, 1.0, 8)
    metrics = evaluate_predictions(
        _arrays(location, target), _normalizer(), RunConfig()
    ).metrics
    assert metrics["target_positive_rate"] == 0.0
    assert metrics["target_sign_degenerate"] is True
    assert metrics["directional_accuracy"] is None
    assert metrics["directional_metrics_valid"] is False
    assert metrics["directional_log_loss"] is None
    assert metrics["brier_score"] is None
    assert metrics["direction_calibration_ece"] is None
    json.dumps(metrics, allow_nan=False)


def test_sweep_is_gated_on_degenerate_targets():
    config = RunConfig(threshold_sweep=(0.0, 0.5))
    target = np.full(8, 0.5)
    location = np.linspace(-1.0, 1.0, 8)
    metrics = evaluate_predictions(
        _arrays(location, target),
        _normalizer(),
        config,
        include_threshold_sweep=True,
    ).metrics
    assert "diagnostic_threshold_sweep" not in metrics
    assert metrics["strategy_metrics_note"] == "undefined: target has a single sign"


def test_sign_symmetric_target_keeps_directional_and_strategy_metrics():
    target = np.array([-1.0, 1.0, -1.0, 1.0])
    location = np.array([-2.0, 2.0, 1.0, -1.0])
    metrics = evaluate_predictions(
        _arrays(location, target), _normalizer(), RunConfig()
    ).metrics
    assert metrics["target_positive_rate"] == 0.5
    assert metrics["target_sign_degenerate"] is False
    assert metrics["directional_metrics_valid"] is True
    assert metrics["directional_accuracy"] == pytest.approx(0.5)
    assert "directional_accuracy_note" not in metrics
    assert "strategy_metrics_note" not in metrics
    assert "strategy_gross_return" in metrics
    assert math.isfinite(metrics["strategy_gross_return"])
    assert math.isfinite(metrics["active_directional_accuracy"])
    # With both signs present, the probabilistic directional scores stay
    # reported as finite floats.
    for key in ("directional_log_loss", "brier_score", "direction_calibration_ece"):
        value = metrics[key]
        assert isinstance(value, float) and math.isfinite(value)
    json.dumps(metrics, allow_nan=False)


def test_npn_moments_diagnostic_counts_bound_guards():
    mean = torch.tensor([2.0e10, 0.0, 1.0])
    variance = torch.tensor([-1.0, 0.5, 0.1])
    output_mean, output_variance, stats = npn_moments_diagnostic(mean, variance)
    reference_mean, reference_variance = npn_moments(mean, variance)
    torch.testing.assert_close(output_mean, reference_mean)
    torch.testing.assert_close(output_variance, reference_variance)
    assert set(stats) == {
        "mean_outside_guard",
        "variance_clamped_from_below",
        "log_ratio_clamped",
    }
    assert stats["mean_outside_guard"] == 1
    assert stats["variance_clamped_from_below"] == 1
    # The log-ratio floor is float-rounding protection; exact arithmetic keeps
    # the pre-clamp value non-negative, so a well-scaled input counts zero.
    assert stats["log_ratio_clamped"] == 0
    # The saturated element collapses to the r - 0 limit of the activation.
    assert output_mean[0].item() == 1.0


def test_npn_moments_diagnostic_counts_zero_on_clean_input():
    mean = torch.tensor([0.0, 1.0])
    variance = torch.tensor([0.1, 1.0])
    _, _, stats = npn_moments_diagnostic(mean, variance)
    assert stats == {
        "mean_outside_guard": 0,
        "variance_clamped_from_below": 0,
        "log_ratio_clamped": 0,
    }


def test_model_clamp_stats_accumulate_only_without_grad():
    torch.manual_seed(0)
    model = BayesianReturnModel(window_size=3, num_features=6)
    with torch.no_grad():
        cast(BayesianLinear, model.bnn_layers[-1]).bias_mu[1] = 100.0
    assert model.clamp_stats.forward_calls == 0
    # Grad-enabled forward (the training path) must not accumulate.
    model(torch.randn(4, 3, 6))
    assert model.clamp_stats.forward_calls == 0
    # Eval/no-grad forward accumulates and shows the max clamp binding.
    with torch.no_grad():
        output = model(torch.randn(4, 3, 6))
    stats = model.clamp_stats
    assert stats.forward_calls == 1
    assert stats.elements_observed == 4
    assert stats.log_variance_max_clamp_count == 4
    assert stats.log_variance_max_clamp_fraction == pytest.approx(1.0)
    assert stats.variance_floor_count >= 0
    assert stats.variance_floor_fraction <= 1.0
    assert (
        output.aleatoric_variance.max()
        <= model.variance_floor + math.exp(LOG_VARIANCE_MAX) + 1e-5
    )
    model.reset_clamp_stats()
    assert model.clamp_stats.forward_calls == 0
    assert model.clamp_stats.elements_observed == 0
    assert model.clamp_stats.log_variance_max_clamp_fraction == 0.0
    # Telemetry must stay out of the persisted state dictionary.
    assert all("clamp" not in name for name in model.state_dict())
    diagnostics = model.diagnostics()
    assert diagnostics["clamp_forward_calls"] == 0
    assert diagnostics["clamp_log_variance_max_fraction"] == 0.0


def test_training_history_reports_per_epoch_clamp_fractions():
    timestamp = np.arange(150, dtype=np.int64) * 60_000_000_000
    x = np.arange(150, dtype=np.float64)
    close = 100.0 * np.exp(np.cumsum(0.0005 * np.sin(x / 5.0)))
    open_ = np.concatenate(([close[0]], close[:-1]))
    market = MarketSeries(
        timestamp,
        open_,
        np.maximum(open_, close) * 1.0008,
        np.minimum(open_, close) * 0.9992,
        close,
        1000.0 + 100.0 * np.sin(x / 9.0) ** 2,
    )
    config = RunConfig(
        window_size=5,
        horizon=3,
        train_fraction=0.5,
        validation_fraction=0.25,
        batch_size=8,
        epochs=3,
        patience=2,
        min_epochs=1,
        learning_rate=2e-3,
        device="cpu",
        seed=7,
    )
    result = train_model(config, prepare_data(market, config), close=market.close)
    assert result.history
    for entry in result.history:
        assert 0.0 <= entry["log_variance_clamp_fraction"] <= 1.0
        assert 0.0 <= entry["variance_floor_clamp_fraction"] <= 1.0
    diagnostics = result.model.diagnostics()
    assert 0.0 <= diagnostics["clamp_log_variance_max_fraction"] <= 1.0
