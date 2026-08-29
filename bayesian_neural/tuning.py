"""Exact dynamic-variance tuning diagnostics.

This module only changes the two scalar parameters of an already conditioned
Bayesian model.  It never fits a second head and never reads the ultimate test
split when selecting a candidate.
"""
from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np
import torch
from scipy.stats import t

from .config import RunConfig
from .data import ExampleSplit, PreparedData
from .evaluation import PredictionArrays, predictive_crps, predictive_nll
from .model import BayesianReturnModel
from .probability import (
    filter_sequence,
    initial_dynamic_state,
    probability_positive,
)


def _sequence(
    value: ExampleSplit | tuple[Any, Any, Any],
    data: PreparedData | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if isinstance(value, ExampleSplit):
        if data is None:
            return (
                torch.as_tensor(value.inputs, dtype=torch.float32),
                torch.as_tensor(value.targets, dtype=torch.float64).reshape(-1),
                torch.as_tensor(value.transition_steps, dtype=torch.float64).reshape(-1),
            )
        return (
            torch.from_numpy(data.normalizer.normalize_inputs(value.inputs)),
            torch.from_numpy(data.normalizer.normalize_targets(value.targets)),
            torch.from_numpy(value.transition_steps.copy()).double(),
        )
    if not isinstance(value, tuple) or len(value) != 3:
        raise ValueError("tuning sequences must be ExampleSplit or (inputs, target, transitions)")
    inputs, target, transition = value
    inputs_tensor = torch.as_tensor(inputs, dtype=torch.float32)
    target_tensor = torch.as_tensor(target, dtype=torch.float64).reshape(-1)
    transition_tensor = torch.as_tensor(transition, dtype=torch.float64).reshape(-1)
    if inputs_tensor.dim() != 3 or len(inputs_tensor) != len(target_tensor):
        raise ValueError("tuning inputs and targets have incompatible shapes")
    if transition_tensor.shape != target_tensor.shape:
        raise ValueError("tuning transitions and targets have incompatible shapes")
    return inputs_tensor, target_tensor, transition_tensor


def _candidates(
    values: Iterable[float] | None,
    minimum: float,
    maximum: float,
    initial: float,
) -> tuple[float, ...]:
    if values is None:
        span = maximum - minimum
        values = [
            minimum + span * index / 6.0
            for index in range(1, 6)
        ]
        values = [*values, initial]
    result = sorted({float(value) for value in values})
    if not result:
        raise ValueError("tuning candidate lists must not be empty")
    if any(not minimum < value < maximum for value in result):
        raise ValueError("tuning candidates must lie strictly inside RunConfig bounds")
    return tuple(result)


def _prediction_arrays(
    moments: Any,
    target: torch.Tensor,
) -> PredictionArrays:
    return PredictionArrays(
        moments.location.detach().cpu().numpy(),
        moments.scale.detach().cpu().numpy(),
        moments.degrees_of_freedom.detach().cpu().numpy(),
        moments.epistemic_variance.detach().cpu().numpy(),
        moments.aleatoric_variance.detach().cpu().numpy(),
        moments.total_variance.detach().cpu().numpy(),
        moments.leverage.detach().cpu().numpy(),
        target.detach().cpu().numpy(),
    )


def _metrics(predictions: PredictionArrays, target_scale: float) -> dict[str, float]:
    location = predictions.location * target_scale
    target = predictions.target * target_scale
    scale = predictions.scale * target_scale
    probability = probability_positive(
        torch.from_numpy(location),
        torch.from_numpy(scale),
        torch.from_numpy(predictions.degrees_of_freedom),
    ).numpy()
    binary = target > 0.0
    clipped = np.clip(probability, 1e-7, 1.0 - 1e-7)
    quantiles = {}
    for level in (50, 80, 95):
        half_width = t.ppf(0.5 + level / 200.0, predictions.degrees_of_freedom) * scale
        quantiles[f"coverage_{level}"] = float(
            np.mean(np.abs(target - location) <= half_width)
        )
    nll = predictive_nll(predictions)
    rmse = float(np.sqrt(np.mean((predictions.target - predictions.location) ** 2)))
    return {
        "predictive_nll_normalized": nll,
        "nll": nll,
        "normalized_mean_rmse": rmse,
        "rmse": rmse,
        "crps_raw_return": predictive_crps(predictions, target_scale),
        "directional_accuracy": float(np.mean((location * target) > 0.0)),
        "directional_log_loss": float(
            -np.mean(
                binary * np.log(clipped)
                + (~binary) * np.log(1.0 - clipped)
            )
        ),
        **quantiles,
    }


def _validity(model: BayesianReturnModel, config: RunConfig) -> dict[str, bool]:
    require_rich = config.rich_enabled and config.rich_strength > 0.0
    model.validate_conditioned_state(require_rich=require_rich)
    return {
        "static_fitted": bool(model.static_fitted),
        "dynamic_fitted": bool(model.dynamic_fitted),
        "rich_fitted": bool(model.rich_fitted),
        "exact_bayesian": True,
        "rich_required": require_rich,
    }


def tune_dynamic_hyperparameters(
    model: BayesianReturnModel,
    calibration: PreparedData | ExampleSplit | tuple[Any, Any, Any],
    validation: ExampleSplit | tuple[Any, Any, Any] | None = None,
    config: RunConfig | None = None,
    *,
    process_std_values: Iterable[float] | None = None,
    variance_discount_values: Iterable[float] | None = None,
    device: torch.device | str | None = None,
    target_scale: float | None = None,
    apply: bool = False,
) -> dict[str, Any]:
    """Select dynamic variance parameters on calibration/validation only.

    ``calibration`` is filtered first for each candidate; validation is then
    scored from that exact posterior state.  The returned report is diagnostic
    and leaves the model untouched unless ``apply=True`` is explicitly used.
    """
    # Accept both ``(model, data, config)`` and the explicit
    # ``(model, calibration, validation, config)`` form.
    if isinstance(validation, RunConfig):
        if config is not None:
            raise ValueError("config was supplied twice")
        config, validation = validation, None
    if config is None:
        raise ValueError("config is required for exact dynamic tuning")
    data = calibration if isinstance(calibration, PreparedData) else None
    if data is not None:
        calibration_value: ExampleSplit | tuple[Any, Any, Any] = data.train
        validation_value: ExampleSplit | tuple[Any, Any, Any] = (
            data.validation if validation is None else validation
        )
        if target_scale is None:
            target_scale = data.normalizer.target_scale
    else:
        if validation is None:
            raise ValueError("validation data is required")
        calibration_value = calibration
        validation_value = validation
    if target_scale is None:
        target_scale = 1.0
    if not np.isfinite(target_scale) or target_scale <= 0.0:
        raise ValueError("target_scale must be positive and finite")

    validity = _validity(model, config)
    calibration_tensors = _sequence(calibration_value, data)
    validation_tensors = _sequence(validation_value, data)
    if len(calibration_tensors[1]) == 0 or len(validation_tensors[1]) == 0:
        raise ValueError("calibration and validation data must be non-empty")

    model_device = next(model.parameters()).device
    if device is not None and torch.device(device) != model_device:
        raise ValueError("tuning device must match the model device")
    tuning_device = model_device
    with torch.no_grad():
        calibration_design, calibration_noise, _, _ = model.design_and_noise(
            calibration_tensors[0].to(tuning_device)
        )
        validation_design, validation_noise, _, _ = model.design_and_noise(
            validation_tensors[0].to(tuning_device)
        )
    calibration_target = calibration_tensors[1].to(tuning_device)
    calibration_transition = calibration_tensors[2].to(tuning_device)
    validation_target = validation_tensors[1].to(tuning_device)
    validation_transition = validation_tensors[2].to(tuning_device)

    process_values = _candidates(
        process_std_values,
        config.minimum_process_std,
        config.maximum_process_std,
        config.process_std_init,
    )
    discount_values = _candidates(
        variance_discount_values,
        config.minimum_variance_discount,
        config.maximum_variance_discount,
        config.variance_discount_init,
    )

    candidates: list[dict[str, Any]] = []
    for process_std in process_values:
        for variance_discount in discount_values:
            initial_state = initial_dynamic_state(
                model.posterior_dimension,
                model.prior_precision(),
                config.variance_shape_prior,
                config.variance_scale_prior,
                dtype=torch.float64,
                device=tuning_device,
            )
            with torch.no_grad():
                calibration_moments, calibration_state, calibration_nll = filter_sequence(
                    calibration_design,
                    calibration_noise,
                    calibration_target,
                    initial_state,
                    process_std**2,
                    config.covariance_jitter,
                    calibration_transition,
                    variance_discount,
                )
                validation_moments, _, validation_nll = filter_sequence(
                    validation_design,
                    validation_noise,
                    validation_target,
                    calibration_state,
                    process_std**2,
                    config.covariance_jitter,
                    validation_transition,
                    variance_discount,
                )
            calibration_prediction = _prediction_arrays(
                calibration_moments, calibration_target
            )
            validation_prediction = _prediction_arrays(
                validation_moments, validation_target
            )
            calibration_metrics = _metrics(calibration_prediction, float(target_scale))
            validation_metrics = _metrics(validation_prediction, float(target_scale))
            candidates.append(
                {
                    "process_std": process_std,
                    "variance_discount": variance_discount,
                    "bayesian_validity": validity,
                    "rich_validity": validity["rich_fitted"] or not validity["rich_required"],
                    "calibration": calibration_metrics,
                    "validation": validation_metrics,
                    "calibration_nll": float(calibration_nll)
                    / len(calibration_target),
                    "validation_nll": float(validation_nll)
                    / len(validation_target),
                }
            )

    selected_candidate = min(
        candidates,
        key=lambda item: (
            item["validation"]["predictive_nll_normalized"],
            item["validation"]["normalized_mean_rmse"],
            item["process_std"],
            item["variance_discount"],
        ),
    )
    selected = {
        "process_std": selected_candidate["process_std"],
        "variance_discount": selected_candidate["variance_discount"],
        "validation": selected_candidate["validation"],
    }
    if apply:
        model.set_process_std(selected["process_std"])
        model.set_variance_discount(selected["variance_discount"])
        with torch.no_grad():
            selected_initial = initial_dynamic_state(
                model.posterior_dimension,
                model.prior_precision(),
                config.variance_shape_prior,
                config.variance_scale_prior,
                dtype=torch.float64,
                device=tuning_device,
            )
            _, selected_calibration_state, _ = filter_sequence(
                calibration_design,
                calibration_noise,
                calibration_target,
                selected_initial,
                selected["process_std"] ** 2,
                config.covariance_jitter,
                calibration_transition,
                selected["variance_discount"],
            )
            _, selected_validation_state, _ = filter_sequence(
                validation_design,
                validation_noise,
                validation_target,
                selected_calibration_state,
                selected["process_std"] ** 2,
                config.covariance_jitter,
                validation_transition,
                selected["variance_discount"],
            )
        model.set_dynamic_state(selected_validation_state)
        _validity(model, config)

    return {
        "diagnostic_only": True,
        "uses_ultimate_test_split": False,
        "selection_metric": {
            "primary": "validation.predictive_nll_normalized",
            "secondary": "validation.normalized_mean_rmse",
        },
        "bayesian_validity": validity,
        "validity": validity,
        "rich_validity": validity["rich_fitted"] or not validity["rich_required"],
        "calibration_examples": len(calibration_target),
        "validation_examples": len(validation_target),
        "candidate_order": [
            {"process_std": item["process_std"], "variance_discount": item["variance_discount"]}
            for item in candidates
        ],
        "candidates": candidates,
        "selected": selected,
        "applied": bool(apply),
    }


# A descriptive alias keeps callers from confusing this diagnostic with the
# training-time coordinate search.
tune_dynamic_variance = tune_dynamic_hyperparameters


__all__ = ["tune_dynamic_hyperparameters", "tune_dynamic_variance"]
