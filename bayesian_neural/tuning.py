"""Exact dynamic-variance tuning diagnostics.

This module only changes the two scalar parameters of an already conditioned
Bayesian model.  It never fits a second head and never reads the ultimate test
split when selecting a candidate.
"""
from __future__ import annotations

import time
from collections.abc import Callable, Iterable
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


def _ranges(count: int, size: int) -> Iterable[tuple[int, int]]:
    for start in range(0, count, size):
        yield start, min(count, start + size)


class _MetricBuffer:
    """Bounded-memory metric accumulator for one candidate.

    Only chunk-sized device tensors are alive at any moment.  The buffers keep
    the small per-row prediction columns needed to reproduce whole-split
    metrics exactly; design/noise rows are never retained across chunks.
    """

    def __init__(self) -> None:
        self._chunks: list[tuple[np.ndarray, ...]] = []

    def add(self, moments: Any, target: torch.Tensor) -> None:
        self._chunks.append(
            (
                moments.location.detach().cpu().numpy(),
                moments.scale.detach().cpu().numpy(),
                moments.degrees_of_freedom.detach().cpu().numpy(),
                moments.epistemic_variance.detach().cpu().numpy(),
                moments.aleatoric_variance.detach().cpu().numpy(),
                moments.total_variance.detach().cpu().numpy(),
                moments.leverage.detach().cpu().numpy(),
                target.detach().cpu().numpy(),
            )
        )

    def arrays(self) -> PredictionArrays:
        return PredictionArrays(
            *(np.concatenate(columns) for columns in zip(*self._chunks))
        )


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
    filter_chunk_size: int | None = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Select dynamic variance parameters on calibration/validation only.

    ``calibration`` is filtered first for each candidate; validation is then
    scored from that exact posterior state.  Both splits are processed in
    ``filter_chunk_size``-sized chronological chunks: encoder features are
    recomputed per candidate and chunk, and only the exact ``DynamicState``
    carries across chunk boundaries.  The returned report is diagnostic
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
    chunk_size = (
        config.filter_chunk_size
        if filter_chunk_size is None
        else int(filter_chunk_size)
    )
    if chunk_size <= 0:
        raise ValueError("filter chunk size must be positive")

    def filter_chunks(
        inputs: torch.Tensor,
        target: torch.Tensor,
        transition: torch.Tensor,
        state: Any,
        process_variance: float,
        discount: float,
        buffer: _MetricBuffer | None,
    ) -> tuple[Any, torch.Tensor]:
        """Filter one split chunk by chunk, carrying DynamicState exactly."""
        total_nll = torch.zeros((), dtype=torch.float64, device=tuning_device)
        for start, end in _ranges(len(target), chunk_size):
            design, noise, _, _ = model.design_and_noise(
                inputs[start:end].to(tuning_device)
            )
            chunk_target = target[start:end].to(tuning_device)
            moments, state, nll = filter_sequence(
                design,
                noise,
                chunk_target,
                state,
                process_variance,
                config.covariance_jitter,
                transition[start:end].to(tuning_device),
                discount,
            )
            total_nll = total_nll + nll
            if buffer is not None:
                buffer.add(moments, chunk_target)
        return state, total_nll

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
    total_candidates = len(process_values) * len(discount_values)
    tuning_start = time.perf_counter()
    candidate_index = 0
    for process_std in process_values:
        for variance_discount in discount_values:
            candidate_start = time.perf_counter()
            initial_state = initial_dynamic_state(
                model.posterior_dimension,
                model.prior_precision(),
                config.variance_shape_prior,
                config.variance_scale_prior,
                dtype=torch.float64,
                device=tuning_device,
            )
            calibration_buffer = _MetricBuffer()
            validation_buffer = _MetricBuffer()
            with torch.no_grad():
                # Calibration selection state always precedes validation
                # scoring; only the exact DynamicState crosses the boundary.
                calibration_state, calibration_nll = filter_chunks(
                    calibration_tensors[0],
                    calibration_tensors[1],
                    calibration_tensors[2],
                    initial_state,
                    process_std**2,
                    variance_discount,
                    calibration_buffer,
                )
                validation_state, validation_nll = filter_chunks(
                    validation_tensors[0],
                    validation_tensors[1],
                    validation_tensors[2],
                    calibration_state,
                    process_std**2,
                    variance_discount,
                    validation_buffer,
                )
            calibration_metrics = _metrics(
                calibration_buffer.arrays(), float(target_scale)
            )
            validation_metrics = _metrics(
                validation_buffer.arrays(), float(target_scale)
            )
            candidates.append(
                {
                    "process_std": process_std,
                    "variance_discount": variance_discount,
                    "bayesian_validity": validity,
                    "rich_validity": validity["rich_fitted"] or not validity["rich_required"],
                    "calibration": calibration_metrics,
                    "validation": validation_metrics,
                    "calibration_nll": float(calibration_nll)
                    / len(calibration_tensors[1]),
                    "validation_nll": float(validation_nll)
                    / len(validation_tensors[1]),
                }
            )
            candidate_index += 1
            if progress_callback is not None:
                now = time.perf_counter()
                progress_callback(
                    {
                        "status": "tuning",
                        "phase": "candidate",
                        "candidate_index": candidate_index,
                        "candidate_count": total_candidates,
                        "process_std": process_std,
                        "variance_discount": variance_discount,
                        "elapsed_seconds": now - tuning_start,
                        "candidate_duration_seconds": now - candidate_start,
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
            selected_calibration_state, _ = filter_chunks(
                calibration_tensors[0],
                calibration_tensors[1],
                calibration_tensors[2],
                selected_initial,
                selected["process_std"] ** 2,
                selected["variance_discount"],
                None,
            )
            selected_validation_state, _ = filter_chunks(
                validation_tensors[0],
                validation_tensors[1],
                validation_tensors[2],
                selected_calibration_state,
                selected["process_std"] ** 2,
                selected["variance_discount"],
                None,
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
        "calibration_examples": len(calibration_tensors[1]),
        "validation_examples": len(validation_tensors[1]),
        "filter_chunk_size": chunk_size,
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
