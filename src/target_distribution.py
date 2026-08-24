"""Affine transforms for normalized predictive return distributions."""
from __future__ import annotations

import torch

from canonical_bnn import student_t_direction_probability

_VARIANCE_KEYS = (
    "aleatoric_var",
    "epistemic_var",
    "uncalibrated_aleatoric_var",
    "uncalibrated_epistemic_var",
    "uncalibrated_total_var",
    "total_var",
)
_SCALE_KEYS = (
    "student_t_scale",
    "conditional_student_t_scale",
    "total_std",
)


def _broadcast_stat(value, reference: torch.Tensor, name: str) -> torch.Tensor:
    tensor = torch.as_tensor(
        value,
        device=reference.device,
        dtype=reference.dtype,
    )
    if tensor.numel() == 1:
        return tensor.reshape([1] * reference.dim())
    if tensor.numel() != reference.shape[0]:
        raise ValueError(
            f"{name} has {tensor.numel()} values for a batch of "
            f"{reference.shape[0]}"
        )
    return tensor.reshape(
        reference.shape[0], *([1] * (reference.dim() - 1))
    )


def denormalize_target(
    target: torch.Tensor,
    target_median,
    target_iqr,
) -> torch.Tensor:
    median = _broadcast_stat(target_median, target, "target_median")
    iqr = _broadcast_stat(target_iqr, target, "target_iqr")
    if torch.any(iqr <= 0.0):
        raise ValueError("target_iqr must be positive")
    return target * iqr + median


def denormalize_predictive_distribution(
    prediction: dict[str, torch.Tensor],
    target_median,
    target_iqr,
) -> dict[str, torch.Tensor]:
    """Return an equivalent Student-t approximation in raw target units."""
    location = prediction["location"]
    median = _broadcast_stat(target_median, location, "target_median")
    iqr = _broadcast_stat(target_iqr, location, "target_iqr")
    if torch.any(iqr <= 0.0):
        raise ValueError("target_iqr must be positive")

    scale_factor = iqr.abs()
    variance_factor = scale_factor.square()
    raw = dict(prediction)
    raw_location = location * iqr + median
    raw["location"] = raw_location
    raw["mean"] = raw_location

    for key in _VARIANCE_KEYS:
        if key in prediction:
            raw[key] = prediction[key] * variance_factor
    for key in _SCALE_KEYS:
        if key in prediction:
            raw[key] = prediction[key] * scale_factor
    if "log_var" in prediction:
        raw["log_var"] = raw["total_var"].clamp_min(
            torch.finfo(location.dtype).tiny
        ).log()

    p_up, p_down = student_t_direction_probability(
        raw_location,
        raw["student_t_scale"],
        raw["student_t_df"],
    )
    raw["p_up"] = p_up
    raw["p_down"] = p_down

    for key in ("pred_interval_95", "pred_interval_80"):
        if key not in prediction:
            continue
        raw[key] = {
            "lower": prediction[key]["lower"] * iqr + median,
            "upper": prediction[key]["upper"] * iqr + median,
        }
    return raw
