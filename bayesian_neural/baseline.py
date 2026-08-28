"""Exact unconditional conjugate baseline."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .probability import (
    probability_positive,
    solve_static_posterior,
    static_predictive,
    student_t_crps_numpy,
    student_t_nll,
)


@dataclass(frozen=True, slots=True)
class UnconditionalStudentT:
    location: float
    scale: float
    degrees_of_freedom: float

    def nll(self, target: np.ndarray) -> float:
        values = torch.as_tensor(target, dtype=torch.float64)
        return float(
            student_t_nll(
                torch.full_like(values, self.location),
                torch.full_like(values, self.scale),
                self.degrees_of_freedom,
                values,
            )
        )

    def crps(self, target: np.ndarray) -> float:
        values = np.asarray(target, dtype=np.float64)
        return float(
            student_t_crps_numpy(
                np.full_like(values, self.location),
                np.full_like(values, self.scale),
                self.degrees_of_freedom,
                values,
            ).mean()
        )

    def probability_up(self) -> float:
        return float(
            probability_positive(
                torch.tensor(self.location, dtype=torch.float64),
                torch.tensor(self.scale, dtype=torch.float64),
                self.degrees_of_freedom,
            )
        )

    def to_dict(self) -> dict[str, float]:
        return {
            "location": self.location,
            "scale": self.scale,
            "degrees_of_freedom": self.degrees_of_freedom,
        }


def fit_unconditional_student_t(
    target: np.ndarray,
    *,
    prior_precision: float,
    variance_shape_prior: float,
    variance_scale_prior: float,
) -> UnconditionalStudentT:
    values = torch.as_tensor(target, dtype=torch.float64).reshape(-1)
    if values.numel() == 0:
        raise ValueError("cannot fit an empty baseline")
    design = torch.ones((values.numel(), 1), dtype=torch.float64)
    gram = design.T @ design
    information = design.T @ values
    target_square = values.square().sum()
    prior = torch.tensor([prior_precision], dtype=torch.float64)
    posterior = solve_static_posterior(
        gram + torch.diag(prior),
        information.reshape(-1),
        target_square,
        torch.zeros((), dtype=torch.float64),
        prior,
        variance_shape_prior,
        variance_scale_prior,
        values.numel(),
    )
    predictive = static_predictive(
        torch.ones((1, 1), dtype=torch.float64),
        torch.ones(1, dtype=torch.float64),
        posterior,
    )
    return UnconditionalStudentT(
        location=float(predictive.location[0]),
        scale=float(predictive.scale[0]),
        degrees_of_freedom=float(predictive.degrees_of_freedom),
    )
