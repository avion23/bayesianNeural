"""Train-fitted exact conjugate unconditional baseline."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from .probability import (
    probability_positive,
    solve_normal_inverse_gamma_posterior,
    student_t_crps_numpy,
    student_t_nll,
    student_t_predictive_parameters,
)


@dataclass(frozen=True, slots=True)
class UnconditionalStudentT:
    location: float
    scale: float
    degrees_of_freedom: float
    epistemic_variance: float
    aleatoric_variance: float

    def __post_init__(self) -> None:
        values = (
            self.location,
            self.scale,
            self.degrees_of_freedom,
            self.epistemic_variance,
            self.aleatoric_variance,
        )
        if not np.isfinite(values).all():
            raise ValueError("baseline parameters must be finite")
        if self.scale <= 0.0 or self.degrees_of_freedom <= 2.0:
            raise ValueError("baseline scale/df are invalid")
        if self.epistemic_variance < 0.0 or self.aleatoric_variance <= 0.0:
            raise ValueError("baseline variances are invalid")

    def nll(self, target: np.ndarray) -> float:
        target = np.asarray(target, dtype=np.float64)
        return float(
            student_t_nll(
                torch.full_like(torch.from_numpy(target), self.location),
                torch.full_like(torch.from_numpy(target), self.scale),
                self.degrees_of_freedom,
                torch.from_numpy(target),
            )
        )

    def probability_up(self) -> float:
        return float(
            probability_positive(
                torch.tensor(self.location, dtype=torch.float64),
                torch.tensor(self.scale, dtype=torch.float64),
                self.degrees_of_freedom,
            )
        )

    def crps(self, target: np.ndarray) -> float:
        target = np.asarray(target, dtype=np.float64)
        return float(
            student_t_crps_numpy(
                np.full_like(target, self.location),
                np.full_like(target, self.scale),
                self.degrees_of_freedom,
                target,
            ).mean()
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "location": self.location,
            "scale": self.scale,
            "degrees_of_freedom": self.degrees_of_freedom,
            "epistemic_variance": self.epistemic_variance,
            "aleatoric_variance": self.aleatoric_variance,
        }


def fit_unconditional_student_t(
    target: np.ndarray,
    *,
    prior_precision: float,
    variance_shape_prior: float,
    variance_scale_prior: float,
) -> UnconditionalStudentT:
    target_array = np.asarray(target, dtype=np.float64).reshape(-1)
    if len(target_array) < 2 or not np.isfinite(target_array).all():
        raise ValueError("baseline target must contain at least two finite values")
    y = torch.from_numpy(target_array)
    design = torch.ones((len(y), 1), dtype=torch.float64)
    relative_noise = torch.ones(len(y), dtype=torch.float64)
    alpha = torch.tensor([float(prior_precision)], dtype=torch.float64)
    precision = torch.diag(alpha) + design.T @ design
    information = design.T @ y
    posterior = solve_normal_inverse_gamma_posterior(
        precision,
        information,
        torch.dot(y, y),
        torch.zeros((), dtype=torch.float64),
        alpha,
        variance_shape_prior,
        variance_scale_prior,
        len(y),
    )
    (
        location,
        predictive_scale,
        degrees_of_freedom,
        epistemic,
        aleatoric,
        _total,
        _leverage,
    ) = student_t_predictive_parameters(
        torch.ones((1, 1), dtype=torch.float64),
        torch.ones(1, dtype=torch.float64),
        posterior.mean,
        posterior.precision_cholesky,
        posterior.variance_shape,
        posterior.variance_scale,
    )
    return UnconditionalStudentT(
        location=float(location[0]),
        scale=float(predictive_scale[0]),
        degrees_of_freedom=float(degrees_of_freedom),
        epistemic_variance=float(epistemic[0]),
        aleatoric_variance=float(aleatoric[0]),
    )
