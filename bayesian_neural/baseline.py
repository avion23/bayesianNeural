"""Train-only unconditional probabilistic baseline."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.stats import t


@dataclass(frozen=True, slots=True)
class UnconditionalStudentT:
    """One location/scale distribution fitted only on training targets."""

    location: float
    scale: float
    degrees_of_freedom: float

    def __post_init__(self) -> None:
        if not np.isfinite(self.location):
            raise ValueError("baseline location must be finite")
        if not np.isfinite(self.scale) or self.scale <= 0.0:
            raise ValueError("baseline scale must be positive and finite")
        if self.degrees_of_freedom <= 2.0:
            raise ValueError("baseline degrees_of_freedom must exceed two")

    def nll(self, target: np.ndarray) -> float:
        target = np.asarray(target, dtype=np.float64)
        return float(
            -np.mean(
                t.logpdf(
                    target,
                    df=self.degrees_of_freedom,
                    loc=self.location,
                    scale=self.scale,
                )
            )
        )

    def probability_up(self) -> float:
        return float(
            t.cdf(
                self.location / self.scale,
                df=self.degrees_of_freedom,
            )
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "location": self.location,
            "scale": self.scale,
            "degrees_of_freedom": self.degrees_of_freedom,
        }


def fit_unconditional_student_t(
    target: np.ndarray,
    degrees_of_freedom: float,
) -> UnconditionalStudentT:
    """Fit deterministic location and scale by maximum likelihood."""
    target = np.asarray(target, dtype=np.float64).reshape(-1)
    if len(target) == 0 or not np.isfinite(target).all():
        raise ValueError("baseline target must be finite and non-empty")
    if degrees_of_freedom <= 2.0:
        raise ValueError("degrees_of_freedom must exceed two")

    initial_location = float(np.median(target))
    initial_std = max(float(np.std(target)), 1e-4)
    initial_scale = initial_std * np.sqrt(
        (degrees_of_freedom - 2.0) / degrees_of_freedom
    )

    def objective(parameters: np.ndarray) -> float:
        location = float(parameters[0])
        scale = float(np.exp(parameters[1]))
        value = -np.mean(
            t.logpdf(
                target,
                df=degrees_of_freedom,
                loc=location,
                scale=scale,
            )
        )
        return float(value) if np.isfinite(value) else 1e100

    result = minimize(
        objective,
        np.array([initial_location, np.log(initial_scale)], dtype=np.float64),
        method="L-BFGS-B",
        bounds=((None, None), (np.log(1e-6), np.log(1e3))),
        options={"maxiter": 500, "ftol": 1e-12},
    )
    if result.success and np.isfinite(result.fun):
        location = float(result.x[0])
        scale = float(np.exp(result.x[1]))
    else:
        location = initial_location
        scale = initial_scale
    return UnconditionalStudentT(location, scale, degrees_of_freedom)
