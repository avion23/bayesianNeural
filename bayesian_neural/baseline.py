"""Small unconditional Gaussian reference model."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .probability import gaussian_crps_numpy, gaussian_nll


@dataclass(frozen=True, slots=True)
class UnconditionalGaussian:
    mean: float
    variance: float

    def nll(self, target: np.ndarray) -> float:
        values = torch.as_tensor(target, dtype=torch.float64)
        return float(
            gaussian_nll(
                torch.full_like(values, self.mean),
                torch.full_like(values, self.variance),
                values,
            )
        )

    def crps(self, target: np.ndarray) -> float:
        values = np.asarray(target, dtype=np.float64)
        return float(
            gaussian_crps_numpy(
                np.full_like(values, self.mean),
                np.full_like(values, np.sqrt(self.variance)),
                values,
            ).mean()
        )

    def to_dict(self) -> dict[str, float]:
        return {"mean": self.mean, "variance": self.variance}


def fit_unconditional_gaussian(target: np.ndarray) -> UnconditionalGaussian:
    values = np.asarray(target, dtype=np.float64).reshape(-1)
    if len(values) == 0 or not np.isfinite(values).all():
        raise ValueError("cannot fit an unconditional model to empty/non-finite data")
    return UnconditionalGaussian(
        mean=float(np.mean(values)),
        variance=max(float(np.var(values)), np.finfo(np.float64).tiny),
    )
