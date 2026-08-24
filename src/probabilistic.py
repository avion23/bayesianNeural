"""Analytical Student-t return-distribution primitives."""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from .student_t_math import _student_t_cdf_general

EPS_PROB = 1e-7
EPS_LOG = 1e-6


class StudentTPricer(nn.Module):
    def __init__(self, nu: float = 3.0):
        super().__init__()
        if nu <= 2.0:
            raise ValueError("nu must be > 2 for finite variance")
        self.nu = float(nu)
        self.register_buffer("scale", torch.tensor(math.sqrt(nu / (nu - 2.0))))

    def _cdf(self, arg: torch.Tensor, nu: torch.Tensor | None = None):
        if nu is None and self.nu == 3.0:
            sqrt3 = math.sqrt(3.0)
            return 0.5 + (1.0 / math.pi) * (
                torch.atan(arg / sqrt3) + sqrt3 * arg / (3.0 + arg.square())
            )
        return _student_t_cdf_general(arg, self.nu if nu is None else nu)

    def forward(self, sigma, log_moneyness, tte_minutes, mu=None, nu=None):
        tte_minutes = tte_minutes.clamp(min=1e-6)
        sigma_cond = sigma * torch.sqrt(tte_minutes / 5.0)
        sigma_cond = torch.sqrt(sigma_cond.square() + EPS_LOG**2)
        effective_lm = log_moneyness
        if mu is not None:
            effective_lm = log_moneyness + mu * (tte_minutes / 5.0)
        z = effective_lm / sigma_cond
        scale = self.scale if nu is None else torch.sqrt(nu / (nu - 2.0))
        p_up = self._cdf(z * scale, nu=nu)
        return EPS_PROB + (1.0 - 2.0 * EPS_PROB) * p_up


def student_t_nll(location, scale, df, target):
    """Mean Student-t negative log likelihood; ``scale`` is scale, not std."""
    scale = scale.clamp_min(torch.finfo(scale.dtype).tiny)
    z2 = ((target - location) / scale).square()
    per = (
        torch.lgamma(df / 2.0) - torch.lgamma((df + 1.0) / 2.0)
        + 0.5 * torch.log(df * torch.pi) + torch.log(scale)
        + 0.5 * (df + 1.0) * torch.log1p(z2 / df)
    )
    return per.mean()


def student_t_variational_nll_bound(
    location,
    scale,
    df,
    target,
    epistemic_var,
):
    """Closed-form upper bound on expected Student-t NLL.

    Let the latent location be Gaussian with mean ``location`` and variance
    ``epistemic_var``. Concavity of ``log`` gives

        E log(1 + (y-f)^2 / c)
        <= log(1 + E[(y-f)^2] / c),

    where E[(y-f)^2] is residual squared plus epistemic variance. Negating the
    expected log likelihood therefore yields the deterministic upper bound
    below. It is exact when epistemic variance is zero and, with analytical
    Gaussian KL, forms a sampling-free lower bound on log evidence.
    """
    scale = scale.clamp_min(torch.finfo(scale.dtype).tiny)
    epistemic_var = epistemic_var.clamp_min(0.0)
    expected_squared_residual = (target - location).square() + epistemic_var
    per = (
        torch.lgamma(df / 2.0) - torch.lgamma((df + 1.0) / 2.0)
        + 0.5 * torch.log(df * torch.pi) + torch.log(scale)
        + 0.5 * (df + 1.0)
        * torch.log1p(expected_squared_residual / (df * scale.square()))
    )
    return per.mean()


def student_t_crps_numpy(location, scale, df, target):
    import numpy as np
    from scipy.special import beta
    from scipy.stats import t

    location = np.asarray(location)
    scale = np.asarray(scale)
    z = (np.asarray(target) - location) / scale
    cdf = t.cdf(z, df=df)
    pdf = t.pdf(z, df=df)
    constant = (
        2.0 * np.sqrt(df) / (df - 1.0)
        * beta(0.5, df - 0.5) / beta(0.5, df / 2.0) ** 2
    )
    return scale * (
        z * (2.0 * cdf - 1.0)
        + 2.0 * pdf * (df + z * z) / (df - 1.0)
        - constant
    )
