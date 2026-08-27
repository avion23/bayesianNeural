"""Sampling-free probability primitives used by training and inference."""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

_EPS_PROBABILITY = 1e-7


def inverse_softplus(value: float) -> float:
    if value <= 0.0:
        raise ValueError("inverse_softplus requires a positive value")
    if value > 20.0:
        return value
    return math.log(math.expm1(value))


def positive_scale(raw: torch.Tensor, minimum: float) -> torch.Tensor:
    """Map an unconstrained tensor to a strictly positive Student-t scale."""
    return raw.new_tensor(float(minimum)) + F.softplus(raw)


def student_t_nll(
    location: torch.Tensor,
    scale: torch.Tensor,
    degrees_of_freedom: torch.Tensor | float,
    target: torch.Tensor,
) -> torch.Tensor:
    """Mean Student-t negative log likelihood.

    ``scale`` is the Student-t scale parameter, not its standard deviation.
    """
    location, scale, target = torch.broadcast_tensors(location, scale, target)
    scale = scale.clamp_min(torch.finfo(scale.dtype).tiny)
    df = torch.as_tensor(
        degrees_of_freedom, dtype=location.dtype, device=location.device
    )
    squared = ((target - location) / scale).square()
    loss = (
        torch.lgamma(df / 2.0)
        - torch.lgamma((df + 1.0) / 2.0)
        + 0.5 * torch.log(df * torch.pi)
        + torch.log(scale)
        + 0.5 * (df + 1.0) * torch.log1p(squared / df)
    )
    return loss.mean()


def student_t_expected_nll_upper_bound(
    location_mean: torch.Tensor,
    conditional_scale: torch.Tensor,
    degrees_of_freedom: torch.Tensor | float,
    target: torch.Tensor,
    location_variance: torch.Tensor,
) -> torch.Tensor:
    """Closed-form upper bound on expected Student-t negative log likelihood.

    Let ``f ~ Normal(location_mean, location_variance)`` and
    ``y | f ~ StudentT(df, f, conditional_scale)``. Concavity of ``log`` gives

        E log(1 + (y-f)^2 / c)
        <= log(1 + E[(y-f)^2] / c).

    Since ``E[(y-f)^2] = (y-location_mean)^2 + location_variance``, the
    expression below is deterministic, differentiable, and exact when the
    location variance is zero. Together with an analytical Gaussian KL, its
    negative is a valid sampling-free lower bound on log evidence.
    """
    location_mean, conditional_scale, target, location_variance = (
        torch.broadcast_tensors(
            location_mean, conditional_scale, target, location_variance
        )
    )
    conditional_scale = conditional_scale.clamp_min(
        torch.finfo(conditional_scale.dtype).tiny
    )
    location_variance = location_variance.clamp_min(0.0)
    df = torch.as_tensor(
        degrees_of_freedom,
        dtype=location_mean.dtype,
        device=location_mean.device,
    )
    expected_squared_residual = (
        target - location_mean
    ).square() + location_variance
    loss = (
        torch.lgamma(df / 2.0)
        - torch.lgamma((df + 1.0) / 2.0)
        + 0.5 * torch.log(df * torch.pi)
        + torch.log(conditional_scale)
        + 0.5
        * (df + 1.0)
        * torch.log1p(
            expected_squared_residual
            / (df * conditional_scale.square())
        )
    )
    return loss.mean()


def predictive_scale_from_variance(
    total_variance: torch.Tensor,
    degrees_of_freedom: torch.Tensor | float,
) -> torch.Tensor:
    """Student-t scale whose variance equals ``total_variance``."""
    df = torch.as_tensor(
        degrees_of_freedom,
        dtype=total_variance.dtype,
        device=total_variance.device,
    )
    if bool(torch.any(df <= 2.0)):
        raise ValueError("degrees_of_freedom must be greater than two")
    return torch.sqrt(
        total_variance.clamp_min(torch.finfo(total_variance.dtype).tiny)
        * (df - 2.0)
        / df
    )


def _log_beta(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.lgamma(a) + torch.lgamma(b) - torch.lgamma(a + b)


def _beta_continued_fraction(
    a: torch.Tensor,
    b: torch.Tensor,
    x: torch.Tensor,
    iterations: int = 64,
) -> torch.Tensor:
    """Regularized incomplete beta on its convergent branch."""
    tiny = torch.full_like(x, torch.finfo(x.dtype).tiny)
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0

    c = torch.ones_like(x)
    d = 1.0 - qab * x / qap
    d = torch.where(d.abs() < tiny, tiny, d)
    d = d.reciprocal()
    h = d

    for index in range(1, iterations + 1):
        twice = 2 * index
        coefficient = (
            index
            * (b - index)
            * x
            / ((qam + twice) * (a + twice))
        )
        d = 1.0 + coefficient * d
        d = torch.where(d.abs() < tiny, tiny, d)
        c = 1.0 + coefficient / c
        c = torch.where(c.abs() < tiny, tiny, c)
        d = d.reciprocal()
        h = h * d * c

        coefficient = -(
            (a + index)
            * (qab + index)
            * x
            / ((a + twice) * (qap + twice))
        )
        d = 1.0 + coefficient * d
        d = torch.where(d.abs() < tiny, tiny, d)
        c = 1.0 + coefficient / c
        c = torch.where(c.abs() < tiny, tiny, c)
        d = d.reciprocal()
        h = h * d * c

    log_front = (
        a * torch.log(x)
        + b * torch.log1p(-x)
        - torch.log(a)
        - _log_beta(a, b)
    )
    return torch.exp(log_front) * h


def student_t_cdf(
    value: torch.Tensor,
    degrees_of_freedom: torch.Tensor | float,
) -> torch.Tensor:
    """Differentiable Student-t CDF without numerical sampling."""
    df = torch.as_tensor(
        degrees_of_freedom, dtype=value.dtype, device=value.device
    )
    if bool(torch.any(df <= 0.0)):
        raise ValueError("degrees_of_freedom must be positive")

    # For very large df use the first-order Gaussian-limit expansion. The beta
    # continued fraction loses float32 precision in this regime.
    clipped = value.clamp(-12.0, 12.0)
    normal_cdf = 0.5 * (
        1.0 + torch.erf(value / torch.sqrt(value.new_tensor(2.0)))
    )
    normal_pdf = torch.exp(-0.5 * clipped.square()) / torch.sqrt(
        value.new_tensor(2.0 * torch.pi)
    )
    correction = (
        (clipped.pow(3) + clipped) * normal_pdf / (4.0 * df)
    )
    correction = torch.where(
        value.abs() < 12.0, correction, torch.zeros_like(correction)
    )
    asymptotic = normal_cdf - correction

    stable_value = torch.where(df > 1000.0, clipped, value)
    denominator = df + stable_value.square()
    x = df / denominator
    a = df / 2.0
    b = torch.as_tensor(0.5, dtype=value.dtype, device=value.device)
    pivot = (a + 1.0) / (a + b + 2.0)
    complement = x >= pivot

    finfo = torch.finfo(value.dtype)
    x_direct = x.clamp(finfo.tiny, 1.0 - finfo.eps)
    x_complement = (
        stable_value.square() / denominator
    ).clamp(finfo.tiny, 1.0 - finfo.eps)
    x_argument = torch.where(complement, x_complement, x_direct)
    a_argument = torch.where(complement, b, a)
    b_argument = torch.where(complement, a, b)
    fraction = _beta_continued_fraction(
        a_argument, b_argument, x_argument
    )
    regularized = torch.where(complement, 1.0 - fraction, fraction)
    regular = torch.where(
        stable_value > 0.0,
        1.0 - 0.5 * regularized,
        0.5 * regularized,
    )

    # The beta representation is even before the sign branch. Use the analytic
    # derivative at zero to retain the correct local slope.
    log_density_zero = (
        torch.lgamma((df + 1.0) / 2.0)
        - torch.lgamma(df / 2.0)
        - 0.5 * torch.log(df * torch.pi)
    )
    central = 0.5 + stable_value * torch.exp(log_density_zero)
    regular = torch.where(stable_value.abs() < 1e-4, central, regular)
    result = torch.where(df > 1000.0, asymptotic, regular).clamp(0.0, 1.0)
    return torch.where(value == 0.0, value.new_tensor(0.5), result)


def probability_positive(
    location: torch.Tensor,
    predictive_scale: torch.Tensor,
    degrees_of_freedom: torch.Tensor | float,
) -> torch.Tensor:
    """Return ``P(Y > 0)`` for a Student-t location/scale distribution."""
    standardized = location / predictive_scale.clamp_min(
        torch.finfo(predictive_scale.dtype).tiny
    )
    probability = student_t_cdf(standardized, degrees_of_freedom)
    return _EPS_PROBABILITY + (
        1.0 - 2.0 * _EPS_PROBABILITY
    ) * probability


def student_t_quantile(probability: float, degrees_of_freedom: float) -> float:
    if not 0.0 < probability < 1.0:
        raise ValueError("probability must be strictly between zero and one")
    if degrees_of_freedom <= 0.0:
        raise ValueError("degrees_of_freedom must be positive")
    from scipy.stats import t

    return float(t.ppf(probability, degrees_of_freedom))


def student_t_crps_numpy(
    location: np.ndarray,
    scale: np.ndarray,
    degrees_of_freedom: float,
    target: np.ndarray,
) -> np.ndarray:
    """Closed-form CRPS for a Student-t location/scale distribution."""
    from scipy.special import beta
    from scipy.stats import t

    location = np.asarray(location, dtype=np.float64)
    scale = np.asarray(scale, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if np.any(scale <= 0.0):
        raise ValueError("scale must be positive")
    if degrees_of_freedom <= 1.0:
        raise ValueError("CRPS requires degrees_of_freedom greater than one")

    standardized = (target - location) / scale
    cdf = t.cdf(standardized, df=degrees_of_freedom)
    density = t.pdf(standardized, df=degrees_of_freedom)
    constant = (
        2.0
        * np.sqrt(degrees_of_freedom)
        / (degrees_of_freedom - 1.0)
        * beta(0.5, degrees_of_freedom - 0.5)
        / beta(0.5, degrees_of_freedom / 2.0) ** 2
    )
    return scale * (
        standardized * (2.0 * cdf - 1.0)
        + 2.0
        * density
        * (degrees_of_freedom + standardized**2)
        / (degrees_of_freedom - 1.0)
        - constant
    )


def kl_warmup(epoch: int, warmup_epochs: int, schedule: str) -> float:
    """Monotone KL warm-up that reaches exactly one."""
    if epoch <= 0 or warmup_epochs <= 0:
        raise ValueError("epoch and warmup_epochs must be positive")
    progress = min(1.0, epoch / warmup_epochs)
    if schedule == "linear":
        return progress
    if schedule == "cosine":
        return 0.5 * (1.0 - math.cos(math.pi * progress))
    raise ValueError(f"unsupported KL schedule: {schedule}")
