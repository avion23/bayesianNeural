"""Closed-form conjugate Bayesian-linear probability primitives."""
from __future__ import annotations

import math
from dataclasses import dataclass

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


def positive_std(raw: torch.Tensor, minimum: float) -> torch.Tensor:
    if minimum <= 0.0:
        raise ValueError("minimum must be positive")
    return raw.new_tensor(float(minimum)) + F.softplus(raw)


def positive_precision(raw: torch.Tensor, minimum: float = 1e-8) -> torch.Tensor:
    if minimum <= 0.0:
        raise ValueError("minimum must be positive")
    return raw.new_tensor(float(minimum)) + F.softplus(raw)


@dataclass(frozen=True, slots=True)
class ConjugatePosterior:
    mean: torch.Tensor
    precision_cholesky: torch.Tensor
    variance_shape: torch.Tensor
    variance_scale: torch.Tensor
    negative_log_evidence: torch.Tensor


def normal_inverse_gamma_negative_log_evidence(
    posterior_precision: torch.Tensor,
    information: torch.Tensor,
    weighted_target_square: torch.Tensor,
    log_relative_variance_determinant: torch.Tensor,
    prior_precision: torch.Tensor,
    variance_shape_prior: torch.Tensor | float,
    variance_scale_prior: torch.Tensor | float,
    sample_count: int,
) -> torch.Tensor:
    """Exact collapsed evidence for a heteroscedastic neural-linear model.

    Model::

        sigma^2 ~ InverseGamma(a0, b0)
        w | sigma^2 ~ Normal(0, sigma^2 diag(alpha)^-1)
        y_i | w, sigma^2 ~ Normal(phi_i^T w, sigma^2 r_i^2)

    ``posterior_precision`` is ``diag(alpha) + Phi^T R^-1 Phi`` and
    ``information`` is ``Phi^T R^-1 y``.  The function integrates both ``w``
    and ``sigma^2`` exactly.  All inputs may remain attached to autograd.
    """
    if sample_count <= 0:
        raise ValueError("sample_count must be positive")
    if posterior_precision.dim() != 2 or (
        posterior_precision.shape[0] != posterior_precision.shape[1]
    ):
        raise ValueError("posterior_precision must be square")
    dimension = posterior_precision.shape[0]
    if information.shape != (dimension,):
        raise ValueError("information shape does not match precision")
    if prior_precision.shape != (dimension,):
        raise ValueError("prior_precision must match the posterior dimension")
    if bool(torch.any(prior_precision <= 0.0)):
        raise ValueError("prior_precision must be positive")

    a0 = torch.as_tensor(
        variance_shape_prior,
        dtype=posterior_precision.dtype,
        device=posterior_precision.device,
    )
    b0 = torch.as_tensor(
        variance_scale_prior,
        dtype=posterior_precision.dtype,
        device=posterior_precision.device,
    )
    if bool(torch.any(a0 <= 0.0)) or bool(torch.any(b0 <= 0.0)):
        raise ValueError("inverse-gamma prior parameters must be positive")

    cholesky = torch.linalg.cholesky(posterior_precision)
    posterior_mean = torch.cholesky_solve(
        information.unsqueeze(1), cholesky
    ).squeeze(1)
    residual_quadratic = (
        weighted_target_square - torch.dot(information, posterior_mean)
    ).clamp_min(0.0)
    posterior_shape = a0 + 0.5 * float(sample_count)
    posterior_scale = b0 + 0.5 * residual_quadratic

    logdet_posterior_precision = 2.0 * torch.log(
        torch.diagonal(cholesky)
    ).sum()
    logdet_prior_precision = torch.log(prior_precision).sum()
    return (
        0.5 * float(sample_count) * posterior_precision.new_tensor(
            math.log(2.0 * math.pi)
        )
        + 0.5 * log_relative_variance_determinant
        - 0.5 * logdet_prior_precision
        + 0.5 * logdet_posterior_precision
        - a0 * torch.log(b0)
        + posterior_shape * torch.log(posterior_scale)
        - torch.lgamma(posterior_shape)
        + torch.lgamma(a0)
    )


def solve_normal_inverse_gamma_posterior(
    posterior_precision: torch.Tensor,
    information: torch.Tensor,
    weighted_target_square: torch.Tensor,
    log_relative_variance_determinant: torch.Tensor,
    prior_precision: torch.Tensor,
    variance_shape_prior: torch.Tensor | float,
    variance_scale_prior: torch.Tensor | float,
    sample_count: int,
) -> ConjugatePosterior:
    negative_log_evidence = normal_inverse_gamma_negative_log_evidence(
        posterior_precision,
        information,
        weighted_target_square,
        log_relative_variance_determinant,
        prior_precision,
        variance_shape_prior,
        variance_scale_prior,
        sample_count,
    )
    cholesky = torch.linalg.cholesky(posterior_precision)
    mean = torch.cholesky_solve(
        information.unsqueeze(1), cholesky
    ).squeeze(1)
    a0 = torch.as_tensor(
        variance_shape_prior,
        dtype=posterior_precision.dtype,
        device=posterior_precision.device,
    )
    b0 = torch.as_tensor(
        variance_scale_prior,
        dtype=posterior_precision.dtype,
        device=posterior_precision.device,
    )
    residual_quadratic = (
        weighted_target_square - torch.dot(information, mean)
    ).clamp_min(0.0)
    shape = a0 + 0.5 * float(sample_count)
    scale = b0 + 0.5 * residual_quadratic
    return ConjugatePosterior(
        mean,
        cholesky,
        shape,
        scale,
        negative_log_evidence,
    )


def student_t_predictive_parameters(
    design: torch.Tensor,
    relative_noise_std: torch.Tensor,
    posterior_mean: torch.Tensor,
    posterior_precision_cholesky: torch.Tensor,
    variance_shape: torch.Tensor,
    variance_scale: torch.Tensor,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Exact posterior predictive for the conjugate neural-linear head.

    Returns location, Student-t scale, degrees of freedom, epistemic variance,
    aleatoric variance, total variance, and the dimensionless leverage term.
    """
    if design.dim() != 2:
        raise ValueError("design must have shape [batch, dimension]")
    if relative_noise_std.shape != (design.shape[0],):
        raise ValueError("relative_noise_std must have shape [batch]")
    if posterior_mean.shape != (design.shape[1],):
        raise ValueError("posterior_mean shape does not match design")
    if posterior_precision_cholesky.shape != (
        design.shape[1],
        design.shape[1],
    ):
        raise ValueError("posterior precision Cholesky has the wrong shape")
    if variance_shape.numel() != 1 or variance_scale.numel() != 1:
        raise ValueError("posterior variance parameters must be scalar")
    if bool(variance_shape <= 1.0) or bool(variance_scale <= 0.0):
        raise ValueError("posterior variance parameters are invalid")

    location = design @ posterior_mean
    whitened = torch.linalg.solve_triangular(
        posterior_precision_cholesky,
        design.T,
        upper=False,
    )
    leverage = whitened.square().sum(dim=0)
    relative_noise_variance = relative_noise_std.square()
    joint_factor = relative_noise_variance + leverage

    degrees_of_freedom = 2.0 * variance_shape
    predictive_scale_squared = (
        variance_scale / variance_shape
    ) * joint_factor
    predictive_scale = torch.sqrt(
        predictive_scale_squared.clamp_min(
            torch.finfo(predictive_scale_squared.dtype).tiny
        )
    )

    expected_global_variance = variance_scale / (variance_shape - 1.0)
    aleatoric_variance = expected_global_variance * relative_noise_variance
    epistemic_variance = expected_global_variance * leverage
    total_variance = aleatoric_variance + epistemic_variance
    return (
        location,
        predictive_scale,
        degrees_of_freedom,
        epistemic_variance,
        aleatoric_variance,
        total_variance,
        leverage,
    )


def student_t_nll(
    location: torch.Tensor,
    scale: torch.Tensor,
    degrees_of_freedom: torch.Tensor | float,
    target: torch.Tensor,
) -> torch.Tensor:
    location, scale, target = torch.broadcast_tensors(location, scale, target)
    scale = scale.clamp_min(torch.finfo(scale.dtype).tiny)
    df = torch.as_tensor(
        degrees_of_freedom,
        dtype=location.dtype,
        device=location.device,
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


def _log_beta(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.lgamma(a) + torch.lgamma(b) - torch.lgamma(a + b)


def _beta_continued_fraction(
    a: torch.Tensor,
    b: torch.Tensor,
    x: torch.Tensor,
    iterations: int = 64,
) -> torch.Tensor:
    tiny = torch.full_like(x, torch.finfo(x.dtype).tiny)
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = torch.ones_like(x)
    d = 1.0 - qab * x / qap
    d = torch.where(d.abs() < tiny, tiny, d).reciprocal()
    h = d
    for index in range(1, iterations + 1):
        twice = 2 * index
        coefficient = index * (b - index) * x / (
            (qam + twice) * (a + twice)
        )
        d = torch.where(
            (1.0 + coefficient * d).abs() < tiny,
            tiny,
            1.0 + coefficient * d,
        )
        c = torch.where(
            (1.0 + coefficient / c).abs() < tiny,
            tiny,
            1.0 + coefficient / c,
        )
        d = d.reciprocal()
        h = h * d * c

        coefficient = -(
            (a + index) * (qab + index) * x
            / ((a + twice) * (qap + twice))
        )
        d = torch.where(
            (1.0 + coefficient * d).abs() < tiny,
            tiny,
            1.0 + coefficient * d,
        )
        c = torch.where(
            (1.0 + coefficient / c).abs() < tiny,
            tiny,
            1.0 + coefficient / c,
        )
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
    """Differentiable Student-t CDF with deterministic special functions."""
    df = torch.as_tensor(
        degrees_of_freedom,
        dtype=value.dtype,
        device=value.device,
    )
    if bool(torch.any(df <= 0.0)):
        raise ValueError("degrees_of_freedom must be positive")

    clipped = value.clamp(-12.0, 12.0)
    normal_cdf = 0.5 * (
        1.0 + torch.erf(value / torch.sqrt(value.new_tensor(2.0)))
    )
    normal_pdf = torch.exp(-0.5 * clipped.square()) / torch.sqrt(
        value.new_tensor(2.0 * torch.pi)
    )
    correction = (clipped.pow(3) + clipped) * normal_pdf / (4.0 * df)
    correction = torch.where(
        value.abs() < 12.0,
        correction,
        torch.zeros_like(correction),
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
    x_flip = (stable_value.square() / denominator).clamp(
        finfo.tiny, 1.0 - finfo.eps
    )
    x_argument = torch.where(complement, x_flip, x_direct)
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
    from scipy.special import beta
    from scipy.stats import t

    location = np.asarray(location, dtype=np.float64)
    scale = np.asarray(scale, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if np.any(scale <= 0.0):
        raise ValueError("scale must be positive")
    if degrees_of_freedom <= 1.0:
        raise ValueError("CRPS requires degrees_of_freedom greater than one")
    z = (target - location) / scale
    cdf = t.cdf(z, df=degrees_of_freedom)
    density = t.pdf(z, df=degrees_of_freedom)
    constant = (
        2.0
        * np.sqrt(degrees_of_freedom)
        / (degrees_of_freedom - 1.0)
        * beta(0.5, degrees_of_freedom - 0.5)
        / beta(0.5, degrees_of_freedom / 2.0) ** 2
    )
    return scale * (
        z * (2.0 * cdf - 1.0)
        + 2.0
        * density
        * (degrees_of_freedom + z**2)
        / (degrees_of_freedom - 1.0)
        - constant
    )
