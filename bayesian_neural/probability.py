"""Analytical Gaussian scores and diagonal moment propagation helpers."""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F


def inverse_softplus(value: float) -> float:
    if value <= 0.0:
        raise ValueError("inverse_softplus requires a positive value")
    return value if value > 20.0 else math.log(math.expm1(value))


def positive_variance(raw: torch.Tensor, minimum: float = 1e-6) -> torch.Tensor:
    """Map an unconstrained scalar output to a strictly positive variance."""
    if minimum <= 0.0:
        raise ValueError("minimum must be positive")
    return raw.new_tensor(float(minimum)) + F.softplus(raw)


def npn_moments(
    mean: torch.Tensor,
    variance: torch.Tensor,
    *,
    r: float = 1.0,
    q: float = 2.0,
    tau: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Propagate diagonal Gaussian moments through the NPN activation.

    The scalar integrals are analytical. Treating each hidden coordinate as
    independent after every layer is the diagonal assumed-density
    approximation used by the supported network.
    """
    if q <= 0.0 or tau <= 0.0:
        raise ValueError("q and tau must be positive")
    variance = variance.clamp_min(0.0)
    tau_variance = tau * variance
    denominator_one = 1.0 + tau_variance
    denominator_two = 2.0 * denominator_one - 1.0
    stable_mean = mean.clamp(-1.0e10, 1.0e10)
    tau_mean_square = tau * stable_mean.square()
    expected_exp = (
        q
        * torch.rsqrt(denominator_one)
        * torch.exp(-tau_mean_square / (2.0 * denominator_one))
    )
    output_mean = mean.new_tensor(float(r)) - expected_exp
    log_second = (
        2.0 * math.log(q)
        - 0.5 * torch.log(denominator_two)
        - tau_mean_square / denominator_two
    )
    log_ratio = (
        torch.log(denominator_one)
        - 0.5 * torch.log(denominator_two)
        + (tau_mean_square / denominator_one) * (tau_variance / denominator_two)
    ).clamp_min(0.0)
    output_variance = torch.exp(log_second) * (-torch.expm1(-log_ratio))
    return output_mean, output_variance.clamp_min(0.0)


def npn_moments_diagnostic(
    mean: torch.Tensor,
    variance: torch.Tensor,
    *,
    r: float = 1.0,
    q: float = 2.0,
    tau: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, int]]:
    """Recompute :func:`npn_moments` and count how often its guards bound.

    Audit-only helper for offline analysis; the training hot path stays in
    :func:`npn_moments`, which keeps no counters.  The guard expressions are
    duplicated here on purpose so the returned moments can be compared
    element-for-element against a plain :func:`npn_moments` call.  Note the
    ``log_ratio`` floor is float-rounding protection: analytically the
    pre-clamp value is non-negative, so a zero count is expected for
    well-scaled inputs.

    Returns the output moments plus counts of ``mean`` elements outside the
    ``±1e10`` guard, variance elements clamped up from below zero, and
    ``log_ratio`` elements that were clamped up to zero.
    """
    if q <= 0.0 or tau <= 0.0:
        raise ValueError("q and tau must be positive")
    output_mean, output_variance = npn_moments(mean, variance, r=r, q=q, tau=tau)
    with torch.no_grad():
        clamped_variance = variance.clamp_min(0.0)
        tau_variance = tau * clamped_variance
        denominator_one = 1.0 + tau_variance
        denominator_two = 2.0 * denominator_one - 1.0
        stable_mean = mean.clamp(-1.0e10, 1.0e10)
        tau_mean_square = tau * stable_mean.square()
        unclamped_log_ratio = (
            torch.log(denominator_one)
            - 0.5 * torch.log(denominator_two)
            + (tau_mean_square / denominator_one) * (tau_variance / denominator_two)
        )
        stats = {
            "mean_outside_guard": int((mean.abs() > 1.0e10).sum()),
            "variance_clamped_from_below": int((variance < 0.0).sum()),
            "log_ratio_clamped": int((unclamped_log_ratio < 0.0).sum()),
        }
    return output_mean, output_variance, stats


def gaussian_log_prob(
    mean: torch.Tensor,
    variance: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    """Elementwise log density for a Gaussian with variance parameterization."""
    mean, variance, target = torch.broadcast_tensors(mean, variance, target)
    variance = variance.clamp_min(torch.finfo(variance.dtype).tiny)
    return -0.5 * (
        torch.log(2.0 * torch.pi * variance) + (target - mean).square() / variance
    )


def gaussian_nll(
    mean: torch.Tensor,
    variance: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    """Mean Gaussian negative log likelihood."""
    return -gaussian_log_prob(mean, variance, target).mean()


def gaussian_crps(
    mean: torch.Tensor,
    standard_deviation: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    """Elementwise analytical CRPS for a Gaussian predictive distribution."""
    mean, standard_deviation, target = torch.broadcast_tensors(
        mean, standard_deviation, target
    )
    standard_deviation = standard_deviation.clamp_min(
        torch.finfo(standard_deviation.dtype).tiny
    )
    z = (target - mean) / standard_deviation
    normal_pdf = torch.exp(-0.5 * z.square()) / math.sqrt(2.0 * math.pi)
    normal_cdf = 0.5 * (1.0 + torch.erf(z / math.sqrt(2.0)))
    return standard_deviation * (
        z * (2.0 * normal_cdf - 1.0) + 2.0 * normal_pdf - 1.0 / math.sqrt(math.pi)
    )


def gaussian_crps_numpy(
    mean: np.ndarray,
    standard_deviation: np.ndarray,
    target: np.ndarray,
) -> np.ndarray:
    """Gaussian CRPS as a NumPy array for report generation."""
    mean = np.asarray(mean, dtype=np.float64)
    standard_deviation = np.maximum(
        np.asarray(standard_deviation, dtype=np.float64), np.finfo(float).tiny
    )
    target = np.asarray(target, dtype=np.float64)
    z = (target - mean) / standard_deviation
    normal_pdf = np.exp(-0.5 * z**2) / math.sqrt(2.0 * math.pi)
    from scipy.special import erf

    normal_cdf = 0.5 * (1.0 + erf(z / math.sqrt(2.0)))
    return standard_deviation * (
        z * (2.0 * normal_cdf - 1.0) + 2.0 * normal_pdf - 1.0 / math.sqrt(math.pi)
    )


def normal_quantile(probability: float) -> float:
    """Return a standard-normal quantile for an inference/report interval."""
    if not 0.0 < probability < 1.0:
        raise ValueError("probability must be strictly between zero and one")
    from scipy.stats import norm

    return float(norm.ppf(probability))


__all__ = [
    "gaussian_crps",
    "gaussian_crps_numpy",
    "gaussian_log_prob",
    "gaussian_nll",
    "inverse_softplus",
    "normal_quantile",
    "npn_moments",
    "npn_moments_diagnostic",
    "positive_variance",
]
