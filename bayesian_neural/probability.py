"""Analytical Gaussian scores and diagonal moment propagation helpers."""

from __future__ import annotations

import math

import numpy as np
import torch

_PI_OVER_8 = math.pi / 8.0


def inverse_softplus(value: float) -> float:
    if value <= 0.0:
        raise ValueError("inverse_softplus requires a positive value")
    return value if value > 20.0 else math.log(math.expm1(value))


def spiegelhalter_sigmoid_moment(
    mean: torch.Tensor,
    variance: torch.Tensor,
) -> torch.Tensor:
    """Analytical probit-approximated E[sigmoid(X)] for X ~ N(mean, variance).

    Uses the Spiegelhalter-Lauritzen (1990) probit scaling
    ``sigmoid(mean / sqrt(1 + (pi / 8) * variance))``, preserving strict
    monotonicity in ``mean`` while propagating epistemic variance cleanly.
    """
    clamped_var = variance.clamp_min(0.0)
    scale = torch.rsqrt(1.0 + _PI_OVER_8 * clamped_var)
    return torch.sigmoid(mean * scale)


def npn_moments(
    mean: torch.Tensor,
    variance: torch.Tensor | None,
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
    stable_mean = mean.clamp(-1.0e10, 1.0e10)
    tau_mean_square = tau * stable_mean.square()
    if variance is None:
        expected_exp = q * torch.exp(-0.5 * tau_mean_square)
        return r - expected_exp, torch.zeros_like(mean)

    variance = variance.clamp_min(0.0)
    tau_variance = tau * variance
    denominator_one = 1.0 + tau_variance
    denominator_two = 1.0 + 2.0 * tau_variance
    inv_one = denominator_one.reciprocal()
    inv_two = denominator_two.reciprocal()

    expected_exp = q * torch.sqrt(inv_one) * torch.exp(-0.5 * tau_mean_square * inv_one)
    output_mean = r - expected_exp

    log_two = torch.log(denominator_two)
    log_second = 2.0 * math.log(q) - 0.5 * log_two - tau_mean_square * inv_two
    # Exact non-negative identity: d1^2 / d2 = 1 + tau_var^2 / d2, avoiding
    # float32 catastrophic cancellation in log(d1) - 0.5 * log(d2) at small var.
    log_ratio = (
        0.5 * torch.log1p(tau_variance.square() * inv_two)
        + tau_mean_square * inv_one * tau_variance * inv_two
    )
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
    """Recompute :func:`npn_moments` and count how often its guards bound."""
    if q <= 0.0 or tau <= 0.0:
        raise ValueError("q and tau must be positive")
    output_mean, output_variance = npn_moments(mean, variance, r=r, q=q, tau=tau)
    with torch.no_grad():
        clamped_variance = variance.clamp_min(0.0)
        tau_variance = tau * clamped_variance
        denominator_one = 1.0 + tau_variance
        denominator_two = 1.0 + 2.0 * tau_variance
        stable_mean = mean.clamp(-1.0e10, 1.0e10)
        tau_mean_square = tau * stable_mean.square()
        unclamped_log_ratio = (
            0.5 * torch.log1p(tau_variance.square() / denominator_two)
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


def elbo_gaussian_nll(
    mean: torch.Tensor,
    aleatoric_variance: torch.Tensor,
    epistemic_variance: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    """Analytical expected Gaussian NLL under posterior predictive mean variance.

    For ``y | x, w ~ N(mu_w(x), sigma_ale^2(x))`` with ``E_q[mu_w] = mean`` and
    ``Var_q[mu_w] = epistemic_variance``, the exact variational expected NLL is
    ``NLL(target; mean, aleatoric_variance) + 0.5 * epistemic_variance / aleatoric_variance``.
    Unlike plugging ``aleatoric + epistemic`` into ``gaussian_nll`` during
    training, this penalizes epistemic variance on observed training points and
    prevents epistemic variance from substituting for aleatoric noise.
    """
    mean, aleatoric_variance, epistemic_variance, target = torch.broadcast_tensors(
        mean, aleatoric_variance, epistemic_variance, target
    )
    safe_aleatoric = aleatoric_variance.clamp_min(
        torch.finfo(aleatoric_variance.dtype).tiny
    )
    safe_epistemic = epistemic_variance.clamp_min(0.0)
    base_nll = -gaussian_log_prob(mean, safe_aleatoric, target)
    trace_penalty = 0.5 * safe_epistemic / safe_aleatoric
    return (base_nll + trace_penalty).mean()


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
    "elbo_gaussian_nll",
    "gaussian_crps",
    "gaussian_crps_numpy",
    "gaussian_log_prob",
    "gaussian_nll",
    "inverse_softplus",
    "normal_quantile",
    "npn_moments",
    "npn_moments_diagnostic",
    "spiegelhalter_sigmoid_moment",
]
