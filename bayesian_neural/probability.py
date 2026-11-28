"""Analytical Gaussian scores and diagonal moment propagation primitives."""

from __future__ import annotations

import math

import numpy as np
import torch
from scipy.special import erf, ndtri

_PI_OVER_8 = math.pi / 8.0
_INV_SQRT_2 = 1.0 / math.sqrt(2.0)
_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)
_INV_SQRT_PI = 1.0 / math.sqrt(math.pi)


def inverse_softplus(value: float) -> float:
    if value <= 0.0:
        raise ValueError("inverse_softplus requires a positive value")
    return value if value > 20.0 else math.log(math.expm1(value))


def spiegelhalter_sigmoid_moments(
    mean: torch.Tensor,
    variance: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Analytical probit E[sigmoid(X)] and Var[sigmoid(X)] for X ~ N(mean, variance)."""
    clamped_var = variance.clamp_min(0.0)
    scale = torch.rsqrt(1.0 + _PI_OVER_8 * clamped_var)
    e_sig = torch.sigmoid(mean * scale)
    var_sig = (e_sig * (1.0 - e_sig) * (1.0 - scale)).clamp_min(0.0)
    return e_sig, var_sig


def spiegelhalter_sigmoid_moment(
    mean: torch.Tensor,
    variance: torch.Tensor,
) -> torch.Tensor:
    """Analytical probit-approximated E[sigmoid(X)] for X ~ N(mean, variance)."""
    return spiegelhalter_sigmoid_moments(mean, variance)[0]


def lognormal_aleatoric_moments(
    raw_mean: torch.Tensor,
    raw_variance: torch.Tensor,
    *,
    log_min: float,
    log_range: float,
    variance_floor: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Closed-form log-normal E[sigma_ale^2] and Var[log sigma_ale^2] under bounded sigmoid."""
    e_sig, var_sig = spiegelhalter_sigmoid_moments(raw_mean, raw_variance)
    mu_log_var = log_min + log_range * e_sig
    var_log_var = (log_range * log_range) * var_sig
    aleatoric = variance_floor + torch.exp(mu_log_var + 0.5 * var_log_var)
    return aleatoric, var_log_var


def _npn_core(
    mean: torch.Tensor,
    variance: torch.Tensor,
    r: float,
    q: float,
    log_q_sq: float,
    tau: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    stable_mean = mean.clamp(-1.0e10, 1.0e10)
    tau_mean_square = tau * stable_mean.square()
    tau_variance = tau * variance.clamp_min(0.0)
    inv_one = (1.0 + tau_variance).reciprocal()
    denominator_two = 1.0 + 2.0 * tau_variance
    inv_two = denominator_two.reciprocal()

    expected_exp = q * torch.sqrt(inv_one) * torch.exp(-0.5 * tau_mean_square * inv_one)
    output_mean = r - expected_exp

    log_second = log_q_sq - 0.5 * torch.log(denominator_two) - tau_mean_square * inv_two
    log_ratio = (
        0.5 * torch.log1p(tau_variance.square() * inv_two)
        + tau_mean_square * inv_one * tau_variance * inv_two
    )
    output_variance = (torch.exp(log_second) * (-torch.expm1(-log_ratio))).clamp_min(0.0)
    return output_mean, output_variance, log_ratio


def npn_moments(
    mean: torch.Tensor,
    variance: torch.Tensor | None,
    *,
    r: float = 1.0,
    q: float = 2.0,
    tau: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Propagate diagonal Gaussian moments through v(x) = r - q * exp(-tau * x^2 / 2)."""
    if q <= 0.0 or tau <= 0.0:
        raise ValueError("q and tau must be positive")
    if variance is None:
        stable_mean = mean.clamp(-1.0e10, 1.0e10)
        return r - q * torch.exp(-0.5 * tau * stable_mean.square()), torch.zeros_like(mean)
    out_mean, out_var, _ = _npn_core(
        mean, variance, float(r), float(q), 2.0 * math.log(q), float(tau)
    )
    return out_mean, out_var


def npn_offdiag_covariance(
    mean: torch.Tensor,
    diag_variance: torch.Tensor,
    covariance: torch.Tensor,
    *,
    q: float = 2.0,
    tau: float = 1.0,
) -> torch.Tensor:
    """Exact bivariate Weierstrass off-diagonal Cov(v(Z_i), v(Z_j)) for correlated Z."""
    if q <= 0.0 or tau <= 0.0:
        raise ValueError("q and tau must be positive")
    stable_mean = mean.clamp(-1.0e10, 1.0e10)
    v = diag_variance.clamp_min(0.0)
    d = 1.0 + tau * v
    inv_d = d.reciprocal()
    mu_sq_over_d = stable_mean.square() * inv_d
    e_1d = torch.sqrt(inv_d) * torch.exp(-0.5 * tau * mu_sq_over_d)

    d_prod = d.unsqueeze(-1) * d.unsqueeze(-2)
    max_c_sq = v.unsqueeze(-1) * v.unsqueeze(-2)
    tau_c = tau * covariance
    tau_c_sq = torch.minimum(tau_c.square(), (tau * tau) * max_c_sq)
    ratio_c = (tau_c_sq / d_prod).clamp(max=1.0 - 1e-7)
    det = (d_prod - tau_c_sq).clamp_min(1.0)

    mu_prod = stable_mean.unsqueeze(-1) * stable_mean.unsqueeze(-2)
    mu_sq_sum = mu_sq_over_d.unsqueeze(-1) + mu_sq_over_d.unsqueeze(-2)
    delta = (
        -0.5 * torch.log1p(-ratio_c)
        + (0.5 * tau / det) * (2.0 * tau_c * mu_prod - tau_c_sq * mu_sq_sum)
    ).clamp(max=40.0)

    cov_h = (q * q) * (e_1d.unsqueeze(-1) * e_1d.unsqueeze(-2)) * torch.expm1(delta)
    width = mean.shape[-1]
    offdiag_mask = 1.0 - torch.eye(width, device=mean.device, dtype=mean.dtype)
    return cov_h * offdiag_mask


def npn_moments_diagnostic(
    mean: torch.Tensor,
    variance: torch.Tensor,
    *,
    r: float = 1.0,
    q: float = 2.0,
    tau: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, int]]:
    """Compute :func:`npn_moments` and count numerical guard activations."""
    if q <= 0.0 or tau <= 0.0:
        raise ValueError("q and tau must be positive")
    out_mean, out_var, log_ratio = _npn_core(
        mean, variance, float(r), float(q), 2.0 * math.log(q), float(tau)
    )
    with torch.no_grad():
        stats = {
            "mean_outside_guard": int((mean.abs() > 1.0e10).sum()),
            "variance_clamped_from_below": int((variance < 0.0).sum()),
            "log_ratio_clamped": int((log_ratio < 0.0).sum()),
        }
    return out_mean, out_var, stats


def gaussian_log_prob(
    mean: torch.Tensor,
    variance: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    """Elementwise log density for N(mean, variance)."""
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
    """Exact variational expected Gaussian NLL: E_q[-log N(y; mu_w, sigma_ale^2)]."""
    mean, aleatoric_variance, epistemic_variance, target = torch.broadcast_tensors(
        mean, aleatoric_variance, epistemic_variance, target
    )
    safe_aleatoric = aleatoric_variance.clamp_min(
        torch.finfo(aleatoric_variance.dtype).tiny
    )
    safe_epistemic = epistemic_variance.clamp_min(0.0)
    base_nll = -gaussian_log_prob(mean, safe_aleatoric, target)
    return (base_nll + 0.5 * safe_epistemic / safe_aleatoric).mean()


def gaussian_crps(
    mean: torch.Tensor,
    standard_deviation: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    """Elementwise analytical CRPS for N(mean, standard_deviation^2)."""
    mean, standard_deviation, target = torch.broadcast_tensors(
        mean, standard_deviation, target
    )
    standard_deviation = standard_deviation.clamp_min(
        torch.finfo(standard_deviation.dtype).tiny
    )
    z = (target - mean) / standard_deviation
    normal_pdf = torch.exp(-0.5 * z.square()) * _INV_SQRT_2PI
    normal_cdf = 0.5 * (1.0 + torch.erf(z * _INV_SQRT_2))
    return standard_deviation * (
        z * (2.0 * normal_cdf - 1.0) + 2.0 * normal_pdf - _INV_SQRT_PI
    )


def gaussian_crps_numpy(
    mean: np.ndarray,
    standard_deviation: np.ndarray,
    target: np.ndarray,
) -> np.ndarray:
    """Elementwise Gaussian CRPS as a contiguous float64 NumPy array."""
    mean_arr = np.asarray(mean, dtype=np.float64)
    std_arr = np.maximum(
        np.asarray(standard_deviation, dtype=np.float64), np.finfo(np.float64).tiny
    )
    target_arr = np.asarray(target, dtype=np.float64)
    z = (target_arr - mean_arr) / std_arr
    normal_pdf = np.exp(-0.5 * z * z) * _INV_SQRT_2PI
    normal_cdf = 0.5 * (1.0 + erf(z * _INV_SQRT_2))
    return std_arr * (
        z * (2.0 * normal_cdf - 1.0) + 2.0 * normal_pdf - _INV_SQRT_PI
    )


def normal_quantile(probability: float) -> float:
    """Standard-normal inverse CDF via C-level Cephes ndtri."""
    if not 0.0 < probability < 1.0:
        raise ValueError("probability must be strictly between zero and one")
    return float(ndtri(probability))


__all__ = [
    "elbo_gaussian_nll",
    "gaussian_crps",
    "gaussian_crps_numpy",
    "gaussian_log_prob",
    "gaussian_nll",
    "inverse_softplus",
    "lognormal_aleatoric_moments",
    "normal_quantile",
    "npn_moments",
    "npn_moments_diagnostic",
    "npn_offdiag_covariance",
    "spiegelhalter_sigmoid_moment",
    "spiegelhalter_sigmoid_moments",
]
