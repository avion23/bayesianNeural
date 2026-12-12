"""Analytical Gaussian scores, Stein-Weierstrass moments, and quadrature primitives."""

from __future__ import annotations

import math
from typing import Literal, overload

import numpy as np
import torch
from scipy.special import erf, ndtri

_PI_OVER_8 = math.pi / 8.0
_INV_SQRT_2 = 1.0 / math.sqrt(2.0)
_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)
_TWO_INV_SQRT_2PI = 2.0 * _INV_SQRT_2PI
_INV_SQRT_PI = 1.0 / math.sqrt(math.pi)
_LOG_2PI = math.log(2.0 * math.pi)

# Exact 11-node and 20-node Gauss-Hermite rules transformed to standard normal Z ~ N(0, 1).
_GH11_X, _GH11_W = np.polynomial.hermite.hermgauss(11)
_GH11_Z_TUPLE = tuple(float(v * math.sqrt(2.0)) for v in _GH11_X)
_GH11_PROB_TUPLE = tuple(float(w / math.sqrt(math.pi)) for w in _GH11_W)
_GH11_CACHE: dict[tuple[torch.device, torch.dtype], tuple[torch.Tensor, torch.Tensor]] = {}

_GH20_X, _GH20_W = np.polynomial.hermite.hermgauss(20)
_GH20_Z_TUPLE = tuple(float(v * math.sqrt(2.0)) for v in _GH20_X)
_GH20_PROB_TUPLE = tuple(float(w / math.sqrt(math.pi)) for w in _GH20_W)
_GH20_CACHE: dict[tuple[torch.device, torch.dtype], tuple[torch.Tensor, torch.Tensor]] = {}


def _gh_standard_normal_rule(
    nodes: int, device: torch.device, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    if nodes == 20:
        z_tuple, prob_tuple, cache = _GH20_Z_TUPLE, _GH20_PROB_TUPLE, _GH20_CACHE
    elif nodes == 11:
        z_tuple, prob_tuple, cache = _GH11_Z_TUPLE, _GH11_PROB_TUPLE, _GH11_CACHE
    else:
        raise ValueError(f"unsupported Gauss-Hermite node count: {nodes}")
    key = (device, dtype)
    cached = cache.get(key)
    if cached is not None:
        return cached
    # Construct cached quadrature nodes outside inference_mode so autograd training
    # never inherits inference tensors when model.predict() runs first.
    with torch.inference_mode(False):
        pair = (
            torch.tensor(z_tuple, device=device, dtype=dtype),
            torch.tensor(prob_tuple, device=device, dtype=dtype),
        )
    cache[key] = pair
    return pair


def _safe_sqrt(variance: torch.Tensor) -> torch.Tensor:
    """Zero-preserving square root with finite zero derivative at variance == 0."""
    clamped = variance.clamp_min(0.0)
    return torch.where(clamped > 0.0, clamped.clamp_min(1.0e-24).sqrt(), torch.zeros_like(clamped))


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


@overload
def lognormal_aleatoric_moments(
    raw_mean: torch.Tensor,
    raw_variance: torch.Tensor,
    *,
    log_min: float,
    log_range: float,
    variance_floor: float,
    return_var_log_var: Literal[True],
) -> tuple[torch.Tensor, torch.Tensor]: ...


@overload
def lognormal_aleatoric_moments(
    raw_mean: torch.Tensor,
    raw_variance: torch.Tensor,
    *,
    log_min: float,
    log_range: float,
    variance_floor: float,
    return_var_log_var: Literal[False] = False,
) -> tuple[torch.Tensor, None]: ...


def lognormal_aleatoric_moments(
    raw_mean: torch.Tensor,
    raw_variance: torch.Tensor,
    *,
    log_min: float,
    log_range: float,
    variance_floor: float,
    return_var_log_var: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """20-node Gauss-Hermite E[sigma_ale^2] with C^1 small-v Taylor branch.

    Uses a heat-equation Taylor expansion for ``raw_variance <= 1e-8`` so the
    right-derivative at ``v = 0+`` is exact without ``1/sqrt(v)`` singularities,
    and 20-node Gauss-Hermite quadrature above ``1e-8``. Guarantees first-order
    stochastic-dominance monotonicity in ``raw_mean`` and upper bound
    ``variance_floor + exp(log_min + log_range)``.
    """
    raw_mean, raw_variance = torch.broadcast_tensors(raw_mean, raw_variance)
    # Preserve right-derivative 1.0 at v == 0.0 (clamp_min(0.0) zeroes the subgradient at 0).
    v_safe = torch.where(raw_variance >= 0.0, raw_variance, torch.zeros_like(raw_variance))
    small_mask = v_safe <= 1.0e-8

    exp_min = math.exp(log_min)
    s = torch.sigmoid(raw_mean)
    ds = s * (1.0 - s)
    g_m = torch.exp(log_range * s) * exp_min
    g_second = log_range * ds * (1.0 - 2.0 * s + log_range * ds) * g_m
    taylor_ale = g_m + 0.5 * v_safe * g_second + variance_floor

    # Mask unused branch away from zero so sqrt(0) never yields NaN gradients.
    v_gh = torch.where(small_mask, torch.ones_like(v_safe), v_safe)
    z_nodes, w_nodes = _gh_standard_normal_rule(20, raw_mean.device, raw_mean.dtype)
    std = torch.sqrt(v_gh).unsqueeze(-1)
    sig = torch.sigmoid(raw_mean.unsqueeze(-1) + std * z_nodes)
    gh_ale = torch.matmul(torch.exp(log_range * sig), w_nodes) * exp_min + variance_floor
    aleatoric = torch.where(small_mask, taylor_ale, gh_ale)
    if not return_var_log_var:
        return aleatoric, None
    taylor_var_log_var = (log_range * ds).square() * v_safe
    mean_sig = torch.matmul(sig, w_nodes).unsqueeze(-1)
    gh_var_log_var = (log_range * log_range) * torch.matmul((sig - mean_sig).square(), w_nodes)
    var_log_var = torch.where(small_mask, taylor_var_log_var, gh_var_log_var.clamp_min(0.0))
    return aleatoric, var_log_var


def _npn_core(
    mean: torch.Tensor,
    variance: torch.Tensor,
    r: float,
    q: float,
    tau: float,
    alpha: float = 0.0,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    stable_mean = mean.clamp(-1.0e10, 1.0e10)
    clamped_var = variance.clamp_min(0.0)
    if tau != 1.0:
        tau_variance = tau * clamped_var
        tau_mean_sq = tau * stable_mean.square()
    else:
        tau_variance = clamped_var
        tau_mean_sq = stable_mean.square()

    d1 = 1.0 + tau_variance
    inv_one = d1.reciprocal()
    denominator_two = 1.0 + 2.0 * tau_variance
    inv_two = denominator_two.reciprocal()

    mu_sq_over_d_notau = stable_mean.square() * inv_one
    e_1d = torch.rsqrt(d1) * torch.exp(-0.5 * tau_mean_sq * inv_one)
    expected_exp = q * e_1d
    output_mean = r - expected_exp

    log_ratio = (
        0.5 * torch.log1p(tau_variance.square() * inv_two)
        + (tau_mean_sq * inv_one) * tau_variance * inv_two
    )
    # Overflow-free second moment factor: (q^2 / sqrt(d2)) * exp(-tau * mu^2 / d2) <= q^2.
    second_factor = (q * q) * torch.rsqrt(denominator_two) * torch.exp(-tau_mean_sq * inv_two)
    output_variance = (second_factor * (-torch.expm1(-log_ratio))).clamp_min(0.0)
    if alpha != 0.0:
        # Exact Stein's Lemma cross-covariance: Cov(Z, v(Z)) = Var(Z) * E[v'(Z)].
        e_vprime = (tau * stable_mean if tau != 1.0 else stable_mean) * inv_one * expected_exp
        output_mean = output_mean + alpha * stable_mean
        output_variance = (
            output_variance + (alpha * alpha) * clamped_var + (2.0 * alpha) * clamped_var * e_vprime
        ).clamp_min(0.0)
    return (
        output_mean,
        output_variance,
        log_ratio,
        stable_mean,
        clamped_var,
        d1,
        inv_one,
        mu_sq_over_d_notau,
        e_1d,
    )


def npn_moments(
    mean: torch.Tensor,
    variance: torch.Tensor | None,
    *,
    r: float = 1.0,
    q: float = 2.0,
    tau: float = 1.0,
    alpha: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Propagate Gaussian moments through f(x) = alpha*x + r - q*exp(-tau*x^2/2)."""
    if q <= 0.0 or tau <= 0.0:
        raise ValueError("q and tau must be positive")
    if not math.isfinite(alpha):
        raise ValueError("alpha must be finite")
    if variance is None:
        stable_mean = mean.clamp(-1.0e10, 1.0e10)
        sq = stable_mean.square()
        exponent = (-0.5 * tau) * sq if tau != 1.0 else -0.5 * sq
        out = r - q * torch.exp(exponent)
        if alpha != 0.0:
            out = out + alpha * stable_mean
        return out, torch.zeros_like(mean)
    out_mean, out_var, *_ = _npn_core(
        mean,
        variance,
        float(r),
        float(q),
        float(tau),
        float(alpha),
    )
    return out_mean, out_var


def _bivariate_weierstrass_covariance(
    mu_i: torch.Tensor,
    mu_j: torch.Tensor,
    v_i: torch.Tensor,
    v_j: torch.Tensor,
    d_i: torch.Tensor,
    d_j: torch.Tensor,
    e_1d_i: torch.Tensor,
    e_1d_j: torch.Tensor,
    c: torch.Tensor,
    *,
    q: float,
    tau: float,
) -> torch.Tensor:
    """Cancellation-free bivariate Weierstrass covariance Cov(h(Z_i), h(Z_j))."""
    max_c_sq = v_i * v_j
    c_sq_raw = c.square()
    c_sq = torch.where(c_sq_raw > max_c_sq, max_c_sq, c_sq_raw)

    ones = torch.ones_like(c)
    sign_c = torch.where(c >= 0.0, ones, -ones)
    abs_c_raw = c * sign_c
    v_prod_pos = max_c_sq > 0.0
    v_prod_safe = torch.where(v_prod_pos, max_c_sq, torch.ones_like(max_c_sq))
    max_abs_c = torch.where(v_prod_pos, torch.sqrt(v_prod_safe), torch.zeros_like(max_c_sq))
    abs_c = torch.where(abs_c_raw > max_abs_c, max_abs_c, abs_c_raw)

    # Evaluate D = 1 + tau*(v_i + v_j) + tau^2*(v_i*v_j - c^2) directly to avoid
    # (1 + tau*v_i)*(1 + tau*v_j) - (tau*c)^2 cancellation at large variances.
    v_diff = (max_c_sq - c_sq).clamp_min(0.0)
    d_det = (1.0 + tau * (v_i + v_j) + (tau * tau) * v_diff).clamp_min(1.0)
    tau_c_sq = (tau * tau) * c_sq

    # Complete the square with sign(c) to avoid O(tau^2 * v^2) cancellation in the mean term.
    bracket = (
        -(mu_i - sign_c * mu_j).square()
        + ((1.0 + tau * (v_i - abs_c)) / d_i) * mu_i.square()
        + ((1.0 + tau * (v_j - abs_c)) / d_j) * mu_j.square()
    )
    delta = (
        0.5 * torch.log1p(tau_c_sq / d_det) + (0.5 * (tau * tau) * abs_c / d_det) * bracket
    ).clamp(max=40.0)
    return (q * q) * (e_1d_i * e_1d_j) * torch.expm1(delta)


def npn_moments_and_offdiag_utri(
    mean: torch.Tensor,
    diag_variance: torch.Tensor,
    cov_z_utri: torch.Tensor,
    idx_i: torch.Tensor,
    idx_j: torch.Tensor,
    *,
    r: float = 1.0,
    q: float = 2.0,
    tau: float = 1.0,
    alpha: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused 1D Stein-Weierstrass moments and upper-triangular off-diagonal covariances."""
    out_mean, out_var, _, stable_mean, v, d, inv_d, _, e_1d = _npn_core(
        mean,
        diag_variance,
        float(r),
        float(q),
        float(tau),
        float(alpha),
    )
    cov_utri = _bivariate_weierstrass_covariance(
        stable_mean[:, idx_i],
        stable_mean[:, idx_j],
        v[:, idx_i],
        v[:, idx_j],
        d[:, idx_i],
        d[:, idx_j],
        e_1d[:, idx_i],
        e_1d[:, idx_j],
        cov_z_utri,
        q=float(q),
        tau=float(tau),
    )
    if alpha != 0.0:
        e_vprime = ((q * tau) if tau != 1.0 else q) * stable_mean * inv_d * e_1d
        cov_utri = (
            cov_utri
            + (alpha * alpha) * cov_z_utri
            + alpha * cov_z_utri * (e_vprime[:, idx_i] + e_vprime[:, idx_j])
        )
    return out_mean, out_var, cov_utri


def npn_offdiag_covariance(
    mean: torch.Tensor,
    diag_variance: torch.Tensor,
    covariance: torch.Tensor,
    *,
    q: float = 2.0,
    tau: float = 1.0,
    alpha: float = 0.0,
) -> torch.Tensor:
    """Exact bivariate Weierstrass + Stein off-diagonal Cov(f(Z_i), f(Z_j))."""
    if q <= 0.0 or tau <= 0.0:
        raise ValueError("q and tau must be positive")
    if not math.isfinite(alpha):
        raise ValueError("alpha must be finite")
    stable_mean = mean.clamp(-1.0e10, 1.0e10)
    v = diag_variance.clamp_min(0.0)
    d = 1.0 + tau * v
    inv_d = d.reciprocal()
    e_1d = torch.rsqrt(d) * torch.exp(-0.5 * tau * stable_mean.square() * inv_d)

    cov_h = _bivariate_weierstrass_covariance(
        stable_mean.unsqueeze(-1),
        stable_mean.unsqueeze(-2),
        v.unsqueeze(-1),
        v.unsqueeze(-2),
        d.unsqueeze(-1),
        d.unsqueeze(-2),
        e_1d.unsqueeze(-1),
        e_1d.unsqueeze(-2),
        covariance,
        q=float(q),
        tau=float(tau),
    )
    width = mean.shape[-1]
    offdiag_mask = 1.0 - torch.eye(width, device=mean.device, dtype=mean.dtype)
    cov_off = cov_h * offdiag_mask
    if alpha != 0.0:
        # Bivariate Stein's Lemma: Cov(Z_i, v(Z_j)) = C_ij * E[v'(Z_j)].
        e_vprime = (q * tau) * stable_mean * inv_d * e_1d
        c_off = covariance * offdiag_mask
        cov_off = (
            cov_off
            + (alpha * alpha) * c_off
            + alpha * c_off * (e_vprime.unsqueeze(-1) + e_vprime.unsqueeze(-2))
        )
    return cov_off


def npn_moments_diagnostic(
    mean: torch.Tensor,
    variance: torch.Tensor,
    *,
    r: float = 1.0,
    q: float = 2.0,
    tau: float = 1.0,
    alpha: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, int]]:
    """Compute :func:`npn_moments` and count numerical guard activations."""
    if q <= 0.0 or tau <= 0.0:
        raise ValueError("q and tau must be positive")
    if not math.isfinite(alpha):
        raise ValueError("alpha must be finite")
    out_mean, out_var, log_ratio, *_ = _npn_core(
        mean,
        variance,
        float(r),
        float(q),
        float(tau),
        float(alpha),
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
    return -0.5 * (_LOG_2PI + torch.log(variance) + (target - mean).square() / variance)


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
    """Moment-matched surrogate for the variational expected Gaussian NLL.

    Substitutes ``log(E[A])`` and ``E[A]^{-1}`` (where ``A = aleatoric_variance =
    E_q[sigma_ale^2]``) in place of exact ``E_q[log sigma_ale^2]`` and
    ``E_q[sigma_ale^{-2}]``.
    """
    mean, aleatoric_variance, epistemic_variance, target = torch.broadcast_tensors(
        mean, aleatoric_variance, epistemic_variance, target
    )
    safe_aleatoric = aleatoric_variance.clamp_min(torch.finfo(aleatoric_variance.dtype).tiny)
    safe_epistemic = epistemic_variance.clamp_min(0.0)
    return (
        0.5
        * (
            _LOG_2PI
            + torch.log(safe_aleatoric)
            + ((target - mean).square() + safe_epistemic) / safe_aleatoric
        ).mean()
    )


def predictive_gaussian_nll(
    mean: torch.Tensor,
    aleatoric_variance: torch.Tensor,
    epistemic_variance: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    """Predictive Gaussian NLL on total variance ``aleatoric + epistemic``."""
    mean, aleatoric_variance, epistemic_variance, target = torch.broadcast_tensors(
        mean, aleatoric_variance, epistemic_variance, target
    )
    tiny = torch.finfo(aleatoric_variance.dtype).tiny
    total_variance = aleatoric_variance.clamp_min(tiny) + epistemic_variance.clamp_min(0.0)
    return gaussian_nll(mean, total_variance, target)


def predictive_nll_crps_hybrid(
    mean: torch.Tensor,
    aleatoric_variance: torch.Tensor,
    epistemic_variance: torch.Tensor,
    target: torch.Tensor,
    *,
    crps_weight: float = 0.5,
) -> torch.Tensor:
    """Convex combination of predictive Gaussian NLL and predictive Gaussian CRPS."""
    if not math.isfinite(crps_weight) or not 0.0 <= crps_weight <= 1.0:
        raise ValueError("crps_weight must be finite and in [0, 1]")
    mean, aleatoric_variance, epistemic_variance, target = torch.broadcast_tensors(
        mean, aleatoric_variance, epistemic_variance, target
    )
    tiny = torch.finfo(aleatoric_variance.dtype).tiny
    safe_ale = aleatoric_variance.clamp_min(tiny)
    safe_epi = epistemic_variance.clamp_min(0.0)
    total_variance = safe_ale + safe_epi
    if crps_weight == 0.0:
        return gaussian_nll(mean, total_variance, target)
    tot_std = torch.sqrt(total_variance)
    crps = gaussian_crps(mean, tot_std, target).mean()
    if crps_weight == 1.0:
        return crps
    pred = gaussian_nll(mean, total_variance, target)
    return (1.0 - crps_weight) * pred + crps_weight * crps


def gaussian_kl_divergence(
    weight_mu: torch.Tensor,
    weight_std: torch.Tensor,
    bias_mu: torch.Tensor,
    bias_std: torch.Tensor,
    log_prior_var: torch.Tensor,
    inv_prior_var: torch.Tensor,
    log_bias_prior_var: torch.Tensor,
    inv_bias_prior_var: torch.Tensor,
    *,
    weight_prior_mean: torch.Tensor | None = None,
    free_bits_per_neuron: float = 0.0,
) -> torch.Tensor:
    """Diagonal Gaussian KL with optional per-output-neuron Free-Bits floor."""
    if not math.isfinite(free_bits_per_neuron) or free_bits_per_neuron < 0.0:
        raise ValueError("free_bits_per_neuron must be non-negative and finite")
    weight_diff = weight_mu - weight_prior_mean if weight_prior_mean is not None else weight_mu
    kl_weight = 0.5 * (
        log_prior_var
        - 2.0 * torch.log(weight_std)
        + (weight_std.square() + weight_diff.square()) * inv_prior_var
        - 1.0
    )
    kl_bias = 0.5 * (
        log_bias_prior_var
        - 2.0 * torch.log(bias_std)
        + (bias_std.square() + bias_mu.square()) * inv_bias_prior_var
        - 1.0
    )
    if free_bits_per_neuron <= 0.0:
        return kl_weight.sum() + kl_bias.sum()
    kl_neuron = kl_weight.sum(dim=-1) + kl_bias
    return kl_neuron.clamp_min(free_bits_per_neuron).sum()


def gaussian_crps(
    mean: torch.Tensor,
    standard_deviation: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    """Elementwise analytical CRPS for N(mean, standard_deviation^2)."""
    mean, standard_deviation, target = torch.broadcast_tensors(mean, standard_deviation, target)
    standard_deviation = standard_deviation.clamp_min(torch.finfo(standard_deviation.dtype).tiny)
    z = (target - mean) / standard_deviation
    return standard_deviation * (
        z * torch.erf(z * _INV_SQRT_2)
        + _TWO_INV_SQRT_2PI * torch.exp(-0.5 * z.square())
        - _INV_SQRT_PI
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
    return std_arr * (
        z * erf(z * _INV_SQRT_2) + _TWO_INV_SQRT_2PI * np.exp(-0.5 * z * z) - _INV_SQRT_PI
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
    "gaussian_kl_divergence",
    "gaussian_log_prob",
    "gaussian_nll",
    "inverse_softplus",
    "lognormal_aleatoric_moments",
    "normal_quantile",
    "npn_moments",
    "npn_moments_and_offdiag_utri",
    "npn_moments_diagnostic",
    "npn_offdiag_covariance",
    "predictive_gaussian_nll",
    "predictive_nll_crps_hybrid",
    "spiegelhalter_sigmoid_moment",
    "spiegelhalter_sigmoid_moments",
]
