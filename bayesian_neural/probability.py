"""Analytical Gaussian scores, Stein-Weierstrass moments, and quadrature primitives."""

from __future__ import annotations

import math

import numpy as np
import torch
from scipy.special import erf, ndtri

_PI_OVER_8 = math.pi / 8.0
_INV_SQRT_2 = 1.0 / math.sqrt(2.0)
_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)
_INV_SQRT_PI = 1.0 / math.sqrt(math.pi)

# Exact 11-node and 7-node Gauss-Hermite rules transformed to standard normal Z ~ N(0, 1).
_GH11_X, _GH11_W = np.polynomial.hermite.hermgauss(11)
_GH11_Z_TUPLE = tuple(float(v * math.sqrt(2.0)) for v in _GH11_X)
_GH11_PROB_TUPLE = tuple(float(w / math.sqrt(math.pi)) for w in _GH11_W)
_GH11_CACHE: dict[tuple[torch.device, torch.dtype], tuple[torch.Tensor, torch.Tensor]] = {}

_GH7_X, _GH7_W = np.polynomial.hermite.hermgauss(7)
_GH7_Z_TUPLE = tuple(float(v * math.sqrt(2.0)) for v in _GH7_X)
_GH7_PROB_TUPLE = tuple(float(w / math.sqrt(math.pi)) for w in _GH7_W)
_GH7_CACHE: dict[tuple[torch.device, torch.dtype], tuple[torch.Tensor, torch.Tensor]] = {}


def _gh_standard_normal_rule(
    nodes: int, device: torch.device, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    cache = _GH11_CACHE if nodes == 11 else _GH7_CACHE
    key = (device, dtype)
    cached = cache.get(key)
    if cached is not None:
        return cached
    z_src = _GH11_Z_TUPLE if nodes == 11 else _GH7_Z_TUPLE
    w_src = _GH11_PROB_TUPLE if nodes == 11 else _GH7_PROB_TUPLE
    pair = (
        torch.tensor(z_src, device=device, dtype=dtype),
        torch.tensor(w_src, device=device, dtype=dtype),
    )
    cache[key] = pair
    return pair


def _safe_sqrt(variance: torch.Tensor) -> torch.Tensor:
    """Zero-preserving square root with finite zero derivative at variance == 0."""
    clamped = variance.clamp_min(0.0)
    return torch.where(
        clamped > 0.0, clamped.clamp_min(1.0e-24).sqrt(), torch.zeros_like(clamped)
    )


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
    """Exact 11-node Gauss-Hermite E[sigma_ale^2] and Var[log sigma_ale^2].

    Guarantees first-order stochastic-dominance monotonicity in ``raw_mean`` and
    strict upper bound ``variance_floor + exp(log_min + log_range)`` for all variances.
    """
    raw_mean, raw_variance = torch.broadcast_tensors(raw_mean, raw_variance)
    z_nodes, w_nodes = _gh_standard_normal_rule(11, raw_mean.device, raw_mean.dtype)
    std = _safe_sqrt(raw_variance).unsqueeze(-1)
    sig = torch.sigmoid(raw_mean.unsqueeze(-1) + std * z_nodes)
    log_v = log_min + log_range * sig
    aleatoric = variance_floor + (torch.exp(log_v) * w_nodes).sum(dim=-1)
    mean_sig = (sig * w_nodes).sum(dim=-1, keepdim=True)
    var_log_var = (log_range * log_range) * (
        (sig - mean_sig).square() * w_nodes
    ).sum(dim=-1)
    return aleatoric, var_log_var.clamp_min(0.0)


def _npn_core(
    mean: torch.Tensor,
    variance: torch.Tensor,
    r: float,
    q: float,
    log_q_sq: float,
    tau: float,
    alpha: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    stable_mean = mean.clamp(-1.0e10, 1.0e10)
    tau_mean_square = tau * stable_mean.square()
    clamped_var = variance.clamp_min(0.0)
    tau_variance = tau * clamped_var
    inv_one = (1.0 + tau_variance).reciprocal()
    denominator_two = 1.0 + 2.0 * tau_variance
    inv_two = denominator_two.reciprocal()

    expected_exp = (
        q * torch.sqrt(inv_one) * torch.exp(-0.5 * tau_mean_square * inv_one)
    )
    output_mean = r - expected_exp

    log_second = (
        log_q_sq - 0.5 * torch.log(denominator_two) - tau_mean_square * inv_two
    )
    log_ratio = (
        0.5 * torch.log1p(tau_variance.square() * inv_two)
        + tau_mean_square * inv_one * tau_variance * inv_two
    )
    output_variance = (
        torch.exp(log_second) * (-torch.expm1(-log_ratio))
    ).clamp_min(0.0)
    if alpha != 0.0:
        # Exact Stein's Lemma cross-covariance: Cov(Z, v(Z)) = Var(Z) * E[v'(Z)].
        e_vprime = tau * stable_mean * inv_one * expected_exp
        output_mean = output_mean + alpha * stable_mean
        output_variance = (
            output_variance
            + (alpha * alpha) * clamped_var
            + (2.0 * alpha) * clamped_var * e_vprime
        ).clamp_min(0.0)
    return output_mean, output_variance, log_ratio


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
        out = r - q * torch.exp(-0.5 * tau * stable_mean.square())
        if alpha != 0.0:
            out = out + alpha * stable_mean
        return out, torch.zeros_like(mean)
    out_mean, out_var, _ = _npn_core(
        mean,
        variance,
        float(r),
        float(q),
        2.0 * math.log(q),
        float(tau),
        float(alpha),
    )
    return out_mean, out_var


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
    out_mean, out_var, log_ratio = _npn_core(
        mean,
        variance,
        float(r),
        float(q),
        2.0 * math.log(q),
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
    """Moment-matched variational expected Gaussian NLL using E_q[sigma_ale^2].

    Evaluates E_{mu_w}[ -log N(y; mu_w, E_q[sigma_ale^2]) ] in closed form.
    Using E_q[sigma_ale^2] directly (rather than E_q[1/sigma_ale^2]) keeps the
    training objective aligned with moment-matched predictive NLL at inference.
    """
    mean, aleatoric_variance, epistemic_variance, target = torch.broadcast_tensors(
        mean, aleatoric_variance, epistemic_variance, target
    )
    safe_aleatoric = aleatoric_variance.clamp_min(
        torch.finfo(aleatoric_variance.dtype).tiny
    )
    safe_epistemic = epistemic_variance.clamp_min(0.0)
    base_nll = -gaussian_log_prob(mean, safe_aleatoric, target)
    return (base_nll + 0.5 * safe_epistemic / safe_aleatoric).mean()


def elbo_gaussian_crps(
    mean: torch.Tensor,
    aleatoric_variance: torch.Tensor,
    epistemic_variance: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    """Exact closed-form E_q[CRPS(N(mu_w, sigma_ale^2), y)], linear O(|y - mu|) in tails."""
    mean, aleatoric_variance, epistemic_variance, target = torch.broadcast_tensors(
        mean, aleatoric_variance, epistemic_variance, target
    )
    tiny = torch.finfo(aleatoric_variance.dtype).tiny
    safe_ale = aleatoric_variance.clamp_min(tiny)
    safe_tot = safe_ale + epistemic_variance.clamp_min(0.0)
    ale_std = torch.sqrt(safe_ale)
    tot_std = torch.sqrt(safe_tot)
    crps_tot = gaussian_crps(mean, tot_std, target)
    return (crps_tot + _INV_SQRT_PI * (tot_std - ale_std)).mean()


def elbo_student_t_nll(
    mean: torch.Tensor,
    aleatoric_variance: torch.Tensor,
    epistemic_variance: torch.Tensor,
    target: torch.Tensor,
    *,
    df: float = 4.5,
) -> torch.Tensor:
    """Variance-matched 7-node Gauss-Hermite variational expected Student-t NLL."""
    if not math.isfinite(df) or df <= 2.0:
        raise ValueError("Student-t df must be finite and strictly greater than 2")
    mean, aleatoric_variance, epistemic_variance, target = torch.broadcast_tensors(
        mean, aleatoric_variance, epistemic_variance, target
    )
    tiny = torch.finfo(aleatoric_variance.dtype).tiny
    scale_sq = ((df - 2.0) / df) * aleatoric_variance.clamp_min(tiny)
    z_nodes, w_nodes = _gh_standard_normal_rule(7, mean.device, mean.dtype)
    epi_std = _safe_sqrt(epistemic_variance).unsqueeze(-1)
    mu_nodes = mean.unsqueeze(-1) + epi_std * z_nodes
    diff_sq = (target.unsqueeze(-1) - mu_nodes).square()
    log_norm = (
        math.lgamma(0.5 * (df + 1.0))
        - math.lgamma(0.5 * df)
        - 0.5 * math.log(math.pi * df)
    )
    nll_nodes = (
        -log_norm
        + 0.5 * torch.log(scale_sq.unsqueeze(-1))
        + 0.5 * (df + 1.0) * torch.log1p(diff_sq / (df * scale_sq.unsqueeze(-1)))
    )
    return (nll_nodes * w_nodes).sum(dim=-1).mean()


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
    "elbo_gaussian_crps",
    "elbo_gaussian_nll",
    "elbo_student_t_nll",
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
