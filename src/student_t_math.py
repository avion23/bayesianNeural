"""Pure numerical math utilities for BNN models.

Contains differentiable special functions (regularized incomplete beta,
Student-t CDF) with no coupling to model state or training.
"""

from __future__ import annotations

import torch


def _log_beta(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Log of the Beta function: log B(a, b) = lgamma(a) + lgamma(b) - lgamma(a+b)."""
    return torch.lgamma(a) + torch.lgamma(b) - torch.lgamma(a + b)


def _betainc_lentz(
    a: torch.Tensor, b: torch.Tensor, x: torch.Tensor, max_iter: int = 50
) -> torch.Tensor:
    """Regularized incomplete beta I_x(a, b) via modified Lentz continued fraction.

    Valid for x in (0, (a+1)/(a+b+2)).  For larger x, use the symmetry identity
    I_x(a,b) = 1 - I_{1-x}(b,a) before calling this function.
    Reference: Numerical Recipes 6.4 (betacf).
    """
    log_front = (
        a * torch.log(x) + b * torch.log1p(-x) - torch.log(a) - _log_beta(a, b)
    )
    tiny = torch.full_like(x, torch.finfo(x.dtype).tiny)
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0

    # Numerical Recipes betacf initialization. Starting the fraction at zero
    # is not equivalent: it is especially inaccurate for x near zero, which is
    # exactly the complemented branch used by the Student-t CDF near t=0.
    c = torch.ones_like(x)
    d = 1.0 - qab * x / qap
    d = torch.where(d.abs() < tiny, tiny, d)
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = torch.where(d.abs() < tiny, tiny, d)
        c = 1.0 + aa / c
        c = torch.where(c.abs() < tiny, tiny, c)
        d = 1.0 / d
        h = h * d * c

        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = torch.where(d.abs() < tiny, tiny, d)
        c = 1.0 + aa / c
        c = torch.where(c.abs() < tiny, tiny, c)
        d = 1.0 / d
        h = h * d * c
    return torch.exp(log_front) * h


def _student_t_cdf_general(t: torch.Tensor, nu: float | torch.Tensor) -> torch.Tensor:
    """Differentiable Student-t CDF for arbitrary nu >= 2.0.

    Uses the regularized incomplete beta function via Lentz continued fractions:
      F(t; nu) = 1 - 0.5 * I_{nu/(nu+t^2)}(nu/2, 0.5)  for t >= 0
      F(t; nu) = 0.5 * I_{nu/(nu+t^2)}(nu/2, 0.5)       for t < 0

    For numerical stability, when x = nu/(nu+t^2) > pivot = (a+1)/(a+b+2),
    the symmetry identity I_x(a,b) = 1 - I_{1-x}(b,a) is applied so that
    the CF always evaluates in its convergent domain.

    ``nu`` may be a scalar tensor. Gradients then flow through both ``t`` and
    ``nu`` (lgamma, log, and the continued fraction are differentiable). The
    branch switch is a boolean mask and is therefore only piecewise smooth.
    """
    dev = t.device
    nu_t = torch.as_tensor(nu, dtype=t.dtype, device=dev)
    a = nu_t / 2.0
    b = torch.tensor(0.5, dtype=t.dtype, device=dev)

    # torch.where evaluates both branches. Keep the unused beta branch finite
    # in the large-df regime so its backward pass cannot contribute 0 * NaN.
    beta_t = torch.where(nu_t > 1000.0, t.clamp(-12.0, 12.0), t)
    denom = nu_t + beta_t.square()
    x = nu_t / denom                         # in (0, 1]; equals 1 at t=0
    pivot = (a + 1.0) / (a + b + 2.0)       # CF valid for x < pivot
    use_complement = x >= pivot

    finfo = torch.finfo(t.dtype)
    x_safe = x.clamp(finfo.tiny, 1.0 - finfo.eps)
    # Compute the complement algebraically. `1 - x` catastrophically loses
    # precision near t=0, and a fixed 1e-7 floor materially biases the CDF for
    # large nu. This ratio is the exact complement before rounding.
    x_flip = (beta_t.square() / denom).clamp(finfo.tiny, 1.0 - finfo.eps)

    # Compute only the branch needed for each element; avoids out-of-domain intermediates.
    x_arg = torch.where(use_complement, x_flip, x_safe)
    a_arg = torch.where(use_complement, b, a)
    b_arg = torch.where(use_complement, a, b)
    betainc = _betainc_lentz(a_arg, b_arg, x_arg)
    I = torch.where(use_complement, 1.0 - betainc, betainc)

    # Avoid catastrophic cancellation: at extreme t the old (0.5 + sign*0.5*(1-I)) form
    # loses all significant digits when I ≈ 2.  Use the equivalent branch-free form.
    # The beta representation is even in t before the final sign branch, so
    # autograd would incorrectly report zero dF/dt at t=0. Use the analytic
    # first-order expansion there; F'(0) is the Student-t density at zero.
    half = torch.tensor(0.5, dtype=t.dtype, device=t.device)
    regular = torch.where(beta_t > 0, 1.0 - 0.5 * I, 0.5 * I)
    log_pdf_zero = (
        torch.lgamma((nu_t + 1.0) / 2.0)
        - torch.lgamma(nu_t / 2.0)
        - 0.5 * torch.log(nu_t * torch.pi)
    )
    central = half + beta_t * torch.exp(log_pdf_zero)
    result = torch.where(beta_t.abs() < 1e-4, central, regular)

    # The beta continued fraction loses float32 precision when a=nu/2 is very
    # large. The first-order large-nu expansion has O(nu^-2) error and preserves
    # the correct Gaussian limit:
    #   F_nu(t) = Phi(t) - (t^3+t) phi(t)/(4 nu) + O(nu^-2).
    normal_cdf = 0.5 * (1.0 + torch.erf(t / torch.sqrt(t.new_tensor(2.0))))
    # In the Gaussian tails the correction is already below float precision.
    # Evaluating it with an unbounded t would form inf * 0 for large finite t,
    # turning an otherwise well-defined CDF into NaN.  Twelve is conservative:
    # (t^3+t) phi(t) is below 4e-29 there.
    correction_t = t.clamp(-12.0, 12.0)
    normal_pdf = torch.exp(-0.5 * correction_t.square()) / torch.sqrt(
        t.new_tensor(2.0 * torch.pi)
    )
    correction = (correction_t.pow(3) + correction_t) * normal_pdf / (4.0 * nu_t)
    correction = torch.where(t.abs() < 12.0, correction, torch.zeros_like(correction))
    asymptotic = normal_cdf - correction
    return torch.where(nu_t > 1000.0, asymptotic, result)


def student_t_quantile(probability: float, nu: torch.Tensor) -> torch.Tensor:
    """Deterministic scalar Student-t quantile for inference intervals.

    This is outside the training objective. Export tracing intentionally
    freezes the quantile at the checkpoint's learned scalar df.
    """
    if not 0.0 < probability < 1.0:
        raise ValueError("probability must be strictly between zero and one")
    from scipy.stats import t
    value = t.ppf(probability, float(nu.detach().cpu()))
    return nu.new_tensor(value)
