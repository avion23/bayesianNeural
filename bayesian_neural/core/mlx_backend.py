"""Apple Silicon MLX backend for the analytical Stein-Weierstrass BNN.

Pure data-oriented functional implementation using ``mx.compile`` for both
analytical PFP inference and ELBO + KL + AdamW training. Imports ``mlx``
lazily inside functions so environments without MLX (e.g., Linux CI) never
fail at module import time.
"""

from __future__ import annotations

import math
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

LOG_VARIANCE_MIN = -6.0
LOG_VARIANCE_MAX = 4.0
LOG_VARIANCE_RANGE = LOG_VARIANCE_MAX - LOG_VARIANCE_MIN
_INPUT_SOFT_CLIP = 10.0

_PI_OVER_8 = math.pi / 8.0
_INV_SQRT_2 = 1.0 / math.sqrt(2.0)
_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)
_INV_SQRT_PI = 1.0 / math.sqrt(math.pi)
_LOG_TWO_PI = math.log(2.0 * math.pi)
_F32_TINY = float(np.finfo(np.float32).tiny)

_EB_A0 = 2.0
_EB_ALPHA = 0.15
_EB_LAMBDA_MIN = 1e-8
_EB_BURNIN_EPOCHS = 3
_SHUFFLE_EPOCH_STRIDE = 1_000_003

# Exact 11-node and 7-node Gauss-Hermite rules transformed to Z ~ N(0, 1).
_GH11_X, _GH11_W = np.polynomial.hermite.hermgauss(11)
_GH11_Z_NP = (_GH11_X * math.sqrt(2.0)).astype(np.float32)
_GH11_PROB_NP = (_GH11_W / math.sqrt(math.pi)).astype(np.float32)

_GH7_X, _GH7_W = np.polynomial.hermite.hermgauss(7)
_GH7_Z_NP = (_GH7_X * math.sqrt(2.0)).astype(np.float32)
_GH7_PROB_NP = (_GH7_W / math.sqrt(math.pi)).astype(np.float32)


def _require_mlx() -> Any:
    try:
        import mlx.core as mx
    except ImportError as exc:
        raise RuntimeError(
            "MLX backend requires 'mlx' (Apple Silicon). "
            "Install with: python3.13 -m pip install -U mlx"
        ) from exc
    return mx


def is_mlx_available() -> bool:
    """Return True if Apple MLX is importable in the current environment."""
    try:
        import mlx.core  # noqa: F401
    except ImportError:
        return False
    return True


def _resolve_stream(mx: Any, device: str, *, batch_size: int | None = None) -> Any:
    if device == "cpu":
        return mx.cpu
    if device in ("gpu", "mlx"):
        return mx.gpu if mx.metal.is_available() else mx.cpu
    if device == "auto":
        # Small batches are launch-latency bound on Metal; CPU/AMX wins for B <= 8.
        if batch_size is not None and batch_size <= 8:
            return mx.cpu
        return mx.gpu if mx.metal.is_available() else mx.cpu
    raise ValueError(f"unsupported MLX device selector: {device!r}")


@dataclass(frozen=True, slots=True)
class MlxModelConfig:
    """Architecture and hyperparameter specification for MlxBNN."""

    window_size: int = 61
    num_features: int = 6
    num_static_features: int = 0
    hidden_sizes: tuple[int, ...] = (64, 32)
    use_summary_skip: bool = True
    stein_alpha: float = 0.10
    input_leak: float = 0.05
    prior_std: float = 0.1
    rho_init: float = -4.0
    std_floor: float = 1e-4
    variance_floor: float = 1e-6

    def __post_init__(self) -> None:
        if self.window_size <= 0 or self.num_features <= 0:
            raise ValueError("window_size and num_features must be positive")
        if self.num_static_features < 0:
            raise ValueError("num_static_features must be non-negative")
        if not self.hidden_sizes or any(w <= 0 for w in self.hidden_sizes):
            raise ValueError("hidden_sizes must contain positive widths")
        if self.prior_std <= 0.0 or self.std_floor <= 0.0 or self.variance_floor <= 0.0:
            raise ValueError(
                "prior_std, std_floor, and variance_floor must be positive"
            )
        if not math.isfinite(self.stein_alpha) or self.stein_alpha < 0.0:
            raise ValueError("stein_alpha must be non-negative")
        if not math.isfinite(self.input_leak) or not 0.0 <= self.input_leak < 1.0:
            raise ValueError("input_leak must be in [0, 1)")

    @property
    def layer0_width(self) -> int:
        return self.window_size * self.num_features + self.num_static_features

    @property
    def effective_width0(self) -> int:
        return self.window_size * (self.num_features + self.num_static_features)

    @property
    def summary_dim(self) -> int:
        return 3 * self.num_features + 2 * self.num_static_features

    @property
    def vov_dim(self) -> int:
        return 2 * self.num_features + (3 if self.num_static_features > 0 else 0)

    @classmethod
    def from_run_config(cls, config: Any) -> MlxModelConfig:
        """Build from a v2 or v3 RunConfig without importing config.py."""
        if hasattr(config, "resolved_dynamic_features") and hasattr(
            config, "resolved_static_features"
        ):
            dyn = int(config.resolved_dynamic_features)
            static = int(config.resolved_static_features)
        elif hasattr(config, "dynamic_features") and hasattr(config, "static_features"):
            dyn = int(config.dynamic_features)
            static = int(config.static_features)
        else:
            static = (
                len(getattr(config, "rv_horizons", ()))
                + len(getattr(config, "gk_horizons", ()))
                + len(getattr(config, "semivariance_horizons", ()))
            )
            total = int(getattr(config, "resolved_input_features", 6 + static))
            dyn = total - static if static > 0 else min(total, 6)
            if static == 0 and total > 6:
                static = total - 6
                dyn = 6
        return cls(
            window_size=int(config.window_size),
            num_features=dyn,
            num_static_features=static,
            hidden_sizes=tuple(int(w) for w in config.hidden_sizes),
            use_summary_skip=bool(config.use_summary_skip),
            stein_alpha=float(config.stein_alpha),
            input_leak=float(config.input_leak),
            prior_std=float(config.prior_std),
            rho_init=float(config.rho_init),
            std_floor=float(config.std_floor),
            variance_floor=float(config.variance_floor),
        )


@dataclass(frozen=True, slots=True)
class MlxPrecomputedInputs:
    """Contiguous pre-transformed MLX arrays for zero-redundancy epoch/eval loops."""

    flat_bounded: Any
    flat_bounded_sq: Any
    summary_x: Any | None
    summary_x_sq: Any | None
    vov_x: Any | None
    vov_x_sq: Any | None

    def slice_batch(self, start: int, end: int) -> MlxPrecomputedInputs:
        return MlxPrecomputedInputs(
            flat_bounded=self.flat_bounded[start:end],
            flat_bounded_sq=self.flat_bounded_sq[start:end],
            summary_x=None if self.summary_x is None else self.summary_x[start:end],
            summary_x_sq=(
                None if self.summary_x_sq is None else self.summary_x_sq[start:end]
            ),
            vov_x=None if self.vov_x is None else self.vov_x[start:end],
            vov_x_sq=None if self.vov_x_sq is None else self.vov_x_sq[start:end],
        )

    def gather(self, indices: Any) -> MlxPrecomputedInputs:
        return MlxPrecomputedInputs(
            flat_bounded=self.flat_bounded[indices],
            flat_bounded_sq=self.flat_bounded_sq[indices],
            summary_x=None if self.summary_x is None else self.summary_x[indices],
            summary_x_sq=(
                None if self.summary_x_sq is None else self.summary_x_sq[indices]
            ),
            vov_x=None if self.vov_x is None else self.vov_x[indices],
            vov_x_sq=None if self.vov_x_sq is None else self.vov_x_sq[indices],
        )


@dataclass(frozen=True, slots=True)
class MlxModelOutput:
    """Gaussian predictive moments in normalized target units."""

    mean: Any
    aleatoric_variance: Any
    epistemic_variance: Any
    total_variance: Any


@dataclass(frozen=True, slots=True)
class MlxTrainingResult:
    """Result summary from MLX training, mirroring CPU/PyTorch metrics."""

    model: MlxBNN
    best_epoch: int
    best_val_score: float
    duration_seconds: float
    train_seconds: float
    eval_seconds: float
    epochs_ran: int
    history: tuple[dict[str, float], ...]
    validation_metrics: dict[str, float]
    test_metrics: dict[str, float]
    validation_predictions: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    test_predictions: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]


# ---------------------------------------------------------------------------
# Pure MLX analytical primitives (lazy mx passed explicitly)
# ---------------------------------------------------------------------------


def _safe_sqrt(mx: Any, variance: Any) -> Any:
    clamped = mx.maximum(variance, 0.0)
    return mx.where(clamped > 0.0, mx.sqrt(mx.maximum(clamped, 1.0e-24)), 0.0)


def _softplus(mx: Any, x: Any) -> Any:
    return mx.logaddexp(x, 0.0)


def _bound_inputs(mx: Any, x: Any, input_leak: float) -> Any:
    bounded = _INPUT_SOFT_CLIP * mx.tanh(x / _INPUT_SOFT_CLIP)
    if input_leak > 0.0:
        bounded = bounded + input_leak * mx.clip(x, -1.0e4, 1.0e4)
    return bounded


def _skip_source(mx: Any, x: Any) -> Any:
    return _INPUT_SOFT_CLIP * mx.arcsinh(x / _INPUT_SOFT_CLIP)


def _summary_features_mx(mx: Any, win_skip: Any, static_skip: Any | None) -> Any:
    win_mean = mx.mean(win_skip, axis=1)
    win_log_rms = 0.5 * mx.log(mx.mean(win_skip * win_skip, axis=1) + 1e-4)
    win_latest = win_skip[:, -1, :]
    if static_skip is not None and static_skip.shape[-1] > 0:
        static_log_rms = 0.5 * mx.log(static_skip * static_skip + 1e-4)
        return mx.concatenate(
            [win_mean, win_log_rms, win_latest, static_skip, static_log_rms],
            axis=-1,
        )
    return mx.concatenate([win_mean, win_log_rms, win_latest], axis=-1)


def _summary_variance_mx(
    mx: Any,
    typed_win: Any,
    win_skip: Any,
    win_var: Any,
    typed_static: Any | None,
    static_skip: Any | None,
    static_var: Any | None,
) -> Any:
    asinh_deriv_sq = 1.0 / (1.0 + mx.square(typed_win / _INPUT_SOFT_CLIP))
    clamped_var = mx.maximum(win_var, 0.0) * asinh_deriv_sq
    w_inv = 1.0 / float(win_skip.shape[1])
    mean_var = mx.mean(clamped_var, axis=1) * w_inv
    msq = mx.mean(mx.square(win_skip), axis=1) + 1e-4
    log_rms_var = (
        w_inv * mx.mean(mx.square(win_skip) * clamped_var, axis=1) / mx.square(msq)
    )
    latest_var = clamped_var[:, -1, :]
    if static_skip is not None and static_skip.shape[-1] > 0:
        if typed_static is not None and static_var is not None:
            s_deriv_sq = 1.0 / (1.0 + mx.square(typed_static / _INPUT_SOFT_CLIP))
            s_clamped_var = mx.maximum(static_var, 0.0) * s_deriv_sq
            s_msq = mx.square(static_skip) + 1e-4
            s_log_rms_var = (mx.square(static_skip) * s_clamped_var) / mx.square(s_msq)
        else:
            s_clamped_var = mx.zeros_like(static_skip)
            s_log_rms_var = mx.zeros_like(static_skip)
        return mx.concatenate(
            [mean_var, log_rms_var, latest_var, s_clamped_var, s_log_rms_var],
            axis=-1,
        )
    return mx.concatenate([mean_var, log_rms_var, latest_var], axis=-1)


def _compute_input_variances_mx(
    mx: Any,
    w_arr: Any,
    s_arr: Any | None,
    w_var_arr: Any | None,
    s_var_arr: Any | None,
    win_skip: Any | None,
    static_skip: Any | None,
    summary_whiten: Any | None,
    *,
    input_leak: float,
    use_summary_skip: bool,
) -> tuple[Any | None, Any | None]:
    if w_var_arr is None and s_var_arr is None:
        return None, None
    batch = w_arr.shape[0]
    if w_var_arr is not None:
        clamped_w_var = mx.maximum(w_var_arr, 0.0)
        sech_sq_w = 1.0 - mx.square(mx.tanh(w_arr / _INPUT_SOFT_CLIP))
        deriv_w = sech_sq_w + input_leak
        flat_var_w = (deriv_w * deriv_w * clamped_w_var).reshape(batch, -1)
    else:
        clamped_w_var = mx.zeros_like(w_arr)
        flat_var_w = mx.zeros(
            (batch, w_arr.shape[1] * w_arr.shape[2]), dtype=mx.float32
        )

    if s_arr is not None:
        if s_var_arr is not None:
            sech_sq_s = 1.0 - mx.square(mx.tanh(s_arr / _INPUT_SOFT_CLIP))
            deriv_s = sech_sq_s + input_leak
            flat_var_s = deriv_s * deriv_s * mx.maximum(s_var_arr, 0.0)
        else:
            flat_var_s = mx.zeros_like(s_arr)
        flat_var = mx.concatenate([flat_var_w, flat_var_s], axis=-1)
    else:
        flat_var = flat_var_w

    summary_var = None
    if use_summary_skip and win_skip is not None:
        assert summary_whiten is not None
        raw_s_var = _summary_variance_mx(
            mx, w_arr, win_skip, clamped_w_var, s_arr, static_skip, s_var_arr
        )
        summary_var = raw_s_var @ (summary_whiten * summary_whiten)
    return flat_var, summary_var


def _vov_features_mx(mx: Any, bounded_win: Any, bounded_static: Any | None) -> Any:
    abs_bx = mx.abs(bounded_win)
    msq = mx.mean(bounded_win * bounded_win, axis=1)
    abs_dev = abs_bx - mx.mean(abs_bx, axis=1, keepdims=True)
    vov = mx.log(mx.mean(abs_dev * abs_dev, axis=1) + 1e-4)
    max_jump = mx.max(abs_bx, axis=1) - mx.sqrt(msq + 1e-4)
    if bounded_static is not None and bounded_static.shape[-1] > 0:
        rv = bounded_static
        rv_dev = rv - mx.mean(rv, axis=-1, keepdims=True)
        rv_std = mx.sqrt(mx.mean(rv_dev * rv_dev, axis=-1, keepdims=True) + 1e-4)
        rv_slope = mx.abs(rv[:, 0] - rv[:, -1])[:, None]
        rv_max = mx.max(mx.abs(rv_dev), axis=-1, keepdims=True)
        return mx.concatenate([vov, max_jump, rv_std, rv_slope, rv_max], axis=-1)
    return mx.concatenate([vov, max_jump], axis=-1)


def _npn_moments_mx(
    mx: Any,
    mean: Any,
    variance: Any | None,
    *,
    r: float = 1.0,
    q: float = 2.0,
    tau: float = 1.0,
    alpha: float = 0.0,
) -> tuple[Any, Any]:
    stable_mean = mx.clip(mean, -1.0e10, 1.0e10)
    mean_sq = stable_mean * stable_mean
    tau_mean_sq = tau * mean_sq if tau != 1.0 else mean_sq
    if variance is None:
        out = r - q * mx.exp(-0.5 * tau_mean_sq)
        if alpha != 0.0:
            out = out + alpha * stable_mean
        return out, mx.zeros_like(mean)

    clamped_var = mx.maximum(variance, 0.0)
    tau_var = tau * clamped_var if tau != 1.0 else clamped_var
    inv_one = 1.0 / (1.0 + tau_var)
    denom_two = 1.0 + 2.0 * tau_var
    inv_two = 1.0 / denom_two

    expected_exp = q * mx.sqrt(inv_one) * mx.exp(-0.5 * tau_mean_sq * inv_one)
    out_mean = r - expected_exp

    log_ratio = (
        0.5 * mx.log1p(tau_var * tau_var * inv_two)
        + tau_mean_sq * inv_one * tau_var * inv_two
    )
    out_var = mx.maximum(
        (q * q)
        * mx.rsqrt(denom_two)
        * mx.exp(-tau_mean_sq * inv_two)
        * (-mx.expm1(-log_ratio)),
        0.0,
    )
    if alpha != 0.0:
        e_vprime = tau * stable_mean * inv_one * expected_exp
        out_mean = out_mean + alpha * stable_mean
        out_var = mx.maximum(
            out_var
            + (alpha * alpha) * clamped_var
            + (2.0 * alpha) * clamped_var * e_vprime,
            0.0,
        )
    return out_mean, out_var


def _npn_moments_and_offdiag_utri_mx(
    mx: Any,
    mean: Any,
    diag_variance: Any,
    cov_z_utri: Any,
    idx_i: Any,
    idx_j: Any,
    *,
    r: float = 1.0,
    q: float = 2.0,
    tau: float = 1.0,
    alpha: float = 0.0,
) -> tuple[Any, Any, Any]:
    """Fused 1D Stein-Weierstrass moments and upper-triangular off-diagonal covariances."""
    stable_mean = mx.clip(mean, -1.0e10, 1.0e10)
    v = mx.maximum(diag_variance, 0.0)
    tau_v = tau * v if tau != 1.0 else v
    mean_sq = stable_mean * stable_mean
    tau_mean_sq = tau * mean_sq if tau != 1.0 else mean_sq
    d = 1.0 + tau_v
    inv_d = 1.0 / d
    denom_two = 1.0 + 2.0 * tau_v
    inv_two = 1.0 / denom_two

    mu_sq_over_d = mean_sq * inv_d
    e_1d = mx.sqrt(inv_d) * mx.exp(
        -0.5 * (tau * mu_sq_over_d if tau != 1.0 else mu_sq_over_d)
    )
    expected_exp = q * e_1d
    out_mean = r - expected_exp

    log_ratio = (
        0.5 * mx.log1p(tau_v * tau_v * inv_two) + tau_mean_sq * inv_d * tau_v * inv_two
    )
    out_var = mx.maximum(
        (q * q)
        * mx.rsqrt(denom_two)
        * mx.exp(-tau_mean_sq * inv_two)
        * (-mx.expm1(-log_ratio)),
        0.0,
    )
    if alpha != 0.0:
        e_vprime_1d = (
            (tau * stable_mean if tau != 1.0 else stable_mean) * inv_d * expected_exp
        )
        out_mean = out_mean + alpha * stable_mean
        out_var = mx.maximum(
            out_var + (alpha * alpha) * v + (2.0 * alpha) * v * e_vprime_1d,
            0.0,
        )

    d_prod = d[:, idx_i] * d[:, idx_j]
    max_c_sq = v[:, idx_i] * v[:, idx_j]
    tau_c = tau * cov_z_utri if tau != 1.0 else cov_z_utri
    tau_c_sq = mx.minimum(tau_c * tau_c, (tau * tau) * max_c_sq)
    ratio_c = mx.minimum(tau_c_sq / d_prod, 1.0 - 1e-7)
    det = mx.maximum(d_prod - tau_c_sq, 1.0)
    delta = mx.minimum(
        -0.5 * mx.log1p(-ratio_c)
        + (0.5 * tau / det)
        * (
            2.0 * tau_c * (stable_mean[:, idx_i] * stable_mean[:, idx_j])
            - tau_c_sq * (mu_sq_over_d[:, idx_i] + mu_sq_over_d[:, idx_j])
        ),
        40.0,
    )
    cov_utri = (q * q) * (e_1d[:, idx_i] * e_1d[:, idx_j]) * mx.expm1(delta)
    if alpha != 0.0:
        e_vprime = ((q * tau) if tau != 1.0 else q) * stable_mean * inv_d * e_1d
        cov_utri = (
            cov_utri
            + (alpha * alpha) * cov_z_utri
            + alpha * cov_z_utri * (e_vprime[:, idx_i] + e_vprime[:, idx_j])
        )
    return out_mean, out_var, cov_utri


def _lognormal_aleatoric_moments_mx(
    mx: Any,
    raw_mean: Any,
    raw_variance: Any,
    z11_nodes: Any,
    w11_nodes: Any,
    *,
    variance_floor: float,
) -> Any:
    std = _safe_sqrt(mx, raw_variance)[:, None]
    sig = mx.sigmoid(raw_mean[:, None] + std * z11_nodes[None, :])
    return variance_floor + math.exp(LOG_VARIANCE_MIN) * (
        mx.exp(LOG_VARIANCE_RANGE * sig) @ w11_nodes
    )


def elbo_gaussian_nll(
    mean: Any,
    aleatoric_variance: Any,
    epistemic_variance: Any,
    target: Any,
) -> Any:
    """Moment-matched variational expected Gaussian NLL using E_q[sigma_ale^2]."""
    mx = _require_mlx()
    safe_ale = mx.maximum(aleatoric_variance, _F32_TINY)
    safe_epi = mx.maximum(epistemic_variance, 0.0)
    diff = target - mean
    base_nll = 0.5 * (_LOG_TWO_PI + mx.log(safe_ale) + (diff * diff) / safe_ale)
    return mx.mean(base_nll + 0.5 * safe_epi / safe_ale)


def elbo_gaussian_crps(
    mean: Any,
    aleatoric_variance: Any,
    epistemic_variance: Any,
    target: Any,
) -> Any:
    """Closed-form E_q[CRPS(N(mu_w, sigma_ale^2), y)]."""
    mx = _require_mlx()
    safe_ale = mx.maximum(aleatoric_variance, _F32_TINY)
    safe_tot = safe_ale + mx.maximum(epistemic_variance, 0.0)
    ale_std = mx.sqrt(safe_ale)
    tot_std = mx.sqrt(safe_tot)
    z = (target - mean) / tot_std
    normal_pdf = mx.exp(-0.5 * z * z) * _INV_SQRT_2PI
    erf_term = mx.erf(z * _INV_SQRT_2)
    crps_tot = tot_std * (z * erf_term + 2.0 * normal_pdf - _INV_SQRT_PI)
    return mx.mean(crps_tot + _INV_SQRT_PI * (tot_std - ale_std))


def elbo_student_t_nll(
    mean: Any,
    aleatoric_variance: Any,
    epistemic_variance: Any,
    target: Any,
    *,
    df: float = 4.5,
) -> Any:
    """Variance-matched 7-node Gauss-Hermite variational expected Student-t NLL."""
    if not math.isfinite(df) or df <= 2.0:
        raise ValueError("Student-t df must be finite and strictly greater than 2")
    mx = _require_mlx()
    z7 = mx.array(_GH7_Z_NP, dtype=mx.float32)
    w7 = mx.array(_GH7_PROB_NP, dtype=mx.float32)
    scale_sq = ((df - 2.0) / df) * mx.maximum(aleatoric_variance, _F32_TINY)
    epi_std = _safe_sqrt(mx, epistemic_variance)[:, None]
    mu_nodes = mean[:, None] + epi_std * z7[None, :]
    diff = target[:, None] - mu_nodes
    diff_sq = diff * diff
    log_norm = (
        math.lgamma(0.5 * (df + 1.0))
        - math.lgamma(0.5 * df)
        - 0.5 * math.log(math.pi * df)
    )
    tail_expectation = mx.log1p(diff_sq / (df * scale_sq[:, None])) @ w7
    nll = -log_norm + 0.5 * mx.log(scale_sq) + 0.5 * (df + 1.0) * tail_expectation
    return mx.mean(nll)


def _elbo_loss_mx(
    mx: Any,
    mean: Any,
    aleatoric_variance: Any,
    epistemic_variance: Any,
    target: Any,
    *,
    loss_mode: str,
    student_t_df: float,
    z7: Any,
    w7: Any,
) -> Any:
    if loss_mode == "elbo_gaussian":
        safe_ale = mx.maximum(aleatoric_variance, _F32_TINY)
        safe_epi = mx.maximum(epistemic_variance, 0.0)
        diff = target - mean
        return mx.mean(
            0.5 * (_LOG_TWO_PI + mx.log(safe_ale) + (diff * diff + safe_epi) / safe_ale)
        )
    if loss_mode == "elbo_crps":
        safe_ale = mx.maximum(aleatoric_variance, _F32_TINY)
        safe_tot = safe_ale + mx.maximum(epistemic_variance, 0.0)
        ale_std = mx.sqrt(safe_ale)
        tot_std = mx.sqrt(safe_tot)
        z = (target - mean) / tot_std
        normal_pdf = mx.exp(-0.5 * z * z) * _INV_SQRT_2PI
        erf_term = mx.erf(z * _INV_SQRT_2)
        crps_tot = tot_std * (z * erf_term + 2.0 * normal_pdf - _INV_SQRT_PI)
        return mx.mean(crps_tot + _INV_SQRT_PI * (tot_std - ale_std))
    if loss_mode == "elbo_student_t":
        scale_sq = ((student_t_df - 2.0) / student_t_df) * mx.maximum(
            aleatoric_variance, _F32_TINY
        )
        epi_std = _safe_sqrt(mx, epistemic_variance)[:, None]
        mu_nodes = mean[:, None] + epi_std * z7[None, :]
        diff = target[:, None] - mu_nodes
        log_norm = (
            math.lgamma(0.5 * (student_t_df + 1.0))
            - math.lgamma(0.5 * student_t_df)
            - 0.5 * math.log(math.pi * student_t_df)
        )
        tail_exp = mx.log1p((diff * diff) / (student_t_df * scale_sq[:, None])) @ w7
        return mx.mean(
            -log_norm + 0.5 * mx.log(scale_sq) + 0.5 * (student_t_df + 1.0) * tail_exp
        )
    raise ValueError(f"unsupported loss_mode: {loss_mode!r}")


# ---------------------------------------------------------------------------
# Functional model forward + KL + AdamW step
# ---------------------------------------------------------------------------


def _layer_moments_and_kl(
    mx: Any,
    w_mu: Any,
    w_rho: Any,
    b_mu: Any,
    b_rho: Any,
    *,
    std_floor: float,
    inv_w_prior_var: Any,
    log_w_prior_var: Any,
    inv_b_prior_var: Any,
    log_b_prior_var: Any,
    w_prior_mean: Any | None,
    compute_kl: bool,
) -> tuple[Any, Any, Any]:
    w_std = std_floor + _softplus(mx, w_rho)
    b_std = std_floor + _softplus(mx, b_rho)
    w_var = w_std * w_std
    b_var = b_std * b_std
    if not compute_kl:
        return w_var, b_var, mx.array(0.0, dtype=mx.float32)
    w_diff = w_mu - w_prior_mean if w_prior_mean is not None else w_mu
    kl_w = 0.5 * mx.sum(
        log_w_prior_var
        - mx.log(w_var)
        + (w_var + w_diff * w_diff) * inv_w_prior_var
        - 1.0
    )
    kl_b = 0.5 * mx.sum(
        log_b_prior_var - mx.log(b_var) + (b_var + b_mu * b_mu) * inv_b_prior_var - 1.0
    )
    return w_var, b_var, kl_w + kl_b


def _linear_moments(
    mx: Any,
    x_mean: Any,
    x_var: Any | None,
    x_mean_sq: Any,
    w_mu: Any,
    b_mu: Any,
    w_var: Any,
    b_var: Any,
) -> tuple[Any, Any]:
    out_mean = x_mean @ w_mu.T + b_mu
    if x_var is None:
        out_var = x_mean_sq @ w_var.T + b_var
    else:
        second_moment = w_mu * w_mu + w_var
        out_var = mx.maximum(x_var, 0.0) @ second_moment.T + x_mean_sq @ w_var.T + b_var
    return out_mean, mx.maximum(out_var, 0.0)


def _forward_precomputed_train_seq(
    mx: Any,
    param_seq: Sequence[Any],
    prior_seq: Sequence[Any],
    prior_mean_seq: Sequence[Any | None],
    flat_bounded: Any,
    flat_bounded_sq: Any,
    summary_x: Any | None,
    summary_x_sq: Any | None,
    vov_x: Any | None,
    vov_x_sq: Any | None,
    *,
    num_bnn_layers: int,
    use_summary_skip: bool,
    std_floor: float,
    variance_floor: float,
    stein_alpha: float,
    utri_idx_i: Any | None,
    utri_idx_j: Any | None,
    z11_nodes: Any,
    w11_nodes: Any,
    compute_kl: bool,
) -> tuple[Any, Any, Any, Any]:
    """Tuple-indexed analytical forward + KL avoiding dict traversal in compiled steps."""
    value = flat_bounded
    value_sq = flat_bounded_sq
    variance: Any | None = None
    last_idx = num_bnn_layers - 1
    penultimate_idx = last_idx - 1
    offdiag_cov_utri: Any | None = None
    total_kl = mx.array(0.0, dtype=mx.float32)

    for idx in range(num_bnn_layers):
        p_off = idx * 4
        w_mu = param_seq[p_off]
        w_rho = param_seq[p_off + 1]
        b_mu = param_seq[p_off + 2]
        b_rho = param_seq[p_off + 3]
        w_var, b_var, layer_kl = _layer_moments_and_kl(
            mx,
            w_mu,
            w_rho,
            b_mu,
            b_rho,
            std_floor=std_floor,
            inv_w_prior_var=prior_seq[p_off],
            log_w_prior_var=prior_seq[p_off + 1],
            inv_b_prior_var=prior_seq[p_off + 2],
            log_b_prior_var=prior_seq[p_off + 3],
            w_prior_mean=prior_mean_seq[idx],
            compute_kl=compute_kl,
        )
        total_kl = total_kl + layer_kl
        prev_var = variance
        value, variance = _linear_moments(
            mx, value, variance, value_sq, w_mu, b_mu, w_var, b_var
        )
        if idx < last_idx:
            if (
                idx == penultimate_idx
                and prev_var is not None
                and utri_idx_i is not None
                and utri_idx_j is not None
            ):
                p_utri = w_mu[utri_idx_i] * w_mu[utri_idx_j]
                cov_z_utri = mx.maximum(prev_var, 0.0) @ p_utri.T
                value, variance, offdiag_cov_utri = _npn_moments_and_offdiag_utri_mx(
                    mx,
                    value,
                    variance,
                    cov_z_utri,
                    utri_idx_i,
                    utri_idx_j,
                    r=1.0,
                    q=2.0,
                    tau=1.0,
                    alpha=stein_alpha,
                )
            else:
                value, variance = _npn_moments_mx(
                    mx, value, variance, r=1.0, q=2.0, tau=1.0, alpha=stein_alpha
                )
            value_sq = value * value
        elif (
            offdiag_cov_utri is not None
            and utri_idx_i is not None
            and utri_idx_j is not None
        ):
            w_out_utri = w_mu[:, utri_idx_i] * w_mu[:, utri_idx_j]
            offdiag_out_var = 2.0 * (offdiag_cov_utri @ w_out_utri.T)
            variance = mx.maximum(variance + offdiag_out_var, 0.0)

    assert variance is not None

    if use_summary_skip and summary_x is not None and summary_x_sq is not None:
        s_off = num_bnn_layers * 4
        sw_mu = param_seq[s_off]
        sw_rho = param_seq[s_off + 1]
        sb_mu = param_seq[s_off + 2]
        sb_rho = param_seq[s_off + 3]
        sw_var, sb_var, s_kl = _layer_moments_and_kl(
            mx,
            sw_mu,
            sw_rho,
            sb_mu,
            sb_rho,
            std_floor=std_floor,
            inv_w_prior_var=prior_seq[s_off],
            log_w_prior_var=prior_seq[s_off + 1],
            inv_b_prior_var=prior_seq[s_off + 2],
            log_b_prior_var=prior_seq[s_off + 3],
            w_prior_mean=prior_mean_seq[num_bnn_layers],
            compute_kl=compute_kl,
        )
        total_kl = total_kl + s_kl
        s_mean, s_var = _linear_moments(
            mx, summary_x, None, summary_x_sq, sw_mu, sb_mu, sw_var, sb_var
        )
        value = value + s_mean
        variance = variance + s_var

    mean_col = value[:, 0]
    raw_var_mean = value[:, 1]
    raw_epistemic = variance[:, 0]
    raw_var_variance = variance[:, 1]

    if use_summary_skip and vov_x is not None and vov_x_sq is not None:
        v_off = (num_bnn_layers + 1) * 4
        vw_mu = param_seq[v_off]
        vw_rho = param_seq[v_off + 1]
        vb_mu = param_seq[v_off + 2]
        vb_rho = param_seq[v_off + 3]
        vw_var, vb_var, v_kl = _layer_moments_and_kl(
            mx,
            vw_mu,
            vw_rho,
            vb_mu,
            vb_rho,
            std_floor=std_floor,
            inv_w_prior_var=prior_seq[v_off],
            log_w_prior_var=prior_seq[v_off + 1],
            inv_b_prior_var=prior_seq[v_off + 2],
            log_b_prior_var=prior_seq[v_off + 3],
            w_prior_mean=prior_mean_seq[num_bnn_layers + 1],
            compute_kl=compute_kl,
        )
        total_kl = total_kl + v_kl
        v_mean, v_var = _linear_moments(
            mx, vov_x, None, vov_x_sq, vw_mu, vb_mu, vw_var, vb_var
        )
        raw_var_mean = raw_var_mean + v_mean[:, 0]
        raw_var_variance = raw_var_variance + v_var[:, 0]

    clamped_var_variance = mx.maximum(raw_var_variance, 0.0)
    aleatoric = _lognormal_aleatoric_moments_mx(
        mx,
        raw_var_mean,
        clamped_var_variance,
        z11_nodes,
        w11_nodes,
        variance_floor=variance_floor,
    )
    epistemic = mx.maximum(raw_epistemic, 0.0)
    return mean_col, aleatoric, epistemic, total_kl


def _forward_precomputed_train(
    mx: Any,
    params: dict[str, Any],
    priors: dict[str, Any],
    flat_bounded: Any,
    flat_bounded_sq: Any,
    summary_x: Any | None,
    summary_x_sq: Any | None,
    vov_x: Any | None,
    vov_x_sq: Any | None,
    *,
    num_bnn_layers: int,
    use_summary_skip: bool,
    std_floor: float,
    variance_floor: float,
    stein_alpha: float,
    utri_idx_i: Any | None,
    utri_idx_j: Any | None,
    z11_nodes: Any,
    w11_nodes: Any,
    compute_kl: bool,
) -> tuple[Any, Any, Any, Any]:
    prefixes = [f"bnn_{idx}" for idx in range(num_bnn_layers)]
    if use_summary_skip:
        prefixes.extend(["skip", "vov"])
    param_seq: list[Any] = []
    prior_seq: list[Any] = []
    prior_mean_seq: list[Any | None] = []
    for prefix in prefixes:
        param_seq.extend(
            (
                params[f"{prefix}_w_mu"],
                params[f"{prefix}_w_rho"],
                params[f"{prefix}_b_mu"],
                params[f"{prefix}_b_rho"],
            )
        )
        prior_seq.extend(
            (
                priors[f"{prefix}_inv_w"],
                priors[f"{prefix}_log_w"],
                priors[f"{prefix}_inv_b"],
                priors[f"{prefix}_log_b"],
            )
        )
        prior_mean_seq.append(priors.get(f"{prefix}_w_prior_mean"))
    return _forward_precomputed_train_seq(
        mx,
        param_seq,
        prior_seq,
        prior_mean_seq,
        flat_bounded,
        flat_bounded_sq,
        summary_x,
        summary_x_sq,
        vov_x,
        vov_x_sq,
        num_bnn_layers=num_bnn_layers,
        use_summary_skip=use_summary_skip,
        std_floor=std_floor,
        variance_floor=variance_floor,
        stein_alpha=stein_alpha,
        utri_idx_i=utri_idx_i,
        utri_idx_j=utri_idx_j,
        z11_nodes=z11_nodes,
        w11_nodes=w11_nodes,
        compute_kl=compute_kl,
    )


def _forward_eval_cached_tuple(
    mx: Any,
    cache_tup: Sequence[Any],
    flat_bounded: Any,
    flat_bounded_sq: Any,
    summary_x: Any | None,
    summary_x_sq: Any | None,
    vov_x: Any | None,
    vov_x_sq: Any | None,
    flat_var: Any | None,
    summary_var: Any | None,
    *,
    num_bnn_layers: int,
    use_summary_skip: bool,
    variance_floor: float,
    stein_alpha: float,
    utri_idx_i: Any | None,
    utri_idx_j: Any | None,
    z11_nodes: Any,
    w11_nodes: Any,
) -> tuple[Any, Any, Any, Any]:
    value = flat_bounded
    value_sq = flat_bounded_sq
    variance = flat_var
    last_idx = num_bnn_layers - 1
    penultimate_idx = last_idx - 1
    offdiag_cov_utri: Any | None = None
    has_utri = utri_idx_i is not None and utri_idx_j is not None
    utri_base = (num_bnn_layers + (2 if use_summary_skip else 0)) * 5

    for idx in range(num_bnn_layers):
        off = idx * 5
        w_mu = cache_tup[off]
        b_mu = cache_tup[off + 1]
        w_var = cache_tup[off + 2]
        b_var = cache_tup[off + 3]
        prev_var = variance
        out_mean = value @ w_mu.T + b_mu
        if variance is None:
            out_var = value_sq @ w_var.T + b_var
        else:
            second_moment = cache_tup[off + 4]
            out_var = (
                mx.maximum(variance, 0.0) @ second_moment.T + value_sq @ w_var.T + b_var
            )
        value = out_mean
        variance = mx.maximum(out_var, 0.0)

        if idx < last_idx:
            if idx == penultimate_idx and prev_var is not None and has_utri:
                p_utri = cache_tup[utri_base]
                cov_z_utri = mx.maximum(prev_var, 0.0) @ p_utri.T
                value, variance, offdiag_cov_utri = _npn_moments_and_offdiag_utri_mx(
                    mx,
                    value,
                    variance,
                    cov_z_utri,
                    utri_idx_i,
                    utri_idx_j,
                    r=1.0,
                    q=2.0,
                    tau=1.0,
                    alpha=stein_alpha,
                )
            else:
                value, variance = _npn_moments_mx(
                    mx, value, variance, r=1.0, q=2.0, tau=1.0, alpha=stein_alpha
                )
            value_sq = value * value
        elif offdiag_cov_utri is not None and has_utri:
            w_out_utri = cache_tup[utri_base + 1]
            offdiag_out_var = 2.0 * (offdiag_cov_utri @ w_out_utri.T)
            variance = mx.maximum(variance + offdiag_out_var, 0.0)

    assert variance is not None

    if use_summary_skip and summary_x is not None and summary_x_sq is not None:
        s_off = num_bnn_layers * 5
        sw_mu = cache_tup[s_off]
        sb_mu = cache_tup[s_off + 1]
        sw_var = cache_tup[s_off + 2]
        sb_var = cache_tup[s_off + 3]
        s_mean = summary_x @ sw_mu.T + sb_mu
        if summary_var is None:
            s_var = summary_x_sq @ sw_var.T + sb_var
        else:
            s_sec = cache_tup[s_off + 4]
            s_var = (
                mx.maximum(summary_var, 0.0) @ s_sec.T
                + summary_x_sq @ sw_var.T
                + sb_var
            )
        value = value + s_mean
        variance = variance + mx.maximum(s_var, 0.0)

    mean_col = value[:, 0]
    raw_var_mean = value[:, 1]
    raw_epistemic = variance[:, 0]
    raw_var_variance = variance[:, 1]

    if use_summary_skip and vov_x is not None and vov_x_sq is not None:
        v_off = (num_bnn_layers + 1) * 5
        vw_mu = cache_tup[v_off]
        vb_mu = cache_tup[v_off + 1]
        vw_var = cache_tup[v_off + 2]
        vb_var = cache_tup[v_off + 3]
        v_mean = vov_x @ vw_mu.T + vb_mu
        v_var = vov_x_sq @ vw_var.T + vb_var
        raw_var_mean = raw_var_mean + v_mean[:, 0]
        raw_var_variance = raw_var_variance + v_var[:, 0]

    clamped_var_variance = mx.maximum(raw_var_variance, 0.0)
    aleatoric = _lognormal_aleatoric_moments_mx(
        mx,
        raw_var_mean,
        clamped_var_variance,
        z11_nodes,
        w11_nodes,
        variance_floor=variance_floor,
    )
    epistemic = mx.maximum(raw_epistemic, 0.0)
    return mean_col, aleatoric, epistemic, aleatoric + epistemic


def _layer_lr_scale(key: str) -> float:
    if key.startswith("skip_") and key.endswith("_mu"):
        return 3.0
    if key.endswith("_rho"):
        return 2.0
    return 1.0


# ---------------------------------------------------------------------------
# Stateful MLX BNN Wrapper
# ---------------------------------------------------------------------------


class MlxBNN:
    """Data-oriented MLX analytical Stein-Weierstrass BNN (Architecture v3)."""

    def __init__(self, config: MlxModelConfig, *, seed: int = 0) -> None:
        mx = _require_mlx()
        self.mx = mx
        self.config = config
        self._rng = np.random.default_rng(seed)

        widths = (config.layer0_width, *config.hidden_sizes, 2)
        self.widths = widths
        self.num_bnn_layers = len(widths) - 1

        self.params: dict[str, Any] = {}
        self.priors: dict[str, Any] = {}
        self._layer_keys: list[str] = []
        self._layer_meta: dict[str, dict[str, Any]] = {}

        for idx in range(self.num_bnn_layers):
            in_f, out_f = widths[idx], widths[idx + 1]
            is_out = idx == self.num_bnn_layers - 1
            prior_fan_in = config.effective_width0 if idx == 0 else in_f
            layer_prior_std = (
                float(config.prior_std)
                if is_out
                else min(float(config.prior_std) * 2.0, 1.0 / math.sqrt(prior_fan_in))
            )
            prefix = f"bnn_{idx}"
            self._init_layer(
                prefix,
                in_f,
                out_f,
                prior_std=layer_prior_std,
                bias_prior_std=1.0,
                rho_init=config.rho_init,
                is_output=is_out,
                zero_mu=False,
            )

        if config.use_summary_skip:
            skip_prior = max(float(config.prior_std), 0.25)
            self._init_layer(
                "skip",
                config.summary_dim,
                2,
                prior_std=skip_prior,
                bias_prior_std=1.0,
                rho_init=config.rho_init,
                is_output=True,
                zero_mu=True,
            )
            self._init_layer(
                "vov",
                config.vov_dim,
                1,
                prior_std=skip_prior,
                bias_prior_std=1.0,
                rho_init=config.rho_init,
                is_output=True,
                zero_mu=True,
            )
            self.summary_mean = mx.zeros((config.summary_dim,), dtype=mx.float32)
            self.summary_whiten = mx.eye(config.summary_dim, dtype=mx.float32)
        else:
            self.summary_mean = None
            self.summary_whiten = None

        penultimate_idx = self.num_bnn_layers - 2
        if penultimate_idx >= 0 and 1 < widths[penultimate_idx + 1] <= 128:
            d_pen = widths[penultimate_idx + 1]
            ii, jj = np.triu_indices(d_pen, k=1)
            self.utri_idx_i = mx.array(ii.astype(np.int32), dtype=mx.int32)
            self.utri_idx_j = mx.array(jj.astype(np.int32), dtype=mx.int32)
        else:
            self.utri_idx_i = None
            self.utri_idx_j = None

        self._z11_nodes = mx.array(_GH11_Z_NP, dtype=mx.float32)
        self._w11_nodes = mx.array(_GH11_PROB_NP, dtype=mx.float32)
        self._z7_nodes = mx.array(_GH7_Z_NP, dtype=mx.float32)
        self._w7_nodes = mx.array(_GH7_PROB_NP, dtype=mx.float32)

        self._eval_cache: dict[str, Any] | None = None
        self._eval_cache_tuple: tuple[Any, ...] | None = None
        self._compiled_raw_predict: dict[str, Any] = {}
        self._compiled_precomputed_predict: dict[str, Any] = {}
        self._compiled_eval_selection: dict[tuple[str, float, str], Any] = {}
        self._compiled_train_steps: dict[tuple[str, float, float, bool, str], Any] = {}
        self._compiled_tuple_train_steps: dict[
            tuple[str, float, float, bool, bool, str], Any
        ] = {}

    def _init_layer(
        self,
        prefix: str,
        in_features: int,
        out_features: int,
        *,
        prior_std: float,
        bias_prior_std: float,
        rho_init: float,
        is_output: bool,
        zero_mu: bool,
    ) -> None:
        mx = self.mx
        fan_std = 1.0 / math.sqrt(in_features)
        if zero_mu:
            w_mu_np = np.zeros((out_features, in_features), dtype=np.float32)
            b_mu_np = np.zeros((out_features,), dtype=np.float32)
        elif is_output:
            w_mu_np = self._rng.normal(
                0.0, 0.05 * fan_std, size=(out_features, in_features)
            ).astype(np.float32)
            b_mu_np = np.zeros((out_features,), dtype=np.float32)
            if out_features >= 2:
                p0 = (0.0 - LOG_VARIANCE_MIN) / LOG_VARIANCE_RANGE
                b_mu_np[1] = math.log(p0 / (1.0 - p0))
        else:
            w_mu_np = self._rng.normal(
                0.0, fan_std, size=(out_features, in_features)
            ).astype(np.float32)
            b_mu_np = self._rng.uniform(-1.0, 1.0, size=(out_features,)).astype(
                np.float32
            )

        self.params[f"{prefix}_w_mu"] = mx.array(w_mu_np, dtype=mx.float32)
        self.params[f"{prefix}_w_rho"] = mx.full(
            (out_features, in_features), float(rho_init), dtype=mx.float32
        )
        self.params[f"{prefix}_b_mu"] = mx.array(b_mu_np, dtype=mx.float32)
        self.params[f"{prefix}_b_rho"] = mx.full(
            (out_features,), float(rho_init), dtype=mx.float32
        )

        p_var = prior_std * prior_std
        bp_var = bias_prior_std * bias_prior_std
        self.priors[f"{prefix}_inv_w"] = mx.array(1.0 / p_var, dtype=mx.float32)
        self.priors[f"{prefix}_log_w"] = mx.array(math.log(p_var), dtype=mx.float32)
        self.priors[f"{prefix}_inv_b"] = mx.array(1.0 / bp_var, dtype=mx.float32)
        self.priors[f"{prefix}_log_b"] = mx.array(math.log(bp_var), dtype=mx.float32)

        self._layer_keys.append(prefix)
        self._layer_meta[prefix] = {
            "prior_std": float(prior_std),
            "bias_prior_std": float(bias_prior_std),
            "explicit_bias_prior": True,
            "eb_b0": p_var * (_EB_A0 + 1.0),
        }

    def invalidate_eval_cache(self) -> None:
        self._eval_cache = None
        self._eval_cache_tuple = None

    def _get_eval_cache_tuple(self) -> tuple[Any, ...]:
        if self._eval_cache_tuple is not None:
            return self._eval_cache_tuple
        cache = self._get_eval_cache()
        items: list[Any] = []
        for prefix in self._layer_keys:
            items.extend(
                (
                    cache[f"{prefix}_w_mu"],
                    cache[f"{prefix}_b_mu"],
                    cache[f"{prefix}_w_var"],
                    cache[f"{prefix}_b_var"],
                    cache[f"{prefix}_second_moment"],
                )
            )
        if self.utri_idx_i is not None and self.utri_idx_j is not None:
            items.extend((cache["p_utri"], cache["w_out_utri"]))
        tup = tuple(items)
        self._eval_cache_tuple = tup
        return tup

    def _get_eval_cache(self) -> dict[str, Any]:
        if self._eval_cache is not None:
            return self._eval_cache
        mx = self.mx
        cache: dict[str, Any] = {}
        for prefix in self._layer_keys:
            w_mu = self.params[f"{prefix}_w_mu"]
            w_rho = self.params[f"{prefix}_w_rho"]
            b_mu = self.params[f"{prefix}_b_mu"]
            b_rho = self.params[f"{prefix}_b_rho"]
            w_std = self.config.std_floor + _softplus(mx, w_rho)
            b_std = self.config.std_floor + _softplus(mx, b_rho)
            w_var = w_std * w_std
            b_var = b_std * b_std
            cache[f"{prefix}_w_mu"] = w_mu
            cache[f"{prefix}_b_mu"] = b_mu
            cache[f"{prefix}_w_var"] = w_var
            cache[f"{prefix}_b_var"] = b_var
            cache[f"{prefix}_second_moment"] = w_mu * w_mu + w_var
        if self.utri_idx_i is not None and self.utri_idx_j is not None:
            pen_prefix = f"bnn_{self.num_bnn_layers - 2}"
            out_prefix = f"bnn_{self.num_bnn_layers - 1}"
            w_pen = cache[f"{pen_prefix}_w_mu"]
            w_out = cache[f"{out_prefix}_w_mu"]
            cache["p_utri"] = w_pen[self.utri_idx_i] * w_pen[self.utri_idx_j]
            cache["w_out_utri"] = w_out[:, self.utri_idx_i] * w_out[:, self.utri_idx_j]
        mx.eval(*cache.values())
        self._eval_cache = cache
        return cache

    def load_state_dict(self, state_dict: Mapping[str, Any]) -> None:
        """Load weights/buffers from a PyTorch or NumPy state dict (v3 layout)."""
        mx = self.mx

        def _to_np(val: Any) -> np.ndarray:
            if hasattr(val, "detach"):
                return val.detach().cpu().numpy()
            return np.asarray(val)

        for idx in range(self.num_bnn_layers):
            pt_prefix = f"bnn_layers.{idx}"
            prefix = f"bnn_{idx}"
            self.params[f"{prefix}_w_mu"] = mx.array(
                _to_np(state_dict[f"{pt_prefix}.weight_mu"]), dtype=mx.float32
            )
            self.params[f"{prefix}_w_rho"] = mx.array(
                _to_np(state_dict[f"{pt_prefix}.weight_rho"]), dtype=mx.float32
            )
            self.params[f"{prefix}_b_mu"] = mx.array(
                _to_np(state_dict[f"{pt_prefix}.bias_mu"]), dtype=mx.float32
            )
            self.params[f"{prefix}_b_rho"] = mx.array(
                _to_np(state_dict[f"{pt_prefix}.bias_rho"]), dtype=mx.float32
            )
            if f"{pt_prefix}.prior_std" in state_dict:
                p_std = float(_to_np(state_dict[f"{pt_prefix}.prior_std"]).item())
                p_var = p_std * p_std
                self.priors[f"{prefix}_inv_w"] = mx.array(1.0 / p_var, dtype=mx.float32)
                self.priors[f"{prefix}_log_w"] = mx.array(
                    math.log(p_var), dtype=mx.float32
                )
                self._layer_meta[prefix]["prior_std"] = p_std
            if f"{pt_prefix}.weight_prior_mean" in state_dict:
                self.priors[f"{prefix}_w_prior_mean"] = mx.array(
                    _to_np(state_dict[f"{pt_prefix}.weight_prior_mean"]),
                    dtype=mx.float32,
                )

        if self.config.use_summary_skip:
            for pt_prefix, prefix in (("summary_skip", "skip"), ("vov_head", "vov")):
                self.params[f"{prefix}_w_mu"] = mx.array(
                    _to_np(state_dict[f"{pt_prefix}.weight_mu"]), dtype=mx.float32
                )
                self.params[f"{prefix}_w_rho"] = mx.array(
                    _to_np(state_dict[f"{pt_prefix}.weight_rho"]), dtype=mx.float32
                )
                self.params[f"{prefix}_b_mu"] = mx.array(
                    _to_np(state_dict[f"{pt_prefix}.bias_mu"]), dtype=mx.float32
                )
                self.params[f"{prefix}_b_rho"] = mx.array(
                    _to_np(state_dict[f"{pt_prefix}.bias_rho"]), dtype=mx.float32
                )
                if f"{pt_prefix}.prior_std" in state_dict:
                    p_std = float(_to_np(state_dict[f"{pt_prefix}.prior_std"]).item())
                    p_var = p_std * p_std
                    self.priors[f"{prefix}_inv_w"] = mx.array(
                        1.0 / p_var, dtype=mx.float32
                    )
                    self.priors[f"{prefix}_log_w"] = mx.array(
                        math.log(p_var), dtype=mx.float32
                    )
                    self._layer_meta[prefix]["prior_std"] = p_std
            self.summary_mean = mx.array(
                _to_np(state_dict["summary_mean"]), dtype=mx.float32
            )
            self.summary_whiten = mx.array(
                _to_np(state_dict["summary_whiten"]), dtype=mx.float32
            )

        mx.eval(*self.params.values(), *self.priors.values())
        if self.summary_mean is not None:
            mx.eval(self.summary_mean, self.summary_whiten)
        self.invalidate_eval_cache()

    def state_dict(self) -> dict[str, np.ndarray]:
        """Export parameters and buffers as NumPy float32 arrays (v3 keys)."""
        out: dict[str, np.ndarray] = {}
        for idx in range(self.num_bnn_layers):
            pt_prefix = f"bnn_layers.{idx}"
            prefix = f"bnn_{idx}"
            out[f"{pt_prefix}.weight_mu"] = np.array(self.params[f"{prefix}_w_mu"])
            out[f"{pt_prefix}.weight_rho"] = np.array(self.params[f"{prefix}_w_rho"])
            out[f"{pt_prefix}.bias_mu"] = np.array(self.params[f"{prefix}_b_mu"])
            out[f"{pt_prefix}.bias_rho"] = np.array(self.params[f"{prefix}_b_rho"])
            out[f"{pt_prefix}.prior_std"] = np.array(
                self._layer_meta[prefix]["prior_std"], dtype=np.float32
            )
        if self.config.use_summary_skip:
            for pt_prefix, prefix in (("summary_skip", "skip"), ("vov_head", "vov")):
                out[f"{pt_prefix}.weight_mu"] = np.array(self.params[f"{prefix}_w_mu"])
                out[f"{pt_prefix}.weight_rho"] = np.array(
                    self.params[f"{prefix}_w_rho"]
                )
                out[f"{pt_prefix}.bias_mu"] = np.array(self.params[f"{prefix}_b_mu"])
                out[f"{pt_prefix}.bias_rho"] = np.array(self.params[f"{prefix}_b_rho"])
                out[f"{pt_prefix}.prior_std"] = np.array(
                    self._layer_meta[prefix]["prior_std"], dtype=np.float32
                )
            out["summary_mean"] = np.array(self.summary_mean)
            out["summary_whiten"] = np.array(self.summary_whiten)
        return out

    def clone_params(self) -> dict[str, Any]:
        mx = self.mx
        mx.eval(*self.params.values())
        return {k: mx.array(v) for k, v in self.params.items()}

    def restore_params(self, snapshot: Mapping[str, Any]) -> None:
        mx = self.mx
        self.params = {k: mx.array(v) for k, v in snapshot.items()}
        mx.eval(*self.params.values())
        self.invalidate_eval_cache()

    def _validate_inputs_np_or_mx(
        self, window_inputs: Any, static_inputs: Any | None
    ) -> tuple[Any, Any | None]:
        mx = self.mx
        w_arr = (
            window_inputs
            if isinstance(window_inputs, mx.array)
            else mx.array(np.asarray(window_inputs, dtype=np.float32), dtype=mx.float32)
        )
        if w_arr.dtype != mx.float32:
            w_arr = w_arr.astype(mx.float32)
        if w_arr.ndim != 3 or tuple(w_arr.shape[1:]) != (
            self.config.window_size,
            self.config.num_features,
        ):
            raise ValueError(
                f"expected window_inputs [B, {self.config.window_size}, {self.config.num_features}], "
                f"got {tuple(w_arr.shape)}"
            )
        if self.config.num_static_features == 0:
            if static_inputs is not None and static_inputs.shape[-1] != 0:
                raise ValueError(
                    f"expected 0 static features, got {tuple(static_inputs.shape)}"
                )
            return w_arr, None
        if static_inputs is None:
            raise ValueError(
                f"expected static_inputs [B, {self.config.num_static_features}], got None"
            )
        s_arr = (
            static_inputs
            if isinstance(static_inputs, mx.array)
            else mx.array(np.asarray(static_inputs, dtype=np.float32), dtype=mx.float32)
        )
        if s_arr.dtype != mx.float32:
            s_arr = s_arr.astype(mx.float32)
        if s_arr.ndim != 2 or tuple(s_arr.shape) != (
            w_arr.shape[0],
            self.config.num_static_features,
        ):
            raise ValueError(
                f"expected static_inputs [{w_arr.shape[0]}, {self.config.num_static_features}], "
                f"got {tuple(s_arr.shape)}"
            )
        return w_arr, s_arr

    def fit_summary_whitening(
        self,
        window_inputs: np.ndarray | Any,
        static_inputs: np.ndarray | Any | None = None,
        reg: float = 1e-3,
    ) -> None:
        """Fit centered ZCA Mahalanobis whitening in float64 on CPU."""
        if not self.config.use_summary_skip:
            return
        w_np = np.asarray(window_inputs, dtype=np.float64)
        if len(w_np) < 2:
            return
        w_skip = _INPUT_SOFT_CLIP * np.arcsinh(w_np / _INPUT_SOFT_CLIP)
        win_mean = w_skip.mean(axis=1)
        win_log_rms = 0.5 * np.log(np.mean(w_skip * w_skip, axis=1) + 1e-4)
        win_latest = w_skip[:, -1, :]
        if self.config.num_static_features > 0:
            if static_inputs is None:
                raise ValueError("static_inputs required when num_static_features > 0")
            s_np = np.asarray(static_inputs, dtype=np.float64)
            s_skip = _INPUT_SOFT_CLIP * np.arcsinh(s_np / _INPUT_SOFT_CLIP)
            s_log_rms = 0.5 * np.log(s_skip * s_skip + 1e-4)
            summary = np.concatenate(
                [win_mean, win_log_rms, win_latest, s_skip, s_log_rms], axis=-1
            )
        else:
            summary = np.concatenate([win_mean, win_log_rms, win_latest], axis=-1)

        s_mean = summary.mean(axis=0, keepdims=True)
        centered = summary - s_mean
        cov = (centered.T @ centered) / float(len(centered)) + reg * np.eye(
            centered.shape[1], dtype=np.float64
        )
        eigvals, eigvecs = np.linalg.eigh(cov)
        inv_sqrt = 1.0 / np.sqrt(np.maximum(eigvals, reg))
        whiten = (eigvecs * inv_sqrt[None, :]) @ eigvecs.T

        mx = self.mx
        self.summary_mean = mx.array(
            s_mean.squeeze(0).astype(np.float32), dtype=mx.float32
        )
        self.summary_whiten = mx.array(whiten.astype(np.float32), dtype=mx.float32)
        mx.eval(self.summary_mean, self.summary_whiten)

    def precompute_inputs(
        self,
        window_inputs: np.ndarray | Any,
        static_inputs: np.ndarray | Any | None = None,
        *,
        device: str = "auto",
    ) -> MlxPrecomputedInputs:
        """Transform dataset inputs once outside multi-epoch training/eval loops."""
        mx = self.mx
        stream = _resolve_stream(mx, device)
        w_arr, s_arr = self._validate_inputs_np_or_mx(window_inputs, static_inputs)
        with mx.stream(stream):
            bounded_win = _bound_inputs(mx, w_arr, self.config.input_leak)
            flat_win = bounded_win.reshape(w_arr.shape[0], -1)
            if s_arr is not None:
                bounded_static = _bound_inputs(mx, s_arr, self.config.input_leak)
                flat_bounded = mx.concatenate([flat_win, bounded_static], axis=-1)
            else:
                bounded_static = None
                flat_bounded = flat_win
            flat_bounded_sq = flat_bounded * flat_bounded

            summary_x = None
            summary_x_sq = None
            vov_x = None
            vov_x_sq = None
            if self.config.use_summary_skip:
                assert self.summary_mean is not None and self.summary_whiten is not None
                win_skip = _skip_source(mx, w_arr)
                static_skip = _skip_source(mx, s_arr) if s_arr is not None else None
                summary_raw = (
                    _summary_features_mx(mx, win_skip, static_skip) - self.summary_mean
                )
                summary_x = summary_raw @ self.summary_whiten
                summary_x_sq = summary_x * summary_x
                vov_x = _vov_features_mx(mx, bounded_win, bounded_static)
                vov_x_sq = vov_x * vov_x

        to_eval = [flat_bounded, flat_bounded_sq]
        if summary_x is not None:
            to_eval.extend([summary_x, summary_x_sq, vov_x, vov_x_sq])
        mx.eval(*to_eval)
        return MlxPrecomputedInputs(
            flat_bounded=flat_bounded,
            flat_bounded_sq=flat_bounded_sq,
            summary_x=summary_x,
            summary_x_sq=summary_x_sq,
            vov_x=vov_x,
            vov_x_sq=vov_x_sq,
        )

    def _get_compiled_raw_predict(
        self, device_key: str, *, has_w_var: bool, has_s_var: bool
    ) -> Any:
        cache_key = f"{device_key}_w{int(has_w_var)}_s{int(has_s_var)}"
        fn = self._compiled_raw_predict.get(cache_key)
        if fn is not None:
            return fn
        mx = self.mx
        cfg = self.config
        num_layers = self.num_bnn_layers
        utri_i = self.utri_idx_i
        utri_j = self.utri_idx_j
        z11 = self._z11_nodes
        w11 = self._w11_nodes

        def _predict_raw(
            cache_tup: tuple[Any, ...],
            w_arr: Any,
            s_arr: Any | None,
            summary_mean: Any | None,
            summary_whiten: Any | None,
            w_var_arr: Any | None,
            s_var_arr: Any | None,
        ) -> tuple[Any, Any, Any, Any]:
            bounded_win = _bound_inputs(mx, w_arr, cfg.input_leak)
            flat_win = bounded_win.reshape(w_arr.shape[0], -1)
            if s_arr is not None:
                bounded_static = _bound_inputs(mx, s_arr, cfg.input_leak)
                flat_bounded = mx.concatenate([flat_win, bounded_static], axis=-1)
            else:
                bounded_static = None
                flat_bounded = flat_win
            flat_bounded_sq = flat_bounded * flat_bounded

            if cfg.use_summary_skip:
                assert summary_mean is not None and summary_whiten is not None
                win_skip = _skip_source(mx, w_arr)
                static_skip = _skip_source(mx, s_arr) if s_arr is not None else None
                summary_raw = (
                    _summary_features_mx(mx, win_skip, static_skip) - summary_mean
                )
                summary_x = summary_raw @ summary_whiten
                summary_x_sq = summary_x * summary_x
                vov_x = _vov_features_mx(mx, bounded_win, bounded_static)
                vov_x_sq = vov_x * vov_x
            else:
                win_skip = None
                static_skip = None
                summary_x = None
                summary_x_sq = None
                vov_x = None
                vov_x_sq = None

            flat_var, summary_var = _compute_input_variances_mx(
                mx,
                w_arr,
                s_arr,
                w_var_arr,
                s_var_arr,
                win_skip,
                static_skip,
                summary_whiten,
                input_leak=cfg.input_leak,
                use_summary_skip=cfg.use_summary_skip,
            )

            return _forward_eval_cached_tuple(
                mx,
                cache_tup,
                flat_bounded,
                flat_bounded_sq,
                summary_x,
                summary_x_sq,
                vov_x,
                vov_x_sq,
                flat_var,
                summary_var,
                num_bnn_layers=num_layers,
                use_summary_skip=cfg.use_summary_skip,
                variance_floor=cfg.variance_floor,
                stein_alpha=cfg.stein_alpha,
                utri_idx_i=utri_i,
                utri_idx_j=utri_j,
                z11_nodes=z11,
                w11_nodes=w11,
            )

        def _predict_raw_no_var(
            cache_tup: tuple[Any, ...],
            w_arr: Any,
            s_arr: Any | None,
            summary_mean: Any | None,
            summary_whiten: Any | None,
        ) -> tuple[Any, Any, Any, Any]:
            return _predict_raw(
                cache_tup, w_arr, s_arr, summary_mean, summary_whiten, None, None
            )

        compiled = mx.compile(
            _predict_raw if (has_w_var or has_s_var) else _predict_raw_no_var
        )
        self._compiled_raw_predict[cache_key] = compiled
        return compiled

    def _get_compiled_precomputed_predict(self, device_key: str) -> Any:
        fn = self._compiled_precomputed_predict.get(device_key)
        if fn is not None:
            return fn
        mx = self.mx
        cfg = self.config
        num_layers = self.num_bnn_layers
        utri_i = self.utri_idx_i
        utri_j = self.utri_idx_j
        z11 = self._z11_nodes
        w11 = self._w11_nodes

        def _predict_pre(
            cache_tup: tuple[Any, ...],
            flat_bounded: Any,
            flat_bounded_sq: Any,
            summary_x: Any | None,
            summary_x_sq: Any | None,
            vov_x: Any | None,
            vov_x_sq: Any | None,
        ) -> tuple[Any, Any, Any, Any]:
            return _forward_eval_cached_tuple(
                mx,
                cache_tup,
                flat_bounded,
                flat_bounded_sq,
                summary_x,
                summary_x_sq,
                vov_x,
                vov_x_sq,
                None,
                None,
                num_bnn_layers=num_layers,
                use_summary_skip=cfg.use_summary_skip,
                variance_floor=cfg.variance_floor,
                stein_alpha=cfg.stein_alpha,
                utri_idx_i=utri_i,
                utri_idx_j=utri_j,
                z11_nodes=z11,
                w11_nodes=w11,
            )

        compiled = mx.compile(_predict_pre)
        self._compiled_precomputed_predict[device_key] = compiled
        return compiled

    def _get_compiled_eval_selection(
        self,
        *,
        loss_mode: str,
        student_t_df: float,
        device_key: str,
    ) -> Any:
        cache_key = (loss_mode, float(student_t_df), device_key)
        fn = self._compiled_eval_selection.get(cache_key)
        if fn is not None:
            return fn
        mx = self.mx
        cfg = self.config
        num_layers = self.num_bnn_layers
        utri_i = self.utri_idx_i
        utri_j = self.utri_idx_j
        z11 = self._z11_nodes
        w11 = self._w11_nodes
        df = float(student_t_df)
        t_log_norm = (
            math.lgamma(0.5 * (df + 1.0))
            - math.lgamma(0.5 * df)
            - 0.5 * math.log(math.pi * df)
        )

        def _eval_sel(
            cache_tup: tuple[Any, ...],
            flat_bounded: Any,
            flat_bounded_sq: Any,
            summary_x: Any | None,
            summary_x_sq: Any | None,
            vov_x: Any | None,
            vov_x_sq: Any | None,
            target: Any,
        ) -> tuple[Any, Any]:
            mean, _, _, tot = _forward_eval_cached_tuple(
                mx,
                cache_tup,
                flat_bounded,
                flat_bounded_sq,
                summary_x,
                summary_x_sq,
                vov_x,
                vov_x_sq,
                None,
                None,
                num_bnn_layers=num_layers,
                use_summary_skip=cfg.use_summary_skip,
                variance_floor=cfg.variance_floor,
                stein_alpha=cfg.stein_alpha,
                utri_idx_i=utri_i,
                utri_idx_j=utri_j,
                z11_nodes=z11,
                w11_nodes=w11,
            )
            safe_var = mx.maximum(tot, _F32_TINY)
            diff = target - mean
            diff_sq = diff * diff
            batch_nll = 0.5 * (_LOG_TWO_PI + mx.log(safe_var) + diff_sq / safe_var)
            nll_sum = mx.sum(batch_nll)
            if loss_mode == "elbo_gaussian":
                sel_sum = nll_sum
            elif loss_mode == "elbo_student_t":
                scale_sq = ((df - 2.0) / df) * safe_var
                batch_t = (
                    -t_log_norm
                    + 0.5 * mx.log(scale_sq)
                    + 0.5 * (df + 1.0) * mx.log1p(diff_sq / (df * scale_sq))
                )
                sel_sum = mx.sum(batch_t)
            else:
                tot_std = mx.sqrt(safe_var)
                z = diff / tot_std
                normal_pdf = mx.exp(-0.5 * z * z) * _INV_SQRT_2PI
                erf_term = mx.erf(z * _INV_SQRT_2)
                batch_crps = tot_std * (z * erf_term + 2.0 * normal_pdf - _INV_SQRT_PI)
                sel_sum = mx.sum(batch_crps)
            return nll_sum, sel_sum

        compiled = mx.compile(_eval_sel)
        self._compiled_eval_selection[cache_key] = compiled
        return compiled

    def predict(
        self,
        window_inputs: np.ndarray | Any,
        static_inputs: np.ndarray | Any | None = None,
        *,
        window_variance: np.ndarray | Any | None = None,
        static_variance: np.ndarray | Any | None = None,
        device: str = "auto",
        compiled: bool = True,
        sync: bool = True,
    ) -> MlxModelOutput:
        """Run analytical Stein-Weierstrass forward inference."""
        mx = self.mx
        w_arr, s_arr = self._validate_inputs_np_or_mx(window_inputs, static_inputs)
        stream = _resolve_stream(mx, device, batch_size=int(w_arr.shape[0]))
        device_key = "cpu" if stream == mx.cpu else "gpu"
        w_var_arr = None
        s_var_arr = None
        if window_variance is not None:
            w_var_arr = (
                window_variance
                if isinstance(window_variance, mx.array)
                else mx.array(
                    np.asarray(window_variance, dtype=np.float32), dtype=mx.float32
                )
            )
            if w_var_arr.dtype != mx.float32:
                w_var_arr = w_var_arr.astype(mx.float32)
            if tuple(w_var_arr.shape) != tuple(w_arr.shape):
                raise ValueError(
                    f"window_variance shape {tuple(w_var_arr.shape)} must match "
                    f"window_inputs {tuple(w_arr.shape)}"
                )
        if static_variance is not None and s_arr is not None:
            s_var_arr = (
                static_variance
                if isinstance(static_variance, mx.array)
                else mx.array(
                    np.asarray(static_variance, dtype=np.float32), dtype=mx.float32
                )
            )
            if s_var_arr.dtype != mx.float32:
                s_var_arr = s_var_arr.astype(mx.float32)
            if tuple(s_var_arr.shape) != tuple(s_arr.shape):
                raise ValueError(
                    f"static_variance shape {tuple(s_var_arr.shape)} must match "
                    f"static_inputs {tuple(s_arr.shape)}"
                )

        cache_tup = self._get_eval_cache_tuple()
        if compiled:
            has_wv = w_var_arr is not None
            has_sv = s_var_arr is not None
            fn = self._get_compiled_raw_predict(
                device_key,
                has_w_var=has_wv,
                has_s_var=has_sv,
            )
            with mx.stream(stream):
                if has_wv or has_sv:
                    mean, ale, epi, tot = fn(
                        cache_tup,
                        w_arr,
                        s_arr,
                        self.summary_mean,
                        self.summary_whiten,
                        w_var_arr,
                        s_var_arr,
                    )
                else:
                    mean, ale, epi, tot = fn(
                        cache_tup,
                        w_arr,
                        s_arr,
                        self.summary_mean,
                        self.summary_whiten,
                    )
        else:
            with mx.stream(stream):
                bounded_win = _bound_inputs(mx, w_arr, self.config.input_leak)
                flat_win = bounded_win.reshape(w_arr.shape[0], -1)
                if s_arr is not None:
                    bounded_static = _bound_inputs(mx, s_arr, self.config.input_leak)
                    flat_bounded = mx.concatenate([flat_win, bounded_static], axis=-1)
                else:
                    bounded_static = None
                    flat_bounded = flat_win
                flat_bounded_sq = flat_bounded * flat_bounded
                if self.config.use_summary_skip:
                    assert (
                        self.summary_mean is not None
                        and self.summary_whiten is not None
                    )
                    win_skip = _skip_source(mx, w_arr)
                    static_skip = _skip_source(mx, s_arr) if s_arr is not None else None
                    summary_raw = (
                        _summary_features_mx(mx, win_skip, static_skip)
                        - self.summary_mean
                    )
                    summary_x = summary_raw @ self.summary_whiten
                    summary_x_sq = summary_x * summary_x
                    vov_x = _vov_features_mx(mx, bounded_win, bounded_static)
                    vov_x_sq = vov_x * vov_x
                else:
                    win_skip = None
                    static_skip = None
                    summary_x = None
                    summary_x_sq = None
                    vov_x = None
                    vov_x_sq = None
                flat_var, summary_var = _compute_input_variances_mx(
                    mx,
                    w_arr,
                    s_arr,
                    w_var_arr,
                    s_var_arr,
                    win_skip,
                    static_skip,
                    self.summary_whiten,
                    input_leak=self.config.input_leak,
                    use_summary_skip=self.config.use_summary_skip,
                )
                mean, ale, epi, tot = _forward_eval_cached_tuple(
                    mx,
                    cache_tup,
                    flat_bounded,
                    flat_bounded_sq,
                    summary_x,
                    summary_x_sq,
                    vov_x,
                    vov_x_sq,
                    flat_var,
                    summary_var,
                    num_bnn_layers=self.num_bnn_layers,
                    use_summary_skip=self.config.use_summary_skip,
                    variance_floor=self.config.variance_floor,
                    stein_alpha=self.config.stein_alpha,
                    utri_idx_i=self.utri_idx_i,
                    utri_idx_j=self.utri_idx_j,
                    z11_nodes=self._z11_nodes,
                    w11_nodes=self._w11_nodes,
                )
        if sync:
            mx.eval(mean, ale, epi, tot)
        return MlxModelOutput(mean, ale, epi, tot)

    def predict_precomputed(
        self,
        precomputed: MlxPrecomputedInputs,
        *,
        device: str = "auto",
        sync: bool = True,
    ) -> MlxModelOutput:
        """Compiled inference on already-precomputed arrays."""
        mx = self.mx
        stream = _resolve_stream(
            mx, device, batch_size=int(precomputed.flat_bounded.shape[0])
        )
        device_key = "cpu" if stream == mx.cpu else "gpu"
        cache_tup = self._get_eval_cache_tuple()
        fn = self._get_compiled_precomputed_predict(device_key)
        with mx.stream(stream):
            mean, ale, epi, tot = fn(
                cache_tup,
                precomputed.flat_bounded,
                precomputed.flat_bounded_sq,
                precomputed.summary_x,
                precomputed.summary_x_sq,
                precomputed.vov_x,
                precomputed.vov_x_sq,
            )
        if sync:
            mx.eval(mean, ale, epi, tot)
        return MlxModelOutput(mean, ale, epi, tot)

    def predict_split(
        self,
        precomputed: MlxPrecomputedInputs,
        batch_size: int,
        *,
        device: str = "auto",
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Predict an entire split in batches, returning NumPy float32 arrays."""
        mx = self.mx
        total = int(precomputed.flat_bounded.shape[0])
        stream = _resolve_stream(mx, device, batch_size=total)
        device_resolved = "cpu" if stream == mx.cpu else "gpu"
        means: list[Any] = []
        ales: list[Any] = []
        epis: list[Any] = []
        tots: list[Any] = []
        with mx.stream(stream):
            for start in range(0, total, batch_size):
                end = min(total, start + batch_size)
                out = self.predict_precomputed(
                    precomputed.slice_batch(start, end),
                    device=device_resolved,
                    sync=False,
                )
                means.append(out.mean)
                ales.append(out.aleatoric_variance)
                epis.append(out.epistemic_variance)
                tots.append(out.total_variance)
            cat_mean = means[0] if len(means) == 1 else mx.concatenate(means, axis=0)
            cat_ale = ales[0] if len(ales) == 1 else mx.concatenate(ales, axis=0)
            cat_epi = epis[0] if len(epis) == 1 else mx.concatenate(epis, axis=0)
            cat_tot = tots[0] if len(tots) == 1 else mx.concatenate(tots, axis=0)
        mx.eval(cat_mean, cat_ale, cat_epi, cat_tot)
        return (
            np.array(cat_mean, dtype=np.float32),
            np.array(cat_ale, dtype=np.float32),
            np.array(cat_epi, dtype=np.float32),
            np.array(cat_tot, dtype=np.float32),
        )

    def kl_divergence(self) -> Any:
        """Compute total analytical KL divergence across all Bayesian layers."""
        mx = self.mx
        total_kl = mx.array(0.0, dtype=mx.float32)
        for prefix in self._layer_keys:
            _, _, layer_kl = _layer_moments_and_kl(
                mx,
                self.params[f"{prefix}_w_mu"],
                self.params[f"{prefix}_w_rho"],
                self.params[f"{prefix}_b_mu"],
                self.params[f"{prefix}_b_rho"],
                std_floor=self.config.std_floor,
                inv_w_prior_var=self.priors[f"{prefix}_inv_w"],
                log_w_prior_var=self.priors[f"{prefix}_log_w"],
                inv_b_prior_var=self.priors[f"{prefix}_inv_b"],
                log_b_prior_var=self.priors[f"{prefix}_log_b"],
                w_prior_mean=self.priors.get(f"{prefix}_w_prior_mean"),
                compute_kl=True,
            )
            total_kl = total_kl + layer_kl
        mx.eval(total_kl)
        return total_kl

    def eb_update(self, beta: float = 1.0) -> list[float]:
        """Closed-form damped Empirical-Bayes update of per-layer prior_std."""
        mx = self.mx
        half_beta = 0.5 * max(float(beta), 0.0)
        sq_sums = []
        counts = []
        for prefix in self._layer_keys:
            w_mu = self.params[f"{prefix}_w_mu"]
            w_rho = self.params[f"{prefix}_w_rho"]
            w_std = self.config.std_floor + _softplus(mx, w_rho)
            w_prior_mean = self.priors.get(f"{prefix}_w_prior_mean")
            w_diff = w_mu - w_prior_mean if w_prior_mean is not None else w_mu
            sq_sum = mx.sum(w_diff * w_diff + w_std * w_std)
            sq_sums.append(sq_sum)
            counts.append(float(w_mu.size))

        mx.eval(*sq_sums)
        new_stds: list[float] = []
        for idx, prefix in enumerate(self._layer_keys):
            meta = self._layer_meta[prefix]
            second_moment_sum = float(sq_sums[idx].item())
            count = counts[idx]
            lambda_hat = max(
                (meta["eb_b0"] + half_beta * second_moment_sum)
                / (_EB_A0 + half_beta * count + 1.0),
                _EB_LAMBDA_MIN,
            )
            lambda_old = meta["prior_std"] ** 2
            lambda_new = max(
                (1.0 - _EB_ALPHA) * lambda_old + _EB_ALPHA * lambda_hat,
                _EB_LAMBDA_MIN,
            )
            new_std = math.sqrt(lambda_new)
            meta["prior_std"] = new_std
            self.priors[f"{prefix}_inv_w"] = mx.array(
                1.0 / lambda_new, dtype=mx.float32
            )
            self.priors[f"{prefix}_log_w"] = mx.array(
                math.log(lambda_new), dtype=mx.float32
            )
            new_stds.append(new_std)
        mx.eval(
            *[self.priors[f"{p}_inv_w"] for p in self._layer_keys],
            *[self.priors[f"{p}_log_w"] for p in self._layer_keys],
        )
        return new_stds

    def loss_and_grads(
        self,
        precomputed: MlxPrecomputedInputs,
        target: np.ndarray | Any,
        *,
        loss_mode: str = "elbo_gaussian",
        student_t_df: float = 4.5,
        beta: float = 0.5,
        effective_examples: float = 1000.0,
    ) -> tuple[float, float, float, dict[str, np.ndarray]]:
        """Evaluate ELBO loss + KL and return parameter gradients (unclipped, for parity)."""
        mx = self.mx
        t_arr = (
            target
            if isinstance(target, mx.array)
            else mx.array(np.asarray(target, dtype=np.float32), dtype=mx.float32)
        )
        cfg = self.config
        num_layers = self.num_bnn_layers
        utri_i = self.utri_idx_i
        utri_j = self.utri_idx_j
        z11 = self._z11_nodes
        w11 = self._w11_nodes
        z7 = self._z7_nodes
        w7 = self._w7_nodes
        compute_kl = beta != 0.0

        def _loss_fn(
            params: dict[str, Any],
        ) -> tuple[Any, tuple[Any, Any]]:
            mean, ale, epi, kl = _forward_precomputed_train(
                mx,
                params,
                self.priors,
                precomputed.flat_bounded,
                precomputed.flat_bounded_sq,
                precomputed.summary_x,
                precomputed.summary_x_sq,
                precomputed.vov_x,
                precomputed.vov_x_sq,
                num_bnn_layers=num_layers,
                use_summary_skip=cfg.use_summary_skip,
                std_floor=cfg.std_floor,
                variance_floor=cfg.variance_floor,
                stein_alpha=cfg.stein_alpha,
                utri_idx_i=utri_i,
                utri_idx_j=utri_j,
                z11_nodes=z11,
                w11_nodes=w11,
                compute_kl=compute_kl,
            )
            nll = _elbo_loss_mx(
                mx,
                mean,
                ale,
                epi,
                t_arr,
                loss_mode=loss_mode,
                student_t_df=student_t_df,
                z7=z7,
                w7=w7,
            )
            obj = nll + (beta / effective_examples) * kl
            return obj, (nll, kl)

        (obj, (nll, kl)), grads = mx.value_and_grad(_loss_fn)(self.params)
        mx.eval(obj, nll, kl, *grads.values())
        pt_grads: dict[str, np.ndarray] = {}
        for idx in range(self.num_bnn_layers):
            pt_p = f"bnn_layers.{idx}"
            p = f"bnn_{idx}"
            pt_grads[f"{pt_p}.weight_mu"] = np.array(grads[f"{p}_w_mu"])
            pt_grads[f"{pt_p}.weight_rho"] = np.array(grads[f"{p}_w_rho"])
            pt_grads[f"{pt_p}.bias_mu"] = np.array(grads[f"{p}_b_mu"])
            pt_grads[f"{pt_p}.bias_rho"] = np.array(grads[f"{p}_b_rho"])
        if self.config.use_summary_skip:
            for pt_p, p in (("summary_skip", "skip"), ("vov_head", "vov")):
                pt_grads[f"{pt_p}.weight_mu"] = np.array(grads[f"{p}_w_mu"])
                pt_grads[f"{pt_p}.weight_rho"] = np.array(grads[f"{p}_w_rho"])
                pt_grads[f"{pt_p}.bias_mu"] = np.array(grads[f"{p}_b_mu"])
                pt_grads[f"{pt_p}.bias_rho"] = np.array(grads[f"{p}_b_rho"])
        return float(obj.item()), float(nll.item()), float(kl.item()), pt_grads

    def _init_adamw_state(self) -> dict[str, Any]:
        mx = self.mx
        state: dict[str, Any] = {
            "step": mx.array(0, dtype=mx.float32),
            "m": {k: mx.zeros_like(v) for k, v in self.params.items()},
            "v": {k: mx.zeros_like(v) for k, v in self.params.items()},
        }
        mx.eval(state["step"], *state["m"].values(), *state["v"].values())
        return state

    def _get_compiled_train_step(
        self,
        *,
        loss_mode: str,
        student_t_df: float,
        gradient_clip: float,
        compute_kl: bool,
        device_key: str,
    ) -> Any:
        cache_key = (
            loss_mode,
            float(student_t_df),
            float(gradient_clip),
            compute_kl,
            device_key,
        )
        fn = self._compiled_train_steps.get(cache_key)
        if fn is not None:
            return fn

        mx = self.mx
        cfg = self.config
        num_layers = self.num_bnn_layers
        utri_i = self.utri_idx_i
        utri_j = self.utri_idx_j
        z11 = self._z11_nodes
        w11 = self._w11_nodes
        z7 = self._z7_nodes
        w7 = self._w7_nodes
        param_keys = tuple(self.params.keys())
        lr_scales = {k: _layer_lr_scale(k) for k in param_keys}
        beta1 = 0.9
        beta2 = 0.999
        eps = 1e-8

        def _loss_fn(
            params: dict[str, Any],
            priors: dict[str, Any],
            flat_bounded: Any,
            flat_bounded_sq: Any,
            summary_x: Any | None,
            summary_x_sq: Any | None,
            vov_x: Any | None,
            vov_x_sq: Any | None,
            target: Any,
            beta_over_eff: Any,
        ) -> tuple[Any, tuple[Any, Any]]:
            mean, ale, epi, kl = _forward_precomputed_train(
                mx,
                params,
                priors,
                flat_bounded,
                flat_bounded_sq,
                summary_x,
                summary_x_sq,
                vov_x,
                vov_x_sq,
                num_bnn_layers=num_layers,
                use_summary_skip=cfg.use_summary_skip,
                std_floor=cfg.std_floor,
                variance_floor=cfg.variance_floor,
                stein_alpha=cfg.stein_alpha,
                utri_idx_i=utri_i,
                utri_idx_j=utri_j,
                z11_nodes=z11,
                w11_nodes=w11,
                compute_kl=compute_kl,
            )
            nll = _elbo_loss_mx(
                mx,
                mean,
                ale,
                epi,
                target,
                loss_mode=loss_mode,
                student_t_df=student_t_df,
                z7=z7,
                w7=w7,
            )
            obj = nll + beta_over_eff * kl if compute_kl else nll
            return obj, (nll, kl)

        val_and_grad = mx.value_and_grad(_loss_fn, argnums=0)

        def _step(
            params: dict[str, Any],
            priors: dict[str, Any],
            opt_state: dict[str, Any],
            lr: Any,
            beta_over_eff: Any,
            flat_bounded: Any,
            flat_bounded_sq: Any,
            summary_x: Any | None,
            summary_x_sq: Any | None,
            vov_x: Any | None,
            vov_x_sq: Any | None,
            target: Any,
        ) -> tuple[dict[str, Any], dict[str, Any], Any, Any, Any]:
            (obj, (nll, kl)), grads = val_and_grad(
                params,
                priors,
                flat_bounded,
                flat_bounded_sq,
                summary_x,
                summary_x_sq,
                vov_x,
                vov_x_sq,
                target,
                beta_over_eff,
            )

            if gradient_clip > 0.0:
                total_sq = mx.array(0.0, dtype=mx.float32)
                for k in param_keys:
                    g = grads[k]
                    total_sq = total_sq + mx.sum(g * g)
                clip_coef = mx.minimum(gradient_clip / (mx.sqrt(total_sq) + 1e-6), 1.0)
            else:
                clip_coef = mx.array(1.0, dtype=mx.float32)

            next_step = opt_state["step"] + 1.0
            bias_corr1 = 1.0 - mx.power(beta1, next_step)
            bias_corr2_sqrt = mx.sqrt(1.0 - mx.power(beta2, next_step))
            m_prev = opt_state["m"]
            v_prev = opt_state["v"]

            new_params: dict[str, Any] = {}
            new_m: dict[str, Any] = {}
            new_v: dict[str, Any] = {}
            for k in param_keys:
                g = grads[k] * clip_coef if gradient_clip > 0.0 else grads[k]
                m_k = beta1 * m_prev[k] + (1.0 - beta1) * g
                v_k = beta2 * v_prev[k] + (1.0 - beta2) * (g * g)
                step_size = (lr * lr_scales[k]) / bias_corr1
                denom = (mx.sqrt(v_k) / bias_corr2_sqrt) + eps
                new_params[k] = params[k] - step_size * (m_k / denom)
                new_m[k] = m_k
                new_v[k] = v_k

            new_opt_state = {"step": next_step, "m": new_m, "v": new_v}
            return new_params, new_opt_state, nll, kl, obj

        compiled = mx.compile(_step)
        self._compiled_train_steps[cache_key] = compiled
        return compiled

    def _param_key_order(self) -> tuple[str, ...]:
        keys: list[str] = []
        for prefix in self._layer_keys:
            keys.extend(
                (
                    f"{prefix}_w_mu",
                    f"{prefix}_w_rho",
                    f"{prefix}_b_mu",
                    f"{prefix}_b_rho",
                )
            )
        return tuple(keys)

    def _prior_tuple_and_means(self) -> tuple[tuple[Any, ...], tuple[Any | None, ...]]:
        pr_list: list[Any] = []
        pm_list: list[Any | None] = []
        for prefix in self._layer_keys:
            pr_list.extend(
                (
                    self.priors[f"{prefix}_inv_w"],
                    self.priors[f"{prefix}_log_w"],
                    self.priors[f"{prefix}_inv_b"],
                    self.priors[f"{prefix}_log_b"],
                )
            )
            pm_list.append(self.priors.get(f"{prefix}_w_prior_mean"))
        return tuple(pr_list), tuple(pm_list)

    def _get_compiled_tuple_train_step(
        self,
        *,
        loss_mode: str,
        student_t_df: float,
        gradient_clip: float,
        compute_kl: bool,
        has_prior_means: bool,
        device_key: str,
    ) -> Any:
        cache_key = (
            loss_mode,
            float(student_t_df),
            float(gradient_clip),
            compute_kl,
            has_prior_means,
            device_key,
        )
        fn = self._compiled_tuple_train_steps.get(cache_key)
        if fn is not None:
            return fn

        mx = self.mx
        cfg = self.config
        num_layers = self.num_bnn_layers
        utri_i = self.utri_idx_i
        utri_j = self.utri_idx_j
        z11 = self._z11_nodes
        w11 = self._w11_nodes
        z7 = self._z7_nodes
        w7 = self._w7_nodes
        param_keys = self._param_key_order()
        n_params = len(param_keys)
        lr_scales = tuple(_layer_lr_scale(k) for k in param_keys)
        beta1 = 0.9
        beta2 = 0.999
        eps = 1e-8
        empty_pm = tuple(None for _ in self._layer_keys)

        def _step_core(
            param_tup: tuple[Any, ...],
            prior_tup: tuple[Any, ...],
            prior_mean_tup: tuple[Any | None, ...],
            m_tup: tuple[Any, ...],
            v_tup: tuple[Any, ...],
            b1_pow: Any,
            b2_pow: Any,
            lr: Any,
            beta_over_eff: Any,
            flat_bounded: Any,
            flat_bounded_sq: Any,
            summary_x: Any | None,
            summary_x_sq: Any | None,
            vov_x: Any | None,
            vov_x_sq: Any | None,
            target: Any,
        ) -> tuple[
            tuple[Any, ...],
            tuple[Any, ...],
            tuple[Any, ...],
            Any,
            Any,
            Any,
            Any,
            Any,
        ]:
            def _loss_inner(p_tup: tuple[Any, ...]) -> tuple[Any, tuple[Any, Any]]:
                mean, ale, epi, kl = _forward_precomputed_train_seq(
                    mx,
                    p_tup,
                    prior_tup,
                    prior_mean_tup,
                    flat_bounded,
                    flat_bounded_sq,
                    summary_x,
                    summary_x_sq,
                    vov_x,
                    vov_x_sq,
                    num_bnn_layers=num_layers,
                    use_summary_skip=cfg.use_summary_skip,
                    std_floor=cfg.std_floor,
                    variance_floor=cfg.variance_floor,
                    stein_alpha=cfg.stein_alpha,
                    utri_idx_i=utri_i,
                    utri_idx_j=utri_j,
                    z11_nodes=z11,
                    w11_nodes=w11,
                    compute_kl=compute_kl,
                )
                nll = _elbo_loss_mx(
                    mx,
                    mean,
                    ale,
                    epi,
                    target,
                    loss_mode=loss_mode,
                    student_t_df=student_t_df,
                    z7=z7,
                    w7=w7,
                )
                obj = nll + beta_over_eff * kl if compute_kl else nll
                return obj, (nll, kl)

            (obj, (nll, kl)), grads = mx.value_and_grad(_loss_inner)(param_tup)
            if gradient_clip > 0.0:
                total_sq = mx.array(0.0, dtype=mx.float32)
                for g in grads:
                    total_sq = total_sq + mx.sum(g * g)
                clip_coef = mx.minimum(gradient_clip / (mx.sqrt(total_sq) + 1e-6), 1.0)
            else:
                clip_coef = None

            next_b1_pow = b1_pow * beta1
            next_b2_pow = b2_pow * beta2
            bias_corr1 = 1.0 - next_b1_pow
            bias_corr2_sqrt = mx.sqrt(1.0 - next_b2_pow)

            new_p: list[Any] = []
            new_m: list[Any] = []
            new_v: list[Any] = []
            for idx in range(n_params):
                g = grads[idx] * clip_coef if clip_coef is not None else grads[idx]
                m_k = beta1 * m_tup[idx] + (1.0 - beta1) * g
                v_k = beta2 * v_tup[idx] + (1.0 - beta2) * (g * g)
                step_size = (lr * lr_scales[idx]) / bias_corr1
                denom = (mx.sqrt(v_k) / bias_corr2_sqrt) + eps
                new_p.append(param_tup[idx] - step_size * (m_k / denom))
                new_m.append(m_k)
                new_v.append(v_k)

            return (
                tuple(new_p),
                tuple(new_m),
                tuple(new_v),
                next_b1_pow,
                next_b2_pow,
                nll,
                kl,
                obj,
            )

        if has_prior_means:
            compiled = mx.compile(_step_core)
        else:

            def _step_no_pm(
                param_tup: tuple[Any, ...],
                prior_tup: tuple[Any, ...],
                m_tup: tuple[Any, ...],
                v_tup: tuple[Any, ...],
                b1_pow: Any,
                b2_pow: Any,
                lr: Any,
                beta_over_eff: Any,
                flat_bounded: Any,
                flat_bounded_sq: Any,
                summary_x: Any | None,
                summary_x_sq: Any | None,
                vov_x: Any | None,
                vov_x_sq: Any | None,
                target: Any,
            ) -> tuple[
                tuple[Any, ...],
                tuple[Any, ...],
                tuple[Any, ...],
                Any,
                Any,
                Any,
                Any,
                Any,
            ]:
                return _step_core(
                    param_tup,
                    prior_tup,
                    empty_pm,
                    m_tup,
                    v_tup,
                    b1_pow,
                    b2_pow,
                    lr,
                    beta_over_eff,
                    flat_bounded,
                    flat_bounded_sq,
                    summary_x,
                    summary_x_sq,
                    vov_x,
                    vov_x_sq,
                    target,
                )

            compiled = mx.compile(_step_no_pm)
        self._compiled_tuple_train_steps[cache_key] = compiled
        return compiled


def _train_ranges(count: int, size: int) -> Iterable[tuple[int, int]]:
    """Mini-batch ranges merging any tiny trailing remainder (< size // 2)."""
    if count <= size or size <= 1:
        yield 0, count
        return
    min_tail = size // 2
    start = 0
    while start < count:
        end = min(count, start + size)
        if 0 < count - end < min_tail:
            yield start, count
            return
        yield start, end
        start = end


def _predictive_nll_np(
    mean: np.ndarray, total_var: np.ndarray, target: np.ndarray
) -> float:
    m = mean.astype(np.float64, copy=False)
    v = np.maximum(total_var.astype(np.float64, copy=False), np.finfo(np.float64).tiny)
    t = target.astype(np.float64, copy=False)
    diff = t - m
    return float(0.5 * np.mean(_LOG_TWO_PI + np.log(v) + (diff * diff) / v))


def _predictive_student_t_nll_np(
    mean: np.ndarray, total_var: np.ndarray, target: np.ndarray, df: float
) -> float:
    v = np.maximum(total_var.astype(np.float64, copy=False), np.finfo(np.float64).tiny)
    scale_sq = ((df - 2.0) / df) * v
    diff = target.astype(np.float64, copy=False) - mean.astype(np.float64, copy=False)
    log_norm = (
        math.lgamma(0.5 * (df + 1.0))
        - math.lgamma(0.5 * df)
        - 0.5 * math.log(math.pi * df)
    )
    return float(
        np.mean(
            -log_norm
            + 0.5 * np.log(scale_sq)
            + 0.5 * (df + 1.0) * np.log1p((diff * diff) / (df * scale_sq))
        )
    )


def _predictive_crps_np(
    mean: np.ndarray, total_var: np.ndarray, target: np.ndarray
) -> float:
    from scipy.special import erf  # type: ignore[import-untyped]

    m = mean.astype(np.float64, copy=False)
    s = np.sqrt(
        np.maximum(total_var.astype(np.float64, copy=False), np.finfo(np.float64).tiny)
    )
    t = target.astype(np.float64, copy=False)
    z = (t - m) / s
    pdf = np.exp(-0.5 * z * z) * _INV_SQRT_2PI
    cdf = 0.5 * (1.0 + erf(z * _INV_SQRT_2))
    return float(np.mean(s * (z * (2.0 * cdf - 1.0) + 2.0 * pdf - _INV_SQRT_PI)))


def _eval_split_metrics(
    mean: np.ndarray,
    ale_var: np.ndarray,
    epi_var: np.ndarray,
    tot_var: np.ndarray,
    target: np.ndarray,
) -> dict[str, float]:
    nll = _predictive_nll_np(mean, tot_var, target)
    m64 = mean.astype(np.float64, copy=False)
    t64 = target.astype(np.float64, copy=False)
    corr = 0.0
    if np.std(m64) > 1e-12 and np.std(t64) > 1e-12:
        corr = float(np.nan_to_num(np.corrcoef(m64, t64)[0, 1]))
    rmse = float(np.sqrt(np.mean((t64 - m64) ** 2)))
    return {
        "nll_normalized": nll,
        "correlation": corr,
        "rmse_normalized": rmse,
        "mean_aleatoric_var": float(np.mean(ale_var)),
        "mean_epistemic_var": float(np.mean(epi_var)),
    }


def _score_selection_mx(
    model: MlxBNN,
    pre_sel: MlxPrecomputedInputs,
    dev_sel_target: Any,
    eval_batch_size: int,
    *,
    loss_mode: str,
    student_t_df: float,
    device: str,
) -> tuple[float, float]:
    """Compute validation NLL and loss-matched selection score via compiled MLX graph."""
    mx = model.mx
    total = int(pre_sel.flat_bounded.shape[0])
    stream = _resolve_stream(mx, device, batch_size=total)
    device_key = "cpu" if stream == mx.cpu else "gpu"
    cache_tup = model._get_eval_cache_tuple()
    eval_fn = model._get_compiled_eval_selection(
        loss_mode=loss_mode, student_t_df=student_t_df, device_key=device_key
    )
    nll_sum = mx.array(0.0, dtype=mx.float32)
    sel_sum = mx.array(0.0, dtype=mx.float32)
    with mx.stream(stream):
        for start in range(0, total, eval_batch_size):
            end = min(total, start + eval_batch_size)
            bp = pre_sel.slice_batch(start, end)
            b_nll, b_sel = eval_fn(
                cache_tup,
                bp.flat_bounded,
                bp.flat_bounded_sq,
                bp.summary_x,
                bp.summary_x_sq,
                bp.vov_x,
                bp.vov_x_sq,
                dev_sel_target[start:end],
            )
            nll_sum = nll_sum + b_nll
            sel_sum = sel_sum + b_sel
    mx.eval(nll_sum, sel_sum)
    inv_total = 1.0 / float(total)
    return float(nll_sum.item()) * inv_total, float(sel_sum.item()) * inv_total


def train_mlx(
    *,
    train_win: np.ndarray,
    train_static: np.ndarray | None,
    train_target: np.ndarray,
    val_win: np.ndarray,
    val_static: np.ndarray | None,
    val_target: np.ndarray,
    test_win: np.ndarray,
    test_static: np.ndarray | None,
    test_target: np.ndarray,
    config: MlxModelConfig,
    horizon: int,
    train_stride: int = 0,
    batch_size: int = 256,
    epochs: int = 50,
    patience: int = 20,
    min_epochs: int = 5,
    learning_rate: float = 1e-3,
    gradient_clip: float = 10.0,
    kl_weight: float = 0.5,
    kl_warmup_epochs: int = 5,
    eb_enabled: bool = True,
    loss_mode: str = "elbo_gaussian",
    student_t_df: float = 4.5,
    effective_sample_size: float = 0.0,
    selection_val_tail_fraction: float = 1.0,
    seed: int = 0,
    device: str = "auto",
    eval_every_batches: int = 32,
) -> MlxTrainingResult:
    """End-to-end compiled MLX training + validation selection + test evaluation."""
    mx = _require_mlx()
    stream = _resolve_stream(mx, device)
    device_key = "cpu" if stream == mx.cpu else "gpu"

    started = time.perf_counter()
    model = MlxBNN(config, seed=seed)
    model.fit_summary_whitening(train_win, train_static)

    pre_train = model.precompute_inputs(train_win, train_static, device=device)
    val_count = len(val_target)
    tail_count = (
        math.ceil(selection_val_tail_fraction * val_count)
        if selection_val_tail_fraction < 1.0
        else val_count
    )
    sel_start = val_count - tail_count
    sel_win = val_win[sel_start:]
    sel_static = None if val_static is None else val_static[sel_start:]
    sel_target_np = np.asarray(val_target[sel_start:], dtype=np.float32).reshape(-1)
    pre_sel = model.precompute_inputs(sel_win, sel_static, device=device)

    with mx.stream(stream):
        dev_train_target = mx.array(
            np.asarray(train_target, dtype=np.float32).reshape(-1), dtype=mx.float32
        )
        dev_sel_target = mx.array(sel_target_np, dtype=mx.float32)
    mx.eval(dev_train_target, dev_sel_target)

    param_keys = model._param_key_order()
    p_tup = tuple(model.params[k] for k in param_keys)
    m_tup = tuple(mx.zeros_like(v) for v in p_tup)
    v_tup = tuple(mx.zeros_like(v) for v in p_tup)
    b1_pow = mx.array(1.0, dtype=mx.float32)
    b2_pow = mx.array(1.0, dtype=mx.float32)
    mx.eval(*p_tup, *m_tup, *v_tup, b1_pow, b2_pow)

    total_examples = len(train_target)
    resolved_stride = train_stride or horizon
    stride_ratio = min(1.0, resolved_stride / float(horizon))
    eff_examples = (
        float(effective_sample_size)
        if effective_sample_size > 0.0
        else max(1.0, total_examples * stride_ratio)
    )

    best_params: dict[str, Any] | None = None
    best_priors: dict[str, Any] | None = None
    best_metric = float("inf")
    best_epoch = 0
    stale = 0
    history: list[dict[str, float]] = []

    train_elapsed = 0.0
    eval_elapsed = 0.0
    epochs_ran = 0
    batch_ranges = list(_train_ranges(total_examples, batch_size))
    eval_batch_size = max(batch_size, 4096)

    for epoch in range(1, epochs + 1):
        epochs_ran = epoch
        t_ep0 = time.perf_counter()
        if epochs <= 1:
            epoch_lr = learning_rate
        else:
            prog = min(max(epoch - 1, 0), epochs - 1) / float(epochs - 1)
            min_lr = 0.05 * learning_rate
            epoch_lr = min_lr + 0.5 * (learning_rate - min_lr) * (
                1.0 + math.cos(math.pi * prog)
            )
        beta = (
            kl_weight * min(1.0, epoch / kl_warmup_epochs)
            if kl_warmup_epochs > 0
            else kl_weight
        )
        compute_kl = beta != 0.0
        prior_tup, prior_mean_tup = model._prior_tuple_and_means()
        has_prior_means = any(pm is not None for pm in prior_mean_tup)
        step_fn = model._get_compiled_tuple_train_step(
            loss_mode=loss_mode,
            student_t_df=student_t_df,
            gradient_clip=gradient_clip,
            compute_kl=compute_kl,
            has_prior_means=has_prior_means,
            device_key=device_key,
        )

        with mx.stream(stream):
            if total_examples > batch_size:
                perm_mx = mx.random.permutation(
                    total_examples,
                    key=mx.random.key(seed + _SHUFFLE_EPOCH_STRIDE * epoch),
                )
                epoch_pre = pre_train.gather(perm_mx)
                epoch_tgt = dev_train_target[perm_mx]
            else:
                epoch_pre = pre_train
                epoch_tgt = dev_train_target

            lr_arr = mx.array(epoch_lr, dtype=mx.float32)
            beta_eff_arr = mx.array(beta / eff_examples, dtype=mx.float32)

            nll_accum = mx.array(0.0, dtype=mx.float32)
            kl_accum = mx.array(0.0, dtype=mx.float32)

            for b_idx, (start, end) in enumerate(batch_ranges):
                weight = (end - start) / float(total_examples)
                batch_pre = epoch_pre.slice_batch(start, end)
                batch_tgt = epoch_tgt[start:end]
                if has_prior_means:
                    p_tup, m_tup, v_tup, b1_pow, b2_pow, b_nll, b_kl, _ = step_fn(
                        p_tup,
                        prior_tup,
                        prior_mean_tup,
                        m_tup,
                        v_tup,
                        b1_pow,
                        b2_pow,
                        lr_arr,
                        beta_eff_arr,
                        batch_pre.flat_bounded,
                        batch_pre.flat_bounded_sq,
                        batch_pre.summary_x,
                        batch_pre.summary_x_sq,
                        batch_pre.vov_x,
                        batch_pre.vov_x_sq,
                        batch_tgt,
                    )
                else:
                    p_tup, m_tup, v_tup, b1_pow, b2_pow, b_nll, b_kl, _ = step_fn(
                        p_tup,
                        prior_tup,
                        m_tup,
                        v_tup,
                        b1_pow,
                        b2_pow,
                        lr_arr,
                        beta_eff_arr,
                        batch_pre.flat_bounded,
                        batch_pre.flat_bounded_sq,
                        batch_pre.summary_x,
                        batch_pre.summary_x_sq,
                        batch_pre.vov_x,
                        batch_pre.vov_x_sq,
                        batch_tgt,
                    )
                nll_accum = nll_accum + b_nll * weight
                kl_accum = kl_accum + b_kl * weight
                if eval_every_batches > 0 and (b_idx + 1) % eval_every_batches == 0:
                    mx.eval(
                        nll_accum,
                        kl_accum,
                        b1_pow,
                        b2_pow,
                        *p_tup,
                        *m_tup,
                        *v_tup,
                    )

        mx.eval(
            nll_accum,
            kl_accum,
            b1_pow,
            b2_pow,
            *p_tup,
            *m_tup,
            *v_tup,
        )
        model.params = dict(zip(param_keys, p_tup))
        train_nll = float(nll_accum.item())
        kl_val = float(kl_accum.item())
        obj_val = (
            train_nll + (beta / eff_examples) * kl_val if compute_kl else train_nll
        )
        if not (
            math.isfinite(train_nll)
            and math.isfinite(kl_val)
            and math.isfinite(obj_val)
        ):
            raise FloatingPointError(f"non-finite objective at epoch {epoch}")

        if eb_enabled and epoch >= _EB_BURNIN_EPOCHS:
            model.eb_update(max(beta, 0.05))
        model.invalidate_eval_cache()
        train_elapsed += time.perf_counter() - t_ep0

        t_ev0 = time.perf_counter()
        sel_nll, sel_score = _score_selection_mx(
            model,
            pre_sel,
            dev_sel_target,
            eval_batch_size,
            loss_mode=loss_mode,
            student_t_df=student_t_df,
            device=device,
        )
        if not math.isfinite(sel_score):
            raise FloatingPointError(f"non-finite selection score at epoch {epoch}")
        eval_elapsed += time.perf_counter() - t_ev0

        history.append(
            {
                "epoch": float(epoch),
                "train_nll": train_nll,
                "objective": obj_val,
                "kl": kl_val,
                "kl_weight": float(beta),
                "validation_nll": sel_nll,
                "selection_metric": sel_score,
                "learning_rate": float(epoch_lr),
            }
        )
        if epoch >= min_epochs:
            if sel_score < best_metric:
                best_metric = sel_score
                best_epoch = epoch
                stale = 0
                best_params = model.clone_params()
                best_priors = {k: mx.array(v) for k, v in model.priors.items()}
            else:
                stale += 1
        if epoch >= min_epochs and stale >= patience:
            break

    if best_params is not None:
        model.restore_params(best_params)
    if best_priors is not None:
        model.priors = {k: mx.array(v) for k, v in best_priors.items()}
        mx.eval(*model.priors.values())
    if best_epoch == 0:
        best_epoch = epochs_ran

    t_fin0 = time.perf_counter()
    pre_val = (
        pre_sel
        if selection_val_tail_fraction >= 1.0
        else model.precompute_inputs(val_win, val_static, device=device)
    )
    pre_test = model.precompute_inputs(test_win, test_static, device=device)
    val_preds = model.predict_split(pre_val, eval_batch_size, device=device)
    test_preds = model.predict_split(pre_test, eval_batch_size, device=device)
    val_metrics = _eval_split_metrics(
        *val_preds, np.asarray(val_target, dtype=np.float32).reshape(-1)
    )
    test_metrics = _eval_split_metrics(
        *test_preds, np.asarray(test_target, dtype=np.float32).reshape(-1)
    )
    eval_elapsed += time.perf_counter() - t_fin0

    return MlxTrainingResult(
        model=model,
        best_epoch=best_epoch,
        best_val_score=best_metric
        if math.isfinite(best_metric)
        else val_metrics["nll_normalized"],
        duration_seconds=time.perf_counter() - started,
        train_seconds=train_elapsed,
        eval_seconds=eval_elapsed,
        epochs_ran=epochs_ran,
        history=tuple(history),
        validation_metrics=val_metrics,
        test_metrics=test_metrics,
        validation_predictions=val_preds,
        test_predictions=test_preds,
    )


__all__ = [
    "LOG_VARIANCE_MAX",
    "LOG_VARIANCE_MIN",
    "LOG_VARIANCE_RANGE",
    "MlxBNN",
    "MlxModelConfig",
    "MlxModelOutput",
    "MlxPrecomputedInputs",
    "MlxTrainingResult",
    "elbo_gaussian_crps",
    "elbo_gaussian_nll",
    "elbo_student_t_nll",
    "is_mlx_available",
    "train_mlx",
]
