"""Metal kernels, analytical PFP primitives, losses, and Muon/NGVI math for MLX."""

from __future__ import annotations

import math
from collections.abc import Sequence
from functools import lru_cache
from typing import Any

import numpy as np

LOG_VARIANCE_MIN = -6.0
LOG_VARIANCE_MAX = 4.0
LOG_VARIANCE_RANGE = LOG_VARIANCE_MAX - LOG_VARIANCE_MIN
_INPUT_SOFT_CLIP = 10.0

_INV_SQRT_2 = 1.0 / math.sqrt(2.0)
_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)
_INV_SQRT_PI = 1.0 / math.sqrt(math.pi)
_LOG_TWO_PI = math.log(2.0 * math.pi)
_F32_TINY = float(np.finfo(np.float32).tiny)

_NS5_A = 3.4445
_NS5_B = -4.7750
_NS5_C = 2.0315
_NGVI_MIN_PRIOR_STD_RATIO = 0.05

_LOSS_MODES: tuple[str, ...] = (
    "elbo_gaussian",
    "predictive_gaussian",
    "hybrid_predictive_crps",
)
_OPTIMIZERS: tuple[str, ...] = ("adamw", "muon_ngvi")

# Exact 20-node Gauss-Hermite rule transformed to Z ~ N(0, 1).
_GH20_X, _GH20_W = np.polynomial.hermite.hermgauss(20)
_GH20_Z_NP = (_GH20_X * math.sqrt(2.0)).astype(np.float32)
_GH20_PROB_NP = (_GH20_W / math.sqrt(math.pi)).astype(np.float32)

# Backward-compatible aliases for callers importing GH11 node names.
_GH11_X, _GH11_W = _GH20_X, _GH20_W
_GH11_Z_NP = _GH20_Z_NP
_GH11_PROB_NP = _GH20_PROB_NP


_METAL_MATH_HEADER = """
inline float bnn_log1p(float x) {
    if (metal::abs(x) < 1.0e-4f) {
        return x * (1.0f - x * (0.5f - x * (1.0f / 3.0f - 0.25f * x)));
    }
    float u = 1.0f + x;
    return (u == 1.0f) ? x : metal::log(u) * (x / (u - 1.0f));
}

inline float bnn_expm1(float x) {
    if (metal::abs(x) < 1.0e-2f) {
        return x * (
            1.0f + x * (
                0.5f + x * (
                    1.0f / 6.0f + x * (1.0f / 24.0f + x * (1.0f / 120.0f + x / 720.0f))
                )
            )
        );
    }
    return metal::exp(x) - 1.0f;
}

inline float bnn_neg_expm1_neg(float x) {
    return -bnn_expm1(-x);
}
"""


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
        # Tiny batches are launch-latency bound on Metal; CPU/AMX wins for B <= 4.
        if batch_size is not None and batch_size <= 4:
            return mx.cpu
        return mx.gpu if mx.metal.is_available() else mx.cpu
    raise ValueError(f"unsupported MLX device selector: {device!r}")


def _f32_lit(val: float) -> str:
    return f"{float(val):.9e}f"


def _can_use_metal(mx: Any, use_metal: bool) -> bool:
    return bool(use_metal and mx.metal.is_available())


@lru_cache(maxsize=32)
def _get_npn1d_metal_fn(r: float, q: float, tau: float, alpha: float) -> Any:
    mx = _require_mlx()
    r_s = _f32_lit(r)
    q_s = _f32_lit(q)
    qq_s = _f32_lit(q * q)
    tau_s = _f32_lit(tau)
    alpha_s = _f32_lit(alpha)
    aa_s = _f32_lit(alpha * alpha)
    a2_s = _f32_lit(2.0 * alpha)

    fwd_k = mx.fast.metal_kernel(
        name="bnn_npn1d_fwd",
        input_names=["mean", "var"],
        output_names=["out_mean", "out_var"],
        header=_METAL_MATH_HEADER,
        source=f"""
        uint i = thread_position_in_grid.x;
        float m = mean[i];
        float vv = var[i];
        float sm = metal::clamp(m, -1.0e10f, 1.0e10f);
        float v = vv > 0.0f ? vv : 0.0f;
        float tau_v = {tau_s} * v;
        float m_sq = sm * sm;
        float tau_m_sq = {tau_s} * m_sq;
        float d = 1.0f + tau_v;
        float inv_d = 1.0f / d;
        float denom_two = 1.0f + 2.0f * tau_v;
        float inv_two = 1.0f / denom_two;
        float e_1d = metal::sqrt(inv_d) * metal::exp(-0.5f * tau_m_sq * inv_d);
        float expected_exp = {q_s} * e_1d;
        float om = {r_s} - expected_exp;
        float log_ratio = 0.5f * bnn_log1p(tau_v * tau_v * inv_two)
                        + tau_m_sq * inv_d * tau_v * inv_two;
        float ov = {qq_s} * metal::rsqrt(denom_two) * metal::exp(-tau_m_sq * inv_two)
                 * bnn_neg_expm1_neg(log_ratio);
        if (ov < 0.0f) ov = 0.0f;
        if ({alpha_s} != 0.0f) {{
            float e_vp = {tau_s} * sm * inv_d * expected_exp;
            om += {alpha_s} * sm;
            ov += {aa_s} * v + {a2_s} * v * e_vp;
            if (ov < 0.0f) ov = 0.0f;
        }}
        out_mean[i] = om;
        out_var[i] = ov;
        """,
    )
    bwd_k = mx.fast.metal_kernel(
        name="bnn_npn1d_bwd",
        input_names=["mean", "var", "cot_m", "cot_v"],
        output_names=["d_mean", "d_var"],
        header=_METAL_MATH_HEADER,
        source=f"""
        uint i = thread_position_in_grid.x;
        float m = mean[i];
        float vv = var[i];
        float gm = cot_m[i];
        float gv = cot_v[i];
        float sm = metal::clamp(m, -1.0e10f, 1.0e10f);
        bool m_in = (m >= -1.0e10f && m <= 1.0e10f);
        float v = vv > 0.0f ? vv : 0.0f;
        bool v_pos = (vv > 0.0f);
        float tau_v = {tau_s} * v;
        float m_sq = sm * sm;
        float tau_m_sq = {tau_s} * m_sq;
        float d = 1.0f + tau_v;
        float inv_d = 1.0f / d;
        float denom_two = 1.0f + 2.0f * tau_v;
        float inv_two = 1.0f / denom_two;
        float e1 = {q_s} * metal::sqrt(inv_d) * metal::exp(-0.5f * tau_m_sq * inv_d);
        float e2 = {qq_s} * metal::rsqrt(denom_two) * metal::exp(-tau_m_sq * inv_two);
        float log_ratio = 0.5f * bnn_log1p(tau_v * tau_v * inv_two)
                        + tau_m_sq * inv_d * tau_v * inv_two;
        float p_ratio = bnn_neg_expm1_neg(log_ratio);
        float ov_base = e2 * p_ratio;

        float de1_dm = -{tau_s} * sm * inv_d * e1;
        float de1_dv = 0.5f * {tau_s} * inv_d * (tau_m_sq * inv_d - 1.0f) * e1;
        float de2_dm = -2.0f * {tau_s} * sm * inv_two * e2;
        float de2_dv = {tau_s} * inv_two * (2.0f * tau_m_sq * inv_two - 1.0f) * e2;

        float dom_dm = -de1_dm + {alpha_s};
        float dom_dv = -de1_dv;
        float e_vp = {tau_s} * sm * inv_d * e1;
        float ov_raw = (ov_base > 0.0f ? ov_base : 0.0f) + {aa_s} * v + {a2_s} * v * e_vp;
        float ov_gate = (ov_raw > 0.0f) ? 1.0f : 0.0f;
        float base_gate = (ov_base > 0.0f) ? 1.0f : 0.0f;

        float inv_d_two = inv_d * inv_two;
        float dlog_dm = 2.0f * ({tau_s} * {tau_s}) * sm * v * inv_d_two;
        float dlog_dv = ({tau_s} * {tau_s}) * (
            v * inv_d_two
            + m_sq * inv_d_two * (inv_d_two - 2.0f * (tau_v * inv_d) * (tau_v * inv_two))
        );
        float e1_sq = e1 * e1;
        float dov_base_dm = base_gate * (de2_dm * p_ratio + e1_sq * dlog_dm);
        float dov_base_dv = base_gate * (de2_dv * p_ratio + e1_sq * dlog_dv);
        float devp_dm = {tau_s} * inv_d * (e1 + sm * de1_dm);
        float devp_dv = {tau_s} * sm * inv_d * (de1_dv - {tau_s} * inv_d * e1);
        float dov_dm = ov_gate * (dov_base_dm + {a2_s} * v * devp_dm);
        float dov_dv = ov_gate * (dov_base_dv + {aa_s} + {a2_s} * (e_vp + v * devp_dv));

        d_mean[i] = m_in ? (gm * dom_dm + gv * dov_dm) : 0.0f;
        d_var[i] = v_pos ? (gm * dom_dv + gv * dov_dv) : 0.0f;
        """,
    )

    @mx.custom_function
    def _npn1d(mean: Any, var: Any) -> tuple[Any, Any]:
        n = int(mean.size)
        om, ov = fwd_k(
            inputs=[mean, var],
            template=[],
            grid=(n, 1, 1),
            threadgroup=(min(256, n), 1, 1),
            output_shapes=[mean.shape, mean.shape],
            output_dtypes=[mx.float32, mx.float32],
        )
        return om, ov

    @_npn1d.vjp
    def _npn1d_vjp(primals: Any, cotangents: Any, outputs: Any) -> tuple[Any, Any]:
        mean, var = primals
        gm, gv = cotangents
        n = int(mean.size)
        dm, dv = bwd_k(
            inputs=[mean, var, gm, gv],
            template=[],
            grid=(n, 1, 1),
            threadgroup=(min(256, n), 1, 1),
            output_shapes=[mean.shape, mean.shape],
            output_dtypes=[mx.float32, mx.float32],
        )
        return dm, dv

    return _npn1d


@lru_cache(maxsize=32)
def _get_p_utri_metal_fn(d_dim: int) -> Any:
    mx = _require_mlx()
    p_dim = (d_dim * (d_dim - 1)) // 2
    fwd_k = mx.fast.metal_kernel(
        name=f"bnn_p_utri_fwd_{d_dim}",
        input_names=["w", "ui", "uj"],
        output_names=["out"],
        source="""
        uint tid = thread_position_in_grid.x;
        uint H = w_shape[1];
        uint p = tid / H;
        uint k = tid - p * H;
        uint i = (uint)ui[p];
        uint j = (uint)uj[p];
        out[tid] = w[i * H + k] * w[j * H + k];
        """,
    )
    bwd_k = mx.fast.metal_kernel(
        name=f"bnn_p_utri_bwd_{d_dim}",
        input_names=["w", "cot"],
        output_names=["dw"],
        source=f"""
        uint tid = thread_position_in_grid.x;
        uint H = w_shape[1];
        uint i = tid / H;
        uint k = tid - i * H;
        float acc = 0.0f;
        for (uint j = 0; j < {d_dim}u; ++j) {{
            if (j == i) continue;
            uint a = i < j ? i : j;
            uint b = i < j ? j : i;
            uint p = a * {d_dim}u - ((a * (a + 1u)) >> 1) + (b - a - 1u);
            acc += cot[p * H + k] * w[j * H + k];
        }}
        dw[tid] = acc;
        """,
    )

    @mx.custom_function
    def _p_utri(w_in: Any, ui_in: Any, uj_in: Any) -> Any:
        h_dim = int(w_in.shape[1])
        n = p_dim * h_dim
        return fwd_k(
            inputs=[w_in, ui_in, uj_in],
            template=[],
            grid=(n, 1, 1),
            threadgroup=(min(256, n), 1, 1),
            output_shapes=[(p_dim, h_dim)],
            output_dtypes=[mx.float32],
        )[0]

    @_p_utri.vjp
    def _p_utri_vjp(primals: Any, cotangents: Any, outputs: Any) -> tuple[Any, None, None]:
        w_in = primals[0]
        cot = cotangents[0] if isinstance(cotangents, (list, tuple)) else cotangents
        h_dim = int(w_in.shape[1])
        n = d_dim * h_dim
        dw = bwd_k(
            inputs=[w_in, cot],
            template=[],
            grid=(n, 1, 1),
            threadgroup=(min(256, n), 1, 1),
            output_shapes=[(d_dim, h_dim)],
            output_dtypes=[mx.float32],
        )[0]
        return dw, None, None

    return _p_utri


@lru_cache(maxsize=32)
def _get_npn_offdiag_metal_fn(d_dim: int, r: float, q: float, tau: float, alpha: float) -> Any:
    mx = _require_mlx()
    p_dim = (d_dim * (d_dim - 1)) // 2
    r_s = _f32_lit(r)
    q_s = _f32_lit(q)
    qq_s = _f32_lit(q * q)
    tau_s = _f32_lit(tau)
    alpha_s = _f32_lit(alpha)
    aa_s = _f32_lit(alpha * alpha)
    a2_s = _f32_lit(2.0 * alpha)
    tg_fwd = 128 if p_dim >= 128 else 32
    tg_bwd = ((d_dim + 31) // 32) * 32

    fwd_k = mx.fast.metal_kernel(
        name=f"bnn_npn_offdiag_fwd_{d_dim}",
        input_names=["mean", "var", "cov_z", "ui", "uj"],
        output_names=["out_mean", "out_var", "cov_out"],
        header=_METAL_MATH_HEADER,
        source=f"""
        uint b = threadgroup_position_in_grid.x;
        uint tid = thread_position_in_threadgroup.x;
        threadgroup float sh_sm[{d_dim}];
        threadgroup float sh_v[{d_dim}];
        threadgroup float sh_msqd[{d_dim}];
        threadgroup float sh_e1d[{d_dim}];
        threadgroup float sh_evp[{d_dim}];

        uint row_off = b * {d_dim}u;
        for (uint i = tid; i < {d_dim}u; i += {tg_fwd}u) {{
            float m = mean[row_off + i];
            float vv = var[row_off + i];
            float sm = metal::clamp(m, -1.0e10f, 1.0e10f);
            float v = vv > 0.0f ? vv : 0.0f;
            float tau_v = {tau_s} * v;
            float m_sq = sm * sm;
            float tau_m_sq = {tau_s} * m_sq;
            float d = 1.0f + tau_v;
            float inv_d = 1.0f / d;
            float denom_two = 1.0f + 2.0f * tau_v;
            float inv_two = 1.0f / denom_two;
            float msq_d = m_sq * inv_d;
            float e_1d = metal::sqrt(inv_d) * metal::exp(-0.5f * {tau_s} * msq_d);
            float expected_exp = {q_s} * e_1d;
            float om = {r_s} - expected_exp;
            float log_ratio = 0.5f * bnn_log1p(tau_v * tau_v * inv_two)
                            + tau_m_sq * inv_d * tau_v * inv_two;
            float ov = {qq_s} * metal::rsqrt(denom_two) * metal::exp(-tau_m_sq * inv_two)
                     * bnn_neg_expm1_neg(log_ratio);
            if (ov < 0.0f) ov = 0.0f;
            float e_vp = 0.0f;
            if ({alpha_s} != 0.0f) {{
                e_vp = {tau_s} * sm * inv_d * expected_exp;
                om += {alpha_s} * sm;
                ov += {aa_s} * v + {a2_s} * v * e_vp;
                if (ov < 0.0f) ov = 0.0f;
            }}
            out_mean[row_off + i] = om;
            out_var[row_off + i] = ov;
            sh_sm[i] = sm;
            sh_v[i] = v;
            sh_msqd[i] = msq_d;
            sh_e1d[i] = e_1d;
            sh_evp[i] = e_vp;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint p_off = b * {p_dim}u;
        for (uint p = tid; p < {p_dim}u; p += {tg_fwd}u) {{
            uint i = (uint)ui[p];
            uint j = (uint)uj[p];
            float v_i = sh_v[i];
            float v_j = sh_v[j];
            float max_c_sq = v_i * v_j;
            float cz = cov_z[p_off + p];
            float c_sq = metal::min(cz * cz, max_c_sq);
            float tau_c = {tau_s} * cz;
            float tau_c_sq = ({tau_s} * {tau_s}) * c_sq;
            float v_prod_minus_csq = (max_c_sq == c_sq) ? 0.0f : metal::max(max_c_sq - c_sq, 0.0f);
            float det = metal::max(
                1.0f + {tau_s} * (v_i + v_j) + ({tau_s} * {tau_s}) * v_prod_minus_csq,
                1.0f
            );
            float delta = metal::min(
                0.5f * bnn_log1p(tau_c_sq / det)
                + (0.5f * {tau_s} / det)
                * (
                    2.0f * tau_c * (sh_sm[i] * sh_sm[j])
                    - tau_c_sq * (sh_msqd[i] + sh_msqd[j])
                ),
                40.0f
            );
            float cov = {qq_s} * (sh_e1d[i] * sh_e1d[j]) * bnn_expm1(delta);
            if ({alpha_s} != 0.0f) {{
                cov += {aa_s} * cz + {alpha_s} * cz * (sh_evp[i] + sh_evp[j]);
            }}
            cov_out[p_off + p] = cov;
        }}
        """,
    )
    bwd_k = mx.fast.metal_kernel(
        name=f"bnn_npn_offdiag_bwd_{d_dim}",
        input_names=["mean", "var", "cov_z", "cot_m", "cot_v", "cot_cov"],
        output_names=["d_mean", "d_var", "d_cov_z"],
        header=_METAL_MATH_HEADER,
        source=f"""
        uint b = threadgroup_position_in_grid.x;
        uint tid = thread_position_in_threadgroup.x;
        threadgroup float sh_sm[{d_dim}];
        threadgroup float sh_v[{d_dim}];
        threadgroup float sh_inv_d[{d_dim}];
        threadgroup float sh_msqd[{d_dim}];
        threadgroup float sh_e1d[{d_dim}];
        threadgroup float sh_evp[{d_dim}];

        uint row_off = b * {d_dim}u;
        float acc_dm = 0.0f;
        float acc_dv = 0.0f;
        bool m_in = false;
        bool v_pos = false;

        if (tid < {d_dim}u) {{
            float m = mean[row_off + tid];
            float vv = var[row_off + tid];
            float gm = cot_m[row_off + tid];
            float gv = cot_v[row_off + tid];
            float sm = metal::clamp(m, -1.0e10f, 1.0e10f);
            m_in = (m >= -1.0e10f && m <= 1.0e10f);
            float v = vv > 0.0f ? vv : 0.0f;
            v_pos = (vv > 0.0f);
            float tau_v = {tau_s} * v;
            float m_sq = sm * sm;
            float tau_m_sq = {tau_s} * m_sq;
            float d = 1.0f + tau_v;
            float inv_d = 1.0f / d;
            float denom_two = 1.0f + 2.0f * tau_v;
            float inv_two = 1.0f / denom_two;
            float msq_d = m_sq * inv_d;
            float e_1d = metal::sqrt(inv_d) * metal::exp(-0.5f * {tau_s} * msq_d);
            float e1 = {q_s} * e_1d;
            float e2 = {qq_s} * metal::rsqrt(denom_two) * metal::exp(-tau_m_sq * inv_two);
            float log_ratio = 0.5f * bnn_log1p(tau_v * tau_v * inv_two)
                            + tau_m_sq * inv_d * tau_v * inv_two;
            float p_ratio = bnn_neg_expm1_neg(log_ratio);
            float ov_base = e2 * p_ratio;

            float de1_dm = -{tau_s} * sm * inv_d * e1;
            float de1_dv = 0.5f * {tau_s} * inv_d * (tau_m_sq * inv_d - 1.0f) * e1;
            float de2_dm = -2.0f * {tau_s} * sm * inv_two * e2;
            float de2_dv = {tau_s} * inv_two * (2.0f * tau_m_sq * inv_two - 1.0f) * e2;

            float dom_dm = -de1_dm + {alpha_s};
            float dom_dv = -de1_dv;
            float e_vp = {tau_s} * sm * inv_d * e1;
            float ov_raw = (ov_base > 0.0f ? ov_base : 0.0f) + {aa_s} * v + {a2_s} * v * e_vp;
            float ov_gate = (ov_raw > 0.0f) ? 1.0f : 0.0f;
            float base_gate = (ov_base > 0.0f) ? 1.0f : 0.0f;

            float inv_d_two = inv_d * inv_two;
            float dlog_dm = 2.0f * ({tau_s} * {tau_s}) * sm * v * inv_d_two;
            float dlog_dv = ({tau_s} * {tau_s}) * (
                v * inv_d_two
                + m_sq * inv_d_two * (inv_d_two - 2.0f * (tau_v * inv_d) * (tau_v * inv_two))
            );
            float e1_sq = e1 * e1;
            float dov_base_dm = base_gate * (de2_dm * p_ratio + e1_sq * dlog_dm);
            float dov_base_dv = base_gate * (de2_dv * p_ratio + e1_sq * dlog_dv);
            float devp_dm = {tau_s} * inv_d * (e1 + sm * de1_dm);
            float devp_dv = {tau_s} * sm * inv_d * (de1_dv - {tau_s} * inv_d * e1);
            float dov_dm = ov_gate * (dov_base_dm + {a2_s} * v * devp_dm);
            float dov_dv = ov_gate * (dov_base_dv + {aa_s} + {a2_s} * (e_vp + v * devp_dv));

            acc_dm = gm * dom_dm + gv * dov_dm;
            acc_dv = gm * dom_dv + gv * dov_dv;

            sh_sm[tid] = sm;
            sh_v[tid] = v;
            sh_inv_d[tid] = inv_d;
            sh_msqd[tid] = msq_d;
            sh_e1d[tid] = e_1d;
            sh_evp[tid] = e_vp;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < {d_dim}u) {{
            uint i = tid;
            float sm_i = sh_sm[i];
            float v_i = sh_v[i];
            float inv_d_i = sh_inv_d[i];
            float msqd_i = sh_msqd[i];
            float e1d_i = sh_e1d[i];
            float evp_i = sh_evp[i];
            float de1d_i_dm = -{tau_s} * sm_i * inv_d_i * e1d_i;
            float de1d_i_dv = 0.5f * {tau_s} * inv_d_i * ({tau_s} * msqd_i - 1.0f) * e1d_i;
            float devp_i_dm = {q_s} * {tau_s} * inv_d_i * (e1d_i + sm_i * de1d_i_dm);
            float devp_i_dv = {q_s} * {tau_s} * sm_i * inv_d_i
                            * (de1d_i_dv - {tau_s} * inv_d_i * e1d_i);
            float dmsqd_i_dm = 2.0f * sm_i * inv_d_i;
            float dmsqd_i_dv = -msqd_i * {tau_s} * inv_d_i;

            uint p_off = b * {p_dim}u;
            for (uint j = 0; j < {d_dim}u; ++j) {{
                if (j == i) continue;
                uint a = i < j ? i : j;
                uint c_idx = i < j ? j : i;
                uint p = a * {d_dim}u - ((a * (a + 1u)) >> 1) + (c_idx - a - 1u);
                float gc = cot_cov[p_off + p];
                float cz = cov_z[p_off + p];
                float sm_j = sh_sm[j];
                float v_j = sh_v[j];
                float msqd_j = sh_msqd[j];
                float e1d_j = sh_e1d[j];
                float evp_j = sh_evp[j];

                float max_c_sq = v_i * v_j;
                float c_raw_sq = cz * cz;
                bool in_cap = (c_raw_sq <= max_c_sq);
                float c_sq = in_cap ? c_raw_sq : max_c_sq;
                float tau_c = {tau_s} * cz;
                float tau_c_sq = ({tau_s} * {tau_s}) * c_sq;

                float v_prod_minus_csq =
                    (max_c_sq == c_sq) ? 0.0f : metal::max(max_c_sq - c_sq, 0.0f);
                float det_raw =
                    1.0f + {tau_s} * (v_i + v_j) + ({tau_s} * {tau_s}) * v_prod_minus_csq;
                bool det_ok = (det_raw >= 1.0f);
                float det = det_ok ? det_raw : 1.0f;

                float num = 2.0f * tau_c * (sm_i * sm_j) - tau_c_sq * (msqd_i + msqd_j);
                float half_tau_over_det = (0.5f * {tau_s}) / det;
                float ratio_det = tau_c_sq / det;
                float delta_raw = 0.5f * bnn_log1p(ratio_det) + half_tau_over_det * num;
                bool delta_ok = (delta_raw <= 40.0f);
                float delta = delta_ok ? delta_raw : 40.0f;

                float expm1_delta = bnn_expm1(delta);
                float exp_delta = 1.0f + expm1_delta;
                float prod_e = {qq_s} * e1d_i * e1d_j;

                float s_delta = delta_ok ? (gc * prod_e * exp_delta) : 0.0f;
                float s_expm1 = gc * {qq_s} * e1d_j * expm1_delta;

                float det_plus_tcsq = det + tau_c_sq;
                float s_det = det_ok
                    ? (-s_delta * (0.5f * (ratio_det / det_plus_tcsq)
                                   + (half_tau_over_det / det) * num))
                    : 0.0f;
                float s_num = s_delta * half_tau_over_det;
                float s_tau_c_sq_delta = s_delta * (0.5f / det_plus_tcsq)
                                       - s_num * (msqd_i + msqd_j);

                float dm_i = s_expm1 * de1d_i_dm
                           + s_num * (2.0f * tau_c * sm_j - tau_c_sq * dmsqd_i_dm);
                float dv_i = s_expm1 * de1d_i_dv
                           + s_det * {tau_s}
                           + s_num * (-tau_c_sq * dmsqd_i_dv);
                if (in_cap) {{
                    dv_i += s_det * (({tau_s} * {tau_s}) * v_j);
                }} else {{
                    dv_i += s_tau_c_sq_delta * (({tau_s} * {tau_s}) * v_j);
                }}
                if ({alpha_s} != 0.0f) {{
                    dm_i += gc * {alpha_s} * cz * devp_i_dm;
                    dv_i += gc * {alpha_s} * cz * devp_i_dv;
                }}
                acc_dm += dm_i;
                acc_dv += dv_i;

                if (i < j) {{
                    float dcz = s_num * (2.0f * {tau_s} * sm_i * sm_j)
                              + (in_cap ? ((s_tau_c_sq_delta - s_det) * 2.0f * {tau_s} * tau_c)
                                        : 0.0f);
                    if ({alpha_s} != 0.0f) {{
                        dcz += gc * ({aa_s} + {alpha_s} * (evp_i + evp_j));
                    }}
                    d_cov_z[p_off + p] = dcz;
                }}
            }}
            d_mean[row_off + i] = m_in ? acc_dm : 0.0f;
            d_var[row_off + i] = v_pos ? acc_dv : 0.0f;
        }}
        """,
    )

    @mx.custom_function
    def _npn_offdiag(mean_in: Any, var_in: Any, cz_in: Any, ui_in: Any, uj_in: Any) -> Any:
        b_dim = int(mean_in.shape[0])
        om, ov, co = fwd_k(
            inputs=[mean_in, var_in, cz_in, ui_in, uj_in],
            template=[],
            grid=(b_dim * tg_fwd, 1, 1),
            threadgroup=(tg_fwd, 1, 1),
            output_shapes=[(b_dim, d_dim), (b_dim, d_dim), (b_dim, p_dim)],
            output_dtypes=[mx.float32, mx.float32, mx.float32],
        )
        return om, ov, co

    @_npn_offdiag.vjp
    def _npn_offdiag_vjp(primals: Any, cotangents: Any, outputs: Any) -> Any:
        mean_in, var_in, cz_in = primals[0], primals[1], primals[2]
        gm, gv, gc = cotangents
        b_dim = int(mean_in.shape[0])
        dm, dv, dcz = bwd_k(
            inputs=[mean_in, var_in, cz_in, gm, gv, gc],
            template=[],
            grid=(b_dim * tg_bwd, 1, 1),
            threadgroup=(tg_bwd, 1, 1),
            output_shapes=[(b_dim, d_dim), (b_dim, d_dim), (b_dim, p_dim)],
            output_dtypes=[mx.float32, mx.float32, mx.float32],
        )
        return dm, dv, dcz, None, None

    return _npn_offdiag


@lru_cache(maxsize=32)
def _get_gh20_metal_fn(variance_floor: float) -> Any:
    mx = _require_mlx()
    z_consts = ", ".join(_f32_lit(float(x)) for x in _GH20_Z_NP)
    w_consts = ", ".join(_f32_lit(float(x)) for x in _GH20_PROB_NP)
    log_min_exp = _f32_lit(math.exp(LOG_VARIANCE_MIN))
    log_range = _f32_lit(LOG_VARIANCE_RANGE)
    v_floor_s = _f32_lit(variance_floor)
    header = f"""
    constant float GH20_Z[20] = {{{z_consts}}};
    constant float GH20_W[20] = {{{w_consts}}};
    """

    fwd_k = mx.fast.metal_kernel(
        name="bnn_gh20_aleatoric_fwd",
        input_names=["raw_mean", "raw_var"],
        output_names=["out"],
        header=header,
        source=f"""
        uint i = thread_position_in_grid.x;
        float rm = raw_mean[i];
        float rv = raw_var[i];
        float v = rv > 0.0f ? rv : 0.0f;
        if (v <= 1.0e-8f) {{
            float sig = (rm >= 0.0f)
                ? (1.0f / (1.0f + metal::exp(-rm)))
                : (metal::exp(rm) / (1.0f + metal::exp(rm)));
            float u = sig * (1.0f - sig);
            float g_val = {log_min_exp} * metal::exp({log_range} * sig);
            float a = {log_range} * u;
            float g_pp = a * (1.0f - 2.0f * sig + a) * g_val;
            out[i] = {v_floor_s} + g_val + 0.5f * v * g_pp;
        }} else {{
            float s = metal::sqrt(v);
            float acc = 0.0f;
            for (int k = 0; k < 20; ++k) {{
                float x = rm + s * GH20_Z[k];
                float sig = (x >= 0.0f)
                    ? (1.0f / (1.0f + metal::exp(-x)))
                    : (metal::exp(x) / (1.0f + metal::exp(x)));
                acc += GH20_W[k] * metal::exp({log_range} * sig);
            }}
            out[i] = {v_floor_s} + {log_min_exp} * acc;
        }}
        """,
    )
    bwd_k = mx.fast.metal_kernel(
        name="bnn_gh20_aleatoric_bwd",
        input_names=["raw_mean", "raw_var", "cotan"],
        output_names=["d_mean", "d_var"],
        header=header,
        source=f"""
        uint i = thread_position_in_grid.x;
        float rm = raw_mean[i];
        float rv = raw_var[i];
        float g = cotan[i];
        float v = rv > 0.0f ? rv : 0.0f;
        if (v <= 1.0e-8f) {{
            float sig = (rm >= 0.0f)
                ? (1.0f / (1.0f + metal::exp(-rm)))
                : (metal::exp(rm) / (1.0f + metal::exp(rm)));
            float u = sig * (1.0f - sig);
            float g_val = {log_min_exp} * metal::exp({log_range} * sig);
            float a = {log_range} * u;
            float b = 1.0f - 2.0f * sig + a;
            float g_p = a * g_val;
            float g_pp = a * b * g_val;
            float g_ppp = a * (b * b + (1.0f - 2.0f * sig) * a - 2.0f * u) * g_val;
            d_mean[i] = g * (g_p + 0.5f * v * g_ppp);
            d_var[i] = (rv >= 0.0f) ? (g * 0.5f * g_pp) : 0.0f;
        }} else {{
            float s = metal::sqrt(v);
            float ds_drv = 0.5f / s;
            float dm = 0.0f;
            float dv = 0.0f;
            for (int k = 0; k < 20; ++k) {{
                float zk = GH20_Z[k];
                float x = rm + s * zk;
                float sig = (x >= 0.0f)
                    ? (1.0f / (1.0f + metal::exp(-x)))
                    : (metal::exp(x) / (1.0f + metal::exp(x)));
                float e = metal::exp({log_range} * sig);
                float coeff = GH20_W[k] * {log_min_exp} * {log_range} * e * sig * (1.0f - sig);
                dm += coeff;
                dv += coeff * zk;
            }}
            d_mean[i] = g * dm;
            d_var[i] = g * dv * ds_drv;
        }}
        """,
    )

    @mx.custom_function
    def _gh20(rm: Any, rv: Any) -> Any:
        n = int(rm.size)
        return fwd_k(
            inputs=[rm, rv],
            template=[],
            grid=(n, 1, 1),
            threadgroup=(min(256, n), 1, 1),
            output_shapes=[rm.shape],
            output_dtypes=[mx.float32],
        )[0]

    @_gh20.vjp
    def _gh20_vjp(primals: Any, cotangents: Any, outputs: Any) -> tuple[Any, Any]:
        rm, rv = primals
        cot = cotangents[0] if isinstance(cotangents, (list, tuple)) else cotangents
        n = int(rm.size)
        dm, dv = bwd_k(
            inputs=[rm, rv, cot],
            template=[],
            grid=(n, 1, 1),
            threadgroup=(min(256, n), 1, 1),
            output_shapes=[rm.shape, rm.shape],
            output_dtypes=[mx.float32, mx.float32],
        )
        return dm, dv

    return _gh20


_get_gh11_metal_fn = _get_gh20_metal_fn


@lru_cache(maxsize=32)
def _get_raw_features_metal_fn(
    win_len: int,
    num_features: int,
    num_static: int,
    num_rv_static: int,
    input_leak: float,
    use_summary_skip: bool,
) -> Any:
    if not 0 <= num_rv_static <= num_static:
        raise ValueError(f"num_rv_static ({num_rv_static}) must be in [0, {num_static}]")
    mx = _require_mlx()
    clip_s = _f32_lit(_INPUT_SOFT_CLIP)
    leak_s = _f32_lit(input_leak)
    layer0_w = win_len * num_features + num_static
    sum_dim = 3 * num_features + 2 * num_static
    vov_dim = 2 * num_features + (3 if num_rv_static > 0 else 0)
    tg = 64 if max(num_features, num_static) > 32 else 32
    skip_flag = 1 if use_summary_skip else 0

    if num_static > 0:
        if use_summary_skip:
            sh_store = (
                f"\n                if (j < {num_rv_static}u) sh_s[j] = bx;"
                if num_rv_static > 0
                else ""
            )
            static_skip_inner = f"""
                float sx = {clip_s} * exact_asinh(x / {clip_s});
                sum_raw[b * {sum_dim}u + {3 * num_features}u + j] = sx;
                sum_raw[b * {sum_dim}u + {3 * num_features + num_static}u + j] =
                    0.5f * metal::log(sx * sx + 1.0e-4f);{sh_store}
            """
            if num_rv_static > 0:
                static_skip_tail = f"""
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {{
            float sum_bx = 0.0f;
            for (uint j = 0; j < {num_rv_static}u; ++j) sum_bx += sh_s[j];
            float mean_bx = sum_bx / {float(num_rv_static):.9e}f;
            float sum_dev_sq = 0.0f;
            float max_dev = 0.0f;
            for (uint j = 0; j < {num_rv_static}u; ++j) {{
                float dev = sh_s[j] - mean_bx;
                sum_dev_sq += dev * dev;
                max_dev = metal::fmax(max_dev, metal::fabs(dev));
            }}
            float rv_std = metal::sqrt(sum_dev_sq / {float(num_rv_static):.9e}f + 1.0e-4f);
            float rv_slope = metal::fabs(sh_s[0] - sh_s[{num_rv_static - 1}u]);
            uint vo = b * {vov_dim}u;
            vov_out[vo + {2 * num_features}u] = rv_std;
            vov_out[vo + {2 * num_features + 1}u] = rv_slope;
            vov_out[vo + {2 * num_features + 2}u] = max_dev;
        }}
            """
            else:
                static_skip_tail = ""
        else:
            static_skip_inner = ""
            static_skip_tail = ""
        static_block = f"""
        for (uint j = tid; j < {num_static}u; j += {tg}u) {{
            float x = s_in[b * {num_static}u + j];
            float bx = {clip_s} * metal::tanh(x / {clip_s});
            if ({leak_s} > 0.0f) {{
                bx += {leak_s} * metal::clamp(x, -1.0e4f, 1.0e4f);
            }}
            flat_b[b * {layer0_w}u + {win_len * num_features}u + j] = bx;
            {static_skip_inner}
        }}
        {static_skip_tail}
        """
    else:
        static_block = ""

    sh_decl = (
        f"threadgroup float sh_s[{num_rv_static}];"
        if (num_rv_static > 0 and use_summary_skip)
        else ""
    )
    asinh_header = (
        """
    inline float exact_asinh(float u) {
        float a = metal::fabs(u);
        float r = metal::sqrt(a * a + 1.0f);
        float l;
        if (a < 1.0f) {
            float y = a + (a * a) / (r + 1.0f);
            float w = 1.0f + y;
            l = (w == 1.0f) ? y : metal::log(w) * (y / (w - 1.0f));
        } else {
            l = metal::log(a + r);
        }
        return metal::copysign(l, u);
    }
    """
        if use_summary_skip
        else ""
    )
    if use_summary_skip:
        win_skip_vars = """
            float sum_sx = 0.0f;
            float sum_sx_sq = 0.0f;
            float last_sx = 0.0f;
            float sum_abx = 0.0f;
            float sum_bx_sq = 0.0f;
            float max_abx = 0.0f;
        """
        win_skip_loop = f"""
                float sx = {clip_s} * exact_asinh(x / {clip_s});
                sum_sx += sx;
                sum_sx_sq += sx * sx;
                last_sx = sx;
                float abx = metal::fabs(bx);
                sum_abx += abx;
                sum_bx_sq += bx * bx;
                max_abx = metal::fmax(max_abx, abx);
        """
        win_skip_post = f"""
            float mean_abx = sum_abx / {float(win_len):.9e}f;
            float sum_dev_sq = 0.0f;
            for (uint t = 0; t < {win_len}u; ++t) {{
                float dev = metal::fabs(flat_b[out_base + t * {num_features}u]) - mean_abx;
                sum_dev_sq += dev * dev;
            }}
            uint s_off = b * {sum_dim}u;
            sum_raw[s_off + f] = sum_sx / {float(win_len):.9e}f;
            sum_raw[s_off + {num_features}u + f] =
                0.5f * metal::log(sum_sx_sq / {float(win_len):.9e}f + 1.0e-4f);
            sum_raw[s_off + {2 * num_features}u + f] = last_sx;

            uint v_off = b * {vov_dim}u;
            float v0 = metal::log(sum_dev_sq / {float(win_len):.9e}f + 1.0e-4f);
            float v1 = max_abx - metal::sqrt(sum_bx_sq / {float(win_len):.9e}f + 1.0e-4f);
            vov_out[v_off + f] = v0;
            vov_out[v_off + {num_features}u + f] = v1;
        """
    else:
        win_skip_vars = ""
        win_skip_loop = ""
        win_skip_post = ""

    output_names = ["flat_b", "sum_raw", "vov_out"] if use_summary_skip else ["flat_b"]

    kernel = mx.fast.metal_kernel(
        name=f"bnn_raw_feats_{win_len}_{num_features}_{num_static}_{num_rv_static}_{skip_flag}",
        input_names=["w_in", "s_in"] if num_static > 0 else ["w_in"],
        output_names=output_names,
        header=asinh_header,
        source=f"""
        uint b = threadgroup_position_in_grid.x;
        uint tid = thread_position_in_threadgroup.x;
        {sh_decl}

        for (uint f = tid; f < {num_features}u; f += {tg}u) {{
            uint w_base = b * {win_len * num_features}u + f;
            uint out_base = b * {layer0_w}u + f;
            {win_skip_vars}

            for (uint t = 0; t < {win_len}u; ++t) {{
                float x = w_in[w_base + t * {num_features}u];
                float bx = {clip_s} * metal::tanh(x / {clip_s});
                if ({leak_s} > 0.0f) {{
                    bx += {leak_s} * metal::clamp(x, -1.0e4f, 1.0e4f);
                }}
                flat_b[out_base + t * {num_features}u] = bx;
                {win_skip_loop}
            }}
            {win_skip_post}
        }}
        {static_block}
        """,
    )

    def _run_raw(
        w_arr: Any, s_arr: Any | None, summary_mean: Any | None, summary_whiten: Any | None
    ) -> tuple[Any, Any | None, Any | None]:
        b_dim = int(w_arr.shape[0])
        inputs = [w_arr, s_arr] if num_static > 0 else [w_arr]
        if use_summary_skip:
            fb, sum_raw, vx = kernel(
                inputs=inputs,
                template=[],
                grid=(b_dim * tg, 1, 1),
                threadgroup=(tg, 1, 1),
                output_shapes=[(b_dim, layer0_w), (b_dim, sum_dim), (b_dim, vov_dim)],
                output_dtypes=[mx.float32, mx.float32, mx.float32],
            )
            sx = (sum_raw - summary_mean) @ summary_whiten
            return fb, sx, vx
        (fb,) = kernel(
            inputs=inputs,
            template=[],
            grid=(b_dim * tg, 1, 1),
            threadgroup=(tg, 1, 1),
            output_shapes=[(b_dim, layer0_w)],
            output_dtypes=[mx.float32],
        )
        return fb, None, None

    return _run_raw


# ---------------------------------------------------------------------------
# Pure MLX analytical primitives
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
    log_rms_var = w_inv * mx.mean(mx.square(win_skip) * clamped_var, axis=1) / mx.square(msq)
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
        deriv_w = sech_sq_w + input_leak * mx.where(mx.abs(w_arr) < 1.0e4, 1.0, 0.0)
        flat_var_w = (deriv_w * deriv_w * clamped_w_var).reshape(batch, -1)
    else:
        clamped_w_var = mx.zeros_like(w_arr)
        flat_var_w = mx.zeros((batch, w_arr.shape[1] * w_arr.shape[2]), dtype=mx.float32)

    if s_arr is not None:
        if s_var_arr is not None:
            sech_sq_s = 1.0 - mx.square(mx.tanh(s_arr / _INPUT_SOFT_CLIP))
            deriv_s = sech_sq_s + input_leak * mx.where(mx.abs(s_arr) < 1.0e4, 1.0, 0.0)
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


def _vov_features_mx(
    mx: Any,
    bounded_win: Any,
    bounded_static: Any | None,
    num_rv_static: int | None = None,
) -> Any:
    abs_bx = mx.abs(bounded_win)
    msq = mx.mean(bounded_win * bounded_win, axis=1)
    abs_dev = abs_bx - mx.mean(abs_bx, axis=1, keepdims=True)
    vov = mx.log(mx.mean(abs_dev * abs_dev, axis=1) + 1e-4)
    max_jump = mx.max(abs_bx, axis=1) - mx.sqrt(msq + 1e-4)
    if bounded_static is not None and bounded_static.shape[-1] > 0:
        rv_count = int(bounded_static.shape[-1]) if num_rv_static is None else int(num_rv_static)
        if rv_count < 0 or rv_count > int(bounded_static.shape[-1]):
            raise ValueError(
                f"num_rv_static ({rv_count}) must be in [0, {bounded_static.shape[-1]}]"
            )
        if rv_count > 0:
            rv = bounded_static[:, :rv_count]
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
    use_metal: bool = False,
) -> tuple[Any, Any]:
    if variance is not None and _can_use_metal(mx, use_metal) and int(mean.size) > 0:
        return _get_npn1d_metal_fn(float(r), float(q), float(tau), float(alpha))(mean, variance)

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
        0.5 * mx.log1p(tau_var * tau_var * inv_two) + tau_mean_sq * inv_one * tau_var * inv_two
    )
    out_var = mx.maximum(
        (q * q) * mx.rsqrt(denom_two) * mx.exp(-tau_mean_sq * inv_two) * (-mx.expm1(-log_ratio)),
        0.0,
    )
    if alpha != 0.0:
        e_vprime = tau * stable_mean * inv_one * expected_exp
        out_mean = out_mean + alpha * stable_mean
        out_var = mx.maximum(
            out_var + (alpha * alpha) * clamped_var + (2.0 * alpha) * clamped_var * e_vprime,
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
    use_metal: bool = False,
) -> tuple[Any, Any, Any]:
    """Fused 1D Stein-Weierstrass moments and upper-triangular off-diagonal covariances."""
    d_dim = int(mean.shape[1])
    if _can_use_metal(mx, use_metal) and 1 < d_dim <= 128 and int(mean.shape[0]) > 0:
        return _get_npn_offdiag_metal_fn(d_dim, float(r), float(q), float(tau), float(alpha))(
            mean, diag_variance, cov_z_utri, idx_i, idx_j
        )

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
    e_1d = mx.sqrt(inv_d) * mx.exp(-0.5 * (tau * mu_sq_over_d if tau != 1.0 else mu_sq_over_d))
    expected_exp = q * e_1d
    out_mean = r - expected_exp

    log_ratio = 0.5 * mx.log1p(tau_v * tau_v * inv_two) + tau_mean_sq * inv_d * tau_v * inv_two
    out_var = mx.maximum(
        (q * q) * mx.rsqrt(denom_two) * mx.exp(-tau_mean_sq * inv_two) * (-mx.expm1(-log_ratio)),
        0.0,
    )
    if alpha != 0.0:
        e_vprime_1d = (tau * stable_mean if tau != 1.0 else stable_mean) * inv_d * expected_exp
        out_mean = out_mean + alpha * stable_mean
        out_var = mx.maximum(
            out_var + (alpha * alpha) * v + (2.0 * alpha) * v * e_vprime_1d,
            0.0,
        )

    v_i = v[:, idx_i]
    v_j = v[:, idx_j]
    max_c_sq = v_i * v_j
    c_sq = mx.minimum(cov_z_utri * cov_z_utri, max_c_sq)
    tau_c = tau * cov_z_utri if tau != 1.0 else cov_z_utri
    tau_c_sq = (tau * tau) * c_sq if tau != 1.0 else c_sq
    v_prod_minus_csq = mx.where(mx.isfinite(max_c_sq), mx.maximum(max_c_sq - c_sq, 0.0), 0.0)
    det = mx.maximum(1.0 + tau * (v_i + v_j) + (tau * tau) * v_prod_minus_csq, 1.0)
    delta = mx.minimum(
        0.5 * mx.log1p(tau_c_sq / det)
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
    z11_nodes: Any = None,
    w11_nodes: Any = None,
    *,
    variance_floor: float,
    use_metal: bool = False,
    z20_nodes: Any = None,
    w20_nodes: Any = None,
) -> Any:
    if _can_use_metal(mx, use_metal) and int(raw_mean.size) > 0:
        return _get_gh20_metal_fn(float(variance_floor))(raw_mean, raw_variance)
    z_nodes = z20_nodes if z20_nodes is not None else z11_nodes
    w_nodes = w20_nodes if w20_nodes is not None else w11_nodes
    if z_nodes is None or w_nodes is None:
        z_nodes = mx.array(_GH20_Z_NP, dtype=mx.float32)
        w_nodes = mx.array(_GH20_PROB_NP, dtype=mx.float32)
    v = mx.where(raw_variance >= 0.0, raw_variance, 0.0)
    std = mx.sqrt(mx.maximum(v, 1.0e-8))[:, None]
    sig = mx.sigmoid(raw_mean[:, None] + std * z_nodes[None, :])
    gh_out = variance_floor + math.exp(LOG_VARIANCE_MIN) * (
        mx.exp(LOG_VARIANCE_RANGE * sig) @ w_nodes
    )
    sig0 = mx.sigmoid(raw_mean)
    u0 = sig0 * (1.0 - sig0)
    g0 = math.exp(LOG_VARIANCE_MIN) * mx.exp(LOG_VARIANCE_RANGE * sig0)
    a0 = LOG_VARIANCE_RANGE * u0
    g_pp = a0 * (1.0 - 2.0 * sig0 + a0) * g0
    taylor_out = variance_floor + g0 + 0.5 * v * g_pp
    return mx.where(v <= 1.0e-8, taylor_out, gh_out)


# ---------------------------------------------------------------------------
# Losses (3 supported objectives)
# ---------------------------------------------------------------------------


def _elbo_gaussian_nll_mx(
    mx: Any,
    mean: Any,
    aleatoric_variance: Any,
    epistemic_variance: Any,
    target: Any,
) -> Any:
    safe_ale = mx.maximum(aleatoric_variance, _F32_TINY)
    safe_epi = mx.maximum(epistemic_variance, 0.0)
    diff = target - mean
    return mx.mean(0.5 * (_LOG_TWO_PI + mx.log(safe_ale) + (diff * diff + safe_epi) / safe_ale))


def _predictive_gaussian_nll_mx(
    mx: Any,
    mean: Any,
    aleatoric_variance: Any,
    epistemic_variance: Any,
    target: Any,
) -> Any:
    total_var = mx.maximum(aleatoric_variance, _F32_TINY) + mx.maximum(epistemic_variance, 0.0)
    diff = target - mean
    return mx.mean(0.5 * (_LOG_TWO_PI + mx.log(total_var) + (diff * diff) / total_var))


def _predictive_nll_crps_hybrid_mx(
    mx: Any,
    mean: Any,
    aleatoric_variance: Any,
    epistemic_variance: Any,
    target: Any,
    *,
    crps_weight: float = 0.5,
) -> Any:
    if crps_weight == 0.0:
        return _predictive_gaussian_nll_mx(mx, mean, aleatoric_variance, epistemic_variance, target)
    safe_ale = mx.maximum(aleatoric_variance, _F32_TINY)
    safe_tot = safe_ale + mx.maximum(epistemic_variance, 0.0)
    tot_std = mx.sqrt(safe_tot)
    diff = target - mean
    z = diff / tot_std
    normal_pdf = mx.exp(-0.5 * z * z) * _INV_SQRT_2PI
    erf_term = mx.erf(z * _INV_SQRT_2)
    crps = mx.mean(tot_std * (z * erf_term + 2.0 * normal_pdf - _INV_SQRT_PI))
    if crps_weight == 1.0:
        return crps
    pred = mx.mean(0.5 * (_LOG_TWO_PI + mx.log(safe_tot) + (diff * diff) / safe_tot))
    return (1.0 - crps_weight) * pred + crps_weight * crps


def elbo_gaussian_nll(
    mean: Any,
    aleatoric_variance: Any,
    epistemic_variance: Any,
    target: Any,
) -> Any:
    """Moment-matched variational expected Gaussian NLL using E_q[sigma_ale^2]."""
    return _elbo_gaussian_nll_mx(
        _require_mlx(), mean, aleatoric_variance, epistemic_variance, target
    )


def predictive_gaussian_nll(
    mean: Any,
    aleatoric_variance: Any,
    epistemic_variance: Any,
    target: Any,
) -> Any:
    """Predictive Gaussian NLL on total variance ``aleatoric + epistemic``."""
    return _predictive_gaussian_nll_mx(
        _require_mlx(), mean, aleatoric_variance, epistemic_variance, target
    )


def predictive_nll_crps_hybrid(
    mean: Any,
    aleatoric_variance: Any,
    epistemic_variance: Any,
    target: Any,
    *,
    crps_weight: float = 0.5,
) -> Any:
    """Convex combination of predictive Gaussian NLL and closed-form ELBO Gaussian CRPS."""
    if not math.isfinite(crps_weight) or not 0.0 <= crps_weight <= 1.0:
        raise ValueError("crps_weight must be finite and in [0, 1]")
    return _predictive_nll_crps_hybrid_mx(
        _require_mlx(),
        mean,
        aleatoric_variance,
        epistemic_variance,
        target,
        crps_weight=crps_weight,
    )


def _elbo_loss_mx(
    mx: Any,
    mean: Any,
    aleatoric_variance: Any,
    epistemic_variance: Any,
    target: Any,
    *,
    loss_mode: str,
    hybrid_crps_weight: float = 0.5,
) -> Any:
    if loss_mode == "elbo_gaussian":
        return _elbo_gaussian_nll_mx(mx, mean, aleatoric_variance, epistemic_variance, target)
    if loss_mode == "predictive_gaussian":
        return _predictive_gaussian_nll_mx(mx, mean, aleatoric_variance, epistemic_variance, target)
    if loss_mode == "hybrid_predictive_crps":
        return _predictive_nll_crps_hybrid_mx(
            mx,
            mean,
            aleatoric_variance,
            epistemic_variance,
            target,
            crps_weight=hybrid_crps_weight,
        )
    raise ValueError(f"unsupported loss_mode: {loss_mode!r}")


# ---------------------------------------------------------------------------
# Functional model forward + KL + Muon/NGVI updates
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
    free_bits_per_neuron: float = 0.0,
) -> tuple[Any, Any, Any]:
    w_std = std_floor + _softplus(mx, w_rho)
    b_std = std_floor + _softplus(mx, b_rho)
    w_var = w_std * w_std
    b_var = b_std * b_std
    if not compute_kl:
        return w_var, b_var, mx.array(0.0, dtype=mx.float32)
    w_diff = w_mu - w_prior_mean if w_prior_mean is not None else w_mu
    kl_w = 0.5 * (
        log_w_prior_var - mx.log(w_var) + (w_var + w_diff * w_diff) * inv_w_prior_var - 1.0
    )
    kl_b = 0.5 * (log_b_prior_var - mx.log(b_var) + (b_var + b_mu * b_mu) * inv_b_prior_var - 1.0)
    if free_bits_per_neuron <= 0.0:
        return w_var, b_var, mx.sum(kl_w) + mx.sum(kl_b)
    kl_neuron = mx.sum(kl_w, axis=-1) + kl_b
    return w_var, b_var, mx.sum(mx.maximum(kl_neuron, free_bits_per_neuron))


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
    summary_x: Any | None,
    vov_x: Any | None,
    *,
    num_bnn_layers: int,
    use_summary_skip: bool,
    std_floor: float,
    variance_floor: float,
    stein_alpha: float,
    utri_idx_i: Any | None,
    utri_idx_j: Any | None,
    z11_nodes: Any = None,
    w11_nodes: Any = None,
    compute_kl: bool,
    use_metal: bool = False,
    free_bits_per_neuron: float = 0.0,
    z20_nodes: Any = None,
    w20_nodes: Any = None,
) -> tuple[Any, Any, Any, Any]:
    """Tuple-indexed analytical forward + KL avoiding dict traversal in compiled steps."""
    value = flat_bounded
    value_sq = flat_bounded * flat_bounded
    variance: Any | None = None
    last_idx = num_bnn_layers - 1
    penultimate_idx = last_idx - 1
    offdiag_cov_utri: Any | None = None
    total_kl = mx.array(0.0, dtype=mx.float32)
    metal_active = _can_use_metal(mx, use_metal)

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
            free_bits_per_neuron=free_bits_per_neuron,
        )
        total_kl = total_kl + layer_kl
        prev_var = variance
        value, variance = _linear_moments(mx, value, variance, value_sq, w_mu, b_mu, w_var, b_var)
        if idx < last_idx:
            if (
                idx == penultimate_idx
                and prev_var is not None
                and utri_idx_i is not None
                and utri_idx_j is not None
            ):
                d_pen = int(w_mu.shape[0])
                if metal_active and 1 < d_pen <= 128:
                    p_utri = _get_p_utri_metal_fn(d_pen)(w_mu, utri_idx_i, utri_idx_j)
                else:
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
                    use_metal=metal_active,
                )
            else:
                value, variance = _npn_moments_mx(
                    mx,
                    value,
                    variance,
                    r=1.0,
                    q=2.0,
                    tau=1.0,
                    alpha=stein_alpha,
                    use_metal=metal_active,
                )
            value_sq = value * value
        elif offdiag_cov_utri is not None and utri_idx_i is not None and utri_idx_j is not None:
            d_pen = int(w_mu.shape[1])
            if metal_active and 1 < d_pen <= 128:
                w_out_utri = _get_p_utri_metal_fn(d_pen)(w_mu.T, utri_idx_i, utri_idx_j).T
            else:
                w_out_utri = w_mu[:, utri_idx_i] * w_mu[:, utri_idx_j]
            offdiag_out_var = 2.0 * (offdiag_cov_utri @ w_out_utri.T)
            variance = mx.maximum(variance + offdiag_out_var, 0.0)

    assert variance is not None

    if use_summary_skip and summary_x is not None:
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
            free_bits_per_neuron=free_bits_per_neuron,
        )
        total_kl = total_kl + s_kl
        sx_sq = summary_x * summary_x
        s_mean, s_var = _linear_moments(mx, summary_x, None, sx_sq, sw_mu, sb_mu, sw_var, sb_var)
        value = value + s_mean
        variance = variance + s_var

    mean_col = value[:, 0]
    raw_var_mean = value[:, 1]
    raw_epistemic = variance[:, 0]
    raw_var_variance = variance[:, 1]

    if use_summary_skip and vov_x is not None:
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
            free_bits_per_neuron=free_bits_per_neuron,
        )
        total_kl = total_kl + v_kl
        vx_sq = vov_x * vov_x
        v_mean, v_var = _linear_moments(mx, vov_x, None, vx_sq, vw_mu, vb_mu, vw_var, vb_var)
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
        use_metal=metal_active,
        z20_nodes=z20_nodes,
        w20_nodes=w20_nodes,
    )
    epistemic = mx.maximum(raw_epistemic, 0.0)
    return mean_col, aleatoric, epistemic, total_kl


def _forward_eval_cached_tuple(
    mx: Any,
    cache_tup: Sequence[Any],
    flat_bounded: Any,
    summary_x: Any | None,
    vov_x: Any | None,
    flat_var: Any | None,
    summary_var: Any | None,
    *,
    num_bnn_layers: int,
    use_summary_skip: bool,
    variance_floor: float,
    stein_alpha: float,
    utri_idx_i: Any | None,
    utri_idx_j: Any | None,
    z11_nodes: Any = None,
    w11_nodes: Any = None,
    use_metal: bool = False,
    z20_nodes: Any = None,
    w20_nodes: Any = None,
) -> tuple[Any, Any, Any, Any]:
    value = flat_bounded
    value_sq = flat_bounded * flat_bounded
    variance = flat_var
    last_idx = num_bnn_layers - 1
    penultimate_idx = last_idx - 1
    offdiag_cov_utri: Any | None = None
    has_utri = utri_idx_i is not None and utri_idx_j is not None
    utri_base = (num_bnn_layers + (2 if use_summary_skip else 0)) * 5
    metal_active = _can_use_metal(mx, use_metal)

    for idx in range(num_bnn_layers):
        off = idx * 5
        w_mu_t = cache_tup[off]
        b_mu = cache_tup[off + 1]
        w_var_t = cache_tup[off + 2]
        b_var = cache_tup[off + 3]
        prev_var = variance
        out_mean = value @ w_mu_t + b_mu
        if variance is None:
            out_var = value_sq @ w_var_t + b_var
        else:
            var_pair_t = cache_tup[off + 4]
            out_var = (
                mx.concatenate([mx.maximum(variance, 0.0), value_sq], axis=-1) @ var_pair_t + b_var
            )
        value = out_mean
        variance = mx.maximum(out_var, 0.0)

        if idx < last_idx:
            if idx == penultimate_idx and prev_var is not None and has_utri:
                p_utri_t = cache_tup[utri_base]
                cov_z_utri = mx.maximum(prev_var, 0.0) @ p_utri_t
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
                    use_metal=metal_active,
                )
            else:
                value, variance = _npn_moments_mx(
                    mx,
                    value,
                    variance,
                    r=1.0,
                    q=2.0,
                    tau=1.0,
                    alpha=stein_alpha,
                    use_metal=metal_active,
                )
            value_sq = value * value
        elif offdiag_cov_utri is not None and has_utri:
            w_out_utri_t = cache_tup[utri_base + 1]
            offdiag_out_var = 2.0 * (offdiag_cov_utri @ w_out_utri_t)
            variance = mx.maximum(variance + offdiag_out_var, 0.0)

    assert variance is not None

    if use_summary_skip and summary_x is not None:
        s_off = num_bnn_layers * 5
        sw_mu_t = cache_tup[s_off]
        sb_mu = cache_tup[s_off + 1]
        sw_var_t = cache_tup[s_off + 2]
        sb_var = cache_tup[s_off + 3]
        sx_sq = summary_x * summary_x
        s_mean = summary_x @ sw_mu_t + sb_mu
        if summary_var is None:
            s_var = sx_sq @ sw_var_t + sb_var
        else:
            s_pair_t = cache_tup[s_off + 4]
            s_var = (
                mx.concatenate([mx.maximum(summary_var, 0.0), sx_sq], axis=-1) @ s_pair_t + sb_var
            )
        value = value + s_mean
        variance = variance + mx.maximum(s_var, 0.0)

    mean_col = value[:, 0]
    raw_var_mean = value[:, 1]
    raw_epistemic = variance[:, 0]
    raw_var_variance = variance[:, 1]

    if use_summary_skip and vov_x is not None:
        v_off = (num_bnn_layers + 1) * 5
        vw_mu_t = cache_tup[v_off]
        vb_mu = cache_tup[v_off + 1]
        vw_var_t = cache_tup[v_off + 2]
        vb_var = cache_tup[v_off + 3]
        vx_sq = vov_x * vov_x
        v_mean = vov_x @ vw_mu_t + vb_mu
        v_var = vx_sq @ vw_var_t + vb_var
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
        use_metal=metal_active,
        z20_nodes=z20_nodes,
        w20_nodes=w20_nodes,
    )
    epistemic = mx.maximum(raw_epistemic, 0.0)
    return mean_col, aleatoric, epistemic, aleatoric + epistemic


def _layer_lr_scale(
    key: str,
    *,
    skip_mu_lr_scale: float = 3.0,
    rho_lr_scale: float = 2.0,
    is_muon: bool = False,
    muon_lr_scale: float = 1.0,
) -> float:
    if is_muon:
        return muon_lr_scale
    if key.startswith("skip_") and key.endswith("_mu"):
        return skip_mu_lr_scale
    if key.endswith("_rho"):
        return rho_lr_scale
    return 1.0


def _newton_schulz_5_mx(
    mx: Any,
    grad: Any,
    *,
    rows: int,
    cols: int,
    steps: int = 5,
    eps: float = 1e-7,
) -> Any:
    """5-step quintic Newton-Schulz orthogonalization matching ``optimizers.newton_schulz_5``."""
    mat = grad.T if rows > cols else grad
    mat = mat / (mx.sqrt(mx.sum(mat * mat)) + eps)
    for _ in range(steps):
        gram = mat @ mat.T
        poly = _NS5_B * gram + _NS5_C * (gram @ gram)
        mat = _NS5_A * mat + poly @ mat
    return mat.T if rows > cols else mat


def _std_to_rho_mx(mx: Any, std: Any, std_floor: float, *, min_excess: float = 1e-6) -> Any:
    """Exact vectorized inverse of ``std_floor + softplus(rho)``."""
    excess = mx.maximum(std - std_floor, min_excess)
    return mx.where(
        excess > 20.0,
        excess,
        mx.log(mx.maximum(mx.expm1(excess), 1e-30)),
    )


def _ngvi_update_precision_mx(
    mx: Any,
    mu: Any,
    grad_mu: Any,
    curv_prev: Any,
    prec_prev: Any,
    inv_pv: Any,
    prior_mean: Any | None,
    *,
    kl_scale: Any,
    ngvi_bias_corr2: Any,
    curvature_batch_scale: float,
    ngvi_beta2: float,
    precision_ema: float,
    std_floor: float,
    min_prior_std_ratio: float = _NGVI_MIN_PRIOR_STD_RATIO,
) -> tuple[Any, Any, Any]:
    """Closed-form Fisher precision NGVI update with precision cap against std collapse."""
    diff = mu - prior_mean if prior_mean is not None else mu
    g_data = grad_mu - kl_scale * inv_pv * diff
    curv = ngvi_beta2 * curv_prev + ((1.0 - ngvi_beta2) * curvature_batch_scale) * (g_data * g_data)
    s_hat = curv / ngvi_bias_corr2
    eff_kl = mx.maximum(kl_scale, 1e-8)
    inv_std_floor_sq = 1.0 / (std_floor * std_floor)
    if min_prior_std_ratio > 0.0:
        max_prec = mx.minimum(
            inv_std_floor_sq, inv_pv / (min_prior_std_ratio * min_prior_std_ratio)
        )
    else:
        max_prec = inv_std_floor_sq
    prec_target = mx.minimum(inv_pv + (1.0 / eff_kl) * s_hat, max_prec)
    prec = prec_prev + precision_ema * (prec_target - prec_prev)
    prec = mx.clip(prec, 1e-6, max_prec)
    new_std = mx.rsqrt(prec)
    if min_prior_std_ratio > 0.0:
        min_std = mx.maximum(std_floor, min_prior_std_ratio * mx.rsqrt(inv_pv))
        new_std = mx.maximum(new_std, min_std)
    new_rho = _std_to_rho_mx(mx, new_std, std_floor)
    return prec, curv, new_rho


def _ngvi_update_mu_mx(
    mx: Any,
    mu: Any,
    grad_mu: Any,
    m_prev: Any,
    v_prev: Any,
    inv_pv: Any,
    *,
    lr: Any,
    kl_scale: Any,
    bias_corr1: Any,
    bias_corr2: Any,
    beta1: float,
    beta2: float,
    eps: float,
) -> tuple[Any, Any, Any]:
    """Fisher-damped RMS update for variational mean parameters."""
    m_k = beta1 * m_prev + (1.0 - beta1) * grad_mu
    v_k = beta2 * v_prev + (1.0 - beta2) * (grad_mu * grad_mu)
    m_hat = m_k / bias_corr1
    v_hat = v_k / bias_corr2
    prior_curv = kl_scale * inv_pv
    denom = mx.sqrt(v_hat + prior_curv * prior_curv) + eps
    return mu - lr * (m_hat / denom), m_k, v_k
