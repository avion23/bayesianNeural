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
from functools import lru_cache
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

_NS5_A = 3.4445
_NS5_B = -4.7750
_NS5_C = 2.0315
_NGVI_MIN_PRIOR_STD_RATIO = 0.05

_LOSS_MODES: tuple[str, ...] = (
    "elbo_gaussian",
    "elbo_student_t",
    "elbo_crps",
    "predictive_gaussian",
    "predictive_student_t",
    "hybrid_gaussian_elbo",
    "hybrid_predictive_crps",
)
_OPTIMIZERS: tuple[str, ...] = ("adamw", "muon", "ngvi", "muon_ngvi")

# Exact 11-node and 7-node Gauss-Hermite rules transformed to Z ~ N(0, 1).
_GH11_X, _GH11_W = np.polynomial.hermite.hermgauss(11)
_GH11_Z_NP = (_GH11_X * math.sqrt(2.0)).astype(np.float32)
_GH11_PROB_NP = (_GH11_W / math.sqrt(math.pi)).astype(np.float32)

_GH7_X, _GH7_W = np.polynomial.hermite.hermgauss(7)
_GH7_Z_NP = (_GH7_X * math.sqrt(2.0)).astype(np.float32)
_GH7_PROB_NP = (_GH7_W / math.sqrt(math.pi)).astype(np.float32)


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
        float log_ratio = 0.5f * metal::log(1.0f + tau_v * tau_v * inv_two)
                        + tau_m_sq * inv_d * tau_v * inv_two;
        float ov = {qq_s} * metal::rsqrt(denom_two) * metal::exp(-tau_m_sq * inv_two)
                 * (1.0f - metal::exp(-log_ratio));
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
        float log_ratio = 0.5f * metal::log(1.0f + tau_v * tau_v * inv_two)
                        + tau_m_sq * inv_d * tau_v * inv_two;
        float ov_base = e2 * (1.0f - metal::exp(-log_ratio));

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

        float dov_base_dm = base_gate * (de2_dm - 2.0f * e1 * de1_dm);
        float dov_base_dv = base_gate * (de2_dv - 2.0f * e1 * de1_dv);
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
        source=f"""
        uint b = threadgroup_position_in_grid.x;
        uint tid = thread_position_in_threadgroup.x;
        threadgroup float sh_sm[{d_dim}];
        threadgroup float sh_v[{d_dim}];
        threadgroup float sh_d[{d_dim}];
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
            float log_ratio = 0.5f * metal::log(1.0f + tau_v * tau_v * inv_two)
                            + tau_m_sq * inv_d * tau_v * inv_two;
            float ov = {qq_s} * metal::rsqrt(denom_two) * metal::exp(-tau_m_sq * inv_two)
                     * (1.0f - metal::exp(-log_ratio));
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
            sh_d[i] = d;
            sh_msqd[i] = msq_d;
            sh_e1d[i] = e_1d;
            sh_evp[i] = e_vp;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint p_off = b * {p_dim}u;
        for (uint p = tid; p < {p_dim}u; p += {tg_fwd}u) {{
            uint i = (uint)ui[p];
            uint j = (uint)uj[p];
            float d_prod = sh_d[i] * sh_d[j];
            float max_c_sq = sh_v[i] * sh_v[j];
            float cz = cov_z[p_off + p];
            float tau_c = {tau_s} * cz;
            float tau_c_sq = metal::min(tau_c * tau_c, ({tau_s} * {tau_s}) * max_c_sq);
            float ratio_c = metal::min(tau_c_sq / d_prod, 1.0f - 1.0e-7f);
            float det = metal::max(d_prod - tau_c_sq, 1.0f);
            float delta = metal::min(
                -0.5f * metal::log(1.0f - ratio_c)
                + (0.5f * {tau_s} / det)
                * (
                    2.0f * tau_c * (sh_sm[i] * sh_sm[j])
                    - tau_c_sq * (sh_msqd[i] + sh_msqd[j])
                ),
                40.0f
            );
            float cov = {qq_s} * (sh_e1d[i] * sh_e1d[j]) * (metal::exp(delta) - 1.0f);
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
        source=f"""
        uint b = threadgroup_position_in_grid.x;
        uint tid = thread_position_in_threadgroup.x;
        threadgroup float sh_sm[{d_dim}];
        threadgroup float sh_v[{d_dim}];
        threadgroup float sh_d[{d_dim}];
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
            float log_ratio = 0.5f * metal::log(1.0f + tau_v * tau_v * inv_two)
                            + tau_m_sq * inv_d * tau_v * inv_two;
            float ov_base = e2 * (1.0f - metal::exp(-log_ratio));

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

            float dov_base_dm = base_gate * (de2_dm - 2.0f * e1 * de1_dm);
            float dov_base_dv = base_gate * (de2_dv - 2.0f * e1 * de1_dv);
            float devp_dm = {tau_s} * inv_d * (e1 + sm * de1_dm);
            float devp_dv = {tau_s} * sm * inv_d * (de1_dv - {tau_s} * inv_d * e1);
            float dov_dm = ov_gate * (dov_base_dm + {a2_s} * v * devp_dm);
            float dov_dv = ov_gate * (dov_base_dv + {aa_s} + {a2_s} * (e_vp + v * devp_dv));

            acc_dm = gm * dom_dm + gv * dov_dm;
            acc_dv = gm * dom_dv + gv * dov_dv;

            sh_sm[tid] = sm;
            sh_v[tid] = v;
            sh_d[tid] = d;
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
            float d_i = sh_d[i];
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
                float d_j = sh_d[j];
                float msqd_j = sh_msqd[j];
                float e1d_j = sh_e1d[j];
                float evp_j = sh_evp[j];

                float d_prod = d_i * d_j;
                float max_c_sq = v_i * v_j;
                float tau_c = {tau_s} * cz;
                float tau_c_raw_sq = tau_c * tau_c;
                float cap = ({tau_s} * {tau_s}) * max_c_sq;
                bool in_cap = (tau_c_raw_sq <= cap);
                float tau_c_sq = in_cap ? tau_c_raw_sq : cap;

                float ratio_raw = tau_c_sq / d_prod;
                bool ratio_ok = (ratio_raw <= (1.0f - 1.0e-7f));
                float ratio_c = ratio_ok ? ratio_raw : (1.0f - 1.0e-7f);

                float det_raw = d_prod - tau_c_sq;
                bool det_ok = (det_raw >= 1.0f);
                float det = det_ok ? det_raw : 1.0f;

                float num = 2.0f * tau_c * (sm_i * sm_j) - tau_c_sq * (msqd_i + msqd_j);
                float half_tau_over_det = (0.5f * {tau_s}) / det;
                float delta_raw = -0.5f * metal::log(1.0f - ratio_c) + half_tau_over_det * num;
                bool delta_ok = (delta_raw <= 40.0f);
                float delta = delta_ok ? delta_raw : 40.0f;

                float exp_delta = metal::exp(delta);
                float expm1_delta = exp_delta - 1.0f;
                float prod_e = {qq_s} * e1d_i * e1d_j;

                float s_delta = delta_ok ? (gc * prod_e * exp_delta) : 0.0f;
                float s_expm1 = gc * {qq_s} * e1d_j * expm1_delta;

                float s_ratio = ratio_ok ? (s_delta * 0.5f / (1.0f - ratio_c)) : 0.0f;
                float s_det = det_ok ? (-s_delta * half_tau_over_det * num / det) : 0.0f;
                float s_num = s_delta * half_tau_over_det;

                float s_dprod = s_det - s_ratio * (tau_c_sq / (d_prod * d_prod));
                float s_tau_c_sq = -s_det + s_ratio / d_prod - s_num * (msqd_i + msqd_j);

                float dm_i = s_expm1 * de1d_i_dm
                           + s_num * (2.0f * tau_c * sm_j - tau_c_sq * dmsqd_i_dm);
                float dv_i = s_expm1 * de1d_i_dv
                           + s_dprod * (d_j * {tau_s})
                           + s_num * (-tau_c_sq * dmsqd_i_dv);
                if (!in_cap) {{
                    dv_i += s_tau_c_sq * (({tau_s} * {tau_s}) * v_j);
                }}
                if ({alpha_s} != 0.0f) {{
                    dm_i += gc * {alpha_s} * cz * devp_i_dm;
                    dv_i += gc * {alpha_s} * cz * devp_i_dv;
                }}
                acc_dm += dm_i;
                acc_dv += dv_i;

                if (i < j) {{
                    float d_tau_c = s_num * (2.0f * sm_i * sm_j)
                                  + (in_cap ? (s_tau_c_sq * 2.0f * tau_c) : 0.0f);
                    float dcz = d_tau_c * {tau_s};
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
def _get_gh11_metal_fn(variance_floor: float) -> Any:
    mx = _require_mlx()
    z_consts = ", ".join(_f32_lit(float(x)) for x in _GH11_Z_NP)
    w_consts = ", ".join(_f32_lit(float(x)) for x in _GH11_PROB_NP)
    log_min_exp = _f32_lit(math.exp(LOG_VARIANCE_MIN))
    log_range = _f32_lit(LOG_VARIANCE_RANGE)
    v_floor_s = _f32_lit(variance_floor)
    header = f"""
    constant float GH11_Z[11] = {{{z_consts}}};
    constant float GH11_W[11] = {{{w_consts}}};
    """

    fwd_k = mx.fast.metal_kernel(
        name="bnn_gh11_aleatoric_fwd",
        input_names=["raw_mean", "raw_var"],
        output_names=["out"],
        header=header,
        source=f"""
        uint i = thread_position_in_grid.x;
        float rm = raw_mean[i];
        float rv = raw_var[i];
        float clamped = rv > 0.0f ? rv : 0.0f;
        float s = clamped > 0.0f ? metal::sqrt(clamped > 1.0e-24f ? clamped : 1.0e-24f) : 0.0f;
        float acc = 0.0f;
        for (int k = 0; k < 11; ++k) {{
            float x = rm + s * GH11_Z[k];
            float sig = 1.0f / (1.0f + metal::exp(-x));
            acc += GH11_W[k] * metal::exp({log_range} * sig);
        }}
        out[i] = {v_floor_s} + {log_min_exp} * acc;
        """,
    )
    bwd_k = mx.fast.metal_kernel(
        name="bnn_gh11_aleatoric_bwd",
        input_names=["raw_mean", "raw_var", "cotan"],
        output_names=["d_mean", "d_var"],
        header=header,
        source=f"""
        uint i = thread_position_in_grid.x;
        float rm = raw_mean[i];
        float rv = raw_var[i];
        float g = cotan[i];
        float clamped = rv > 0.0f ? rv : 0.0f;
        float s_safe = clamped > 1.0e-24f ? clamped : 1.0e-24f;
        float s = clamped > 0.0f ? metal::sqrt(s_safe) : 0.0f;
        float ds_drv = (clamped > 1.0e-24f) ? (0.5f / s) : 0.0f;
        float dm = 0.0f;
        float dv = 0.0f;
        for (int k = 0; k < 11; ++k) {{
            float zk = GH11_Z[k];
            float x = rm + s * zk;
            float sig = 1.0f / (1.0f + metal::exp(-x));
            float e = metal::exp({log_range} * sig);
            float coeff = GH11_W[k] * {log_min_exp} * {log_range} * e * sig * (1.0f - sig);
            dm += coeff;
            dv += coeff * zk;
        }}
        d_mean[i] = g * dm;
        d_var[i] = g * dv * ds_drv;
        """,
    )

    @mx.custom_function
    def _gh11(rm: Any, rv: Any) -> Any:
        n = int(rm.shape[0])
        return fwd_k(
            inputs=[rm, rv],
            template=[],
            grid=(n, 1, 1),
            threadgroup=(min(256, n), 1, 1),
            output_shapes=[(n,)],
            output_dtypes=[mx.float32],
        )[0]

    @_gh11.vjp
    def _gh11_vjp(primals: Any, cotangents: Any, outputs: Any) -> tuple[Any, Any]:
        rm, rv = primals
        cot = cotangents[0] if isinstance(cotangents, (list, tuple)) else cotangents
        n = int(rm.shape[0])
        dm, dv = bwd_k(
            inputs=[rm, rv, cot],
            template=[],
            grid=(n, 1, 1),
            threadgroup=(min(256, n), 1, 1),
            output_shapes=[(n,), (n,)],
            output_dtypes=[mx.float32, mx.float32],
        )
        return dm, dv

    return _gh11


@lru_cache(maxsize=32)
def _get_raw_features_metal_fn(
    win_len: int,
    num_features: int,
    num_static: int,
    input_leak: float,
    use_summary_skip: bool,
    include_squares: bool = False,
) -> Any:
    mx = _require_mlx()
    clip_s = _f32_lit(_INPUT_SOFT_CLIP)
    leak_s = _f32_lit(input_leak)
    layer0_w = win_len * num_features + num_static
    sum_dim = 3 * num_features + 2 * num_static
    vov_dim = 2 * num_features + (3 if num_static > 0 else 0)
    tg = 64 if max(num_features, num_static) > 32 else 32
    skip_flag = 1 if use_summary_skip else 0
    sq_flag = 1 if include_squares else 0

    if num_static > 0:
        if use_summary_skip:
            static_skip_inner = f"""
                float sx = {clip_s} * exact_asinh(x / {clip_s});
                sum_raw[b * {sum_dim}u + {3 * num_features}u + j] = sx;
                sum_raw[b * {sum_dim}u + {3 * num_features + num_static}u + j] =
                    0.5f * metal::log(sx * sx + 1.0e-4f);
                sh_s[j] = bx;
            """
            static_vov_sq = (
                f"""
            vov_sq_out[vo + {2 * num_features}u] = rv_std * rv_std;
            vov_sq_out[vo + {2 * num_features + 1}u] = rv_slope * rv_slope;
            vov_sq_out[vo + {2 * num_features + 2}u] = max_dev * max_dev;
                """
                if include_squares
                else ""
            )
            static_skip_tail = f"""
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {{
            float sum_bx = 0.0f;
            for (uint j = 0; j < {num_static}u; ++j) sum_bx += sh_s[j];
            float mean_bx = sum_bx / {float(num_static):.9e}f;
            float sum_dev_sq = 0.0f;
            float max_dev = 0.0f;
            for (uint j = 0; j < {num_static}u; ++j) {{
                float dev = sh_s[j] - mean_bx;
                sum_dev_sq += dev * dev;
                max_dev = metal::fmax(max_dev, metal::fabs(dev));
            }}
            float rv_std = metal::sqrt(sum_dev_sq / {float(num_static):.9e}f + 1.0e-4f);
            float rv_slope = metal::fabs(sh_s[0] - sh_s[{num_static - 1}u]);
            uint vo = b * {vov_dim}u;
            vov_out[vo + {2 * num_features}u] = rv_std;
            vov_out[vo + {2 * num_features + 1}u] = rv_slope;
            vov_out[vo + {2 * num_features + 2}u] = max_dev;
            {static_vov_sq}
        }}
            """
        else:
            static_skip_inner = ""
            static_skip_tail = ""
        static_fb_sq = (
            f"flat_b_sq[b * {layer0_w}u + {win_len * num_features}u + j] = bx * bx;"
            if include_squares
            else ""
        )
        static_block = f"""
        for (uint j = tid; j < {num_static}u; j += {tg}u) {{
            float x = s_in[b * {num_static}u + j];
            float bx = {clip_s} * metal::tanh(x / {clip_s});
            if ({leak_s} > 0.0f) {{
                bx += {leak_s} * metal::clamp(x, -1.0e4f, 1.0e4f);
            }}
            flat_b[b * {layer0_w}u + {win_len * num_features}u + j] = bx;
            {static_fb_sq}
            {static_skip_inner}
        }}
        {static_skip_tail}
        """
    else:
        static_block = ""

    sh_decl = (
        f"threadgroup float sh_s[{max(num_static, 1)}];"
        if (num_static > 0 and use_summary_skip)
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
        win_vov_sq = (
            f"""
            vov_sq_out[v_off + f] = v0 * v0;
            vov_sq_out[v_off + {num_features}u + f] = v1 * v1;
            """
            if include_squares
            else ""
        )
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
            {win_vov_sq}
        """
    else:
        win_skip_vars = ""
        win_skip_loop = ""
        win_skip_post = ""

    win_fb_sq = f"flat_b_sq[out_base + t * {num_features}u] = bx * bx;" if include_squares else ""
    if use_summary_skip:
        output_names = (
            ["flat_b", "flat_b_sq", "sum_raw", "vov_out", "vov_sq_out"]
            if include_squares
            else ["flat_b", "sum_raw", "vov_out"]
        )
    else:
        output_names = ["flat_b", "flat_b_sq"] if include_squares else ["flat_b"]

    kernel = mx.fast.metal_kernel(
        name=f"bnn_raw_feats_{win_len}_{num_features}_{num_static}_{skip_flag}_sq{sq_flag}",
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
                {win_fb_sq}
                {win_skip_loop}
            }}
            {win_skip_post}
        }}
        {static_block}
        """,
    )

    def _run_raw(
        w_arr: Any, s_arr: Any | None, summary_mean: Any | None, summary_whiten: Any | None
    ) -> tuple[Any, Any | None, Any | None, Any | None, Any | None, Any | None]:
        b_dim = int(w_arr.shape[0])
        inputs = [w_arr, s_arr] if num_static > 0 else [w_arr]
        if use_summary_skip:
            if include_squares:
                shapes = [
                    (b_dim, layer0_w),
                    (b_dim, layer0_w),
                    (b_dim, sum_dim),
                    (b_dim, vov_dim),
                    (b_dim, vov_dim),
                ]
                dtypes = [mx.float32, mx.float32, mx.float32, mx.float32, mx.float32]
                fb, fb_sq, sum_raw, vx, vx_sq = kernel(
                    inputs=inputs,
                    template=[],
                    grid=(b_dim * tg, 1, 1),
                    threadgroup=(tg, 1, 1),
                    output_shapes=shapes,
                    output_dtypes=dtypes,
                )
                sx = (sum_raw - summary_mean) @ summary_whiten
                return fb, fb_sq, sx, sx * sx, vx, vx_sq
            shapes = [
                (b_dim, layer0_w),
                (b_dim, sum_dim),
                (b_dim, vov_dim),
            ]
            dtypes = [mx.float32, mx.float32, mx.float32]
            fb, sum_raw, vx = kernel(
                inputs=inputs,
                template=[],
                grid=(b_dim * tg, 1, 1),
                threadgroup=(tg, 1, 1),
                output_shapes=shapes,
                output_dtypes=dtypes,
            )
            sx = (sum_raw - summary_mean) @ summary_whiten
            return fb, None, sx, None, vx, None
        if include_squares:
            fb, fb_sq = kernel(
                inputs=inputs,
                template=[],
                grid=(b_dim * tg, 1, 1),
                threadgroup=(tg, 1, 1),
                output_shapes=[(b_dim, layer0_w), (b_dim, layer0_w)],
                output_dtypes=[mx.float32, mx.float32],
            )
            return fb, fb_sq, None, None, None, None
        (fb,) = kernel(
            inputs=inputs,
            template=[],
            grid=(b_dim * tg, 1, 1),
            threadgroup=(tg, 1, 1),
            output_shapes=[(b_dim, layer0_w)],
            output_dtypes=[mx.float32],
        )
        return fb, None, None, None, None, None

    return _run_raw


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
            raise ValueError("prior_std, std_floor, and variance_floor must be positive")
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
    flat_bounded_sq: Any | None = None
    summary_x: Any | None = None
    summary_x_sq: Any | None = None
    vov_x: Any | None = None
    vov_x_sq: Any | None = None

    def slice_batch(self, start: int, end: int) -> MlxPrecomputedInputs:
        return MlxPrecomputedInputs(
            flat_bounded=self.flat_bounded[start:end],
            flat_bounded_sq=(
                None if self.flat_bounded_sq is None else self.flat_bounded_sq[start:end]
            ),
            summary_x=None if self.summary_x is None else self.summary_x[start:end],
            summary_x_sq=(None if self.summary_x_sq is None else self.summary_x_sq[start:end]),
            vov_x=None if self.vov_x is None else self.vov_x[start:end],
            vov_x_sq=None if self.vov_x_sq is None else self.vov_x_sq[start:end],
        )

    def gather(self, indices: Any) -> MlxPrecomputedInputs:
        return MlxPrecomputedInputs(
            flat_bounded=self.flat_bounded[indices],
            flat_bounded_sq=(
                None if self.flat_bounded_sq is None else self.flat_bounded_sq[indices]
            ),
            summary_x=None if self.summary_x is None else self.summary_x[indices],
            summary_x_sq=(None if self.summary_x_sq is None else self.summary_x_sq[indices]),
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
        deriv_w = sech_sq_w + input_leak
        flat_var_w = (deriv_w * deriv_w * clamped_w_var).reshape(batch, -1)
    else:
        clamped_w_var = mx.zeros_like(w_arr)
        flat_var_w = mx.zeros((batch, w_arr.shape[1] * w_arr.shape[2]), dtype=mx.float32)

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
    use_metal: bool = False,
) -> Any:
    if _can_use_metal(mx, use_metal) and int(raw_mean.shape[0]) > 0:
        return _get_gh11_metal_fn(float(variance_floor))(raw_mean, raw_variance)
    std = _safe_sqrt(mx, raw_variance)[:, None]
    sig = mx.sigmoid(raw_mean[:, None] + std * z11_nodes[None, :])
    return variance_floor + math.exp(LOG_VARIANCE_MIN) * (
        mx.exp(LOG_VARIANCE_RANGE * sig) @ w11_nodes
    )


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


def _elbo_gaussian_crps_mx(
    mx: Any,
    mean: Any,
    aleatoric_variance: Any,
    epistemic_variance: Any,
    target: Any,
) -> Any:
    safe_ale = mx.maximum(aleatoric_variance, _F32_TINY)
    safe_tot = safe_ale + mx.maximum(epistemic_variance, 0.0)
    ale_std = mx.sqrt(safe_ale)
    tot_std = mx.sqrt(safe_tot)
    z = (target - mean) / tot_std
    normal_pdf = mx.exp(-0.5 * z * z) * _INV_SQRT_2PI
    erf_term = mx.erf(z * _INV_SQRT_2)
    crps_tot = tot_std * (z * erf_term + 2.0 * normal_pdf - _INV_SQRT_PI)
    return mx.mean(crps_tot + _INV_SQRT_PI * (tot_std - ale_std))


def _elbo_student_t_nll_mx(
    mx: Any,
    mean: Any,
    aleatoric_variance: Any,
    epistemic_variance: Any,
    target: Any,
    *,
    df: float,
    z7: Any,
    w7: Any,
) -> Any:
    scale_sq = ((df - 2.0) / df) * mx.maximum(aleatoric_variance, _F32_TINY)
    epi_std = _safe_sqrt(mx, epistemic_variance)[:, None]
    mu_nodes = mean[:, None] + epi_std * z7[None, :]
    diff = target[:, None] - mu_nodes
    log_norm = math.lgamma(0.5 * (df + 1.0)) - math.lgamma(0.5 * df) - 0.5 * math.log(math.pi * df)
    tail_exp = mx.log1p((diff * diff) / (df * scale_sq[:, None])) @ w7
    return mx.mean(-log_norm + 0.5 * mx.log(scale_sq) + 0.5 * (df + 1.0) * tail_exp)


def _predictive_student_t_nll_mx(
    mx: Any,
    mean: Any,
    aleatoric_variance: Any,
    epistemic_variance: Any,
    target: Any,
    *,
    df: float,
) -> Any:
    total_var = mx.maximum(aleatoric_variance, _F32_TINY) + mx.maximum(epistemic_variance, 0.0)
    scale_sq = ((df - 2.0) / df) * total_var
    diff = target - mean
    log_norm = math.lgamma(0.5 * (df + 1.0)) - math.lgamma(0.5 * df) - 0.5 * math.log(math.pi * df)
    return mx.mean(
        -log_norm
        + 0.5 * mx.log(scale_sq)
        + 0.5 * (df + 1.0) * mx.log1p((diff * diff) / (df * scale_sq))
    )


def _predictive_qlike_mx(
    mx: Any,
    mean: Any,
    total_variance: Any,
    target: Any,
    *,
    residual_sq_floor: float = 1.0e-8,
) -> Any:
    safe_var = mx.maximum(total_variance, _F32_TINY)
    err = mx.stop_gradient(target - mean)
    err_sq = mx.maximum(err * err, residual_sq_floor)
    ratio = err_sq / safe_var
    return mx.mean(ratio - mx.log(ratio) - 1.0)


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


def elbo_gaussian_crps(
    mean: Any,
    aleatoric_variance: Any,
    epistemic_variance: Any,
    target: Any,
) -> Any:
    """Closed-form E_q[CRPS(N(mu_w, sigma_ale^2), y)]."""
    return _elbo_gaussian_crps_mx(
        _require_mlx(), mean, aleatoric_variance, epistemic_variance, target
    )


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
    return _elbo_student_t_nll_mx(
        mx, mean, aleatoric_variance, epistemic_variance, target, df=df, z7=z7, w7=w7
    )


def predictive_student_t_nll(
    mean: Any,
    aleatoric_variance: Any,
    epistemic_variance: Any,
    target: Any,
    *,
    df: float = 4.5,
) -> Any:
    """Variance-matched predictive Student-t NLL on total variance ``aleatoric + epistemic``."""
    if not math.isfinite(df) or df <= 2.0:
        raise ValueError("Student-t df must be finite and strictly greater than 2")
    return _predictive_student_t_nll_mx(
        _require_mlx(), mean, aleatoric_variance, epistemic_variance, target, df=df
    )


def hybrid_gaussian_elbo_nll(
    mean: Any,
    aleatoric_variance: Any,
    epistemic_variance: Any,
    target: Any,
    *,
    elbo_weight: float = 0.5,
) -> Any:
    """Convex combination of predictive Gaussian NLL and moment-matched ELBO Gaussian NLL."""
    if not math.isfinite(elbo_weight) or not 0.0 <= elbo_weight <= 1.0:
        raise ValueError("elbo_weight must be finite and in [0, 1]")
    mx = _require_mlx()
    if elbo_weight == 0.0:
        return _predictive_gaussian_nll_mx(mx, mean, aleatoric_variance, epistemic_variance, target)
    if elbo_weight == 1.0:
        return _elbo_gaussian_nll_mx(mx, mean, aleatoric_variance, epistemic_variance, target)
    pred = _predictive_gaussian_nll_mx(mx, mean, aleatoric_variance, epistemic_variance, target)
    elbo = _elbo_gaussian_nll_mx(mx, mean, aleatoric_variance, epistemic_variance, target)
    return (1.0 - elbo_weight) * pred + elbo_weight * elbo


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
    mx = _require_mlx()
    if crps_weight == 0.0:
        return _predictive_gaussian_nll_mx(mx, mean, aleatoric_variance, epistemic_variance, target)
    if crps_weight == 1.0:
        return _elbo_gaussian_crps_mx(mx, mean, aleatoric_variance, epistemic_variance, target)
    pred = _predictive_gaussian_nll_mx(mx, mean, aleatoric_variance, epistemic_variance, target)
    crps = _elbo_gaussian_crps_mx(mx, mean, aleatoric_variance, epistemic_variance, target)
    return (1.0 - crps_weight) * pred + crps_weight * crps


def predictive_qlike_penalty(
    mean: Any,
    variance: Any,
    target: Any,
    *,
    residual_sq_floor: float = 1.0e-8,
) -> Any:
    """Mean heteroscedastic QLIKE ``E[e^2 / v - log(e^2 / v) - 1]`` with detached residual."""
    if not math.isfinite(residual_sq_floor) or residual_sq_floor <= 0.0:
        raise ValueError("residual_sq_floor must be positive and finite")
    return _predictive_qlike_mx(
        _require_mlx(), mean, variance, target, residual_sq_floor=residual_sq_floor
    )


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
    hybrid_elbo_weight: float = 0.5,
    hybrid_crps_weight: float = 0.5,
    qlike_weight: float = 0.0,
) -> Any:
    if loss_mode == "elbo_gaussian":
        base_loss = _elbo_gaussian_nll_mx(mx, mean, aleatoric_variance, epistemic_variance, target)
    elif loss_mode == "predictive_gaussian":
        base_loss = _predictive_gaussian_nll_mx(
            mx, mean, aleatoric_variance, epistemic_variance, target
        )
    elif loss_mode == "elbo_crps":
        base_loss = _elbo_gaussian_crps_mx(mx, mean, aleatoric_variance, epistemic_variance, target)
    elif loss_mode == "elbo_student_t":
        base_loss = _elbo_student_t_nll_mx(
            mx,
            mean,
            aleatoric_variance,
            epistemic_variance,
            target,
            df=student_t_df,
            z7=z7,
            w7=w7,
        )
    elif loss_mode == "predictive_student_t":
        base_loss = _predictive_student_t_nll_mx(
            mx,
            mean,
            aleatoric_variance,
            epistemic_variance,
            target,
            df=student_t_df,
        )
    elif loss_mode == "hybrid_gaussian_elbo":
        if hybrid_elbo_weight == 0.0:
            base_loss = _predictive_gaussian_nll_mx(
                mx, mean, aleatoric_variance, epistemic_variance, target
            )
        elif hybrid_elbo_weight == 1.0:
            base_loss = _elbo_gaussian_nll_mx(
                mx, mean, aleatoric_variance, epistemic_variance, target
            )
        else:
            pred = _predictive_gaussian_nll_mx(
                mx, mean, aleatoric_variance, epistemic_variance, target
            )
            elbo = _elbo_gaussian_nll_mx(mx, mean, aleatoric_variance, epistemic_variance, target)
            base_loss = (1.0 - hybrid_elbo_weight) * pred + hybrid_elbo_weight * elbo
    elif loss_mode == "hybrid_predictive_crps":
        if hybrid_crps_weight == 0.0:
            base_loss = _predictive_gaussian_nll_mx(
                mx, mean, aleatoric_variance, epistemic_variance, target
            )
        elif hybrid_crps_weight == 1.0:
            base_loss = _elbo_gaussian_crps_mx(
                mx, mean, aleatoric_variance, epistemic_variance, target
            )
        else:
            pred = _predictive_gaussian_nll_mx(
                mx, mean, aleatoric_variance, epistemic_variance, target
            )
            crps = _elbo_gaussian_crps_mx(mx, mean, aleatoric_variance, epistemic_variance, target)
            base_loss = (1.0 - hybrid_crps_weight) * pred + hybrid_crps_weight * crps
    else:
        raise ValueError(f"unsupported loss_mode: {loss_mode!r}")

    if qlike_weight > 0.0:
        total_var = mx.maximum(aleatoric_variance, _F32_TINY) + mx.maximum(epistemic_variance, 0.0)
        return base_loss + qlike_weight * _predictive_qlike_mx(mx, mean, total_var, target)
    return base_loss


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
    flat_bounded_sq: Any | None,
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
    use_metal: bool = False,
    free_bits_per_neuron: float = 0.0,
) -> tuple[Any, Any, Any, Any]:
    """Tuple-indexed analytical forward + KL avoiding dict traversal in compiled steps."""
    value = flat_bounded
    value_sq = flat_bounded * flat_bounded if flat_bounded_sq is None else flat_bounded_sq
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
        sx_sq = summary_x * summary_x if summary_x_sq is None else summary_x_sq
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
        vx_sq = vov_x * vov_x if vov_x_sq is None else vov_x_sq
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
    )
    epistemic = mx.maximum(raw_epistemic, 0.0)
    return mean_col, aleatoric, epistemic, total_kl


def _forward_precomputed_train(
    mx: Any,
    params: dict[str, Any],
    priors: dict[str, Any],
    flat_bounded: Any,
    flat_bounded_sq: Any | None,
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
    use_metal: bool = False,
    free_bits_per_neuron: float = 0.0,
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
        use_metal=use_metal,
        free_bits_per_neuron=free_bits_per_neuron,
    )


def _forward_eval_cached_tuple(
    mx: Any,
    cache_tup: Sequence[Any],
    flat_bounded: Any,
    flat_bounded_sq: Any | None,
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
    use_metal: bool = False,
) -> tuple[Any, Any, Any, Any]:
    value = flat_bounded
    value_sq = flat_bounded * flat_bounded if flat_bounded_sq is None else flat_bounded_sq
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
        sx_sq = summary_x * summary_x if summary_x_sq is None else summary_x_sq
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
        vx_sq = vov_x * vov_x if vov_x_sq is None else vov_x_sq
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
        self._compiled_eval_selection: dict[tuple[Any, ...], Any] = {}
        self._compiled_train_steps: dict[tuple[Any, ...], Any] = {}
        self._compiled_tuple_train_steps: dict[tuple[Any, ...], Any] = {}
        self._compiled_tuple_k_train_steps: dict[tuple[Any, ...], Any] = {}
        self._compiled_tuple_ngvi_train_steps: dict[tuple[Any, ...], Any] = {}
        self._compiled_tuple_k_ngvi_train_steps: dict[tuple[Any, ...], Any] = {}
        self._compiled_epoch_gather: dict[tuple[bool, bool, str], Any] = {}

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

        def _init_weights(std: float) -> np.ndarray:
            shape = (out_features, in_features)
            u1 = np.clip(self._rng.uniform(0.0, 1.0, size=shape), 1e-7, 1.0 - 1e-7)
            u2 = self._rng.uniform(0.0, 2.0 * math.pi, size=shape)
            return (std * np.sqrt(-2.0 * np.log(u1)) * np.cos(u2)).astype(np.float32)

        if zero_mu:
            w_mu_np = np.zeros((out_features, in_features), dtype=np.float32)
            b_mu_np = np.zeros((out_features,), dtype=np.float32)
        elif is_output:
            w_mu_np = _init_weights(0.05 * fan_std)
            b_mu_np = np.zeros((out_features,), dtype=np.float32)
            if out_features >= 2:
                p0 = (0.0 - LOG_VARIANCE_MIN) / LOG_VARIANCE_RANGE
                b_mu_np[1] = math.log(p0 / (1.0 - p0))
        else:
            w_mu_np = _init_weights(fan_std)
            b_mu_np = self._rng.uniform(-1.0, 1.0, size=(out_features,)).astype(np.float32)

        self.params[f"{prefix}_w_mu"] = mx.array(w_mu_np, dtype=mx.float32)
        self.params[f"{prefix}_w_rho"] = mx.full(
            (out_features, in_features), float(rho_init), dtype=mx.float32
        )
        self.params[f"{prefix}_b_mu"] = mx.array(b_mu_np, dtype=mx.float32)
        self.params[f"{prefix}_b_rho"] = mx.full((out_features,), float(rho_init), dtype=mx.float32)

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
            "has_prior_std_map": False,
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
                    cache[f"{prefix}_w_mu_t"],
                    cache[f"{prefix}_b_mu"],
                    cache[f"{prefix}_w_var_t"],
                    cache[f"{prefix}_b_var"],
                    cache[f"{prefix}_var_pair_t"],
                )
            )
        if self.utri_idx_i is not None and self.utri_idx_j is not None:
            items.extend((cache["p_utri_t"], cache["w_out_utri_t"]))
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
            second_moment = w_mu * w_mu + w_var
            cache[f"{prefix}_w_mu_t"] = mx.contiguous(w_mu.T)
            cache[f"{prefix}_b_mu"] = b_mu
            cache[f"{prefix}_w_var_t"] = mx.contiguous(w_var.T)
            cache[f"{prefix}_b_var"] = b_var
            cache[f"{prefix}_var_pair_t"] = mx.contiguous(
                mx.concatenate([second_moment, w_var], axis=1).T
            )
        if self.utri_idx_i is not None and self.utri_idx_j is not None:
            pen_prefix = f"bnn_{self.num_bnn_layers - 2}"
            out_prefix = f"bnn_{self.num_bnn_layers - 1}"
            w_pen = self.params[f"{pen_prefix}_w_mu"]
            w_out = self.params[f"{out_prefix}_w_mu"]
            cache["p_utri_t"] = mx.contiguous((w_pen[self.utri_idx_i] * w_pen[self.utri_idx_j]).T)
            cache["w_out_utri_t"] = mx.contiguous(
                (w_out[:, self.utri_idx_i] * w_out[:, self.utri_idx_j]).T
            )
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
            if f"{pt_prefix}.weight_prior_std_map" in state_dict:
                std_map_np = _to_np(state_dict[f"{pt_prefix}.weight_prior_std_map"]).astype(
                    np.float32
                )
                p_var_map = std_map_np * std_map_np
                self.priors[f"{prefix}_inv_w"] = mx.array(1.0 / p_var_map, dtype=mx.float32)
                self.priors[f"{prefix}_log_w"] = mx.array(np.log(p_var_map), dtype=mx.float32)
                self.priors[f"{prefix}_w_prior_std_map"] = mx.array(std_map_np, dtype=mx.float32)
                self._layer_meta[prefix]["has_prior_std_map"] = True
            elif f"{pt_prefix}.prior_std" in state_dict:
                p_std = float(_to_np(state_dict[f"{pt_prefix}.prior_std"]).item())
                p_var = p_std * p_std
                self.priors[f"{prefix}_inv_w"] = mx.array(1.0 / p_var, dtype=mx.float32)
                self.priors[f"{prefix}_log_w"] = mx.array(math.log(p_var), dtype=mx.float32)
                self.priors.pop(f"{prefix}_w_prior_std_map", None)
                self._layer_meta[prefix]["prior_std"] = p_std
                self._layer_meta[prefix]["has_prior_std_map"] = False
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
                if f"{pt_prefix}.weight_prior_std_map" in state_dict:
                    std_map_np = _to_np(state_dict[f"{pt_prefix}.weight_prior_std_map"]).astype(
                        np.float32
                    )
                    p_var_map = std_map_np * std_map_np
                    self.priors[f"{prefix}_inv_w"] = mx.array(1.0 / p_var_map, dtype=mx.float32)
                    self.priors[f"{prefix}_log_w"] = mx.array(np.log(p_var_map), dtype=mx.float32)
                    self.priors[f"{prefix}_w_prior_std_map"] = mx.array(
                        std_map_np, dtype=mx.float32
                    )
                    self._layer_meta[prefix]["has_prior_std_map"] = True
                elif f"{pt_prefix}.prior_std" in state_dict:
                    p_std = float(_to_np(state_dict[f"{pt_prefix}.prior_std"]).item())
                    p_var = p_std * p_std
                    self.priors[f"{prefix}_inv_w"] = mx.array(1.0 / p_var, dtype=mx.float32)
                    self.priors[f"{prefix}_log_w"] = mx.array(math.log(p_var), dtype=mx.float32)
                    self.priors.pop(f"{prefix}_w_prior_std_map", None)
                    self._layer_meta[prefix]["prior_std"] = p_std
                    self._layer_meta[prefix]["has_prior_std_map"] = False
                if f"{pt_prefix}.weight_prior_mean" in state_dict:
                    self.priors[f"{prefix}_w_prior_mean"] = mx.array(
                        _to_np(state_dict[f"{pt_prefix}.weight_prior_mean"]),
                        dtype=mx.float32,
                    )
            if "summary_mean" in state_dict and "summary_whiten" in state_dict:
                self.summary_mean = mx.array(_to_np(state_dict["summary_mean"]), dtype=mx.float32)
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
                out[f"{pt_prefix}.weight_rho"] = np.array(self.params[f"{prefix}_w_rho"])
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
                raise ValueError(f"expected 0 static features, got {tuple(static_inputs.shape)}")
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
        chunk_size: int = 16384,
    ) -> None:
        """Fit centered ZCA Mahalanobis whitening via chunked accumulation (float64 cov)."""
        if not self.config.use_summary_skip:
            return
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        n_rows = len(window_inputs)
        if n_rows < 2:
            return
        mx = self.mx
        use_gpu = n_rows >= 1024 and mx.metal.is_available()
        d_sum = self.config.summary_dim
        sum_s = np.zeros((d_sum,), dtype=np.float64)
        sum_ss = np.zeros((d_sum, d_sum), dtype=np.float64)

        for start in range(0, n_rows, chunk_size):
            end = min(n_rows, start + chunk_size)
            w_slice = window_inputs[start:end]
            s_slice = None if static_inputs is None else static_inputs[start:end]
            if use_gpu:
                w_arr, s_arr = self._validate_inputs_np_or_mx(w_slice, s_slice)
                with mx.stream(mx.gpu):
                    win_skip = _skip_source(mx, w_arr)
                    static_skip = _skip_source(mx, s_arr) if s_arr is not None else None
                    summary_mx = _summary_features_mx(mx, win_skip, static_skip)
                mx.eval(summary_mx)
                s_chunk_64 = np.array(summary_mx, dtype=np.float64)
                del w_arr, s_arr, win_skip, static_skip, summary_mx
            else:
                w_np = np.asarray(w_slice, dtype=np.float64)
                w_skip = _INPUT_SOFT_CLIP * np.arcsinh(w_np / _INPUT_SOFT_CLIP)
                win_mean = w_skip.mean(axis=1)
                win_log_rms = 0.5 * np.log(np.mean(w_skip * w_skip, axis=1) + 1e-4)
                win_latest = w_skip[:, -1, :]
                if self.config.num_static_features > 0:
                    if s_slice is None:
                        raise ValueError("static_inputs required when num_static_features > 0")
                    s_np = np.asarray(s_slice, dtype=np.float64)
                    s_skip = _INPUT_SOFT_CLIP * np.arcsinh(s_np / _INPUT_SOFT_CLIP)
                    s_log_rms = 0.5 * np.log(s_skip * s_skip + 1e-4)
                    s_chunk_64 = np.concatenate(
                        [win_mean, win_log_rms, win_latest, s_skip, s_log_rms], axis=-1
                    )
                else:
                    s_chunk_64 = np.concatenate([win_mean, win_log_rms, win_latest], axis=-1)
            sum_s += s_chunk_64.sum(axis=0)
            sum_ss += s_chunk_64.T @ s_chunk_64

        s_mean_1d = sum_s / float(n_rows)
        s_mean = s_mean_1d[None, :]
        cov = (
            sum_ss / float(n_rows)
            - np.outer(s_mean_1d, s_mean_1d)
            + reg * np.eye(d_sum, dtype=np.float64)
        )
        cov = 0.5 * (cov + cov.T)
        eigvals, eigvecs = np.linalg.eigh(cov)
        inv_sqrt = 1.0 / np.sqrt(np.maximum(eigvals, reg))
        whiten = (eigvecs * inv_sqrt[None, :]) @ eigvecs.T

        self.summary_mean = mx.array(s_mean.squeeze(0).astype(np.float32), dtype=mx.float32)
        self.summary_whiten = mx.array(whiten.astype(np.float32), dtype=mx.float32)
        mx.eval(self.summary_mean, self.summary_whiten)

    def precompute_inputs(
        self,
        window_inputs: np.ndarray | Any,
        static_inputs: np.ndarray | Any | None = None,
        *,
        device: str = "auto",
        include_squares: bool = False,
        chunk_size: int = 32768,
    ) -> MlxPrecomputedInputs:
        """Transform dataset inputs once outside multi-epoch training/eval loops."""
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        mx = self.mx
        stream = _resolve_stream(mx, device)

        def _precompute_chunk(w_slice: Any, s_slice: Any | None) -> MlxPrecomputedInputs:
            w_arr, s_arr = self._validate_inputs_np_or_mx(w_slice, s_slice)
            use_raw_metal = (
                stream != mx.cpu
                and mx.metal.is_available()
                and int(w_arr.shape[0]) > 0
                and self.config.num_static_features <= 256
            )
            with mx.stream(stream):
                if use_raw_metal:
                    raw_fn = _get_raw_features_metal_fn(
                        self.config.window_size,
                        self.config.num_features,
                        self.config.num_static_features,
                        self.config.input_leak,
                        self.config.use_summary_skip,
                        include_squares=include_squares,
                    )
                    flat_bounded, flat_bounded_sq, summary_x, summary_x_sq, vov_x, vov_x_sq = (
                        raw_fn(w_arr, s_arr, self.summary_mean, self.summary_whiten)
                    )
                else:
                    bounded_win = _bound_inputs(mx, w_arr, self.config.input_leak)
                    flat_win = bounded_win.reshape(w_arr.shape[0], -1)
                    if s_arr is not None:
                        bounded_static = _bound_inputs(mx, s_arr, self.config.input_leak)
                        flat_bounded = mx.concatenate([flat_win, bounded_static], axis=-1)
                    else:
                        bounded_static = None
                        flat_bounded = flat_win
                    flat_bounded_sq = flat_bounded * flat_bounded if include_squares else None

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
                        summary_x_sq = summary_x * summary_x if include_squares else None
                        vov_x = _vov_features_mx(mx, bounded_win, bounded_static)
                        vov_x_sq = vov_x * vov_x if include_squares else None

            to_eval = [
                arr
                for arr in (
                    flat_bounded,
                    flat_bounded_sq,
                    summary_x,
                    summary_x_sq,
                    vov_x,
                    vov_x_sq,
                )
                if arr is not None
            ]
            mx.eval(*to_eval)
            return MlxPrecomputedInputs(
                flat_bounded=flat_bounded,
                flat_bounded_sq=flat_bounded_sq,
                summary_x=summary_x,
                summary_x_sq=summary_x_sq,
                vov_x=vov_x,
                vov_x_sq=vov_x_sq,
            )

        n_rows = len(window_inputs)
        if n_rows <= chunk_size:
            return _precompute_chunk(window_inputs, static_inputs)

        chunks: list[MlxPrecomputedInputs] = []
        for start in range(0, n_rows, chunk_size):
            end = min(n_rows, start + chunk_size)
            s_slice = None if static_inputs is None else static_inputs[start:end]
            chunks.append(_precompute_chunk(window_inputs[start:end], s_slice))

        with mx.stream(stream):
            flat_bounded = mx.concatenate([c.flat_bounded for c in chunks], axis=0)
            flat_bounded_sq = (
                mx.concatenate([c.flat_bounded_sq for c in chunks], axis=0)
                if chunks[0].flat_bounded_sq is not None
                else None
            )
            summary_x = (
                mx.concatenate([c.summary_x for c in chunks], axis=0)
                if chunks[0].summary_x is not None
                else None
            )
            summary_x_sq = (
                mx.concatenate([c.summary_x_sq for c in chunks], axis=0)
                if chunks[0].summary_x_sq is not None
                else None
            )
            vov_x = (
                mx.concatenate([c.vov_x for c in chunks], axis=0)
                if chunks[0].vov_x is not None
                else None
            )
            vov_x_sq = (
                mx.concatenate([c.vov_x_sq for c in chunks], axis=0)
                if chunks[0].vov_x_sq is not None
                else None
            )
        to_eval = [
            arr
            for arr in (
                flat_bounded,
                flat_bounded_sq,
                summary_x,
                summary_x_sq,
                vov_x,
                vov_x_sq,
            )
            if arr is not None
        ]
        mx.eval(*to_eval)
        chunks.clear()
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
        use_metal = device_key == "gpu" and mx.metal.is_available()
        use_raw_metal = (
            use_metal and not has_w_var and not has_s_var and cfg.num_static_features <= 256
        )
        raw_fn = (
            _get_raw_features_metal_fn(
                cfg.window_size,
                cfg.num_features,
                cfg.num_static_features,
                cfg.input_leak,
                cfg.use_summary_skip,
                include_squares=False,
            )
            if use_raw_metal
            else None
        )

        def _predict_raw(
            cache_tup: tuple[Any, ...],
            w_arr: Any,
            s_arr: Any | None,
            summary_mean: Any | None,
            summary_whiten: Any | None,
            w_var_arr: Any | None,
            s_var_arr: Any | None,
        ) -> tuple[Any, Any, Any, Any]:
            if raw_fn is not None and int(w_arr.shape[0]) > 0:
                flat_bounded, flat_bounded_sq, summary_x, summary_x_sq, vov_x, vov_x_sq = raw_fn(
                    w_arr, s_arr, summary_mean, summary_whiten
                )
                flat_var, summary_var = None, None
            else:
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
                    summary_raw = _summary_features_mx(mx, win_skip, static_skip) - summary_mean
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
                use_metal=use_metal,
            )

        def _predict_raw_no_var(
            cache_tup: tuple[Any, ...],
            w_arr: Any,
            s_arr: Any | None,
            summary_mean: Any | None,
            summary_whiten: Any | None,
        ) -> tuple[Any, Any, Any, Any]:
            return _predict_raw(cache_tup, w_arr, s_arr, summary_mean, summary_whiten, None, None)

        compiled = mx.compile(_predict_raw if (has_w_var or has_s_var) else _predict_raw_no_var)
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
        use_metal = device_key == "gpu" and mx.metal.is_available()

        def _predict_pre(
            cache_tup: tuple[Any, ...],
            flat_bounded: Any,
            flat_bounded_sq: Any | None,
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
                use_metal=use_metal,
            )

        compiled = mx.compile(_predict_pre)
        self._compiled_precomputed_predict[device_key] = compiled
        return compiled

    def _get_compiled_eval_selection(
        self,
        *,
        loss_mode: str,
        student_t_df: float,
        hybrid_crps_weight: float = 0.5,
        device_key: str,
    ) -> Any:
        cache_key = (loss_mode, float(student_t_df), float(hybrid_crps_weight), device_key)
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
        use_metal = device_key == "gpu" and mx.metal.is_available()
        df = float(student_t_df)
        crps_w = float(hybrid_crps_weight)
        t_log_norm = (
            math.lgamma(0.5 * (df + 1.0)) - math.lgamma(0.5 * df) - 0.5 * math.log(math.pi * df)
        )

        def _eval_sel(
            cache_tup: tuple[Any, ...],
            flat_bounded: Any,
            flat_bounded_sq: Any | None,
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
                use_metal=use_metal,
            )
            safe_var = mx.maximum(tot, _F32_TINY)
            diff = target - mean
            diff_sq = diff * diff
            batch_nll = 0.5 * (_LOG_TWO_PI + mx.log(safe_var) + diff_sq / safe_var)
            nll_sum = mx.sum(batch_nll)
            if loss_mode in ("elbo_gaussian", "predictive_gaussian", "hybrid_gaussian_elbo"):
                sel_sum = nll_sum
            elif loss_mode in ("elbo_student_t", "predictive_student_t"):
                scale_sq = ((df - 2.0) / df) * safe_var
                batch_t = (
                    -t_log_norm
                    + 0.5 * mx.log(scale_sq)
                    + 0.5 * (df + 1.0) * mx.log1p(diff_sq / (df * scale_sq))
                )
                sel_sum = mx.sum(batch_t)
            elif loss_mode == "elbo_crps":
                tot_std = mx.sqrt(safe_var)
                z = diff / tot_std
                normal_pdf = mx.exp(-0.5 * z * z) * _INV_SQRT_2PI
                erf_term = mx.erf(z * _INV_SQRT_2)
                batch_crps = tot_std * (z * erf_term + 2.0 * normal_pdf - _INV_SQRT_PI)
                sel_sum = mx.sum(batch_crps)
            elif loss_mode == "hybrid_predictive_crps":
                tot_std = mx.sqrt(safe_var)
                z = diff / tot_std
                normal_pdf = mx.exp(-0.5 * z * z) * _INV_SQRT_2PI
                erf_term = mx.erf(z * _INV_SQRT_2)
                batch_crps = tot_std * (z * erf_term + 2.0 * normal_pdf - _INV_SQRT_PI)
                sel_sum = (1.0 - crps_w) * nll_sum + crps_w * mx.sum(batch_crps)
            else:
                raise ValueError(f"unsupported loss_mode: {loss_mode!r}")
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
                else mx.array(np.asarray(window_variance, dtype=np.float32), dtype=mx.float32)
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
                else mx.array(np.asarray(static_variance, dtype=np.float32), dtype=mx.float32)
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
                    use_metal=(device_key == "gpu"),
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
        stream = _resolve_stream(mx, device, batch_size=int(precomputed.flat_bounded.shape[0]))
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

    def kl_divergence(self, *, free_bits_per_neuron: float = 0.0) -> Any:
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
                free_bits_per_neuron=free_bits_per_neuron,
            )
            total_kl = total_kl + layer_kl
        mx.eval(total_kl)
        return total_kl

    def eb_update(
        self,
        beta: float = 1.0,
        *,
        eb_prior_floor: float = 0.0,
        hidden_prior_floors: Sequence[float] | None = None,
    ) -> list[float]:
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
        floor = float(eb_prior_floor)
        hidden_count = max(self.num_bnn_layers - 1, 0)
        new_stds: list[float] = []
        to_eval: list[Any] = []
        for idx, prefix in enumerate(self._layer_keys):
            meta = self._layer_meta[prefix]
            if meta.get("has_prior_std_map", False):
                new_stds.append(float(meta["prior_std"]))
                continue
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
            layer_floor = (
                min(floor, float(hidden_prior_floors[idx]))
                if hidden_prior_floors is not None and idx < hidden_count
                else floor
            )
            if floor > 0.0 and new_std < layer_floor:
                new_std = layer_floor
                lambda_new = layer_floor * layer_floor
            meta["prior_std"] = new_std
            inv_arr = mx.array(1.0 / lambda_new, dtype=mx.float32)
            log_arr = mx.array(math.log(lambda_new), dtype=mx.float32)
            self.priors[f"{prefix}_inv_w"] = inv_arr
            self.priors[f"{prefix}_log_w"] = log_arr
            to_eval.extend((inv_arr, log_arr))
            new_stds.append(new_std)
        if to_eval:
            mx.eval(*to_eval)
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
        hybrid_elbo_weight: float = 0.5,
        hybrid_crps_weight: float = 0.5,
        qlike_weight: float = 0.0,
        free_bits_per_neuron: float = 0.0,
    ) -> tuple[float, float, float, dict[str, np.ndarray]]:
        """Evaluate objective loss + KL and return parameter gradients (unclipped, for parity)."""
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
        use_metal = mx.default_device() == mx.gpu and mx.metal.is_available()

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
                use_metal=use_metal,
                free_bits_per_neuron=free_bits_per_neuron,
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
                hybrid_elbo_weight=hybrid_elbo_weight,
                hybrid_crps_weight=hybrid_crps_weight,
                qlike_weight=qlike_weight,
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
            flat_bounded_sq: Any | None,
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
            flat_bounded_sq: Any | None,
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

    def _get_compiled_epoch_gather(
        self,
        *,
        use_summary_skip: bool,
        include_squares: bool = False,
        device_key: str,
    ) -> Any:
        cache_key = (use_summary_skip, include_squares, device_key)
        fn = self._compiled_epoch_gather.get(cache_key)
        if fn is not None:
            return fn
        mx = self.mx

        if use_summary_skip and include_squares:

            def _gather_with_skip_sq(
                flat_bounded: Any,
                flat_bounded_sq: Any,
                summary_x: Any,
                summary_x_sq: Any,
                vov_x: Any,
                vov_x_sq: Any,
                target: Any,
                perm: Any,
            ) -> tuple[Any, Any, Any, Any, Any, Any, Any]:
                return (
                    flat_bounded[perm],
                    flat_bounded_sq[perm],
                    summary_x[perm],
                    summary_x_sq[perm],
                    vov_x[perm],
                    vov_x_sq[perm],
                    target[perm],
                )

            compiled = mx.compile(_gather_with_skip_sq)
        elif use_summary_skip:

            def _gather_with_skip(
                flat_bounded: Any,
                summary_x: Any,
                vov_x: Any,
                target: Any,
                perm: Any,
            ) -> tuple[Any, Any, Any, Any]:
                return (
                    flat_bounded[perm],
                    summary_x[perm],
                    vov_x[perm],
                    target[perm],
                )

            compiled = mx.compile(_gather_with_skip)
        elif include_squares:

            def _gather_no_skip_sq(
                flat_bounded: Any,
                flat_bounded_sq: Any,
                target: Any,
                perm: Any,
            ) -> tuple[Any, Any, Any]:
                return flat_bounded[perm], flat_bounded_sq[perm], target[perm]

            compiled = mx.compile(_gather_no_skip_sq)
        else:

            def _gather_no_skip(
                flat_bounded: Any,
                target: Any,
                perm: Any,
            ) -> tuple[Any, Any]:
                return flat_bounded[perm], target[perm]

            compiled = mx.compile(_gather_no_skip)

        self._compiled_epoch_gather[cache_key] = compiled
        return compiled

    def _build_tuple_step_core(
        self,
        *,
        loss_mode: str,
        student_t_df: float,
        gradient_clip: float,
        compute_kl: bool,
        device_key: str = "gpu",
        hybrid_elbo_weight: float = 0.5,
        hybrid_crps_weight: float = 0.5,
        qlike_weight: float = 0.0,
        free_bits_per_neuron: float = 0.0,
        optimizer: str = "adamw",
        muon_lr_scale: float = 1.0,
        skip_mu_lr_scale: float = 3.0,
        rho_lr_scale: float = 2.0,
        curvature_batch_scale: float = 256.0,
        min_prior_std_ratio: float = _NGVI_MIN_PRIOR_STD_RATIO,
    ) -> Any:
        mx = self.mx
        cfg = self.config
        num_layers = self.num_bnn_layers
        utri_i = self.utri_idx_i
        utri_j = self.utri_idx_j
        z11 = self._z11_nodes
        w11 = self._w11_nodes
        z7 = self._z7_nodes
        w7 = self._w7_nodes
        use_metal = device_key == "gpu" and mx.metal.is_available()
        param_keys = self._param_key_order()
        n_params = len(param_keys)
        n_layers = len(self._layer_keys)
        use_muon = optimizer in ("muon", "muon_ngvi")
        use_ngvi = optimizer in ("ngvi", "muon_ngvi")
        is_muon_flags = tuple(
            use_muon
            and k.startswith("bnn_")
            and not k.startswith(f"bnn_{num_layers - 1}_")
            and k.endswith("_w_mu")
            for k in param_keys
        )
        param_shapes = tuple(tuple(int(d) for d in self.params[k].shape) for k in param_keys)
        lr_scales = tuple(
            _layer_lr_scale(
                k,
                skip_mu_lr_scale=skip_mu_lr_scale,
                rho_lr_scale=rho_lr_scale,
                is_muon=is_muon_flags[idx],
                muon_lr_scale=muon_lr_scale,
            )
            for idx, k in enumerate(param_keys)
        )
        beta1 = 0.9
        beta2 = 0.999
        eps = 1e-8
        muon_momentum = 0.95
        ngvi_beta2 = 0.99
        ngvi_precision_ema = 0.02

        def _loss_and_clipped_grads(
            param_tup: tuple[Any, ...],
            prior_tup: tuple[Any, ...],
            prior_mean_tup: tuple[Any | None, ...],
            beta_over_eff: Any,
            flat_bounded: Any,
            flat_bounded_sq: Any | None,
            summary_x: Any | None,
            summary_x_sq: Any | None,
            vov_x: Any | None,
            vov_x_sq: Any | None,
            target: Any,
        ) -> tuple[Any, Any, Any, list[Any]]:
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
                    use_metal=use_metal,
                    free_bits_per_neuron=free_bits_per_neuron,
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
                    hybrid_elbo_weight=hybrid_elbo_weight,
                    hybrid_crps_weight=hybrid_crps_weight,
                    qlike_weight=qlike_weight,
                )
                obj = nll + beta_over_eff * kl if compute_kl else nll
                return obj, (nll, kl)

            (obj, (nll, kl)), grads = mx.value_and_grad(_loss_inner)(param_tup)
            if gradient_clip > 0.0:
                total_sq = mx.array(0.0, dtype=mx.float32)
                for g in grads:
                    total_sq = total_sq + mx.sum(g * g)
                clip_coef = mx.minimum(gradient_clip / (mx.sqrt(total_sq) + 1e-6), 1.0)
                clipped = [g * clip_coef for g in grads]
            else:
                clipped = list(grads)
            return obj, nll, kl, clipped

        if not use_ngvi:

            def _step_core_adam_muon(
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
                flat_bounded_sq: Any | None,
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
                obj, nll, kl, grads = _loss_and_clipped_grads(
                    param_tup,
                    prior_tup,
                    prior_mean_tup,
                    beta_over_eff,
                    flat_bounded,
                    flat_bounded_sq,
                    summary_x,
                    summary_x_sq,
                    vov_x,
                    vov_x_sq,
                    target,
                )
                next_b1_pow = b1_pow * beta1
                next_b2_pow = b2_pow * beta2
                bias_corr1 = 1.0 - next_b1_pow
                bias_corr2_sqrt = mx.sqrt(1.0 - next_b2_pow)

                new_p: list[Any] = []
                new_m: list[Any] = []
                new_v: list[Any] = []
                for idx in range(n_params):
                    g = grads[idx]
                    if is_muon_flags[idx]:
                        rows, cols = param_shapes[idx]
                        buf = muon_momentum * m_tup[idx] + g
                        upd = g + muon_momentum * buf
                        ortho = _newton_schulz_5_mx(mx, upd, rows=rows, cols=cols)
                        aspect = 0.2 * math.sqrt(float(max(rows, cols)))
                        new_p.append(param_tup[idx] - (lr * lr_scales[idx] * aspect) * ortho)
                        new_m.append(buf)
                        new_v.append(v_tup[idx])
                    else:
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

            return _step_core_adam_muon

        def _step_core_ngvi(
            param_tup: tuple[Any, ...],
            prior_tup: tuple[Any, ...],
            prior_mean_tup: tuple[Any | None, ...],
            m_tup: tuple[Any, ...],
            v_tup: tuple[Any, ...],
            curv_tup: tuple[Any, ...],
            prec_tup: tuple[Any, ...],
            b1_pow: Any,
            b2_pow: Any,
            ngvi_b2_pow: Any,
            lr: Any,
            beta_over_eff: Any,
            flat_bounded: Any,
            flat_bounded_sq: Any | None,
            summary_x: Any | None,
            summary_x_sq: Any | None,
            vov_x: Any | None,
            vov_x_sq: Any | None,
            target: Any,
        ) -> tuple[
            tuple[Any, ...],
            tuple[Any, ...],
            tuple[Any, ...],
            tuple[Any, ...],
            tuple[Any, ...],
            Any,
            Any,
            Any,
            Any,
            Any,
            Any,
        ]:
            obj, nll, kl, grads = _loss_and_clipped_grads(
                param_tup,
                prior_tup,
                prior_mean_tup,
                beta_over_eff,
                flat_bounded,
                flat_bounded_sq,
                summary_x,
                summary_x_sq,
                vov_x,
                vov_x_sq,
                target,
            )
            next_b1_pow = b1_pow * beta1
            next_b2_pow = b2_pow * beta2
            next_ngvi_b2_pow = ngvi_b2_pow * ngvi_beta2
            bias_corr1 = 1.0 - next_b1_pow
            bias_corr2 = 1.0 - next_b2_pow
            ngvi_bias_corr2 = 1.0 - next_ngvi_b2_pow

            new_p: list[Any] = [None] * n_params
            new_m: list[Any] = list(m_tup)
            new_v: list[Any] = list(v_tup)
            new_curv: list[Any] = list(curv_tup)
            new_prec: list[Any] = list(prec_tup)

            for layer_i in range(n_layers):
                base = layer_i * 4
                pairs = (
                    (base, base + 1, prior_tup[base], prior_mean_tup[layer_i]),
                    (base + 2, base + 3, prior_tup[base + 2], None),
                )
                for mu_idx, rho_idx, inv_pv, p_mean in pairs:
                    g_mu = grads[mu_idx]
                    cur_mu = param_tup[mu_idx]
                    if is_muon_flags[mu_idx]:
                        rows, cols = param_shapes[mu_idx]
                        buf = muon_momentum * m_tup[mu_idx] + g_mu
                        upd = g_mu + muon_momentum * buf
                        ortho = _newton_schulz_5_mx(mx, upd, rows=rows, cols=cols)
                        aspect = 0.2 * math.sqrt(float(max(rows, cols)))
                        updated_mu = cur_mu - (lr * lr_scales[mu_idx] * aspect) * ortho
                        prec_k, curv_k, updated_rho = _ngvi_update_precision_mx(
                            mx,
                            updated_mu,
                            g_mu,
                            curv_tup[mu_idx],
                            prec_tup[mu_idx],
                            inv_pv,
                            p_mean,
                            kl_scale=beta_over_eff,
                            ngvi_bias_corr2=ngvi_bias_corr2,
                            curvature_batch_scale=curvature_batch_scale,
                            ngvi_beta2=ngvi_beta2,
                            precision_ema=ngvi_precision_ema,
                            std_floor=cfg.std_floor,
                            min_prior_std_ratio=min_prior_std_ratio,
                        )
                        m_next = buf
                        v_next = v_tup[mu_idx]
                    else:
                        prec_k, curv_k, updated_rho = _ngvi_update_precision_mx(
                            mx,
                            cur_mu,
                            g_mu,
                            curv_tup[mu_idx],
                            prec_tup[mu_idx],
                            inv_pv,
                            p_mean,
                            kl_scale=beta_over_eff,
                            ngvi_bias_corr2=ngvi_bias_corr2,
                            curvature_batch_scale=curvature_batch_scale,
                            ngvi_beta2=ngvi_beta2,
                            precision_ema=ngvi_precision_ema,
                            std_floor=cfg.std_floor,
                            min_prior_std_ratio=min_prior_std_ratio,
                        )
                        updated_mu, m_next, v_next = _ngvi_update_mu_mx(
                            mx,
                            cur_mu,
                            g_mu,
                            m_tup[mu_idx],
                            v_tup[mu_idx],
                            inv_pv,
                            lr=lr * lr_scales[mu_idx],
                            kl_scale=beta_over_eff,
                            bias_corr1=bias_corr1,
                            bias_corr2=bias_corr2,
                            beta1=beta1,
                            beta2=beta2,
                            eps=eps,
                        )
                    new_p[mu_idx] = updated_mu
                    new_p[rho_idx] = updated_rho
                    new_m[mu_idx] = m_next
                    new_v[mu_idx] = v_next
                    new_curv[mu_idx] = curv_k
                    new_prec[mu_idx] = prec_k

            return (
                tuple(new_p),
                tuple(new_m),
                tuple(new_v),
                tuple(new_curv),
                tuple(new_prec),
                next_b1_pow,
                next_b2_pow,
                next_ngvi_b2_pow,
                nll,
                kl,
                obj,
            )

        return _step_core_ngvi

    def _get_compiled_tuple_train_step(
        self,
        *,
        loss_mode: str,
        student_t_df: float,
        gradient_clip: float,
        compute_kl: bool,
        has_prior_means: bool,
        device_key: str,
        hybrid_elbo_weight: float = 0.5,
        hybrid_crps_weight: float = 0.5,
        qlike_weight: float = 0.0,
        free_bits_per_neuron: float = 0.0,
        optimizer: str = "adamw",
        muon_lr_scale: float = 1.0,
        skip_mu_lr_scale: float = 3.0,
        rho_lr_scale: float = 2.0,
    ) -> Any:
        cache_key = (
            loss_mode,
            float(student_t_df),
            float(hybrid_elbo_weight),
            float(hybrid_crps_weight),
            float(qlike_weight),
            float(free_bits_per_neuron),
            optimizer,
            float(muon_lr_scale),
            float(skip_mu_lr_scale),
            float(rho_lr_scale),
            float(gradient_clip),
            compute_kl,
            has_prior_means,
            device_key,
        )
        fn = self._compiled_tuple_train_steps.get(cache_key)
        if fn is not None:
            return fn

        mx = self.mx
        empty_pm = tuple(None for _ in self._layer_keys)
        _step_core = self._build_tuple_step_core(
            loss_mode=loss_mode,
            student_t_df=student_t_df,
            gradient_clip=gradient_clip,
            compute_kl=compute_kl,
            device_key=device_key,
            hybrid_elbo_weight=hybrid_elbo_weight,
            hybrid_crps_weight=hybrid_crps_weight,
            qlike_weight=qlike_weight,
            free_bits_per_neuron=free_bits_per_neuron,
            optimizer=optimizer,
            muon_lr_scale=muon_lr_scale,
            skip_mu_lr_scale=skip_mu_lr_scale,
            rho_lr_scale=rho_lr_scale,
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
                flat_bounded_sq: Any | None,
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

    def _get_compiled_tuple_ngvi_train_step(
        self,
        *,
        loss_mode: str,
        student_t_df: float,
        gradient_clip: float,
        compute_kl: bool,
        has_prior_means: bool,
        device_key: str,
        hybrid_elbo_weight: float = 0.5,
        hybrid_crps_weight: float = 0.5,
        qlike_weight: float = 0.0,
        free_bits_per_neuron: float = 0.0,
        optimizer: str = "ngvi",
        muon_lr_scale: float = 1.0,
        skip_mu_lr_scale: float = 3.0,
        curvature_batch_scale: float = 256.0,
        min_prior_std_ratio: float = _NGVI_MIN_PRIOR_STD_RATIO,
    ) -> Any:
        cache_key = (
            loss_mode,
            float(student_t_df),
            float(hybrid_elbo_weight),
            float(hybrid_crps_weight),
            float(qlike_weight),
            float(free_bits_per_neuron),
            optimizer,
            float(muon_lr_scale),
            float(skip_mu_lr_scale),
            float(curvature_batch_scale),
            float(min_prior_std_ratio),
            float(gradient_clip),
            compute_kl,
            has_prior_means,
            device_key,
        )
        fn = self._compiled_tuple_ngvi_train_steps.get(cache_key)
        if fn is not None:
            return fn

        mx = self.mx
        empty_pm = tuple(None for _ in self._layer_keys)
        _step_core = self._build_tuple_step_core(
            loss_mode=loss_mode,
            student_t_df=student_t_df,
            gradient_clip=gradient_clip,
            compute_kl=compute_kl,
            device_key=device_key,
            hybrid_elbo_weight=hybrid_elbo_weight,
            hybrid_crps_weight=hybrid_crps_weight,
            qlike_weight=qlike_weight,
            free_bits_per_neuron=free_bits_per_neuron,
            optimizer=optimizer,
            muon_lr_scale=muon_lr_scale,
            skip_mu_lr_scale=skip_mu_lr_scale,
            curvature_batch_scale=curvature_batch_scale,
            min_prior_std_ratio=min_prior_std_ratio,
        )

        if has_prior_means:
            compiled = mx.compile(_step_core)
        else:

            def _step_no_pm(
                param_tup: tuple[Any, ...],
                prior_tup: tuple[Any, ...],
                m_tup: tuple[Any, ...],
                v_tup: tuple[Any, ...],
                curv_tup: tuple[Any, ...],
                prec_tup: tuple[Any, ...],
                b1_pow: Any,
                b2_pow: Any,
                ngvi_b2_pow: Any,
                lr: Any,
                beta_over_eff: Any,
                flat_bounded: Any,
                flat_bounded_sq: Any | None,
                summary_x: Any | None,
                summary_x_sq: Any | None,
                vov_x: Any | None,
                vov_x_sq: Any | None,
                target: Any,
            ) -> Any:
                return _step_core(
                    param_tup,
                    prior_tup,
                    empty_pm,
                    m_tup,
                    v_tup,
                    curv_tup,
                    prec_tup,
                    b1_pow,
                    b2_pow,
                    ngvi_b2_pow,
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
        self._compiled_tuple_ngvi_train_steps[cache_key] = compiled
        return compiled

    def _get_compiled_tuple_k_train_step(
        self,
        *,
        loss_mode: str,
        student_t_df: float,
        gradient_clip: float,
        compute_kl: bool,
        has_prior_means: bool,
        k_steps: int,
        batch_size: int,
        device_key: str,
        hybrid_elbo_weight: float = 0.5,
        hybrid_crps_weight: float = 0.5,
        qlike_weight: float = 0.0,
        free_bits_per_neuron: float = 0.0,
        optimizer: str = "adamw",
        muon_lr_scale: float = 1.0,
        skip_mu_lr_scale: float = 3.0,
        rho_lr_scale: float = 2.0,
    ) -> Any:
        cache_key = (
            loss_mode,
            float(student_t_df),
            float(hybrid_elbo_weight),
            float(hybrid_crps_weight),
            float(qlike_weight),
            float(free_bits_per_neuron),
            optimizer,
            float(muon_lr_scale),
            float(skip_mu_lr_scale),
            float(rho_lr_scale),
            float(gradient_clip),
            compute_kl,
            has_prior_means,
            k_steps,
            batch_size,
            device_key,
        )
        fn = self._compiled_tuple_k_train_steps.get(cache_key)
        if fn is not None:
            return fn

        mx = self.mx
        empty_pm = tuple(None for _ in self._layer_keys)
        _step_core = self._build_tuple_step_core(
            loss_mode=loss_mode,
            student_t_df=student_t_df,
            gradient_clip=gradient_clip,
            compute_kl=compute_kl,
            device_key=device_key,
            hybrid_elbo_weight=hybrid_elbo_weight,
            hybrid_crps_weight=hybrid_crps_weight,
            qlike_weight=qlike_weight,
            free_bits_per_neuron=free_bits_per_neuron,
            optimizer=optimizer,
            muon_lr_scale=muon_lr_scale,
            skip_mu_lr_scale=skip_mu_lr_scale,
            rho_lr_scale=rho_lr_scale,
        )

        def _k_step_core(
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
            flat_bounded_sq: Any | None,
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
        ]:
            nll_sum = mx.array(0.0, dtype=mx.float32)
            kl_sum = mx.array(0.0, dtype=mx.float32)
            for idx in range(k_steps):
                s = idx * batch_size
                e = s + batch_size
                param_tup, m_tup, v_tup, b1_pow, b2_pow, b_nll, b_kl, _ = _step_core(
                    param_tup,
                    prior_tup,
                    prior_mean_tup,
                    m_tup,
                    v_tup,
                    b1_pow,
                    b2_pow,
                    lr,
                    beta_over_eff,
                    flat_bounded[s:e],
                    None if flat_bounded_sq is None else flat_bounded_sq[s:e],
                    None if summary_x is None else summary_x[s:e],
                    None if summary_x_sq is None else summary_x_sq[s:e],
                    None if vov_x is None else vov_x[s:e],
                    None if vov_x_sq is None else vov_x_sq[s:e],
                    target[s:e],
                )
                nll_sum = nll_sum + b_nll
                kl_sum = kl_sum + b_kl
            return param_tup, m_tup, v_tup, b1_pow, b2_pow, nll_sum, kl_sum

        if has_prior_means:
            compiled = mx.compile(_k_step_core)
        else:

            def _k_step_no_pm(
                param_tup: tuple[Any, ...],
                prior_tup: tuple[Any, ...],
                m_tup: tuple[Any, ...],
                v_tup: tuple[Any, ...],
                b1_pow: Any,
                b2_pow: Any,
                lr: Any,
                beta_over_eff: Any,
                flat_bounded: Any,
                flat_bounded_sq: Any | None,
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
            ]:
                return _k_step_core(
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

            compiled = mx.compile(_k_step_no_pm)
        self._compiled_tuple_k_train_steps[cache_key] = compiled
        return compiled

    def _get_compiled_tuple_k_ngvi_train_step(
        self,
        *,
        loss_mode: str,
        student_t_df: float,
        gradient_clip: float,
        compute_kl: bool,
        has_prior_means: bool,
        k_steps: int,
        batch_size: int,
        device_key: str,
        hybrid_elbo_weight: float = 0.5,
        hybrid_crps_weight: float = 0.5,
        qlike_weight: float = 0.0,
        free_bits_per_neuron: float = 0.0,
        optimizer: str = "ngvi",
        muon_lr_scale: float = 1.0,
        skip_mu_lr_scale: float = 3.0,
        curvature_batch_scale: float = 256.0,
    ) -> Any:
        cache_key = (
            loss_mode,
            float(student_t_df),
            float(hybrid_elbo_weight),
            float(hybrid_crps_weight),
            float(qlike_weight),
            float(free_bits_per_neuron),
            optimizer,
            float(muon_lr_scale),
            float(skip_mu_lr_scale),
            float(curvature_batch_scale),
            float(gradient_clip),
            compute_kl,
            has_prior_means,
            k_steps,
            batch_size,
            device_key,
        )
        fn = self._compiled_tuple_k_ngvi_train_steps.get(cache_key)
        if fn is not None:
            return fn

        mx = self.mx
        empty_pm = tuple(None for _ in self._layer_keys)
        _step_core = self._build_tuple_step_core(
            loss_mode=loss_mode,
            student_t_df=student_t_df,
            gradient_clip=gradient_clip,
            compute_kl=compute_kl,
            device_key=device_key,
            hybrid_elbo_weight=hybrid_elbo_weight,
            hybrid_crps_weight=hybrid_crps_weight,
            qlike_weight=qlike_weight,
            free_bits_per_neuron=free_bits_per_neuron,
            optimizer=optimizer,
            muon_lr_scale=muon_lr_scale,
            skip_mu_lr_scale=skip_mu_lr_scale,
            curvature_batch_scale=curvature_batch_scale,
        )

        def _k_step_core(
            param_tup: tuple[Any, ...],
            prior_tup: tuple[Any, ...],
            prior_mean_tup: tuple[Any | None, ...],
            m_tup: tuple[Any, ...],
            v_tup: tuple[Any, ...],
            curv_tup: tuple[Any, ...],
            prec_tup: tuple[Any, ...],
            b1_pow: Any,
            b2_pow: Any,
            ngvi_b2_pow: Any,
            lr: Any,
            beta_over_eff: Any,
            flat_bounded: Any,
            flat_bounded_sq: Any | None,
            summary_x: Any | None,
            summary_x_sq: Any | None,
            vov_x: Any | None,
            vov_x_sq: Any | None,
            target: Any,
        ) -> Any:
            nll_sum = mx.array(0.0, dtype=mx.float32)
            kl_sum = mx.array(0.0, dtype=mx.float32)
            for idx in range(k_steps):
                s = idx * batch_size
                e = s + batch_size
                (
                    param_tup,
                    m_tup,
                    v_tup,
                    curv_tup,
                    prec_tup,
                    b1_pow,
                    b2_pow,
                    ngvi_b2_pow,
                    b_nll,
                    b_kl,
                    _,
                ) = _step_core(
                    param_tup,
                    prior_tup,
                    prior_mean_tup,
                    m_tup,
                    v_tup,
                    curv_tup,
                    prec_tup,
                    b1_pow,
                    b2_pow,
                    ngvi_b2_pow,
                    lr,
                    beta_over_eff,
                    flat_bounded[s:e],
                    None if flat_bounded_sq is None else flat_bounded_sq[s:e],
                    None if summary_x is None else summary_x[s:e],
                    None if summary_x_sq is None else summary_x_sq[s:e],
                    None if vov_x is None else vov_x[s:e],
                    None if vov_x_sq is None else vov_x_sq[s:e],
                    target[s:e],
                )
                nll_sum = nll_sum + b_nll
                kl_sum = kl_sum + b_kl
            return (
                param_tup,
                m_tup,
                v_tup,
                curv_tup,
                prec_tup,
                b1_pow,
                b2_pow,
                ngvi_b2_pow,
                nll_sum,
                kl_sum,
            )

        if has_prior_means:
            compiled = mx.compile(_k_step_core)
        else:

            def _k_step_no_pm(
                param_tup: tuple[Any, ...],
                prior_tup: tuple[Any, ...],
                m_tup: tuple[Any, ...],
                v_tup: tuple[Any, ...],
                curv_tup: tuple[Any, ...],
                prec_tup: tuple[Any, ...],
                b1_pow: Any,
                b2_pow: Any,
                ngvi_b2_pow: Any,
                lr: Any,
                beta_over_eff: Any,
                flat_bounded: Any,
                flat_bounded_sq: Any | None,
                summary_x: Any | None,
                summary_x_sq: Any | None,
                vov_x: Any | None,
                vov_x_sq: Any | None,
                target: Any,
            ) -> Any:
                return _k_step_core(
                    param_tup,
                    prior_tup,
                    empty_pm,
                    m_tup,
                    v_tup,
                    curv_tup,
                    prec_tup,
                    b1_pow,
                    b2_pow,
                    ngvi_b2_pow,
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

            compiled = mx.compile(_k_step_no_pm)
        self._compiled_tuple_k_ngvi_train_steps[cache_key] = compiled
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


def _predictive_nll_np(mean: np.ndarray, total_var: np.ndarray, target: np.ndarray) -> float:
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
    log_norm = math.lgamma(0.5 * (df + 1.0)) - math.lgamma(0.5 * df) - 0.5 * math.log(math.pi * df)
    return float(
        np.mean(
            -log_norm
            + 0.5 * np.log(scale_sq)
            + 0.5 * (df + 1.0) * np.log1p((diff * diff) / (df * scale_sq))
        )
    )


def _predictive_crps_np(mean: np.ndarray, total_var: np.ndarray, target: np.ndarray) -> float:
    from scipy.special import erf  # type: ignore[import-untyped]

    m = mean.astype(np.float64, copy=False)
    s = np.sqrt(np.maximum(total_var.astype(np.float64, copy=False), np.finfo(np.float64).tiny))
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
    hybrid_crps_weight: float = 0.5,
    device: str,
) -> tuple[float, float]:
    """Compute validation NLL and loss-matched selection score via compiled MLX graph."""
    mx = model.mx
    total = int(pre_sel.flat_bounded.shape[0])
    stream = _resolve_stream(mx, device, batch_size=total)
    device_key = "cpu" if stream == mx.cpu else "gpu"
    cache_tup = model._get_eval_cache_tuple()
    eval_fn = model._get_compiled_eval_selection(
        loss_mode=loss_mode,
        student_t_df=student_t_df,
        hybrid_crps_weight=hybrid_crps_weight,
        device_key=device_key,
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


def _validate_train_mlx_args(
    *,
    loss_mode: str,
    optimizer: str,
    student_t_df: float,
    hybrid_elbo_weight: float,
    hybrid_crps_weight: float,
    qlike_weight: float,
    skip_mu_lr_scale: float,
    rho_lr_scale: float,
    muon_lr_scale: float,
    eb_burnin_epochs: int,
    eb_prior_floor: float,
    free_bits_per_neuron: float,
) -> None:
    if loss_mode not in _LOSS_MODES:
        raise ValueError(f"loss_mode must be one of: {', '.join(_LOSS_MODES)}")
    if optimizer not in _OPTIMIZERS:
        raise ValueError(f"optimizer must be one of: {', '.join(_OPTIMIZERS)}")
    if not math.isfinite(student_t_df) or student_t_df <= 2.0:
        raise ValueError("student_t_df must be finite and strictly greater than 2")
    if not math.isfinite(hybrid_elbo_weight) or not 0.0 <= hybrid_elbo_weight <= 1.0:
        raise ValueError("hybrid_elbo_weight must be finite and in [0, 1]")
    if not math.isfinite(hybrid_crps_weight) or not 0.0 <= hybrid_crps_weight <= 1.0:
        raise ValueError("hybrid_crps_weight must be finite and in [0, 1]")
    if not math.isfinite(qlike_weight) or qlike_weight < 0.0:
        raise ValueError("qlike_weight must be non-negative and finite")
    if not math.isfinite(skip_mu_lr_scale) or skip_mu_lr_scale <= 0.0:
        raise ValueError("skip_mu_lr_scale must be positive and finite")
    if not math.isfinite(rho_lr_scale) or rho_lr_scale <= 0.0:
        raise ValueError("rho_lr_scale must be positive and finite")
    if not math.isfinite(muon_lr_scale) or muon_lr_scale <= 0.0:
        raise ValueError("muon_lr_scale must be positive and finite")
    if eb_burnin_epochs < 0:
        raise ValueError("eb_burnin_epochs must be non-negative")
    if not math.isfinite(eb_prior_floor) or eb_prior_floor < 0.0:
        raise ValueError("eb_prior_floor must be non-negative and finite")
    if not math.isfinite(free_bits_per_neuron) or free_bits_per_neuron < 0.0:
        raise ValueError("free_bits_per_neuron must be non-negative and finite")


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
    hybrid_elbo_weight: float = 0.5,
    hybrid_crps_weight: float = 0.5,
    qlike_weight: float = 0.0,
    skip_mu_lr_scale: float = 3.0,
    rho_lr_scale: float = 2.0,
    eb_burnin_epochs: int = _EB_BURNIN_EPOCHS,
    eb_prior_floor: float = 0.0,
    hidden_prior_floors: Sequence[float] | None = None,
    free_bits_per_neuron: float = 0.0,
    optimizer: str = "adamw",
    muon_lr_scale: float = 1.0,
    initial_state_dict: Mapping[str, np.ndarray] | None = None,
    effective_sample_size: float = 0.0,
    selection_val_tail_fraction: float = 1.0,
    seed: int = 0,
    device: str = "auto",
    eval_every_batches: int = 64,
    multi_batch_k: int = 1,
    async_eval: bool = True,
) -> MlxTrainingResult:
    """End-to-end compiled MLX training + validation selection + test evaluation."""
    _validate_train_mlx_args(
        loss_mode=loss_mode,
        optimizer=optimizer,
        student_t_df=student_t_df,
        hybrid_elbo_weight=hybrid_elbo_weight,
        hybrid_crps_weight=hybrid_crps_weight,
        qlike_weight=qlike_weight,
        skip_mu_lr_scale=skip_mu_lr_scale,
        rho_lr_scale=rho_lr_scale,
        muon_lr_scale=muon_lr_scale,
        eb_burnin_epochs=eb_burnin_epochs,
        eb_prior_floor=eb_prior_floor,
        free_bits_per_neuron=free_bits_per_neuron,
    )
    mx = _require_mlx()
    stream = _resolve_stream(mx, device)
    device_key = "cpu" if stream == mx.cpu else "gpu"

    started = time.perf_counter()
    model = MlxBNN(config, seed=seed)
    if initial_state_dict is not None:
        if config.use_summary_skip and (
            "summary_mean" not in initial_state_dict or "summary_whiten" not in initial_state_dict
        ):
            model.fit_summary_whitening(train_win, train_static)
        model.load_state_dict(initial_state_dict)
    else:
        model.fit_summary_whitening(train_win, train_static)

    pre_train = model.precompute_inputs(
        train_win, train_static, device=device, include_squares=False
    )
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
    pre_sel = model.precompute_inputs(sel_win, sel_static, device=device, include_squares=False)

    with mx.stream(stream):
        dev_train_target = mx.array(
            np.asarray(train_target, dtype=np.float32).reshape(-1), dtype=mx.float32
        )
        dev_sel_target = mx.array(sel_target_np, dtype=mx.float32)
    mx.eval(dev_train_target, dev_sel_target)

    param_keys = model._param_key_order()
    p_tup = tuple(model.params[k] for k in param_keys)
    use_ngvi = optimizer in ("ngvi", "muon_ngvi")
    use_muon = optimizer in ("muon", "muon_ngvi")
    scalar_zero = mx.array(0.0, dtype=mx.float32)
    m_list: list[Any] = []
    v_list: list[Any] = []
    curv_list: list[Any] = []
    prec_list: list[Any] = []
    for idx, k in enumerate(param_keys):
        is_rho = k.endswith("_rho")
        is_hidden_muon = (
            use_muon
            and k.startswith("bnn_")
            and not k.startswith(f"bnn_{model.num_bnn_layers - 1}_")
            and k.endswith("_w_mu")
        )
        if is_rho and use_ngvi:
            m_list.append(scalar_zero)
            v_list.append(scalar_zero)
            curv_list.append(scalar_zero)
            prec_list.append(scalar_zero)
        else:
            m_list.append(mx.zeros_like(p_tup[idx]))
            v_list.append(scalar_zero if is_hidden_muon else mx.zeros_like(p_tup[idx]))
            if use_ngvi:
                curv_list.append(mx.zeros_like(p_tup[idx]))
                init_std = config.std_floor + _softplus(mx, p_tup[idx + 1])
                prec_list.append(1.0 / (init_std * init_std))
            else:
                curv_list.append(scalar_zero)
                prec_list.append(scalar_zero)
    m_tup = tuple(m_list)
    v_tup = tuple(v_list)
    curv_tup = tuple(curv_list)
    prec_tup = tuple(prec_list)
    b1_pow = mx.array(1.0, dtype=mx.float32)
    b2_pow = mx.array(1.0, dtype=mx.float32)
    ngvi_b2_pow = mx.array(1.0, dtype=mx.float32)
    if use_ngvi:
        mx.eval(
            *p_tup,
            *m_tup,
            *v_tup,
            *curv_tup,
            *prec_tup,
            b1_pow,
            b2_pow,
            ngvi_b2_pow,
        )
    else:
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
    best_prior_stds: dict[str, float] | None = None
    best_metric = float("inf")
    best_epoch = 0
    stale = 0
    history: list[dict[str, float]] = []

    train_elapsed = 0.0
    eval_elapsed = 0.0
    epochs_ran = 0
    batch_ranges = list(_train_ranges(total_examples, batch_size))
    n_full_batches = sum(1 for s, e in batch_ranges if (e - s) == batch_size)
    k_chunk = max(1, int(multi_batch_k))
    if k_chunk > n_full_batches:
        k_chunk = 1
    eval_batch_size = max(batch_size, 4096)
    gather_fn = (
        model._get_compiled_epoch_gather(
            use_summary_skip=config.use_summary_skip,
            include_squares=False,
            device_key=device_key,
        )
        if total_examples > batch_size
        else None
    )
    target_chunk_rows = 16384
    chunk_groups: list[tuple[int, int, int, int]] = []
    if gather_fn is None:
        chunk_groups.append((0, len(batch_ranges), 0, total_examples))
    else:
        rem_start = 0
        if k_chunk > 1 and n_full_batches >= k_chunk:
            n_aligned_batches = (n_full_batches // k_chunk) * k_chunk
            k_block_rows = k_chunk * batch_size
            blocks_per_chunk = max(1, target_chunk_rows // max(k_block_rows, 1))
            batches_per_chunk = blocks_per_chunk * k_chunk
            for b0 in range(0, n_aligned_batches, batches_per_chunk):
                b1 = min(n_aligned_batches, b0 + batches_per_chunk)
                chunk_groups.append((b0, b1, batch_ranges[b0][0], batch_ranges[b1 - 1][1]))
            rem_start = n_aligned_batches
        cur_b = rem_start
        while cur_b < len(batch_ranges):
            g_start = batch_ranges[cur_b][0]
            b1 = cur_b + 1
            while b1 < len(batch_ranges) and (batch_ranges[b1][1] - g_start) <= target_chunk_rows:
                b1 += 1
            chunk_groups.append((cur_b, b1, g_start, batch_ranges[b1 - 1][1]))
            cur_b = b1

    prior_tup: tuple[Any, ...] = ()
    prior_mean_tup: tuple[Any | None, ...] = ()

    for epoch in range(1, epochs + 1):
        epochs_ran = epoch
        t_ep0 = time.perf_counter()
        if epochs <= 1:
            epoch_lr = learning_rate
        else:
            prog = min(max(epoch - 1, 0), epochs - 1) / float(epochs - 1)
            min_lr = 0.05 * learning_rate
            epoch_lr = min_lr + 0.5 * (learning_rate - min_lr) * (1.0 + math.cos(math.pi * prog))
        beta = kl_weight * min(1.0, epoch / kl_warmup_epochs) if kl_warmup_epochs > 0 else kl_weight
        compute_kl = beta != 0.0
        prior_tup, prior_mean_tup = model._prior_tuple_and_means()
        has_prior_means = any(pm is not None for pm in prior_mean_tup)
        if use_ngvi:
            step_fn = model._get_compiled_tuple_ngvi_train_step(
                loss_mode=loss_mode,
                student_t_df=student_t_df,
                gradient_clip=gradient_clip,
                compute_kl=compute_kl,
                has_prior_means=has_prior_means,
                device_key=device_key,
                hybrid_elbo_weight=hybrid_elbo_weight,
                hybrid_crps_weight=hybrid_crps_weight,
                qlike_weight=qlike_weight,
                free_bits_per_neuron=free_bits_per_neuron,
                optimizer=optimizer,
                muon_lr_scale=muon_lr_scale,
                skip_mu_lr_scale=skip_mu_lr_scale,
                curvature_batch_scale=float(batch_size),
            )
            k_step_fn = (
                model._get_compiled_tuple_k_ngvi_train_step(
                    loss_mode=loss_mode,
                    student_t_df=student_t_df,
                    gradient_clip=gradient_clip,
                    compute_kl=compute_kl,
                    has_prior_means=has_prior_means,
                    k_steps=k_chunk,
                    batch_size=batch_size,
                    device_key=device_key,
                    hybrid_elbo_weight=hybrid_elbo_weight,
                    hybrid_crps_weight=hybrid_crps_weight,
                    qlike_weight=qlike_weight,
                    free_bits_per_neuron=free_bits_per_neuron,
                    optimizer=optimizer,
                    muon_lr_scale=muon_lr_scale,
                    skip_mu_lr_scale=skip_mu_lr_scale,
                    curvature_batch_scale=float(batch_size),
                )
                if k_chunk > 1
                else None
            )
        else:
            step_fn = model._get_compiled_tuple_train_step(
                loss_mode=loss_mode,
                student_t_df=student_t_df,
                gradient_clip=gradient_clip,
                compute_kl=compute_kl,
                has_prior_means=has_prior_means,
                device_key=device_key,
                hybrid_elbo_weight=hybrid_elbo_weight,
                hybrid_crps_weight=hybrid_crps_weight,
                qlike_weight=qlike_weight,
                free_bits_per_neuron=free_bits_per_neuron,
                optimizer=optimizer,
                muon_lr_scale=muon_lr_scale,
                skip_mu_lr_scale=skip_mu_lr_scale,
                rho_lr_scale=rho_lr_scale,
            )
            k_step_fn = (
                model._get_compiled_tuple_k_train_step(
                    loss_mode=loss_mode,
                    student_t_df=student_t_df,
                    gradient_clip=gradient_clip,
                    compute_kl=compute_kl,
                    has_prior_means=has_prior_means,
                    k_steps=k_chunk,
                    batch_size=batch_size,
                    device_key=device_key,
                    hybrid_elbo_weight=hybrid_elbo_weight,
                    hybrid_crps_weight=hybrid_crps_weight,
                    qlike_weight=qlike_weight,
                    free_bits_per_neuron=free_bits_per_neuron,
                    optimizer=optimizer,
                    muon_lr_scale=muon_lr_scale,
                    skip_mu_lr_scale=skip_mu_lr_scale,
                    rho_lr_scale=rho_lr_scale,
                )
                if k_chunk > 1
                else None
            )

        with mx.stream(stream):
            lr_arr = mx.array(epoch_lr, dtype=mx.float32)
            beta_eff_arr = mx.array(beta / eff_examples, dtype=mx.float32)

            nll_accum = mx.array(0.0, dtype=mx.float32)
            kl_accum = mx.array(0.0, dtype=mx.float32)
            b_idx = 0
            full_weight = batch_size / float(total_examples)

            if gather_fn is not None:
                perm_mx = mx.random.permutation(
                    total_examples,
                    key=mx.random.key(seed + _SHUFFLE_EPOCH_STRIDE * epoch),
                )
                mx.async_eval(perm_mx)
            else:
                perm_mx = None

            for _b_start, b_end, g_start, g_end in chunk_groups:
                if gather_fn is not None:
                    assert perm_mx is not None
                    perm_slice = perm_mx[g_start:g_end]
                    if config.use_summary_skip:
                        fb, sx, vx, chunk_tgt = gather_fn(
                            pre_train.flat_bounded,
                            pre_train.summary_x,
                            pre_train.vov_x,
                            dev_train_target,
                            perm_slice,
                        )
                        chunk_pre: MlxPrecomputedInputs | None = MlxPrecomputedInputs(
                            fb, None, sx, None, vx, None
                        )
                        mx.async_eval(fb, sx, vx, chunk_tgt)
                        del fb, sx, vx
                    else:
                        fb, chunk_tgt = gather_fn(
                            pre_train.flat_bounded,
                            dev_train_target,
                            perm_slice,
                        )
                        chunk_pre = MlxPrecomputedInputs(fb, None, None, None, None, None)
                        mx.async_eval(fb, chunk_tgt)
                        del fb
                    del perm_slice
                else:
                    chunk_pre = pre_train
                    chunk_tgt = dev_train_target

                assert chunk_pre is not None and chunk_tgt is not None

                while k_step_fn is not None and b_idx + k_chunk <= min(b_end, n_full_batches):
                    start = batch_ranges[b_idx][0] - g_start
                    end = start + k_chunk * batch_size
                    sub_pre = chunk_pre.slice_batch(start, end)
                    sub_tgt = chunk_tgt[start:end]
                    if use_ngvi:
                        k_args: tuple[Any, ...] = (
                            (p_tup, prior_tup, prior_mean_tup)
                            if has_prior_means
                            else (p_tup, prior_tup)
                        )
                        (
                            p_tup,
                            m_tup,
                            v_tup,
                            curv_tup,
                            prec_tup,
                            b1_pow,
                            b2_pow,
                            ngvi_b2_pow,
                            k_nll,
                            k_kl,
                        ) = k_step_fn(
                            *k_args,
                            m_tup,
                            v_tup,
                            curv_tup,
                            prec_tup,
                            b1_pow,
                            b2_pow,
                            ngvi_b2_pow,
                            lr_arr,
                            beta_eff_arr,
                            sub_pre.flat_bounded,
                            sub_pre.flat_bounded_sq,
                            sub_pre.summary_x,
                            sub_pre.summary_x_sq,
                            sub_pre.vov_x,
                            sub_pre.vov_x_sq,
                            sub_tgt,
                        )
                    else:
                        k_args = (
                            (p_tup, prior_tup, prior_mean_tup)
                            if has_prior_means
                            else (p_tup, prior_tup)
                        )
                        p_tup, m_tup, v_tup, b1_pow, b2_pow, k_nll, k_kl = k_step_fn(
                            *k_args,
                            m_tup,
                            v_tup,
                            b1_pow,
                            b2_pow,
                            lr_arr,
                            beta_eff_arr,
                            sub_pre.flat_bounded,
                            sub_pre.flat_bounded_sq,
                            sub_pre.summary_x,
                            sub_pre.summary_x_sq,
                            sub_pre.vov_x,
                            sub_pre.vov_x_sq,
                            sub_tgt,
                        )
                    del sub_pre, sub_tgt
                    nll_accum = nll_accum + k_nll * full_weight
                    kl_accum = kl_accum + k_kl * full_weight
                    b_idx += k_chunk
                    if eval_every_batches > 0 and b_idx % eval_every_batches < k_chunk:
                        eval_fn = mx.async_eval if async_eval else mx.eval
                        if use_ngvi:
                            eval_fn(
                                nll_accum,
                                kl_accum,
                                b1_pow,
                                b2_pow,
                                ngvi_b2_pow,
                                *p_tup,
                                *m_tup,
                                *v_tup,
                                *curv_tup,
                                *prec_tup,
                            )
                        else:
                            eval_fn(
                                nll_accum,
                                kl_accum,
                                b1_pow,
                                b2_pow,
                                *p_tup,
                                *m_tup,
                                *v_tup,
                            )

                while b_idx < b_end:
                    raw_start, raw_end = batch_ranges[b_idx]
                    start = raw_start - g_start
                    end = raw_end - g_start
                    weight = (raw_end - raw_start) / float(total_examples)
                    batch_pre = chunk_pre.slice_batch(start, end)
                    batch_tgt = chunk_tgt[start:end]
                    if use_ngvi:
                        s_args: tuple[Any, ...] = (
                            (p_tup, prior_tup, prior_mean_tup)
                            if has_prior_means
                            else (p_tup, prior_tup)
                        )
                        (
                            p_tup,
                            m_tup,
                            v_tup,
                            curv_tup,
                            prec_tup,
                            b1_pow,
                            b2_pow,
                            ngvi_b2_pow,
                            b_nll,
                            b_kl,
                            _,
                        ) = step_fn(
                            *s_args,
                            m_tup,
                            v_tup,
                            curv_tup,
                            prec_tup,
                            b1_pow,
                            b2_pow,
                            ngvi_b2_pow,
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
                        s_args = (
                            (p_tup, prior_tup, prior_mean_tup)
                            if has_prior_means
                            else (p_tup, prior_tup)
                        )
                        p_tup, m_tup, v_tup, b1_pow, b2_pow, b_nll, b_kl, _ = step_fn(
                            *s_args,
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
                    del batch_pre, batch_tgt
                    nll_accum = nll_accum + b_nll * weight
                    kl_accum = kl_accum + b_kl * weight
                    b_idx += 1
                    if eval_every_batches > 0 and b_idx % eval_every_batches == 0:
                        eval_fn = mx.async_eval if async_eval else mx.eval
                        if use_ngvi:
                            eval_fn(
                                nll_accum,
                                kl_accum,
                                b1_pow,
                                b2_pow,
                                ngvi_b2_pow,
                                *p_tup,
                                *m_tup,
                                *v_tup,
                                *curv_tup,
                                *prec_tup,
                            )
                        else:
                            eval_fn(
                                nll_accum,
                                kl_accum,
                                b1_pow,
                                b2_pow,
                                *p_tup,
                                *m_tup,
                                *v_tup,
                            )

                del chunk_pre, chunk_tgt
            del perm_mx

        if use_ngvi:
            mx.eval(
                nll_accum,
                kl_accum,
                b1_pow,
                b2_pow,
                ngvi_b2_pow,
                *p_tup,
                *m_tup,
                *v_tup,
                *curv_tup,
                *prec_tup,
            )
        else:
            mx.eval(
                nll_accum,
                kl_accum,
                b1_pow,
                b2_pow,
                *p_tup,
                *m_tup,
                *v_tup,
            )
        model.params = dict(zip(param_keys, p_tup, strict=True))
        train_nll = float(nll_accum.item())
        kl_val = float(kl_accum.item())
        obj_val = train_nll + (beta / eff_examples) * kl_val if compute_kl else train_nll
        if not (math.isfinite(train_nll) and math.isfinite(kl_val) and math.isfinite(obj_val)):
            raise FloatingPointError(f"non-finite objective at epoch {epoch}")

        if eb_enabled and epoch >= eb_burnin_epochs:
            model.eb_update(
                max(beta, 0.05),
                eb_prior_floor=eb_prior_floor,
                hidden_prior_floors=hidden_prior_floors,
            )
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
            hybrid_crps_weight=hybrid_crps_weight,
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
                best_prior_stds = {
                    p: float(model._layer_meta[p]["prior_std"]) for p in model._layer_keys
                }
            else:
                stale += 1
        if epoch >= min_epochs and stale >= patience:
            break

    if best_params is not None:
        model.restore_params(best_params)
    if best_priors is not None:
        model.priors = {k: mx.array(v) for k, v in best_priors.items()}
        mx.eval(*model.priors.values())
    if best_prior_stds is not None:
        for p, std_v in best_prior_stds.items():
            model._layer_meta[p]["prior_std"] = std_v
    if best_epoch == 0:
        best_epoch = epochs_ran

    del (
        pre_train,
        dev_train_target,
        dev_sel_target,
        m_tup,
        v_tup,
        curv_tup,
        prec_tup,
        p_tup,
        best_params,
        best_priors,
        prior_tup,
        prior_mean_tup,
    )
    mx.clear_cache()

    t_fin0 = time.perf_counter()
    pre_val = (
        pre_sel
        if selection_val_tail_fraction >= 1.0
        else model.precompute_inputs(val_win, val_static, device=device, include_squares=False)
    )
    val_preds = model.predict_split(pre_val, eval_batch_size, device=device)
    val_metrics = _eval_split_metrics(
        *val_preds, np.asarray(val_target, dtype=np.float32).reshape(-1)
    )
    del pre_val, pre_sel
    mx.clear_cache()

    pre_test = model.precompute_inputs(test_win, test_static, device=device, include_squares=False)
    test_preds = model.predict_split(pre_test, eval_batch_size, device=device)
    test_metrics = _eval_split_metrics(
        *test_preds, np.asarray(test_target, dtype=np.float32).reshape(-1)
    )
    del pre_test
    mx.clear_cache()
    eval_elapsed += time.perf_counter() - t_fin0

    return MlxTrainingResult(
        model=model,
        best_epoch=best_epoch,
        best_val_score=best_metric if math.isfinite(best_metric) else val_metrics["nll_normalized"],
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
    "hybrid_gaussian_elbo_nll",
    "is_mlx_available",
    "predictive_gaussian_nll",
    "predictive_nll_crps_hybrid",
    "predictive_qlike_penalty",
    "predictive_student_t_nll",
    "train_mlx",
]
