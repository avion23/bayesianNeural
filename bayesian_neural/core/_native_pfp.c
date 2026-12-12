/*
 * _native_pfp.c — C11 + Apple Accelerate Data-Oriented Analytical PFP Engine.
 *
 * Implements zero-allocation separated (window_inputs [B, W, D], static_inputs [B, S])
 * Stein-Weierstrass Probabilistic Forward Propagation (PFP) with:
 *   - 64-byte aligned workspace & packed weight arenas
 *   - L1-tiled tanh/asinh input transforms + summary_skip + vov_head
 *   - Upper-triangular Hadamard penultimate covariance + bivariate Weierstrass
 *   - Exact 11-node Gauss-Hermite lognormal aleatoric variance head
 *
 * Compile on macOS:
 *   /usr/bin/clang -std=c11 -O3 -mcpu=native -shared -fPIC -framework Accelerate \
 *       _native_pfp.c -o _native_pfp.dylib
 */

#define _POSIX_C_SOURCE 200809L

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(__APPLE__)
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#include <dispatch/dispatch.h>
#endif

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif

#define NPFP_MAX_LAYERS 16
#define NPFP_MAX_WORKERS 8
#define NPFP_INPUT_CLIP 10.0f
#define NPFP_INV_CLIP 0.1f
#define NPFP_LOG_VAR_MIN (-6.0f)
#define NPFP_LOG_VAR_MAX 4.0f
#define NPFP_LOG_VAR_RANGE 10.0f
#define NPFP_EPS 1.0e-4f
#define NPFP_TILE_B 32
#define NPFP_NPN_TILE 2048
#define NPFP_BIV_TILE 8
#define NPFP_ALIGN 64

static inline int32_t npfp_num_workers(int32_t work_items, int32_t min_per_worker, int32_t max_w) {
#if defined(__APPLE__)
    if (work_items < 2 * min_per_worker || max_w <= 1) {
        return 1;
    }
    int32_t w = work_items / min_per_worker;
    if (w > max_w) w = max_w;
    if (w > NPFP_MAX_WORKERS) w = NPFP_MAX_WORKERS;
    return w > 1 ? w : 1;
#else
    (void)work_items;
    (void)min_per_worker;
    (void)max_w;
    return 1;
#endif
}

/* Exact 11-node Gauss-Hermite standard-normal rule: z = sqrt(2)*x_i, w = w_i/sqrt(pi) */
static const float NPFP_GH11_Z[11] = {
    -5.188001224374871f,
    -3.936166607129977f,
    -2.865123160643646f,
    -1.876035020154846f,
    -0.9288689973810639f,
    0.0f,
    0.9288689973810639f,
    1.876035020154846f,
    2.865123160643646f,
    3.936166607129977f,
    5.188001224374871f,
};
static const float NPFP_GH11_W[11] = {
    8.121849790214923e-07f,
    0.0001956719302712229f,
    0.00672028523553728f,
    0.06613874607105782f,
    0.2422402998739699f,
    0.3694083694083694f,
    0.2422402998739699f,
    0.06613874607105782f,
    0.00672028523553728f,
    0.0001956719302712229f,
    8.121849790214923e-07f,
};

static inline void *aligned_alloc64(size_t bytes) {
    if (bytes == 0) {
        bytes = NPFP_ALIGN;
    }
    void *ptr = NULL;
    if (posix_memalign(&ptr, NPFP_ALIGN, bytes) != 0) {
        return NULL;
    }
    return ptr;
}

static inline size_t round_up_64(size_t bytes) {
    return (bytes + (NPFP_ALIGN - 1u)) & ~(size_t)(NPFP_ALIGN - 1u);
}

static inline float fast_softplusf(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

static inline float fast_sigmoidf(float x) {
    if (x >= 0.0f) {
        return 1.0f / (1.0f + expf(-x));
    }
    float e = expf(x);
    return e / (1.0f + e);
}

static inline float clampf(float x, float lo, float hi) {
    return fminf(fmaxf(x, lo), hi);
}

static inline float safe_sqrtf(float v) {
    if (v <= 0.0f) {
        return 0.0f;
    }
    return sqrtf(fmaxf(v, 1.0e-24f));
}

/* Vector math wrappers using Accelerate vForce on macOS, scalar fallback elsewhere */
static inline void vec_tanhf(float *dst, const float *src, int n) {
#if defined(__APPLE__)
    vvtanhf(dst, src, &n);
#else
    for (int i = 0; i < n; ++i) dst[i] = tanhf(src[i]);
#endif
}

static inline void vec_asinhf(float *dst, const float *src, int n) {
#if defined(__APPLE__)
    vvasinhf(dst, src, &n);
#else
    for (int i = 0; i < n; ++i) dst[i] = asinhf(src[i]);
#endif
}

static inline void vec_expf(float *dst, const float *src, int n) {
#if defined(__APPLE__)
    vvexpf(dst, src, &n);
#else
    for (int i = 0; i < n; ++i) dst[i] = expf(src[i]);
#endif
}

static inline void vec_expm1f(float *dst, const float *src, int n) {
#if defined(__APPLE__)
    vvexpm1f(dst, src, &n);
#else
    for (int i = 0; i < n; ++i) dst[i] = expm1f(src[i]);
#endif
}

static inline void vec_log1pf(float *dst, const float *src, int n) {
#if defined(__APPLE__)
    vvlog1pf(dst, src, &n);
#else
    for (int i = 0; i < n; ++i) dst[i] = log1pf(src[i]);
#endif
}

static inline void vec_sqf(float *dst, const float *src, size_t n) {
#if defined(__ARM_NEON) || defined(__aarch64__)
    if (n <= 8192u) {
        size_t i = 0;
        for (; i + 8 <= n; i += 8) {
            float32x4_t v0 = vld1q_f32(src + i);
            float32x4_t v1 = vld1q_f32(src + i + 4);
            vst1q_f32(dst + i, vmulq_f32(v0, v0));
            vst1q_f32(dst + i + 4, vmulq_f32(v1, v1));
        }
        for (; i < n; ++i) dst[i] = src[i] * src[i];
        return;
    }
#endif
#if defined(__APPLE__)
    vDSP_vsq(src, 1, dst, 1, (vDSP_Length)n);
#else
    for (size_t i = 0; i < n; ++i) dst[i] = src[i] * src[i];
#endif
}

/* Compute C[M, N] = A[M, K] @ B[N, K]^T + bias[N] (or += if accum_bias != 0).
 * Uses zero-overhead NEON dot-products for M == 1, Accelerate cblas_sgemm for M > 1.
 */
static void linear_nt_bias(
    int M, int N, int K,
    const float *A,
    const float *B_mat,
    const float *bias,
    float *C,
    int accum_bias
) {
    if (M == 1) {
#if defined(__ARM_NEON) || defined(__aarch64__)
        for (int n = 0; n < N; ++n) {
            const float *brow = B_mat + (size_t)n * (size_t)K;
            float32x4_t acc0 = vdupq_n_f32(0.0f);
            float32x4_t acc1 = vdupq_n_f32(0.0f);
            float32x4_t acc2 = vdupq_n_f32(0.0f);
            float32x4_t acc3 = vdupq_n_f32(0.0f);
            int k = 0;
            for (; k + 16 <= K; k += 16) {
                acc0 = vfmaq_f32(acc0, vld1q_f32(A + k),      vld1q_f32(brow + k));
                acc1 = vfmaq_f32(acc1, vld1q_f32(A + k + 4),  vld1q_f32(brow + k + 4));
                acc2 = vfmaq_f32(acc2, vld1q_f32(A + k + 8),  vld1q_f32(brow + k + 8));
                acc3 = vfmaq_f32(acc3, vld1q_f32(A + k + 12), vld1q_f32(brow + k + 12));
            }
            acc0 = vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3));
            for (; k + 4 <= K; k += 4) {
                acc0 = vfmaq_f32(acc0, vld1q_f32(A + k), vld1q_f32(brow + k));
            }
            float sum = vaddvq_f32(acc0);
            for (; k < K; ++k) {
                sum += A[k] * brow[k];
            }
            if (accum_bias) {
                C[n] += sum;
            } else {
                C[n] = (bias != NULL ? bias[n] : 0.0f) + sum;
            }
        }
#else
        for (int n = 0; n < N; ++n) {
            const float *brow = B_mat + (size_t)n * (size_t)K;
            float sum = 0.0f;
            for (int k = 0; k < K; ++k) sum += A[k] * brow[k];
            if (accum_bias) C[n] += sum;
            else C[n] = (bias != NULL ? bias[n] : 0.0f) + sum;
        }
#endif
        return;
    }

    if (!accum_bias) {
#if defined(__APPLE__)
        cblas_sgemm(
            CblasRowMajor, CblasNoTrans, CblasTrans,
            M, N, K,
            1.0f, A, K,
            B_mat, K,
            0.0f, C, N
        );
        if (bias != NULL) {
            for (int m = 0; m < M; ++m) {
                float *crow = C + (size_t)m * (size_t)N;
                int n = 0;
#if defined(__aarch64__)
                for (; n + 4 <= N; n += 4) {
                    vst1q_f32(crow + n, vaddq_f32(vld1q_f32(crow + n), vld1q_f32(bias + n)));
                }
#endif
                for (; n < N; ++n) crow[n] += bias[n];
            }
        }
        return;
#else
        if (bias != NULL) {
            for (int m = 0; m < M; ++m) {
                memcpy(C + (size_t)m * (size_t)N, bias, (size_t)N * sizeof(float));
            }
        } else {
            memset(C, 0, (size_t)M * (size_t)N * sizeof(float));
        }
#endif
    }
#if defined(__APPLE__)
    cblas_sgemm(
        CblasRowMajor, CblasNoTrans, CblasTrans,
        M, N, K,
        1.0f, A, K,
        B_mat, K,
        1.0f, C, N
    );
#else
    for (int m = 0; m < M; ++m) {
        const float *arow = A + (size_t)m * (size_t)K;
        float *crow = C + (size_t)m * (size_t)N;
        for (int n = 0; n < N; ++n) {
            const float *brow = B_mat + (size_t)n * (size_t)K;
            float s = 0.0f;
            for (int k = 0; k < K; ++k) s += arow[k] * brow[k];
            crow[n] += s;
        }
    }
#endif
}

/* C[M, N] = A[M, K] @ B[K, N] (NoTrans, NoTrans) */
static void matmul_nn(int M, int N, int K, const float *A, const float *B_mat, float *C) {
    if (M == 1) {
        memset(C, 0, (size_t)N * sizeof(float));
        for (int k = 0; k < K; ++k) {
            const float a = A[k];
            const float *brow = B_mat + (size_t)k * (size_t)N;
#if defined(__ARM_NEON) || defined(__aarch64__)
            float32x4_t av = vdupq_n_f32(a);
            int n = 0;
            for (; n + 4 <= N; n += 4) {
                float32x4_t cv = vld1q_f32(C + n);
                cv = vfmaq_f32(cv, av, vld1q_f32(brow + n));
                vst1q_f32(C + n, cv);
            }
            for (; n < N; ++n) C[n] += a * brow[n];
#else
            for (int n = 0; n < N; ++n) C[n] += a * brow[n];
#endif
        }
        return;
    }
#if defined(__APPLE__)
    cblas_sgemm(
        CblasRowMajor, CblasNoTrans, CblasNoTrans,
        M, N, K,
        1.0f, A, K,
        B_mat, N,
        0.0f, C, N
    );
#else
    for (int m = 0; m < M; ++m) {
        const float *arow = A + (size_t)m * (size_t)K;
        float *crow = C + (size_t)m * (size_t)N;
        memset(crow, 0, (size_t)N * sizeof(float));
        for (int k = 0; k < K; ++k) {
            const float a = arow[k];
            const float *brow = B_mat + (size_t)k * (size_t)N;
            for (int n = 0; n < N; ++n) crow[n] += a * brow[n];
        }
    }
#endif
}

/* Fused single-row linear moments for M == 1 (keeps x, x_sq, prev_var hot in L1). */
static void linear_moments_b1(
    int N, int K,
    const float *x,
    const float *x_sq,
    const float *prev_var, /* may be NULL */
    const float *w_mu,
    const float *w_var,
    const float *w_m2,     /* may be NULL when prev_var == NULL */
    const float *b_mu,
    const float *b_var,
    float *out_mean,
    float *out_var
) {
#if defined(__ARM_NEON) || defined(__aarch64__)
    if (prev_var == NULL) {
        for (int n = 0; n < N; ++n) {
            const float *rmu = w_mu + (size_t)n * (size_t)K;
            const float *rvar = w_var + (size_t)n * (size_t)K;
            float32x4_t amu0 = vdupq_n_f32(0.0f), amu1 = vdupq_n_f32(0.0f);
            float32x4_t avar0 = vdupq_n_f32(0.0f), avar1 = vdupq_n_f32(0.0f);
            int k = 0;
            for (; k + 8 <= K; k += 8) {
                float32x4_t x0 = vld1q_f32(x + k), x1 = vld1q_f32(x + k + 4);
                float32x4_t xs0 = vld1q_f32(x_sq + k), xs1 = vld1q_f32(x_sq + k + 4);
                amu0  = vfmaq_f32(amu0,  x0,  vld1q_f32(rmu + k));
                amu1  = vfmaq_f32(amu1,  x1,  vld1q_f32(rmu + k + 4));
                avar0 = vfmaq_f32(avar0, xs0, vld1q_f32(rvar + k));
                avar1 = vfmaq_f32(avar1, xs1, vld1q_f32(rvar + k + 4));
            }
            amu0 = vaddq_f32(amu0, amu1);
            avar0 = vaddq_f32(avar0, avar1);
            for (; k + 4 <= K; k += 4) {
                amu0  = vfmaq_f32(amu0,  vld1q_f32(x + k),    vld1q_f32(rmu + k));
                avar0 = vfmaq_f32(avar0, vld1q_f32(x_sq + k), vld1q_f32(rvar + k));
            }
            float smu = vaddvq_f32(amu0);
            float svar = vaddvq_f32(avar0);
            for (; k < K; ++k) {
                smu += x[k] * rmu[k];
                svar += x_sq[k] * rvar[k];
            }
            out_mean[n] = b_mu[n] + smu;
            out_var[n] = fmaxf(b_var[n] + svar, 0.0f);
        }
    } else {
        for (int n = 0; n < N; ++n) {
            const float *rmu = w_mu + (size_t)n * (size_t)K;
            const float *rvar = w_var + (size_t)n * (size_t)K;
            const float *rm2 = w_m2 + (size_t)n * (size_t)K;
            float32x4_t amu0 = vdupq_n_f32(0.0f), amu1 = vdupq_n_f32(0.0f);
            float32x4_t avar0 = vdupq_n_f32(0.0f), avar1 = vdupq_n_f32(0.0f);
            float32x4_t am20 = vdupq_n_f32(0.0f), am21 = vdupq_n_f32(0.0f);
            int k = 0;
            for (; k + 8 <= K; k += 8) {
                float32x4_t x0 = vld1q_f32(x + k), x1 = vld1q_f32(x + k + 4);
                float32x4_t xs0 = vld1q_f32(x_sq + k), xs1 = vld1q_f32(x_sq + k + 4);
                float32x4_t pv0 = vld1q_f32(prev_var + k), pv1 = vld1q_f32(prev_var + k + 4);
                amu0  = vfmaq_f32(amu0,  x0,  vld1q_f32(rmu + k));
                amu1  = vfmaq_f32(amu1,  x1,  vld1q_f32(rmu + k + 4));
                avar0 = vfmaq_f32(avar0, xs0, vld1q_f32(rvar + k));
                avar1 = vfmaq_f32(avar1, xs1, vld1q_f32(rvar + k + 4));
                am20  = vfmaq_f32(am20,  pv0, vld1q_f32(rm2 + k));
                am21  = vfmaq_f32(am21,  pv1, vld1q_f32(rm2 + k + 4));
            }
            amu0 = vaddq_f32(amu0, amu1);
            avar0 = vaddq_f32(avar0, avar1);
            am20 = vaddq_f32(am20, am21);
            for (; k + 4 <= K; k += 4) {
                amu0  = vfmaq_f32(amu0,  vld1q_f32(x + k),        vld1q_f32(rmu + k));
                avar0 = vfmaq_f32(avar0, vld1q_f32(x_sq + k),     vld1q_f32(rvar + k));
                am20  = vfmaq_f32(am20,  vld1q_f32(prev_var + k), vld1q_f32(rm2 + k));
            }
            float smu = vaddvq_f32(amu0);
            float svar = vaddvq_f32(vaddq_f32(avar0, am20));
            for (; k < K; ++k) {
                smu += x[k] * rmu[k];
                svar += x_sq[k] * rvar[k] + prev_var[k] * rm2[k];
            }
            out_mean[n] = b_mu[n] + smu;
            out_var[n] = fmaxf(b_var[n] + svar, 0.0f);
        }
    }
#else
    linear_nt_bias(1, N, K, x, w_mu, b_mu, out_mean, 0);
    linear_nt_bias(1, N, K, x_sq, w_var, b_var, out_var, 0);
    if (prev_var != NULL) {
        linear_nt_bias(1, N, K, prev_var, w_m2, NULL, out_var, 1);
    }
    for (int n = 0; n < N; ++n) out_var[n] = fmaxf(out_var[n], 0.0f);
#endif
}

static void linear_moments(
    int B, int N, int K,
    const float *x,
    const float *x_sq,
    const float *prev_var,
    const float *w_mu,
    const float *w_var,
    const float *w_m2,
    const float *b_mu,
    const float *b_var,
    float *out_mean,
    float *out_var
) {
    if (B == 1) {
        linear_moments_b1(
            N, K, x, x_sq, prev_var, w_mu, w_var, w_m2, b_mu, b_var, out_mean, out_var
        );
        return;
    }
    linear_nt_bias(B, N, K, x, w_mu, b_mu, out_mean, 0);
    linear_nt_bias(B, N, K, x_sq, w_var, b_var, out_var, 0);
    if (prev_var != NULL) {
        linear_nt_bias(B, N, K, prev_var, w_m2, NULL, out_var, 1);
    }
    const int total = B * N;
    for (int i = 0; i < total; ++i) {
        if (out_var[i] < 0.0f) {
            out_var[i] = 0.0f;
        }
    }
}

typedef struct {
    int32_t in_features;
    int32_t out_features;
    float *w_mu;
    float *w_var;
    float *w_m2;
    float *b_mu;
    float *b_var;
} npfp_layer_t;

typedef struct {
    /* Architecture specification */
    int32_t window_size;
    int32_t num_features;
    int32_t num_static;
    int32_t num_rv_static;
    int32_t in_width;
    int32_t num_layers;
    int32_t layer_widths[NPFP_MAX_LAYERS + 1];
    int32_t max_hidden;
    int32_t max_linear_in;
    int32_t use_summary_skip;
    int32_t summary_dim;
    int32_t vov_dim;
    int32_t penultimate_idx;
    int32_t pen_width;
    int32_t pen_utri_pairs;

    /* Scalar hyperparameters */
    float std_floor;
    float variance_floor;
    float stein_alpha;
    float input_leak;
    float npn_r;
    float npn_q;
    float npn_tau;
    float log_q_sq;

    /* Packed weight arena (single aligned allocation) */
    void *weight_arena;
    npfp_layer_t layers[NPFP_MAX_LAYERS];
    float *p_utri;       /* [pen_utri_pairs, pen_in] */
    float *w_out_utri;   /* [2, pen_utri_pairs] */
    int32_t *utri_i;     /* [pen_utri_pairs] */
    int32_t *utri_j;     /* [pen_utri_pairs] */

    float *summary_mean;
    float *summary_whiten;
    float *summary_whiten_sq;
    npfp_layer_t summary_skip;
    npfp_layer_t vov_head;

    /* Pre-allocated scratch arena (single aligned allocation, grows if B > batch_cap) */
    int32_t batch_cap;
    void *scratch_arena;
    float *flat_bounded;
    float *work_sq;
    float *act_mean_a;
    float *act_mean_b;
    float *act_var_a;
    float *act_var_b;
    float *npn_smean;
    float *npn_v;
    float *npn_d;
    float *npn_mu_sq_d;
    float *npn_e1d;
    float *npn_evp;
    float *cov_z_utri;
    float *cov_h_utri;
    float *summary_raw;
    float *summary_x;
    float *vov_x;
    float *skip_out_mean;
    float *skip_out_var;
    float *vov_out_mean;
    float *vov_out_var;
    float *gh_buf;
    size_t tile_win_stride;
    size_t tile_stat_stride;
    size_t worker_vf_stride;
    float *tile_win_a;
    float *tile_win_b;
    float *tile_win_c;
    float *tile_stat_a;
    float *tile_stat_b;
    float *tile_stat_c;
    float *vforce_a;
    float *vforce_b;
    float *vforce_c;
    float *vforce_d;
    float *vforce_e;
    float *vforce_f;

    /* Optional input-variance scratch (allocated lazily only if needed) */
    int32_t var_batch_cap;
    void *var_scratch_arena;
    float *flat_var_in;
    float *summary_var_raw;
    float *summary_var_x;
    float *tile_wvar;
    float *tile_svar;
} npfp_engine_t;

static int alloc_scratch_arena(npfp_engine_t *e, int32_t cap) {
    if (cap <= e->batch_cap && e->scratch_arena != NULL) {
        return 0;
    }
    if (cap < 1) {
        cap = 1;
    }
    const size_t B = (size_t)cap;
    const size_t in_w = (size_t)e->in_width;
    const size_t max_lin = (size_t)e->max_linear_in;
    const size_t max_h = (size_t)e->max_hidden;
    const size_t pen_w = (size_t)(e->pen_width > 0 ? e->pen_width : 1);
    const size_t utri_m = (size_t)(e->pen_utri_pairs > 0 ? e->pen_utri_pairs : 1);
    const size_t sum_d = (size_t)(e->summary_dim > 0 ? e->summary_dim : 1);
    const size_t vov_d = (size_t)(e->vov_dim > 0 ? e->vov_dim : 1);
    const size_t tile_win_n = (size_t)NPFP_TILE_B * (size_t)(e->window_size * e->num_features);
    const size_t tile_stat_n = (size_t)NPFP_TILE_B * (size_t)(e->num_static > 0 ? e->num_static : 1);
    const size_t tile_win_stride = round_up_64(tile_win_n * sizeof(float)) / sizeof(float);
    const size_t tile_stat_stride = round_up_64(tile_stat_n * sizeof(float)) / sizeof(float);

    const size_t chunk_b = (B + NPFP_MAX_WORKERS - 1u) / NPFP_MAX_WORKERS;
    size_t vf_n = chunk_b * max_h;
    if ((size_t)(B < NPFP_BIV_TILE ? B : NPFP_BIV_TILE) * utri_m > vf_n) {
        vf_n = (size_t)(B < NPFP_BIV_TILE ? B : NPFP_BIV_TILE) * utri_m;
    }
    if (B * 11u > vf_n) {
        vf_n = B * 11u;
    }
    if (B * max_h > vf_n) {
        /* When single-threaded (W=1), worker 0 may process up to B rows. */
        vf_n = B * max_h;
    }
    const size_t vf_stride = round_up_64(vf_n * sizeof(float)) / sizeof(float);

    size_t total_bytes = 0;
    total_bytes += round_up_64(B * in_w * sizeof(float));     /* flat_bounded */
    total_bytes += round_up_64(B * max_lin * sizeof(float));  /* work_sq */
    total_bytes += round_up_64(B * max_h * sizeof(float));    /* act_mean_a */
    total_bytes += round_up_64(B * max_h * sizeof(float));    /* act_mean_b */
    total_bytes += round_up_64(B * max_h * sizeof(float));    /* act_var_a */
    total_bytes += round_up_64(B * max_h * sizeof(float));    /* act_var_b */
    total_bytes += round_up_64(B * pen_w * sizeof(float));    /* npn_smean */
    total_bytes += round_up_64(B * pen_w * sizeof(float));    /* npn_v */
    total_bytes += round_up_64(B * pen_w * sizeof(float));    /* npn_d */
    total_bytes += round_up_64(B * pen_w * sizeof(float));    /* npn_mu_sq_d */
    total_bytes += round_up_64(B * pen_w * sizeof(float));    /* npn_e1d */
    total_bytes += round_up_64(B * pen_w * sizeof(float));    /* npn_evp */
    total_bytes += round_up_64(B * utri_m * sizeof(float));   /* cov_z_utri */
    total_bytes += round_up_64(B * utri_m * sizeof(float));   /* cov_h_utri */
    total_bytes += round_up_64(B * sum_d * sizeof(float));    /* summary_raw */
    total_bytes += round_up_64(B * sum_d * sizeof(float));    /* summary_x */
    total_bytes += round_up_64(B * vov_d * sizeof(float));    /* vov_x */
    total_bytes += round_up_64(B * 2u * sizeof(float));       /* skip_out_mean */
    total_bytes += round_up_64(B * 2u * sizeof(float));       /* skip_out_var */
    total_bytes += round_up_64(B * 1u * sizeof(float));       /* vov_out_mean */
    total_bytes += round_up_64(B * 1u * sizeof(float));       /* vov_out_var */
    total_bytes += round_up_64(B * 11u * sizeof(float));      /* gh_buf */
    total_bytes += tile_win_stride * sizeof(float) * 3u * NPFP_MAX_WORKERS;
    total_bytes += tile_stat_stride * sizeof(float) * 3u * NPFP_MAX_WORKERS;
    total_bytes += vf_stride * sizeof(float) * 6u * NPFP_MAX_WORKERS;

    void *mem = aligned_alloc64(total_bytes);
    if (mem == NULL) {
        return -1;
    }
    free(e->scratch_arena);
    e->scratch_arena = mem;
    e->batch_cap = cap;
    e->tile_win_stride = tile_win_stride;
    e->tile_stat_stride = tile_stat_stride;
    e->worker_vf_stride = vf_stride;

    uint8_t *p = (uint8_t *)mem;
#define CARVE(ptr, count) do { (ptr) = (float *)p; p += round_up_64((size_t)(count) * sizeof(float)); } while (0)
    CARVE(e->tile_win_a, tile_win_stride * NPFP_MAX_WORKERS);
    CARVE(e->tile_win_b, tile_win_stride * NPFP_MAX_WORKERS);
    CARVE(e->tile_win_c, tile_win_stride * NPFP_MAX_WORKERS);
    CARVE(e->tile_stat_a, tile_stat_stride * NPFP_MAX_WORKERS);
    CARVE(e->tile_stat_b, tile_stat_stride * NPFP_MAX_WORKERS);
    CARVE(e->tile_stat_c, tile_stat_stride * NPFP_MAX_WORKERS);
    CARVE(e->flat_bounded, B * in_w);
    CARVE(e->work_sq, B * max_lin);
    CARVE(e->act_mean_a, B * max_h);
    CARVE(e->act_mean_b, B * max_h);
    CARVE(e->act_var_a, B * max_h);
    CARVE(e->act_var_b, B * max_h);
    CARVE(e->npn_smean, B * pen_w);
    CARVE(e->npn_v, B * pen_w);
    CARVE(e->npn_d, B * pen_w);
    CARVE(e->npn_mu_sq_d, B * pen_w);
    CARVE(e->npn_e1d, B * pen_w);
    CARVE(e->npn_evp, B * pen_w);
    CARVE(e->cov_z_utri, B * utri_m);
    CARVE(e->cov_h_utri, B * utri_m);
    CARVE(e->summary_raw, B * sum_d);
    CARVE(e->summary_x, B * sum_d);
    CARVE(e->vov_x, B * vov_d);
    CARVE(e->skip_out_mean, B * 2u);
    CARVE(e->skip_out_var, B * 2u);
    CARVE(e->vov_out_mean, B);
    CARVE(e->vov_out_var, B);
    CARVE(e->gh_buf, B * 11u);
    CARVE(e->vforce_a, vf_stride * NPFP_MAX_WORKERS);
    CARVE(e->vforce_b, vf_stride * NPFP_MAX_WORKERS);
    CARVE(e->vforce_c, vf_stride * NPFP_MAX_WORKERS);
    CARVE(e->vforce_d, vf_stride * NPFP_MAX_WORKERS);
    CARVE(e->vforce_e, vf_stride * NPFP_MAX_WORKERS);
    CARVE(e->vforce_f, vf_stride * NPFP_MAX_WORKERS);
#undef CARVE
    return 0;
}

static int alloc_var_scratch(npfp_engine_t *e, int32_t cap) {
    if (cap <= e->var_batch_cap && e->var_scratch_arena != NULL) {
        return 0;
    }
    const size_t B = (size_t)cap;
    const size_t in_w = (size_t)e->in_width;
    const size_t sum_d = (size_t)(e->summary_dim > 0 ? e->summary_dim : 1);
    const size_t tile_win_stride = e->tile_win_stride;
    const size_t tile_stat_stride = e->tile_stat_stride;

    size_t total_bytes = 0;
    total_bytes += round_up_64(B * in_w * sizeof(float));
    total_bytes += round_up_64(B * sum_d * sizeof(float)) * 2u;
    total_bytes += tile_win_stride * sizeof(float) * NPFP_MAX_WORKERS;
    total_bytes += tile_stat_stride * sizeof(float) * NPFP_MAX_WORKERS;

    void *mem = aligned_alloc64(total_bytes);
    if (mem == NULL) {
        return -1;
    }
    free(e->var_scratch_arena);
    e->var_scratch_arena = mem;
    e->var_batch_cap = cap;

    uint8_t *p = (uint8_t *)mem;
    e->flat_var_in = (float *)p; p += round_up_64(B * in_w * sizeof(float));
    e->summary_var_raw = (float *)p; p += round_up_64(B * sum_d * sizeof(float));
    e->summary_var_x = (float *)p; p += round_up_64(B * sum_d * sizeof(float));
    e->tile_wvar = (float *)p; p += tile_win_stride * sizeof(float) * NPFP_MAX_WORKERS;
    e->tile_svar = (float *)p;
    return 0;
}

void npfp_engine_destroy(npfp_engine_t *e) {
    if (e == NULL) return;
    free(e->weight_arena);
    free(e->scratch_arena);
    free(e->var_scratch_arena);
    free(e);
}

npfp_engine_t *npfp_engine_create(
    int32_t window_size,
    int32_t num_features,
    int32_t num_static,
    int32_t num_rv_static,
    int32_t num_layers,
    const int32_t *layer_widths,
    int32_t use_summary_skip,
    float std_floor,
    float variance_floor,
    float stein_alpha,
    float input_leak,
    int32_t initial_batch_cap
) {
    if (window_size <= 0 || num_features <= 0 || num_static < 0 ||
        num_rv_static < 0 || num_rv_static > num_static ||
        num_layers < 2 || num_layers > NPFP_MAX_LAYERS || layer_widths == NULL) {
        return NULL;
    }
    npfp_engine_t *e = (npfp_engine_t *)calloc(1, sizeof(npfp_engine_t));
    if (e == NULL) return NULL;

    e->window_size = window_size;
    e->num_features = num_features;
    e->num_static = num_static;
    e->num_rv_static = num_rv_static;
    e->in_width = window_size * num_features + num_static;
    e->num_layers = num_layers;
    e->use_summary_skip = use_summary_skip ? 1 : 0;
    e->std_floor = std_floor;
    e->variance_floor = variance_floor;
    e->stein_alpha = stein_alpha;
    e->input_leak = input_leak;
    e->npn_r = 1.0f;
    e->npn_q = 2.0f;
    e->npn_tau = 1.0f;
    e->log_q_sq = 2.0f * logf(2.0f);

    int32_t max_h = 2;
    int32_t max_lin = e->in_width;
    for (int i = 0; i <= num_layers; ++i) {
        e->layer_widths[i] = layer_widths[i];
        if (i > 0 && layer_widths[i] > max_h) max_h = layer_widths[i];
        if (i < num_layers && layer_widths[i] > max_lin) max_lin = layer_widths[i];
    }
    if (e->use_summary_skip) {
        e->summary_dim = 3 * num_features + 2 * num_static;
        e->vov_dim = 2 * num_features + (num_rv_static > 0 ? 3 : 0);
        if (e->summary_dim > max_lin) max_lin = e->summary_dim;
        if (e->vov_dim > max_lin) max_lin = e->vov_dim;
    }
    e->max_hidden = max_h;
    e->max_linear_in = max_lin;
    e->penultimate_idx = num_layers - 2;
    e->pen_width = layer_widths[e->penultimate_idx + 1];
    e->pen_utri_pairs = (e->pen_width <= 128)
        ? (e->pen_width * (e->pen_width - 1)) / 2
        : 0;

    /* Compute single aligned weight arena size */
    size_t w_bytes = 0;
    for (int l = 0; l < num_layers; ++l) {
        size_t inf = (size_t)layer_widths[l];
        size_t outf = (size_t)layer_widths[l + 1];
        w_bytes += round_up_64(outf * inf * sizeof(float)) * 3u; /* mu, var, m2 */
        w_bytes += round_up_64(outf * sizeof(float)) * 2u;       /* b_mu, b_var */
    }
    if (e->pen_utri_pairs > 0) {
        size_t m = (size_t)e->pen_utri_pairs;
        size_t pen_in = (size_t)layer_widths[e->penultimate_idx];
        w_bytes += round_up_64(m * pen_in * sizeof(float));
        w_bytes += round_up_64(2u * m * sizeof(float));
        w_bytes += round_up_64(m * sizeof(int32_t)) * 2u;
    }
    if (e->use_summary_skip) {
        size_t sd = (size_t)e->summary_dim;
        size_t vd = (size_t)e->vov_dim;
        w_bytes += round_up_64(sd * sizeof(float));       /* summary_mean */
        w_bytes += round_up_64(sd * sd * sizeof(float)) * 2u; /* summary_whiten, sq */
        w_bytes += round_up_64(2u * sd * sizeof(float)) * 3u; /* skip w_mu, w_var, w_m2 */
        w_bytes += round_up_64(2u * sizeof(float)) * 2u;      /* skip b_mu, b_var */
        w_bytes += round_up_64(vd * sizeof(float)) * 3u;      /* vov w_mu, w_var, w_m2 */
        w_bytes += round_up_64(1u * sizeof(float)) * 2u;      /* vov b_mu, b_var */
    }

    e->weight_arena = aligned_alloc64(w_bytes);
    if (e->weight_arena == NULL) {
        npfp_engine_destroy(e);
        return NULL;
    }
    memset(e->weight_arena, 0, w_bytes);

    uint8_t *wp = (uint8_t *)e->weight_arena;
#define WCARVE(ptr, count) do { (ptr) = (float *)wp; wp += round_up_64((size_t)(count) * sizeof(float)); } while (0)
    for (int l = 0; l < num_layers; ++l) {
        int32_t inf = layer_widths[l];
        int32_t outf = layer_widths[l + 1];
        e->layers[l].in_features = inf;
        e->layers[l].out_features = outf;
        WCARVE(e->layers[l].w_mu, (size_t)outf * (size_t)inf);
        WCARVE(e->layers[l].w_var, (size_t)outf * (size_t)inf);
        WCARVE(e->layers[l].w_m2, (size_t)outf * (size_t)inf);
        WCARVE(e->layers[l].b_mu, (size_t)outf);
        WCARVE(e->layers[l].b_var, (size_t)outf);
    }
    if (e->pen_utri_pairs > 0) {
        size_t m = (size_t)e->pen_utri_pairs;
        size_t pen_in = (size_t)layer_widths[e->penultimate_idx];
        WCARVE(e->p_utri, m * pen_in);
        WCARVE(e->w_out_utri, 2u * m);
        e->utri_i = (int32_t *)wp; wp += round_up_64(m * sizeof(int32_t));
        e->utri_j = (int32_t *)wp; wp += round_up_64(m * sizeof(int32_t));
        int32_t p = 0;
        for (int32_t i = 0; i < e->pen_width; ++i) {
            for (int32_t j = i + 1; j < e->pen_width; ++j) {
                e->utri_i[p] = i;
                e->utri_j[p] = j;
                ++p;
            }
        }
    }
    if (e->use_summary_skip) {
        size_t sd = (size_t)e->summary_dim;
        size_t vd = (size_t)e->vov_dim;
        WCARVE(e->summary_mean, sd);
        WCARVE(e->summary_whiten, sd * sd);
        WCARVE(e->summary_whiten_sq, sd * sd);
        e->summary_skip.in_features = e->summary_dim;
        e->summary_skip.out_features = 2;
        WCARVE(e->summary_skip.w_mu, 2u * sd);
        WCARVE(e->summary_skip.w_var, 2u * sd);
        WCARVE(e->summary_skip.w_m2, 2u * sd);
        WCARVE(e->summary_skip.b_mu, 2u);
        WCARVE(e->summary_skip.b_var, 2u);
        e->vov_head.in_features = e->vov_dim;
        e->vov_head.out_features = 1;
        WCARVE(e->vov_head.w_mu, vd);
        WCARVE(e->vov_head.w_var, vd);
        WCARVE(e->vov_head.w_m2, vd);
        WCARVE(e->vov_head.b_mu, 1u);
        WCARVE(e->vov_head.b_var, 1u);
    }
#undef WCARVE

    if (alloc_scratch_arena(e, initial_batch_cap > 0 ? initial_batch_cap : 256) != 0) {
        npfp_engine_destroy(e);
        return NULL;
    }
    return e;
}

static void pack_layer_from_rho(
    npfp_layer_t *L,
    float std_floor,
    const float *w_mu,
    const float *w_rho,
    const float *b_mu,
    const float *b_rho
) {
    const size_t nw = (size_t)L->out_features * (size_t)L->in_features;
    const size_t nb = (size_t)L->out_features;
    memcpy(L->w_mu, w_mu, nw * sizeof(float));
    memcpy(L->b_mu, b_mu, nb * sizeof(float));
    for (size_t i = 0; i < nw; ++i) {
        float s = std_floor + fast_softplusf(w_rho[i]);
        float v = s * s;
        L->w_var[i] = v;
        L->w_m2[i] = w_mu[i] * w_mu[i] + v;
    }
    for (size_t i = 0; i < nb; ++i) {
        float s = std_floor + fast_softplusf(b_rho[i]);
        L->b_var[i] = s * s;
    }
}

void npfp_engine_set_layer_weights(
    npfp_engine_t *e,
    int32_t layer_idx,
    const float *w_mu,
    const float *w_rho,
    const float *b_mu,
    const float *b_rho
) {
    if (e == NULL || layer_idx < 0 || layer_idx >= e->num_layers) return;
    pack_layer_from_rho(&e->layers[layer_idx], e->std_floor, w_mu, w_rho, b_mu, b_rho);
}

void npfp_engine_set_summary_weights(
    npfp_engine_t *e,
    const float *summary_mean,
    const float *summary_whiten,
    const float *skip_w_mu,
    const float *skip_w_rho,
    const float *skip_b_mu,
    const float *skip_b_rho,
    const float *vov_w_mu,
    const float *vov_w_rho,
    const float *vov_b_mu,
    const float *vov_b_rho
) {
    if (e == NULL || !e->use_summary_skip) return;
    const size_t sd = (size_t)e->summary_dim;
    if (summary_mean != NULL) {
        memcpy(e->summary_mean, summary_mean, sd * sizeof(float));
    }
    if (summary_whiten != NULL) {
        memcpy(e->summary_whiten, summary_whiten, sd * sd * sizeof(float));
        for (size_t i = 0; i < sd * sd; ++i) {
            e->summary_whiten_sq[i] = summary_whiten[i] * summary_whiten[i];
        }
    }
    pack_layer_from_rho(&e->summary_skip, e->std_floor, skip_w_mu, skip_w_rho, skip_b_mu, skip_b_rho);
    pack_layer_from_rho(&e->vov_head, e->std_floor, vov_w_mu, vov_w_rho, vov_b_mu, vov_b_rho);
}

/* Must be called after updating layer weights so P_utri and W_out_utri match. */
void npfp_engine_finalize_weights(npfp_engine_t *e) {
    if (e == NULL || e->pen_utri_pairs <= 0) return;
    const npfp_layer_t *pen = &e->layers[e->penultimate_idx];
    const npfp_layer_t *out = &e->layers[e->num_layers - 1];
    const int32_t pen_in = pen->in_features;
    const int32_t pen_w = e->pen_width;
    const int32_t M = e->pen_utri_pairs;

    for (int32_t p = 0; p < M; ++p) {
        const int32_t i = e->utri_i[p];
        const int32_t j = e->utri_j[p];
        const float *wi = pen->w_mu + (size_t)i * (size_t)pen_in;
        const float *wj = pen->w_mu + (size_t)j * (size_t)pen_in;
        float *prow = e->p_utri + (size_t)p * (size_t)pen_in;
        for (int32_t k = 0; k < pen_in; ++k) {
            prow[k] = wi[k] * wj[k];
        }
        e->w_out_utri[p]     = 2.0f * out->w_mu[i]         * out->w_mu[j];
        e->w_out_utri[M + p] = 2.0f * out->w_mu[pen_w + i] * out->w_mu[pen_w + j];
    }
}

/* L1-tiled input preprocessing worker over batch slice [b_start, b_end). */
static void preprocess_inputs_worker(
    npfp_engine_t *e,
    int32_t b_start,
    int32_t b_end,
    size_t worker_id,
    const float *win,
    const float *stat,
    const float *win_var,
    const float *stat_var
) {
    const int32_t W = e->window_size;
    const int32_t D = e->num_features;
    const int32_t S = e->num_static;
    const int32_t S_rv = e->num_rv_static;
    const int32_t WD = W * D;
    const int32_t in_w = e->in_width;
    const float leak = e->input_leak;
    const float inv_w = 1.0f / (float)W;
    const int has_var = (win_var != NULL || stat_var != NULL);
    const float inv_rv = (S_rv > 0) ? (1.0f / (float)S_rv) : 0.0f;

    float *wa = e->tile_win_a + worker_id * e->tile_win_stride;
    float *wb = e->tile_win_b + worker_id * e->tile_win_stride;
    float *wc = e->tile_win_c + worker_id * e->tile_win_stride;
    float *sa = e->tile_stat_a + worker_id * e->tile_stat_stride;
    float *sb = e->tile_stat_b + worker_id * e->tile_stat_stride;
    float *sc = e->tile_stat_c + worker_id * e->tile_stat_stride;
    float *wvar_buf = has_var ? (e->tile_wvar + worker_id * e->tile_win_stride) : NULL;

    for (int32_t b0 = b_start; b0 < b_end; b0 += NPFP_TILE_B) {
        const int32_t nb = (b0 + NPFP_TILE_B <= b_end) ? NPFP_TILE_B : (b_end - b0);
        const int n_win = nb * WD;
        const float *w_src = win + (size_t)b0 * (size_t)WD;

        int i = 0;
#if defined(__aarch64__)
        const float32x4_t inv_clip_v = vdupq_n_f32(NPFP_INV_CLIP);
        for (; i + 4 <= n_win; i += 4) {
            vst1q_f32(wa + i, vmulq_f32(vld1q_f32(w_src + i), inv_clip_v));
        }
#endif
        for (; i < n_win; ++i) {
            wa[i] = w_src[i] * NPFP_INV_CLIP;
        }
        vec_tanhf(wb, wa, n_win);
        if (e->use_summary_skip) {
            vec_asinhf(wc, wa, n_win);
        }

        if (has_var && win_var != NULL) {
            const float *wv_src = win_var + (size_t)b0 * (size_t)WD;
            i = 0;
#if defined(__aarch64__)
            const float32x4_t zero_v = vdupq_n_f32(0.0f);
            const float32x4_t one_v = vdupq_n_f32(1.0f);
            const float32x4_t leak_v = vdupq_n_f32(leak);
            for (; i + 4 <= n_win; i += 4) {
                const float32x4_t tv = vmaxq_f32(vld1q_f32(wv_src + i), zero_v);
                const float32x4_t th = vld1q_f32(wb + i);
                const float32x4_t deriv = vaddq_f32(vfmsq_f32(one_v, th, th), leak_v);
                vst1q_f32(wvar_buf + i, vmulq_f32(vmulq_f32(deriv, deriv), tv));
            }
#endif
            for (; i < n_win; ++i) {
                float tv = fmaxf(wv_src[i], 0.0f);
                float th = wb[i];
                float sech_sq = 1.0f - th * th;
                float deriv = sech_sq + leak;
                wvar_buf[i] = deriv * deriv * tv;
            }
            for (int32_t r = 0; r < nb; ++r) {
                memcpy(
                    e->flat_var_in + (size_t)(b0 + r) * (size_t)in_w,
                    wvar_buf + (size_t)r * (size_t)WD,
                    (size_t)WD * sizeof(float)
                );
            }
        } else if (has_var) {
            for (int32_t r = 0; r < nb; ++r) {
                memset(
                    e->flat_var_in + (size_t)(b0 + r) * (size_t)in_w,
                    0,
                    (size_t)WD * sizeof(float)
                );
            }
        }

        for (int32_t r = 0; r < nb; ++r) {
            const int32_t b = b0 + r;
            const float *w_r = w_src + (size_t)r * (size_t)WD;
            const float *tb_r = wb + (size_t)r * (size_t)WD;
            float *fb_r = e->flat_bounded + (size_t)b * (size_t)in_w;

            if (leak > 0.0f) {
                int j = 0;
#if defined(__aarch64__)
                const float32x4_t clip_v = vdupq_n_f32(NPFP_INPUT_CLIP);
                const float32x4_t leak_v = vdupq_n_f32(leak);
                const float32x4_t clo = vdupq_n_f32(-1.0e4f);
                const float32x4_t chi = vdupq_n_f32(1.0e4f);
                for (; j + 4 <= WD; j += 4) {
                    const float32x4_t c = vminq_f32(vmaxq_f32(vld1q_f32(w_r + j), clo), chi);
                    vst1q_f32(fb_r + j, vfmaq_f32(vmulq_f32(clip_v, vld1q_f32(tb_r + j)), leak_v, c));
                }
#endif
                for (; j < WD; ++j) {
                    float c = clampf(w_r[j], -1.0e4f, 1.0e4f);
                    fb_r[j] = NPFP_INPUT_CLIP * tb_r[j] + leak * c;
                }
            } else {
                int j = 0;
#if defined(__aarch64__)
                const float32x4_t clip_v = vdupq_n_f32(NPFP_INPUT_CLIP);
                for (; j + 4 <= WD; j += 4) {
                    vst1q_f32(fb_r + j, vmulq_f32(clip_v, vld1q_f32(tb_r + j)));
                }
#endif
                for (; j < WD; ++j) {
                    fb_r[j] = NPFP_INPUT_CLIP * tb_r[j];
                }
            }

            if (e->use_summary_skip) {
                const float *tc_r = wc + (size_t)r * (size_t)WD;
                float *sr = e->summary_raw + (size_t)b * (size_t)e->summary_dim;
                float *vx = e->vov_x + (size_t)b * (size_t)e->vov_dim;

                if (D == 6) {
#if defined(__aarch64__)
                    const float32x4_t clip_v = vdupq_n_f32(NPFP_INPUT_CLIP);
                    float32x4_t s_sum4 = vdupq_n_f32(0.0f), s_sq4 = vdupq_n_f32(0.0f);
                    float32x4_t v_asum4 = vdupq_n_f32(0.0f), v_sq4 = vdupq_n_f32(0.0f), v_amax4 = vdupq_n_f32(0.0f);
                    float32x2_t s_sum2 = vdup_n_f32(0.0f), s_sq2 = vdup_n_f32(0.0f);
                    float32x2_t v_asum2 = vdup_n_f32(0.0f), v_sq2 = vdup_n_f32(0.0f), v_amax2 = vdup_n_f32(0.0f);
                    for (int32_t w = 0; w < W; ++w) {
                        const float *tc_w = tc_r + (size_t)w * 6u;
                        const float *fb_w = fb_r + (size_t)w * 6u;
                        const float32x4_t sv4 = vmulq_f32(clip_v, vld1q_f32(tc_w));
                        const float32x2_t sv2 = vmul_f32(vget_low_f32(clip_v), vld1_f32(tc_w + 4));
                        const float32x4_t bv4 = vld1q_f32(fb_w);
                        const float32x2_t bv2 = vld1_f32(fb_w + 4);
                        const float32x4_t abv4 = vabsq_f32(bv4);
                        const float32x2_t abv2 = vabs_f32(bv2);
                        s_sum4 = vaddq_f32(s_sum4, sv4); s_sum2 = vadd_f32(s_sum2, sv2);
                        s_sq4 = vfmaq_f32(s_sq4, sv4, sv4); s_sq2 = vfma_f32(s_sq2, sv2, sv2);
                        v_asum4 = vaddq_f32(v_asum4, abv4); v_asum2 = vadd_f32(v_asum2, abv2);
                        v_sq4 = vfmaq_f32(v_sq4, bv4, bv4); v_sq2 = vfma_f32(v_sq2, bv2, bv2);
                        v_amax4 = vmaxq_f32(v_amax4, abv4); v_amax2 = vmax_f32(v_amax2, abv2);
                    }
                    const float32x4_t inv_w4 = vdupq_n_f32(inv_w);
                    const float32x2_t inv_w2 = vdup_n_f32(inv_w);
                    const float32x4_t amean4 = vmulq_f32(v_asum4, inv_w4);
                    const float32x2_t amean2 = vmul_f32(v_asum2, inv_w2);
                    float32x4_t v_dev_sq4 = vdupq_n_f32(0.0f);
                    float32x2_t v_dev_sq2 = vdup_n_f32(0.0f);
                    for (int32_t w = 0; w < W; ++w) {
                        const float *fb_w = fb_r + (size_t)w * 6u;
                        const float32x4_t diff4 = vsubq_f32(vabsq_f32(vld1q_f32(fb_w)), amean4);
                        const float32x2_t diff2 = vsub_f32(vabs_f32(vld1_f32(fb_w + 4)), amean2);
                        v_dev_sq4 = vfmaq_f32(v_dev_sq4, diff4, diff4);
                        v_dev_sq2 = vfma_f32(v_dev_sq2, diff2, diff2);
                    }
                    float s_sum[6], s_sq[6], v_sq[6], v_amax[6], v_dev_sq[6];
                    vst1q_f32(s_sum, s_sum4); vst1_f32(s_sum + 4, s_sum2);
                    vst1q_f32(s_sq, s_sq4); vst1_f32(s_sq + 4, s_sq2);
                    vst1q_f32(v_sq, v_sq4); vst1_f32(v_sq + 4, v_sq2);
                    vst1q_f32(v_amax, v_amax4); vst1_f32(v_amax + 4, v_amax2);
                    vst1q_f32(v_dev_sq, v_dev_sq4); vst1_f32(v_dev_sq + 4, v_dev_sq2);
                    const float *tc_last = tc_r + (size_t)(W - 1) * 6u;
                    for (int32_t d = 0; d < 6; ++d) {
                        sr[d]      = s_sum[d] * inv_w - e->summary_mean[d];
                        sr[6 + d]  = 0.5f * logf(s_sq[d] * inv_w + NPFP_EPS) - e->summary_mean[6 + d];
                        sr[12 + d] = NPFP_INPUT_CLIP * tc_last[d] - e->summary_mean[12 + d];
                        vx[d]      = logf(v_dev_sq[d] * inv_w + NPFP_EPS);
                        vx[6 + d]  = v_amax[d] - sqrtf(v_sq[d] * inv_w + NPFP_EPS);
                    }
#else
                    float s_sum[6] = {0}, s_sq[6] = {0};
                    float v_asum[6] = {0}, v_sq[6] = {0}, v_amax[6] = {0};
                    for (int32_t w = 0; w < W; ++w) {
                        const float *tc_w = tc_r + (size_t)w * 6u;
                        const float *fb_w = fb_r + (size_t)w * 6u;
                        for (int32_t d = 0; d < 6; ++d) {
                            float sv = NPFP_INPUT_CLIP * tc_w[d];
                            s_sum[d] += sv;
                            s_sq[d] += sv * sv;
                            float bv = fb_w[d];
                            float abv = fabsf(bv);
                            v_asum[d] += abv;
                            v_sq[d] += bv * bv;
                            if (abv > v_amax[d]) v_amax[d] = abv;
                        }
                    }
                    const float *tc_last = tc_r + (size_t)(W - 1) * 6u;
                    float v_dev_sq[6] = {0}, amean[6];
                    for (int32_t d = 0; d < 6; ++d) amean[d] = v_asum[d] * inv_w;
                    for (int32_t w = 0; w < W; ++w) {
                        const float *fb_w = fb_r + (size_t)w * 6u;
                        for (int32_t d = 0; d < 6; ++d) {
                            float diff = fabsf(fb_w[d]) - amean[d];
                            v_dev_sq[d] += diff * diff;
                        }
                    }
                    for (int32_t d = 0; d < 6; ++d) {
                        sr[d]      = s_sum[d] * inv_w - e->summary_mean[d];
                        sr[6 + d]  = 0.5f * logf(s_sq[d] * inv_w + NPFP_EPS) - e->summary_mean[6 + d];
                        sr[12 + d] = NPFP_INPUT_CLIP * tc_last[d] - e->summary_mean[12 + d];
                        vx[d]      = logf(v_dev_sq[d] * inv_w + NPFP_EPS);
                        vx[6 + d]  = v_amax[d] - sqrtf(v_sq[d] * inv_w + NPFP_EPS);
                    }
#endif
                } else if (D <= 16) {
                    float s_sum[16] = {0}, s_sq[16] = {0};
                    float v_asum[16] = {0}, v_sq[16] = {0}, v_amax[16] = {0};
                    for (int32_t w = 0; w < W; ++w) {
                        const float *tc_w = tc_r + (size_t)w * (size_t)D;
                        const float *fb_w = fb_r + (size_t)w * (size_t)D;
                        for (int32_t d = 0; d < D; ++d) {
                            float sv = NPFP_INPUT_CLIP * tc_w[d];
                            s_sum[d] += sv;
                            s_sq[d] += sv * sv;
                            float bv = fb_w[d];
                            float abv = fabsf(bv);
                            v_asum[d] += abv;
                            v_sq[d] += bv * bv;
                            if (abv > v_amax[d]) v_amax[d] = abv;
                        }
                    }
                    const float *tc_last = tc_r + (size_t)(W - 1) * (size_t)D;
                    float v_dev_sq[16] = {0};
                    float amean[16];
                    for (int32_t d = 0; d < D; ++d) amean[d] = v_asum[d] * inv_w;
                    for (int32_t w = 0; w < W; ++w) {
                        const float *fb_w = fb_r + (size_t)w * (size_t)D;
                        for (int32_t d = 0; d < D; ++d) {
                            float diff = fabsf(fb_w[d]) - amean[d];
                            v_dev_sq[d] += diff * diff;
                        }
                    }
                    for (int32_t d = 0; d < D; ++d) {
                        sr[d]         = s_sum[d] * inv_w - e->summary_mean[d];
                        sr[D + d]     = 0.5f * logf(s_sq[d] * inv_w + NPFP_EPS) - e->summary_mean[D + d];
                        sr[2 * D + d] = NPFP_INPUT_CLIP * tc_last[d] - e->summary_mean[2 * D + d];
                        vx[d]         = logf(v_dev_sq[d] * inv_w + NPFP_EPS);
                        vx[D + d]     = v_amax[d] - sqrtf(v_sq[d] * inv_w + NPFP_EPS);
                    }
                } else {
                    for (int32_t d = 0; d < D; ++d) {
                        float ss = 0.0f, ssq = 0.0f, va = 0.0f, vsq = 0.0f, vm = 0.0f;
                        for (int32_t w = 0; w < W; ++w) {
                            float sv = NPFP_INPUT_CLIP * tc_r[(size_t)w * (size_t)D + d];
                            ss += sv;
                            ssq += sv * sv;
                            float bv = fb_r[(size_t)w * (size_t)D + d];
                            float abv = fabsf(bv);
                            va += abv;
                            vsq += bv * bv;
                            if (abv > vm) vm = abv;
                        }
                        float am = va * inv_w;
                        float vdsq = 0.0f;
                        for (int32_t w = 0; w < W; ++w) {
                            float diff = fabsf(fb_r[(size_t)w * (size_t)D + d]) - am;
                            vdsq += diff * diff;
                        }
                        sr[d]         = ss * inv_w - e->summary_mean[d];
                        sr[D + d]     = 0.5f * logf(ssq * inv_w + NPFP_EPS) - e->summary_mean[D + d];
                        sr[2 * D + d] = NPFP_INPUT_CLIP * tc_r[(size_t)(W - 1) * (size_t)D + d] - e->summary_mean[2 * D + d];
                        vx[d]         = logf(vdsq * inv_w + NPFP_EPS);
                        vx[D + d]     = vm - sqrtf(vsq * inv_w + NPFP_EPS);
                    }
                }

                if (has_var && win_var != NULL) {
                    const float *wv_r = win_var + (size_t)b * (size_t)WD;
                    float *svr = e->summary_var_raw + (size_t)b * (size_t)e->summary_dim;
                    for (int32_t d = 0; d < D; ++d) {
                        float cv_sum = 0.0f, ssq_cv_sum = 0.0f, ssq = 0.0f;
                        float cv_last = 0.0f;
                        for (int32_t w = 0; w < W; ++w) {
                            size_t idx = (size_t)w * (size_t)D + (size_t)d;
                            float x_norm = w_r[idx] * NPFP_INV_CLIP;
                            float deriv_sq = 1.0f / (1.0f + x_norm * x_norm);
                            float cv = fmaxf(wv_r[idx], 0.0f) * deriv_sq;
                            float sv = NPFP_INPUT_CLIP * tc_r[idx];
                            cv_sum += cv;
                            ssq += sv * sv;
                            ssq_cv_sum += sv * sv * cv;
                            if (w == W - 1) cv_last = cv;
                        }
                        float msq = ssq * inv_w + NPFP_EPS;
                        svr[d]         = (cv_sum * inv_w) * inv_w;
                        svr[D + d]     = inv_w * (ssq_cv_sum * inv_w) / (msq * msq);
                        svr[2 * D + d] = cv_last;
                    }
                } else if (has_var) {
                    float *svr = e->summary_var_raw + (size_t)b * (size_t)e->summary_dim;
                    memset(svr, 0, (size_t)(3 * D) * sizeof(float));
                }
            }
        }

        /* Static part [nb, S] */
        if (S > 0 && stat != NULL) {
            const int n_st = nb * S;
            const float *s_src = stat + (size_t)b0 * (size_t)S;

            for (int i = 0; i < n_st; ++i) {
                sa[i] = s_src[i] * NPFP_INV_CLIP;
            }
            vec_tanhf(sb, sa, n_st);
            if (e->use_summary_skip) {
                vec_asinhf(sc, sa, n_st);
            }

            for (int32_t r = 0; r < nb; ++r) {
                const int32_t b = b0 + r;
                const float *s_r = s_src + (size_t)r * (size_t)S;
                const float *sb_r = sb + (size_t)r * (size_t)S;
                float *fb_s = e->flat_bounded + (size_t)b * (size_t)in_w + WD;

                if (leak > 0.0f) {
                    for (int32_t s = 0; s < S; ++s) {
                        float c = clampf(s_r[s], -1.0e4f, 1.0e4f);
                        fb_s[s] = NPFP_INPUT_CLIP * sb_r[s] + leak * c;
                    }
                } else {
                    for (int32_t s = 0; s < S; ++s) {
                        fb_s[s] = NPFP_INPUT_CLIP * sb_r[s];
                    }
                }

                if (has_var && stat_var != NULL) {
                    const float *sv_r = stat_var + (size_t)b * (size_t)S;
                    float *fv_s = e->flat_var_in + (size_t)b * (size_t)in_w + WD;
                    for (int32_t s = 0; s < S; ++s) {
                        float tv = fmaxf(sv_r[s], 0.0f);
                        float th = sb_r[s];
                        float deriv = (1.0f - th * th) + leak;
                        fv_s[s] = deriv * deriv * tv;
                    }
                } else if (has_var) {
                    float *fv_s = e->flat_var_in + (size_t)b * (size_t)in_w + WD;
                    memset(fv_s, 0, (size_t)S * sizeof(float));
                }

                if (e->use_summary_skip) {
                    const float *sc_r = sc + (size_t)r * (size_t)S;
                    float *sr_s = e->summary_raw + (size_t)b * (size_t)e->summary_dim + 3 * D;
                    const float *sm_s = e->summary_mean + 3 * D;

                    for (int32_t s = 0; s < S; ++s) {
                        float sv = NPFP_INPUT_CLIP * sc_r[s];
                        sr_s[s]     = sv - sm_s[s];
                        sr_s[S + s] = 0.5f * logf(sv * sv + NPFP_EPS) - sm_s[S + s];
                    }
                    if (S_rv > 0) {
                        float *vx_s = e->vov_x + (size_t)b * (size_t)e->vov_dim + 2 * D;
                        float rv_sum = 0.0f;
                        for (int32_t s = 0; s < S_rv; ++s) {
                            rv_sum += fb_s[s];
                        }
                        float rv_mean = rv_sum * inv_rv;
                        float rv_dev_sq = 0.0f, rv_max = 0.0f;
                        for (int32_t s = 0; s < S_rv; ++s) {
                            float dev = fb_s[s] - rv_mean;
                            float adev = fabsf(dev);
                            rv_dev_sq += dev * dev;
                            if (adev > rv_max) rv_max = adev;
                        }
                        vx_s[0] = sqrtf(rv_dev_sq * inv_rv + NPFP_EPS);
                        vx_s[1] = fabsf(fb_s[0] - fb_s[S_rv - 1]);
                        vx_s[2] = rv_max;
                    }

                    if (has_var) {
                        float *svr_s = e->summary_var_raw + (size_t)b * (size_t)e->summary_dim + 3 * D;
                        if (stat_var != NULL) {
                            const float *sv_r = stat_var + (size_t)b * (size_t)S;
                            for (int32_t s = 0; s < S; ++s) {
                                float xn = s_r[s] * NPFP_INV_CLIP;
                                float dsq = 1.0f / (1.0f + xn * xn);
                                float cv = fmaxf(sv_r[s], 0.0f) * dsq;
                                float sv = NPFP_INPUT_CLIP * sc_r[s];
                                float msq = sv * sv + NPFP_EPS;
                                svr_s[s]     = cv;
                                svr_s[S + s] = (sv * sv * cv) / (msq * msq);
                            }
                        } else {
                            memset(svr_s, 0, (size_t)(2 * S) * sizeof(float));
                        }
                    }
                }
            }
        }
    }
}

/* L1-tiled input preprocessing: bound inputs + summary_raw + vov_x (GCD multi-core for B >= 64). */
static void preprocess_inputs_tiled(
    npfp_engine_t *e,
    int32_t B,
    const float *win,
    const float *stat,
    const float *win_var,
    const float *stat_var
) {
    const int32_t WD = e->window_size * e->num_features;
    const int32_t nw = npfp_num_workers(B * WD, 8192, NPFP_MAX_WORKERS);
    if (nw <= 1) {
        preprocess_inputs_worker(e, 0, B, 0, win, stat, win_var, stat_var);
    } else {
#if defined(__APPLE__)
        dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
        dispatch_apply((size_t)nw, q, ^(size_t w) {
            int32_t b0 = (int32_t)((w * (size_t)B) / (size_t)nw);
            int32_t b1 = (int32_t)(((w + 1u) * (size_t)B) / (size_t)nw);
            if (b1 > b0) {
                preprocess_inputs_worker(e, b0, b1, w, win, stat, win_var, stat_var);
            }
        });
#endif
    }

    if (e->use_summary_skip) {
        const int32_t sd = e->summary_dim;
        const int has_var = (win_var != NULL || stat_var != NULL);
        matmul_nn(B, sd, sd, e->summary_raw, e->summary_whiten, e->summary_x);
        if (has_var) {
            matmul_nn(B, sd, sd, e->summary_var_raw, e->summary_whiten_sq, e->summary_var_x);
        }
    }
}

/* 1D NPN activation moments worker over batch slice [b_start, b_end). */
/* 1D NPN activation moments worker over batch slice [b_start, b_end), L1-tiled + NEON. */
static void npn_1d_worker(
    npfp_engine_t *e,
    int32_t b_start,
    int32_t b_end,
    size_t worker_id,
    int32_t width,
    const float *mean_in,
    const float *var_in,
    float *mean_out,
    float *var_out,
    int save_for_biv
) {
    const size_t off = (size_t)b_start * (size_t)width;
    const int n_total = (b_end - b_start) * width;
    const float r = e->npn_r;
    const float q = e->npn_q;
    const float tau = e->npn_tau;
    const float alpha = e->stein_alpha;
    const float q_sq = q * q;

    const size_t vf_off = worker_id * e->worker_vf_stride;
    float *smean = e->vforce_a + vf_off;
    float *clamped_v = e->vforce_b + vf_off;
    float *exp_arg = e->vforce_c + vf_off;
    float *sec_exp = e->vforce_d + vf_off;
    float *log1p_arg = e->vforce_e + vf_off;
    float *expm1_arg = e->vforce_f + vf_off;

    for (int base = 0; base < n_total; base += NPFP_NPN_TILE) {
        const int n = (base + NPFP_NPN_TILE <= n_total) ? NPFP_NPN_TILE : (n_total - base);
        const float *mi = mean_in + off + (size_t)base;
        const float *vi = var_in + off + (size_t)base;
        float *mo = mean_out + off + (size_t)base;
        float *vo = var_out + off + (size_t)base;

        int i = 0;
#if defined(__ARM_NEON) || defined(__aarch64__)
        const float32x4_t c_lo = vdupq_n_f32(-1.0e10f);
        const float32x4_t c_hi = vdupq_n_f32(1.0e10f);
        const float32x4_t zero_v = vdupq_n_f32(0.0f);
        const float32x4_t one_v = vdupq_n_f32(1.0f);
        const float32x4_t two_v = vdupq_n_f32(2.0f);
        const float32x4_t neg_half_v = vdupq_n_f32(-0.5f);
        const float32x4_t half_v = vdupq_n_f32(0.5f);
        const float32x4_t tau_v = vdupq_n_f32(tau);
        const float32x4_t q_v = vdupq_n_f32(q);
        const float32x4_t q_sq_v = vdupq_n_f32(q_sq);
        for (; i + 4 <= n; i += 4) {
            const float32x4_t sm = vminq_f32(vmaxq_f32(vld1q_f32(mi + i), c_lo), c_hi);
            const float32x4_t cv = vmaxq_f32(vld1q_f32(vi + i), zero_v);
            const float32x4_t tv = vmulq_f32(tau_v, cv);
            const float32x4_t inv1 = vdivq_f32(one_v, vaddq_f32(one_v, tv));
            const float32x4_t inv2 = vdivq_f32(one_v, vfmaq_f32(one_v, two_v, tv));
            const float32x4_t tmsq = vmulq_f32(tau_v, vmulq_f32(sm, sm));
            const float32x4_t tv_inv2 = vmulq_f32(tv, inv2);
            vst1q_f32(smean + i, sm);
            vst1q_f32(clamped_v + i, cv);
            vst1q_f32(exp_arg + i, vmulq_f32(neg_half_v, vmulq_f32(tmsq, inv1)));
            vst1q_f32(sec_exp + i, vnegq_f32(vmulq_f32(tmsq, inv2)));
            vst1q_f32(log1p_arg + i, vmulq_f32(tv, tv_inv2));
            vst1q_f32(mo + i, vmulq_f32(vmulq_f32(tmsq, inv1), tv_inv2));
            vst1q_f32(vo + i, inv2);
        }
#endif
        for (; i < n; ++i) {
            float sm = clampf(mi[i], -1.0e10f, 1.0e10f);
            float cv = fmaxf(vi[i], 0.0f);
            float tv = tau * cv;
            float inv_one = 1.0f / (1.0f + tv);
            float inv_two = 1.0f / (1.0f + 2.0f * tv);
            float tmsq = tau * sm * sm;
            float tv_inv_two = tv * inv_two;
            smean[i] = sm;
            clamped_v[i] = cv;
            exp_arg[i] = -0.5f * tmsq * inv_one;
            sec_exp[i] = -tmsq * inv_two;
            log1p_arg[i] = tv * tv_inv_two;
            mo[i] = tmsq * inv_one * tv_inv_two;
            vo[i] = inv_two;
        }

        vec_expf(exp_arg, exp_arg, n);
        vec_expf(sec_exp, sec_exp, n);
        vec_log1pf(log1p_arg, log1p_arg, n);

        if (save_for_biv) {
            const size_t boff = off + (size_t)base;
            float *b_sm = e->npn_smean + boff;
            float *b_v = e->npn_v + boff;
            float *b_d = e->npn_d + boff;
            float *b_msqd = e->npn_mu_sq_d + boff;
            float *b_e1d = e->npn_e1d + boff;
            float *b_evp = e->npn_evp + boff;
            i = 0;
#if defined(__ARM_NEON) || defined(__aarch64__)
            const float32x4_t q_tau_v = vdupq_n_f32(q * tau);
            for (; i + 4 <= n; i += 4) {
                const float32x4_t cv = vld1q_f32(clamped_v + i);
                const float32x4_t sm = vld1q_f32(smean + i);
                const float32x4_t d1 = vfmaq_f32(one_v, tau_v, cv);
                const float32x4_t inv1 = vdivq_f32(one_v, d1);
                const float32x4_t e1d = vmulq_f32(vsqrtq_f32(inv1), vld1q_f32(exp_arg + i));
                const float32x4_t sec = vmulq_f32(q_sq_v, vmulq_f32(vsqrtq_f32(vld1q_f32(vo + i)), vld1q_f32(sec_exp + i)));
                const float32x4_t log_ratio = vfmaq_f32(vld1q_f32(mo + i), half_v, vld1q_f32(log1p_arg + i));
                vst1q_f32(expm1_arg + i, vnegq_f32(vmaxq_f32(log_ratio, zero_v)));
                vst1q_f32(sec_exp + i, sec);
                vst1q_f32(b_sm + i, sm);
                vst1q_f32(b_v + i, cv);
                vst1q_f32(b_d + i, d1);
                vst1q_f32(b_msqd + i, vmulq_f32(vmulq_f32(sm, sm), inv1));
                vst1q_f32(b_e1d + i, e1d);
                vst1q_f32(b_evp + i, vmulq_f32(q_tau_v, vmulq_f32(vmulq_f32(sm, inv1), e1d)));
                vst1q_f32(mo + i, vmulq_f32(q_v, e1d));
            }
#endif
            for (; i < n; ++i) {
                float cv = clamped_v[i];
                float sm = smean[i];
                float d1 = 1.0f + tau * cv;
                float inv_one = 1.0f / d1;
                float e1d = sqrtf(inv_one) * exp_arg[i];
                float sec = q_sq * sqrtf(vo[i]) * sec_exp[i];
                float log_ratio = 0.5f * log1p_arg[i] + mo[i];
                expm1_arg[i] = -fmaxf(log_ratio, 0.0f);
                sec_exp[i] = sec;
                b_sm[i] = sm;
                b_v[i] = cv;
                b_d[i] = d1;
                b_msqd[i] = (sm * sm) * inv_one;
                b_e1d[i] = e1d;
                b_evp[i] = (q * tau) * sm * inv_one * e1d;
                mo[i] = q * e1d;
            }
        } else {
            i = 0;
#if defined(__ARM_NEON) || defined(__aarch64__)
            for (; i + 4 <= n; i += 4) {
                const float32x4_t cv = vld1q_f32(clamped_v + i);
                const float32x4_t inv1 = vdivq_f32(one_v, vfmaq_f32(one_v, tau_v, cv));
                const float32x4_t e1d = vmulq_f32(vsqrtq_f32(inv1), vld1q_f32(exp_arg + i));
                const float32x4_t sec = vmulq_f32(q_sq_v, vmulq_f32(vsqrtq_f32(vld1q_f32(vo + i)), vld1q_f32(sec_exp + i)));
                const float32x4_t log_ratio = vfmaq_f32(vld1q_f32(mo + i), half_v, vld1q_f32(log1p_arg + i));
                vst1q_f32(expm1_arg + i, vnegq_f32(vmaxq_f32(log_ratio, zero_v)));
                vst1q_f32(sec_exp + i, sec);
                vst1q_f32(mo + i, vmulq_f32(q_v, e1d));
            }
#endif
            for (; i < n; ++i) {
                float cv = clamped_v[i];
                float d1 = 1.0f + tau * cv;
                float e1d = sqrtf(1.0f / d1) * exp_arg[i];
                float sec = q_sq * sqrtf(vo[i]) * sec_exp[i];
                float log_ratio = 0.5f * log1p_arg[i] + mo[i];
                expm1_arg[i] = -fmaxf(log_ratio, 0.0f);
                sec_exp[i] = sec;
                mo[i] = q * e1d;
            }
        }

        vec_expm1f(expm1_arg, expm1_arg, n);

        if (alpha != 0.0f) {
            const float alpha_sq = alpha * alpha;
            const float two_alpha = 2.0f * alpha;
            i = 0;
#if defined(__ARM_NEON) || defined(__aarch64__)
            const float32x4_t r_v = vdupq_n_f32(r);
            const float32x4_t alpha_v = vdupq_n_f32(alpha);
            const float32x4_t alpha_sq_v = vdupq_n_f32(alpha_sq);
            const float32x4_t two_alpha_v = vdupq_n_f32(two_alpha);
            for (; i + 4 <= n; i += 4) {
                const float32x4_t sm = vld1q_f32(smean + i);
                const float32x4_t cv = vld1q_f32(clamped_v + i);
                const float32x4_t ee = vld1q_f32(mo + i);
                const float32x4_t om = vfmaq_f32(vsubq_f32(r_v, ee), alpha_v, sm);
                const float32x4_t ov_base = vmaxq_f32(vmulq_f32(vld1q_f32(sec_exp + i), vnegq_f32(vld1q_f32(expm1_arg + i))), zero_v);
                const float32x4_t evp = vmulq_f32(vdivq_f32(vmulq_f32(tau_v, sm), vfmaq_f32(one_v, tau_v, cv)), ee);
                const float32x4_t ov = vmaxq_f32(vfmaq_f32(vfmaq_f32(ov_base, alpha_sq_v, cv), two_alpha_v, vmulq_f32(cv, evp)), zero_v);
                vst1q_f32(mo + i, om);
                vst1q_f32(vo + i, ov);
            }
#endif
            for (; i < n; ++i) {
                float sm = smean[i];
                float cv = clamped_v[i];
                float expected_exp = mo[i];
                float om = r - expected_exp + alpha * sm;
                float ov = fmaxf(sec_exp[i] * (-expm1_arg[i]), 0.0f);
                float e_vp = tau * sm / (1.0f + tau * cv) * expected_exp;
                ov = fmaxf(ov + alpha_sq * cv + two_alpha * cv * e_vp, 0.0f);
                mo[i] = om;
                vo[i] = ov;
            }
        } else {
            i = 0;
#if defined(__ARM_NEON) || defined(__aarch64__)
            const float32x4_t r_v = vdupq_n_f32(r);
            for (; i + 4 <= n; i += 4) {
                vst1q_f32(mo + i, vsubq_f32(r_v, vld1q_f32(mo + i)));
                vst1q_f32(vo + i, vmaxq_f32(vmulq_f32(vld1q_f32(sec_exp + i), vnegq_f32(vld1q_f32(expm1_arg + i))), zero_v));
            }
#endif
            for (; i < n; ++i) {
                mo[i] = r - mo[i];
                vo[i] = fmaxf(sec_exp[i] * (-expm1_arg[i]), 0.0f);
            }
        }
    }
}

static void npn_1d_forward(
    npfp_engine_t *e,
    int32_t B,
    int32_t width,
    const float *mean_in,
    const float *var_in,
    float *mean_out,
    float *var_out,
    int save_for_biv
) {
    const int32_t nw = npfp_num_workers(B * width, 8192, NPFP_MAX_WORKERS);
    if (nw <= 1) {
        npn_1d_worker(e, 0, B, 0, width, mean_in, var_in, mean_out, var_out, save_for_biv);
        return;
    }
#if defined(__APPLE__)
    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply((size_t)nw, q, ^(size_t w) {
        int32_t b0 = (int32_t)((w * (size_t)B) / (size_t)nw);
        int32_t b1 = (int32_t)(((w + 1u) * (size_t)B) / (size_t)nw);
        if (b1 > b0) {
            npn_1d_worker(e, b0, b1, w, width, mean_in, var_in, mean_out, var_out, save_for_biv);
        }
    });
#endif
}

/* L2-tiled upper-triangular bivariate Weierstrass covariance worker over [b_start, b_end). */
static void npn_offdiag_utri_worker(
    npfp_engine_t *e,
    int32_t b_start,
    int32_t b_end,
    size_t worker_id
) {
    const int32_t Dp = e->pen_width;
    const int32_t M = e->pen_utri_pairs;
    const float tau = e->npn_tau;
    const float half_tau = 0.5f * tau;
    const float tau_sq = tau * tau;
    const float q_sq = e->npn_q * e->npn_q;
    const float alpha = e->stein_alpha;
    const float alpha_sq = alpha * alpha;
    const float one_minus_eps = 1.0f - 1.0e-7f;

    const size_t vf_off = worker_id * e->worker_vf_stride;
    float *neg_ratio = e->vforce_a + vf_off;
    float *delta_lin = e->vforce_b + vf_off;
    float *scale_buf = e->vforce_c + vf_off;
    float *stein_buf = e->vforce_d + vf_off;
    float *log1p_out = e->vforce_e + vf_off;
    float *delta_buf = e->vforce_f + vf_off;

    for (int32_t b0 = b_start; b0 < b_end; b0 += NPFP_BIV_TILE) {
        const int32_t nb = (b0 + NPFP_BIV_TILE <= b_end) ? NPFP_BIV_TILE : (b_end - b0);
        const int n = nb * M;

        if (alpha != 0.0f) {
            for (int32_t r = 0; r < nb; ++r) {
                const int32_t b = b0 + r;
                const float *d = e->npn_d + (size_t)b * (size_t)Dp;
                const float *v = e->npn_v + (size_t)b * (size_t)Dp;
                const float *sm = e->npn_smean + (size_t)b * (size_t)Dp;
                const float *msqd = e->npn_mu_sq_d + (size_t)b * (size_t)Dp;
                const float *e1d = e->npn_e1d + (size_t)b * (size_t)Dp;
                const float *evp = e->npn_evp + (size_t)b * (size_t)Dp;
                const float *cz = e->cov_z_utri + (size_t)b * (size_t)M;
                const size_t off = (size_t)r * (size_t)M;
                float inv_d[128];
                for (int32_t k = 0; k < Dp; ++k) inv_d[k] = 1.0f / d[k];
                int32_t p = 0;
                for (int32_t i = 0; i < Dp; ++i) {
                    const float di = d[i], inv_di = inv_d[i], vi = v[i], smi = sm[i];
                    const float msqdi = msqd[i], qe1i = q_sq * e1d[i], evpi = evp[i];
                    int32_t j = i + 1;
#if defined(__aarch64__)
                    const float32x4_t di_v = vdupq_n_f32(di);
                    const float32x4_t inv_di_v = vdupq_n_f32(inv_di);
                    const float32x4_t tau_sq_vi_v = vdupq_n_f32(tau_sq * vi);
                    const float32x4_t two_tau_smi_v = vdupq_n_f32(2.0f * tau * smi);
                    const float32x4_t msqdi_v = vdupq_n_f32(msqdi);
                    const float32x4_t qe1i_v = vdupq_n_f32(qe1i);
                    const float32x4_t evpi_v = vdupq_n_f32(evpi);
                    const float32x4_t tau_v = vdupq_n_f32(tau);
                    const float32x4_t half_tau_v = vdupq_n_f32(half_tau);
                    const float32x4_t one_minus_eps_v = vdupq_n_f32(one_minus_eps);
                    const float32x4_t one_v = vdupq_n_f32(1.0f);
                    const float32x4_t alpha_v = vdupq_n_f32(alpha);
                    const float32x4_t alpha_sq_v = vdupq_n_f32(alpha_sq);
                    for (; j + 4 <= Dp; j += 4, p += 4) {
                        const float32x4_t cij = vld1q_f32(cz + p);
                        const float32x4_t d_prod = vmulq_f32(di_v, vld1q_f32(d + j));
                        const float32x4_t inv_dp = vmulq_f32(inv_di_v, vld1q_f32(inv_d + j));
                        const float32x4_t tau_c = vmulq_f32(tau_v, cij);
                        const float32x4_t tau_c_sq = vminq_f32(vmulq_f32(tau_c, tau_c), vmulq_f32(tau_sq_vi_v, vld1q_f32(v + j)));
                        const float32x4_t ratio_c = vminq_f32(vmulq_f32(tau_c_sq, inv_dp), one_minus_eps_v);
                        const float32x4_t det = vmaxq_f32(vsubq_f32(d_prod, tau_c_sq), one_v);
                        const float32x4_t num = vsubq_f32(
                            vmulq_f32(two_tau_smi_v, vmulq_f32(cij, vld1q_f32(sm + j))),
                            vmulq_f32(tau_c_sq, vaddq_f32(msqdi_v, vld1q_f32(msqd + j)))
                        );
                        const size_t idx = off + (size_t)p;
                        vst1q_f32(neg_ratio + idx, vnegq_f32(ratio_c));
                        vst1q_f32(delta_lin + idx, vmulq_f32(vdivq_f32(half_tau_v, det), num));
                        vst1q_f32(scale_buf + idx, vmulq_f32(qe1i_v, vld1q_f32(e1d + j)));
                        vst1q_f32(stein_buf + idx, vmulq_f32(cij, vfmaq_f32(alpha_sq_v, alpha_v, vaddq_f32(evpi_v, vld1q_f32(evp + j)))));
                    }
#endif
                    for (; j < Dp; ++j, ++p) {
                        const float cij = cz[p];
                        const float d_prod = di * d[j];
                        const float tau_c = tau * cij;
                        const float tau_c_sq = fminf(tau_c * tau_c, tau_sq * (vi * v[j]));
                        const float ratio_c = fminf(tau_c_sq * (inv_di * inv_d[j]), one_minus_eps);
                        const float det = fmaxf(d_prod - tau_c_sq, 1.0f);
                        const size_t idx = off + (size_t)p;
                        neg_ratio[idx] = -ratio_c;
                        delta_lin[idx] = (half_tau / det) * (2.0f * tau_c * (smi * sm[j]) - tau_c_sq * (msqdi + msqd[j]));
                        scale_buf[idx] = qe1i * e1d[j];
                        stein_buf[idx] = alpha_sq * cij + alpha * cij * (evpi + evp[j]);
                    }
                }
            }
        } else {
            for (int32_t r = 0; r < nb; ++r) {
                const int32_t b = b0 + r;
                const float *d = e->npn_d + (size_t)b * (size_t)Dp;
                const float *v = e->npn_v + (size_t)b * (size_t)Dp;
                const float *sm = e->npn_smean + (size_t)b * (size_t)Dp;
                const float *msqd = e->npn_mu_sq_d + (size_t)b * (size_t)Dp;
                const float *e1d = e->npn_e1d + (size_t)b * (size_t)Dp;
                const float *cz = e->cov_z_utri + (size_t)b * (size_t)M;
                const size_t off = (size_t)r * (size_t)M;
                int32_t p = 0;
                for (int32_t i = 0; i < Dp; ++i) {
                    const float di = d[i], vi = v[i], smi = sm[i];
                    const float msqdi = msqd[i], qe1i = q_sq * e1d[i];
                    int32_t j = i + 1;
#if defined(__ARM_NEON) || defined(__aarch64__)
                    const float32x4_t di_v = vdupq_n_f32(di);
                    const float32x4_t tau_sq_vi_v = vdupq_n_f32(tau_sq * vi);
                    const float32x4_t two_tau_smi_v = vdupq_n_f32(2.0f * tau * smi);
                    const float32x4_t msqdi_v = vdupq_n_f32(msqdi);
                    const float32x4_t qe1i_v = vdupq_n_f32(qe1i);
                    const float32x4_t tau_v = vdupq_n_f32(tau);
                    const float32x4_t half_tau_v = vdupq_n_f32(half_tau);
                    const float32x4_t one_minus_eps_v = vdupq_n_f32(one_minus_eps);
                    const float32x4_t one_v = vdupq_n_f32(1.0f);
                    for (; j + 4 <= Dp; j += 4, p += 4) {
                        const float32x4_t cij = vld1q_f32(cz + p);
                        const float32x4_t d_prod = vmulq_f32(di_v, vld1q_f32(d + j));
                        const float32x4_t tau_c = vmulq_f32(tau_v, cij);
                        const float32x4_t tau_c_sq = vminq_f32(vmulq_f32(tau_c, tau_c), vmulq_f32(tau_sq_vi_v, vld1q_f32(v + j)));
                        const float32x4_t ratio_c = vminq_f32(vdivq_f32(tau_c_sq, d_prod), one_minus_eps_v);
                        const float32x4_t det = vmaxq_f32(vsubq_f32(d_prod, tau_c_sq), one_v);
                        const float32x4_t num = vsubq_f32(
                            vmulq_f32(two_tau_smi_v, vmulq_f32(cij, vld1q_f32(sm + j))),
                            vmulq_f32(tau_c_sq, vaddq_f32(msqdi_v, vld1q_f32(msqd + j)))
                        );
                        const size_t idx = off + (size_t)p;
                        vst1q_f32(neg_ratio + idx, vnegq_f32(ratio_c));
                        vst1q_f32(delta_lin + idx, vmulq_f32(vdivq_f32(half_tau_v, det), num));
                        vst1q_f32(scale_buf + idx, vmulq_f32(qe1i_v, vld1q_f32(e1d + j)));
                    }
#endif
                    for (; j < Dp; ++j, ++p) {
                        const float cij = cz[p];
                        const float d_prod = di * d[j];
                        const float tau_c = tau * cij;
                        const float tau_c_sq = fminf(tau_c * tau_c, tau_sq * (vi * v[j]));
                        const float ratio_c = fminf(tau_c_sq / d_prod, one_minus_eps);
                        const float det = fmaxf(d_prod - tau_c_sq, 1.0f);
                        const size_t idx = off + (size_t)p;
                        neg_ratio[idx] = -ratio_c;
                        delta_lin[idx] = (half_tau / det) * (2.0f * tau_c * (smi * sm[j]) - tau_c_sq * (msqdi + msqd[j]));
                        scale_buf[idx] = qe1i * e1d[j];
                    }
                }
            }
        }

        vec_log1pf(log1p_out, neg_ratio, n);
        int i = 0;
#if defined(__aarch64__)
        const float32x4_t neg_half_v = vdupq_n_f32(-0.5f);
        const float32x4_t forty_v = vdupq_n_f32(40.0f);
        for (; i + 4 <= n; i += 4) {
            vst1q_f32(delta_buf + i, vminq_f32(vfmaq_f32(vld1q_f32(delta_lin + i), neg_half_v, vld1q_f32(log1p_out + i)), forty_v));
        }
#endif
        for (; i < n; ++i) {
            delta_buf[i] = fminf(-0.5f * log1p_out[i] + delta_lin[i], 40.0f);
        }
        vec_expm1f(delta_buf, delta_buf, n);

        float *dst = e->cov_h_utri + (size_t)b0 * (size_t)M;
        if (alpha != 0.0f) {
            i = 0;
#if defined(__aarch64__)
            for (; i + 4 <= n; i += 4) {
                vst1q_f32(dst + i, vfmaq_f32(vld1q_f32(stein_buf + i), vld1q_f32(scale_buf + i), vld1q_f32(delta_buf + i)));
            }
#endif
            for (; i < n; ++i) {
                dst[i] = scale_buf[i] * delta_buf[i] + stein_buf[i];
            }
        } else {
            i = 0;
#if defined(__aarch64__)
            for (; i + 4 <= n; i += 4) {
                vst1q_f32(dst + i, vmulq_f32(vld1q_f32(scale_buf + i), vld1q_f32(delta_buf + i)));
            }
#endif
            for (; i < n; ++i) {
                dst[i] = scale_buf[i] * delta_buf[i];
            }
        }
    }
}

static void npn_offdiag_utri_forward(npfp_engine_t *e, int32_t B) {
    const int32_t M = e->pen_utri_pairs;
    const int32_t nw = npfp_num_workers(B * M, 16384, NPFP_MAX_WORKERS);
    if (nw <= 1) {
        npn_offdiag_utri_worker(e, 0, B, 0);
        return;
    }
#if defined(__APPLE__)
    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply((size_t)nw, q, ^(size_t w) {
        int32_t b0 = (int32_t)((w * (size_t)B) / (size_t)nw);
        int32_t b1 = (int32_t)(((w + 1u) * (size_t)B) / (size_t)nw);
        if (b1 > b0) {
            npn_offdiag_utri_worker(e, b0, b1, w);
        }
    });
#endif
}

/* Forward pass from already-prepared flat_bounded / summary_x / vov_x. */
static void forward_from_parts(
    npfp_engine_t *e,
    int32_t B,
    const float *flat_b,
    const float *flat_v_in, /* may be NULL */
    const float *sum_x,     /* may be NULL */
    const float *sum_var_x, /* may be NULL */
    const float *vx,        /* may be NULL */
    float *out_mean,        /* [B] */
    float *out_aleatoric,   /* [B] */
    float *out_epistemic,   /* [B] */
    float *out_total        /* [B] */
) {
    const float *cur_x = flat_b;
    const float *cur_v = flat_v_in;
    float *mean_bufs[2] = {e->act_mean_a, e->act_mean_b};
    float *var_bufs[2] = {e->act_var_a, e->act_var_b};
    int buf_idx = 0;

    const int32_t last_idx = e->num_layers - 1;
    const int32_t pen_idx = e->penultimate_idx;
    int has_offdiag = 0;

    for (int32_t l = 0; l < e->num_layers; ++l) {
        const npfp_layer_t *L = &e->layers[l];
        const int32_t inf = L->in_features;
        const int32_t outf = L->out_features;

        const size_t n_in = (size_t)B * (size_t)inf;
        vec_sqf(e->work_sq, cur_x, n_in);

        float *next_m = mean_bufs[buf_idx];
        float *next_v = var_bufs[buf_idx];
        linear_moments(
            B, outf, inf,
            cur_x, e->work_sq, cur_v,
            L->w_mu, L->w_var, L->w_m2, L->b_mu, L->b_var,
            next_m, next_v
        );

        if (l < last_idx) {
            int save_biv = (l == pen_idx && cur_v != NULL && e->pen_utri_pairs > 0);
            if (save_biv) {
                /* cov_z_utri = cur_v @ P_utri^T */
                linear_nt_bias(B, e->pen_utri_pairs, inf, cur_v, e->p_utri, NULL, e->cov_z_utri, 0);
            }
            float *act_m = mean_bufs[buf_idx ^ 1];
            float *act_v = var_bufs[buf_idx ^ 1];
            npn_1d_forward(e, B, outf, next_m, next_v, act_m, act_v, save_biv);
            if (save_biv) {
                npn_offdiag_utri_forward(e, B);
                has_offdiag = 1;
            }
            cur_x = act_m;
            cur_v = act_v;
        } else {
            if (has_offdiag) {
                /* next_v += cov_h_utri @ w_out_utri^T */
                linear_nt_bias(B, 2, e->pen_utri_pairs, e->cov_h_utri, e->w_out_utri, NULL, next_v, 1);
                const int total = B * 2;
                for (int i = 0; i < total; ++i) {
                    if (next_v[i] < 0.0f) next_v[i] = 0.0f;
                }
            }
            cur_x = next_m;
            cur_v = next_v;
        }
    }

    /* Final output logits: [B, 2] in cur_x and cur_v */
    float *out_m2 = (float *)cur_x;
    float *out_v2 = (float *)cur_v;

    if (e->use_summary_skip && sum_x != NULL) {
        const int32_t sd = e->summary_dim;
        const size_t n_sum = (size_t)B * (size_t)sd;
        vec_sqf(e->work_sq, sum_x, n_sum);
        linear_moments(
            B, 2, sd,
            sum_x, e->work_sq, sum_var_x,
            e->summary_skip.w_mu, e->summary_skip.w_var, e->summary_skip.w_m2,
            e->summary_skip.b_mu, e->summary_skip.b_var,
            e->skip_out_mean, e->skip_out_var
        );
        const int total2 = B * 2;
        for (int i = 0; i < total2; ++i) {
            out_m2[i] += e->skip_out_mean[i];
            out_v2[i] += e->skip_out_var[i];
        }
    }

    if (e->use_summary_skip && vx != NULL) {
        const int32_t vd = e->vov_dim;
        const size_t n_vov = (size_t)B * (size_t)vd;
        vec_sqf(e->work_sq, vx, n_vov);
        linear_moments(
            B, 1, vd,
            vx, e->work_sq, NULL,
            e->vov_head.w_mu, e->vov_head.w_var, NULL,
            e->vov_head.b_mu, e->vov_head.b_var,
            e->vov_out_mean, e->vov_out_var
        );
        for (int32_t b = 0; b < B; ++b) {
            out_m2[(size_t)b * 2u + 1u] += e->vov_out_mean[b];
            out_v2[(size_t)b * 2u + 1u] += e->vov_out_var[b];
        }
    }

    /* GH11 Variance Head: aleatoric = floor + sum_k w_k * exp(log_min + log_range * sigmoid(mu + std * z_k)) */
    if (B == 1) {
        out_mean[0] = out_m2[0];
        const float epi = fmaxf(out_v2[0], 0.0f);
        const float raw_vm = out_m2[1];
        const float raw_vv = fmaxf(out_v2[1], 0.0f);
        const float std_v = safe_sqrtf(raw_vv);
        float ale_sum = 0.0f;
        for (int k = 0; k < 11; ++k) {
            float sig = fast_sigmoidf(raw_vm + std_v * NPFP_GH11_Z[k]);
            float lv = NPFP_LOG_VAR_MIN + NPFP_LOG_VAR_RANGE * sig;
            ale_sum += expf(lv) * NPFP_GH11_W[k];
        }
        const float ale = e->variance_floor + ale_sum;
        out_aleatoric[0] = ale;
        out_epistemic[0] = epi;
        out_total[0] = ale + epi;
        return;
    }

    float *gh_neg = e->gh_buf;
    for (int32_t b = 0; b < B; ++b) {
        const float raw_vm = out_m2[(size_t)b * 2u + 1u];
        const float raw_vv = fmaxf(out_v2[(size_t)b * 2u + 1u], 0.0f);
        const float std_v = safe_sqrtf(raw_vv);
        float *row = gh_neg + (size_t)b * 11u;
        for (int k = 0; k < 11; ++k) {
            row[k] = clampf(-(raw_vm + std_v * NPFP_GH11_Z[k]), -88.0f, 88.0f);
        }
    }
    const int n_gh = B * 11;
    vec_expf(e->vforce_a, gh_neg, n_gh);
    for (int i = 0; i < n_gh; ++i) {
        float sig = 1.0f / (1.0f + e->vforce_a[i]);
        e->vforce_b[i] = NPFP_LOG_VAR_MIN + NPFP_LOG_VAR_RANGE * sig;
    }
    vec_expf(e->vforce_a, e->vforce_b, n_gh);

    for (int32_t b = 0; b < B; ++b) {
        const float *row = e->vforce_a + (size_t)b * 11u;
        float ale_sum = 0.0f;
        for (int k = 0; k < 11; ++k) {
            ale_sum += row[k] * NPFP_GH11_W[k];
        }
        const float ale = e->variance_floor + ale_sum;
        const float epi = fmaxf(out_v2[(size_t)b * 2u], 0.0f);
        out_mean[b] = out_m2[(size_t)b * 2u];
        out_aleatoric[b] = ale;
        out_epistemic[b] = epi;
        out_total[b] = ale + epi;
    }
}

/* Public inference entry point (zero allocation when B <= batch_cap). */
int npfp_forward(
    npfp_engine_t *e,
    int32_t B,
    const float *window_inputs,
    const float *static_inputs,
    const float *window_variance,
    const float *static_variance,
    float *out_mean,
    float *out_aleatoric,
    float *out_epistemic,
    float *out_total
) {
    if (e == NULL || B <= 0 || window_inputs == NULL ||
        out_mean == NULL || out_aleatoric == NULL ||
        out_epistemic == NULL || out_total == NULL) {
        return -1;
    }
    if (e->num_static > 0 && static_inputs == NULL) {
        return -1;
    }
    if (B > e->batch_cap) {
        if (alloc_scratch_arena(e, B) != 0) return -1;
    }
    const int has_var = (window_variance != NULL || static_variance != NULL);
    if (has_var && B > e->var_batch_cap) {
        if (alloc_var_scratch(e, B) != 0) return -1;
    }

    preprocess_inputs_tiled(e, B, window_inputs, static_inputs, window_variance, static_variance);
    forward_from_parts(
        e, B,
        e->flat_bounded,
        has_var ? e->flat_var_in : NULL,
        e->use_summary_skip ? e->summary_x : NULL,
        (has_var && e->use_summary_skip) ? e->summary_var_x : NULL,
        e->use_summary_skip ? e->vov_x : NULL,
        out_mean, out_aleatoric, out_epistemic, out_total
    );
    return 0;
}

/* Public precomputed inference entry point (zero allocation when B <= batch_cap). */
int npfp_forward_precomputed(
    npfp_engine_t *e,
    int32_t B,
    const float *flat_bounded,
    const float *summary_x,
    const float *vov_x,
    float *out_mean,
    float *out_aleatoric,
    float *out_epistemic,
    float *out_total
) {
    if (e == NULL || B <= 0 || flat_bounded == NULL ||
        out_mean == NULL || out_aleatoric == NULL ||
        out_epistemic == NULL || out_total == NULL) {
        return -1;
    }
    if (B > e->batch_cap) {
        if (alloc_scratch_arena(e, B) != 0) return -1;
    }
    forward_from_parts(
        e, B,
        flat_bounded,
        NULL,
        e->use_summary_skip ? summary_x : NULL,
        NULL,
        e->use_summary_skip ? vov_x : NULL,
        out_mean, out_aleatoric, out_epistemic, out_total
    );
    return 0;
}

/* Public precompute helper for training datasets (transforms [N, W, D] + [N, S] once). */
int npfp_precompute_inputs(
    npfp_engine_t *e,
    int32_t N,
    const float *window_inputs,
    const float *static_inputs,
    float *out_flat_bounded,
    float *out_summary_x,
    float *out_vov_x
) {
    if (e == NULL || N <= 0 || window_inputs == NULL || out_flat_bounded == NULL) {
        return -1;
    }
    if (e->num_static > 0 && static_inputs == NULL) {
        return -1;
    }
    if (N > e->batch_cap) {
        if (alloc_scratch_arena(e, N) != 0) return -1;
    }
    preprocess_inputs_tiled(e, N, window_inputs, static_inputs, NULL, NULL);
    memcpy(out_flat_bounded, e->flat_bounded, (size_t)N * (size_t)e->in_width * sizeof(float));
    if (e->use_summary_skip) {
        if (out_summary_x != NULL) {
            memcpy(out_summary_x, e->summary_x, (size_t)N * (size_t)e->summary_dim * sizeof(float));
        }
        if (out_vov_x != NULL) {
            memcpy(out_vov_x, e->vov_x, (size_t)N * (size_t)e->vov_dim * sizeof(float));
        }
    }
    return 0;
}

