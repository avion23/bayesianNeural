/*
 * _native_pfp.c — C11 + Apple Accelerate Data-Oriented Analytical PFP Engine.
 *
 * Implements zero-allocation separated (window_inputs [B, W, D], static_inputs [B, S])
 * Stein-Weierstrass Probabilistic Forward Propagation (PFP) with:
 *   - 64-byte aligned workspace & packed weight arenas
 *   - L1-tiled tanh/asinh input transforms + summary_skip + vov_head
 *   - Upper-triangular Hadamard penultimate covariance + bivariate Weierstrass
 *   - Exact 11-node Gauss-Hermite lognormal aleatoric variance head
 *   - Fused training forward + ELBO (Gaussian NLL / CRPS / Student-t) + KL + backward + AdamW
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

/* Exact 7-node Gauss-Hermite standard-normal rule for Student-t ELBO */
static const float NPFP_GH7_Z[7] = {
    -3.750439717725742f,
    -2.366759410734542f,
    -1.154405394739968f,
    0.0f,
    1.154405394739968f,
    2.366759410734542f,
    3.750439717725742f,
};
static const float NPFP_GH7_W[7] = {
    0.0005482688559722184f,
    0.03075712396758652f,
    0.2401231786050126f,
    0.4571428571428572f,
    0.2401231786050126f,
    0.03075712396758652f,
    0.0005482688559722184f,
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

static inline void vec_logf(float *dst, const float *src, int n) {
#if defined(__APPLE__)
    vvlogf(dst, src, &n);
#else
    for (int i = 0; i < n; ++i) dst[i] = logf(src[i]);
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

/* C[M, N] = beta * C[M, N] + A[K, M]^T @ B[K, N] (Trans, NoTrans) */
static void matmul_tn(
    int M, int N, int K,
    const float *A, int lda,
    const float *B_mat, int ldb,
    float beta,
    float *C, int ldc
) {
#if defined(__APPLE__)
    cblas_sgemm(
        CblasRowMajor, CblasTrans, CblasNoTrans,
        M, N, K,
        1.0f, A, lda,
        B_mat, ldb,
        beta, C, ldc
    );
#else
    if (beta == 0.0f) {
        for (int m = 0; m < M; ++m) {
            memset(C + (size_t)m * (size_t)ldc, 0, (size_t)N * sizeof(float));
        }
    } else if (beta != 1.0f) {
        for (int m = 0; m < M; ++m) {
            float *crow = C + (size_t)m * (size_t)ldc;
            for (int n = 0; n < N; ++n) crow[n] *= beta;
        }
    }
    for (int k = 0; k < K; ++k) {
        const float *arow = A + (size_t)k * (size_t)lda;
        const float *brow = B_mat + (size_t)k * (size_t)ldb;
        for (int m = 0; m < M; ++m) {
            const float a = arow[m];
            float *crow = C + (size_t)m * (size_t)ldc;
            for (int n = 0; n < N; ++n) crow[n] += a * brow[n];
        }
    }
#endif
}

/* C[M, N] = beta * C[M, N] + A[M, K] @ B[K, N] (NoTrans, NoTrans) */
static void matmul_nn_beta(
    int M, int N, int K,
    const float *A, int lda,
    const float *B_mat, int ldb,
    float beta,
    float *C, int ldc
) {
#if defined(__APPLE__)
    cblas_sgemm(
        CblasRowMajor, CblasNoTrans, CblasNoTrans,
        M, N, K,
        1.0f, A, lda,
        B_mat, ldb,
        beta, C, ldc
    );
#else
    if (beta == 0.0f) {
        for (int m = 0; m < M; ++m) {
            memset(C + (size_t)m * (size_t)ldc, 0, (size_t)N * sizeof(float));
        }
    } else if (beta != 1.0f) {
        for (int m = 0; m < M; ++m) {
            float *crow = C + (size_t)m * (size_t)ldc;
            for (int n = 0; n < N; ++n) crow[n] *= beta;
        }
    }
    for (int m = 0; m < M; ++m) {
        const float *arow = A + (size_t)m * (size_t)lda;
        float *crow = C + (size_t)m * (size_t)ldc;
        for (int k = 0; k < K; ++k) {
            const float a = arow[k];
            const float *brow = B_mat + (size_t)k * (size_t)ldb;
            for (int n = 0; n < N; ++n) crow[n] += a * brow[n];
        }
    }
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
        num_layers < 2 || num_layers > NPFP_MAX_LAYERS || layer_widths == NULL) {
        return NULL;
    }
    npfp_engine_t *e = (npfp_engine_t *)calloc(1, sizeof(npfp_engine_t));
    if (e == NULL) return NULL;

    e->window_size = window_size;
    e->num_features = num_features;
    e->num_static = num_static;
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
        e->vov_dim = 2 * num_features + (num_static > 0 ? 3 : 0);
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
    const int32_t WD = W * D;
    const int32_t in_w = e->in_width;
    const float leak = e->input_leak;
    const float inv_w = 1.0f / (float)W;
    const int has_var = (win_var != NULL || stat_var != NULL);
    const float inv_s = (S > 0) ? (1.0f / (float)S) : 0.0f;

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
                    float *vx_s = e->vov_x + (size_t)b * (size_t)e->vov_dim + 2 * D;

                    float rv_sum = 0.0f;
                    for (int32_t s = 0; s < S; ++s) {
                        float sv = NPFP_INPUT_CLIP * sc_r[s];
                        sr_s[s]     = sv - sm_s[s];
                        sr_s[S + s] = 0.5f * logf(sv * sv + NPFP_EPS) - sm_s[S + s];
                        rv_sum += fb_s[s];
                    }
                    float rv_mean = rv_sum * inv_s;
                    float rv_dev_sq = 0.0f, rv_max = 0.0f;
                    for (int32_t s = 0; s < S; ++s) {
                        float dev = fb_s[s] - rv_mean;
                        float adev = fabsf(dev);
                        rv_dev_sq += dev * dev;
                        if (adev > rv_max) rv_max = adev;
                    }
                    vx_s[0] = sqrtf(rv_dev_sq * inv_s + NPFP_EPS);
                    vx_s[1] = fabsf(fb_s[0] - fb_s[S - 1]);
                    vx_s[2] = rv_max;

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

/* ============================================================================
 * Fused C11 Training Kernel: Forward + ELBO + KL + Backward + AdamW
 * ============================================================================ */

typedef struct {
    float *mu;
    float *rho;
    float *grad_mu;
    float *grad_rho;
    float *m_mu;
    float *v_mu;
    float *m_rho;
    float *v_rho;
    float *w_var;
    float *w_m2;
    float *w_sig;  /* sigmoid(rho) = d_std / d_rho */
    float *w_std;  /* std_floor + softplus(rho) */
    int32_t size;
} npfp_param_t;

typedef struct {
    npfp_param_t w;
    npfp_param_t b;
    int32_t in_features;
    int32_t out_features;
    float inv_prior_var;
    float log_prior_var;
    float eb_a0;
    float eb_b0;
    float eb_alpha;
    float eb_lambda_min;
    int32_t explicit_bias_prior;
    float inv_bias_prior_var;
    float log_bias_prior_var;
    float prior_std;
} npfp_train_layer_t;

typedef struct {
    npfp_engine_t *eng;
    int32_t max_batch;
    int32_t num_layers;
    npfp_train_layer_t layers[NPFP_MAX_LAYERS];
    npfp_train_layer_t summary_skip;
    npfp_train_layer_t vov_head;
    int32_t adam_step;

    void *param_arena;
    void *act_arena;

    /* Per-layer saved forward activations for backward pass */
    float *z_mean[NPFP_MAX_LAYERS];
    float *z_var[NPFP_MAX_LAYERS];
    float *h_mean[NPFP_MAX_LAYERS];
    float *h_var[NPFP_MAX_LAYERS];
    float *npn_ee[NPFP_MAX_LAYERS];
    float *npn_sec[NPFP_MAX_LAYERS];
    float *npn_ov_base[NPFP_MAX_LAYERS];
    /* Saved 1D NPN backward sensitivities wrt z_mean, z_var */
    float *npn_dz_m[NPFP_MAX_LAYERS];
    float *npn_dz_v[NPFP_MAX_LAYERS];
    /* Saved penultimate upper-tri tensors */
    float *p_utri;
    float *w_out_utri;
    float *cov_z_utri;
    float *cov_h_utri;
    float *npn_smean;
    float *npn_v;
    float *npn_d;
    float *npn_mu_sq_d;
    float *npn_e1d;
    float *npn_evp;
    float *biv_dcz;
    float *biv_dcov_h;
    float *biv_expm1_d;
    uint8_t *biv_flags;
    float *d_p_utri;
    float *d_w_out_utri;
    /* Backward activation scratch & per-worker vForce buffers */
    float *d_act_m_a;
    float *d_act_m_b;
    float *d_act_v_a;
    float *d_act_v_b;
    float *d_out_m2;
    float *d_out_v2;
    float *gh_sig;
    float *gh_exp;
    float *skip_m;
    float *skip_v;
    float *vov_m;
    float *vov_v;
    float *in_sq;
    float *d_w_var_tmp;
    float *d_w_m2_tmp;
    size_t tr_vf_stride;
    float *tr_vf_a;
    float *tr_vf_b;
    float *tr_vf_c;
    float *tr_vf_d;
    float *tr_vf_e;
    float *tr_vf_f;
    /* Pre-allocated epoch mini-batch gather buffers */
    float *ep_fb;
    float *ep_sx;
    float *ep_vx;
    float *ep_tgt;
} npfp_trainer_t;

void npfp_trainer_destroy(npfp_trainer_t *t) {
    if (t == NULL) return;
    free(t->param_arena);
    free(t->act_arena);
    free(t);
}

static int alloc_trainer_act_arena(npfp_trainer_t *t, int32_t cap) {
    if (cap <= t->max_batch && t->act_arena != NULL) {
        return 0;
    }
    if (cap < 1) {
        cap = 1;
    }
    const npfp_engine_t *eng = t->eng;
    const size_t B = (size_t)cap;
    const size_t max_h = (size_t)eng->max_hidden;
    const size_t pen_w = (size_t)(eng->pen_width > 0 ? eng->pen_width : 1);
    const size_t utri_m = (size_t)(eng->pen_utri_pairs > 0 ? eng->pen_utri_pairs : 1);
    const size_t pen_in = (size_t)eng->layer_widths[eng->penultimate_idx];
    size_t max_w_sz = (size_t)eng->max_linear_in * max_h;
    size_t max_p_sz = 1;
    for (int l = 0; l < eng->num_layers; ++l) {
        size_t sz = (size_t)eng->layers[l].in_features * (size_t)eng->layers[l].out_features;
        if (sz > max_w_sz) max_w_sz = sz;
        if (sz > max_p_sz) max_p_sz = sz;
    }
    const size_t sd_sz = (size_t)(eng->summary_dim > 0 ? eng->summary_dim : 1);
    const size_t vd_sz = (size_t)(eng->vov_dim > 0 ? eng->vov_dim : 1);
    if (2u * sd_sz > max_p_sz) max_p_sz = 2u * sd_sz;
    if (vd_sz > max_p_sz) max_p_sz = vd_sz;

    size_t tr_vf_n = B * max_h;
    if ((size_t)(B < NPFP_BIV_TILE ? B : NPFP_BIV_TILE) * utri_m > tr_vf_n) {
        tr_vf_n = (size_t)(B < NPFP_BIV_TILE ? B : NPFP_BIV_TILE) * utri_m;
    }
    if (B * 11u > tr_vf_n) tr_vf_n = B * 11u;
    if (max_p_sz > tr_vf_n) tr_vf_n = max_p_sz;
    const size_t tr_vf_stride = round_up_64(tr_vf_n * sizeof(float)) / sizeof(float);

    size_t a_bytes = 0;
    for (int l = 0; l < eng->num_layers; ++l) {
        size_t outf = (size_t)eng->layers[l].out_features;
        a_bytes += round_up_64(B * outf * sizeof(float)) * 9u; /* z_m, z_v, h_m, h_v, ee, sec, ov_base, dz_m, dz_v */
    }
    a_bytes += round_up_64(utri_m * pen_in * sizeof(float)) * 2u; /* p_utri, d_p_utri */
    a_bytes += round_up_64(2u * utri_m * sizeof(float)) * 2u;     /* w_out_utri, d_w_out_utri */
    a_bytes += round_up_64(B * utri_m * sizeof(float)) * 5u;      /* cov_z, cov_h, biv_dcz, biv_dcov_h, expm1_d */
    a_bytes += round_up_64(B * utri_m * sizeof(uint8_t));         /* biv_flags */
    a_bytes += round_up_64(B * pen_w * sizeof(float)) * 6u;       /* smean, v, d, msqd, e1d, evp */
    a_bytes += round_up_64(B * max_h * sizeof(float)) * 4u;       /* d_act_m/v a/b */
    a_bytes += round_up_64(B * 2u * sizeof(float)) * 4u;          /* d_out_m2/v2, skip_m/v */
    a_bytes += round_up_64(B * sizeof(float)) * 2u;               /* vov_m/v */
    a_bytes += round_up_64(B * 11u * sizeof(float)) * 2u;         /* gh_sig, gh_exp */
    a_bytes += round_up_64(B * (size_t)eng->max_linear_in * sizeof(float)); /* in_sq */
    a_bytes += round_up_64(max_w_sz * sizeof(float)) * 2u;        /* d_w_var_tmp, d_w_m2_tmp */
    a_bytes += tr_vf_stride * sizeof(float) * 6u * NPFP_MAX_WORKERS;
    a_bytes += round_up_64(B * (size_t)eng->in_width * sizeof(float)); /* ep_fb */
    a_bytes += round_up_64(B * sd_sz * sizeof(float));                 /* ep_sx */
    a_bytes += round_up_64(B * vd_sz * sizeof(float));                 /* ep_vx */
    a_bytes += round_up_64(B * sizeof(float));                         /* ep_tgt */

    void *mem = aligned_alloc64(a_bytes);
    if (mem == NULL) {
        return -1;
    }
    free(t->act_arena);
    t->act_arena = mem;
    t->max_batch = cap;
    t->tr_vf_stride = tr_vf_stride;

    uint8_t *ap = (uint8_t *)mem;
#define ACARVE(ptr, count) do { (ptr) = (float *)ap; ap += round_up_64((size_t)(count) * sizeof(float)); } while (0)
    for (int l = 0; l < eng->num_layers; ++l) {
        size_t n = B * (size_t)eng->layers[l].out_features;
        ACARVE(t->z_mean[l], n);
        ACARVE(t->z_var[l], n);
        ACARVE(t->h_mean[l], n);
        ACARVE(t->h_var[l], n);
        ACARVE(t->npn_ee[l], n);
        ACARVE(t->npn_sec[l], n);
        ACARVE(t->npn_ov_base[l], n);
        ACARVE(t->npn_dz_m[l], n);
        ACARVE(t->npn_dz_v[l], n);
    }
    ACARVE(t->p_utri, utri_m * pen_in);
    ACARVE(t->d_p_utri, utri_m * pen_in);
    ACARVE(t->w_out_utri, 2u * utri_m);
    ACARVE(t->d_w_out_utri, 2u * utri_m);
    ACARVE(t->cov_z_utri, B * utri_m);
    ACARVE(t->cov_h_utri, B * utri_m);
    ACARVE(t->biv_dcz, B * utri_m);
    ACARVE(t->biv_dcov_h, B * utri_m);
    ACARVE(t->biv_expm1_d, B * utri_m);
    t->biv_flags = (uint8_t *)ap; ap += round_up_64(B * utri_m * sizeof(uint8_t));
    ACARVE(t->npn_smean, B * pen_w);
    ACARVE(t->npn_v, B * pen_w);
    ACARVE(t->npn_d, B * pen_w);
    ACARVE(t->npn_mu_sq_d, B * pen_w);
    ACARVE(t->npn_e1d, B * pen_w);
    ACARVE(t->npn_evp, B * pen_w);
    ACARVE(t->d_act_m_a, B * max_h);
    ACARVE(t->d_act_m_b, B * max_h);
    ACARVE(t->d_act_v_a, B * max_h);
    ACARVE(t->d_act_v_b, B * max_h);
    ACARVE(t->d_out_m2, B * 2u);
    ACARVE(t->d_out_v2, B * 2u);
    ACARVE(t->skip_m, B * 2u);
    ACARVE(t->skip_v, B * 2u);
    ACARVE(t->vov_m, B);
    ACARVE(t->vov_v, B);
    ACARVE(t->gh_sig, B * 11u);
    ACARVE(t->gh_exp, B * 11u);
    ACARVE(t->in_sq, B * (size_t)eng->max_linear_in);
    ACARVE(t->d_w_var_tmp, max_w_sz);
    ACARVE(t->d_w_m2_tmp, max_w_sz);
    ACARVE(t->tr_vf_a, tr_vf_stride * NPFP_MAX_WORKERS);
    ACARVE(t->tr_vf_b, tr_vf_stride * NPFP_MAX_WORKERS);
    ACARVE(t->tr_vf_c, tr_vf_stride * NPFP_MAX_WORKERS);
    ACARVE(t->tr_vf_d, tr_vf_stride * NPFP_MAX_WORKERS);
    ACARVE(t->tr_vf_e, tr_vf_stride * NPFP_MAX_WORKERS);
    ACARVE(t->tr_vf_f, tr_vf_stride * NPFP_MAX_WORKERS);
    ACARVE(t->ep_fb, B * (size_t)eng->in_width);
    ACARVE(t->ep_sx, B * sd_sz);
    ACARVE(t->ep_vx, B * vd_sz);
    ACARVE(t->ep_tgt, B);
#undef ACARVE
    return 0;
}

npfp_trainer_t *npfp_trainer_create(
    npfp_engine_t *eng,
    int32_t max_batch,
    const float *layer_prior_stds,
    float summary_prior_std,
    float vov_prior_std
) {
    if (eng == NULL || max_batch <= 0 || layer_prior_stds == NULL) return NULL;
    npfp_trainer_t *t = (npfp_trainer_t *)calloc(1, sizeof(npfp_trainer_t));
    if (t == NULL) return NULL;
    t->eng = eng;
    t->max_batch = 0;
    t->num_layers = eng->num_layers;

    /* Count parameter arena size: 12 float arrays per param (mu, rho, gmu, grho, m_mu, v_mu, m_rho, v_rho, var, m2, sig, std) */
    size_t p_bytes = 0;
    for (int l = 0; l < eng->num_layers; ++l) {
        size_t nw = (size_t)eng->layers[l].out_features * (size_t)eng->layers[l].in_features;
        size_t nb = (size_t)eng->layers[l].out_features;
        p_bytes += round_up_64(nw * sizeof(float)) * 12u;
        p_bytes += round_up_64(nb * sizeof(float)) * 12u;
    }
    if (eng->use_summary_skip) {
        size_t nsw = (size_t)2 * (size_t)eng->summary_dim;
        size_t nvw = (size_t)eng->vov_dim;
        p_bytes += round_up_64(nsw * sizeof(float)) * 12u + round_up_64(2u * sizeof(float)) * 12u;
        p_bytes += round_up_64(nvw * sizeof(float)) * 12u + round_up_64(1u * sizeof(float)) * 12u;
    }
    t->param_arena = aligned_alloc64(p_bytes);
    if (t->param_arena == NULL) {
        npfp_trainer_destroy(t);
        return NULL;
    }
    memset(t->param_arena, 0, p_bytes);

    uint8_t *pp = (uint8_t *)t->param_arena;
#define INIT_PARAM(prm, sz) do { \
    (prm).size = (int32_t)(sz); \
    size_t _b = round_up_64((size_t)(sz) * sizeof(float)); \
    (prm).mu      = (float *)pp; pp += _b; \
    (prm).rho     = (float *)pp; pp += _b; \
    (prm).grad_mu = (float *)pp; pp += _b; \
    (prm).grad_rho= (float *)pp; pp += _b; \
    (prm).m_mu    = (float *)pp; pp += _b; \
    (prm).v_mu    = (float *)pp; pp += _b; \
    (prm).m_rho   = (float *)pp; pp += _b; \
    (prm).v_rho   = (float *)pp; pp += _b; \
    (prm).w_var   = (float *)pp; pp += _b; \
    (prm).w_m2    = (float *)pp; pp += _b; \
    (prm).w_sig   = (float *)pp; pp += _b; \
    (prm).w_std   = (float *)pp; pp += _b; \
} while (0)

    for (int l = 0; l < eng->num_layers; ++l) {
        npfp_train_layer_t *L = &t->layers[l];
        L->in_features = eng->layers[l].in_features;
        L->out_features = eng->layers[l].out_features;
        float ps = layer_prior_stds[l];
        L->prior_std = ps;
        L->inv_prior_var = 1.0f / (ps * ps);
        L->log_prior_var = 2.0f * logf(ps);
        L->eb_a0 = 2.0f;
        L->eb_b0 = (ps * ps) * 3.0f;
        L->eb_alpha = 0.15f;
        L->eb_lambda_min = 1.0e-8f;
        L->explicit_bias_prior = 1;
        L->inv_bias_prior_var = 1.0f;
        L->log_bias_prior_var = 0.0f;
        INIT_PARAM(L->w, (size_t)L->out_features * (size_t)L->in_features);
        INIT_PARAM(L->b, (size_t)L->out_features);
    }
    if (eng->use_summary_skip) {
        t->summary_skip.in_features = eng->summary_dim;
        t->summary_skip.out_features = 2;
        t->summary_skip.prior_std = summary_prior_std;
        t->summary_skip.inv_prior_var = 1.0f / (summary_prior_std * summary_prior_std);
        t->summary_skip.log_prior_var = 2.0f * logf(summary_prior_std);
        t->summary_skip.eb_a0 = 2.0f;
        t->summary_skip.eb_b0 = (summary_prior_std * summary_prior_std) * 3.0f;
        t->summary_skip.eb_alpha = 0.15f;
        t->summary_skip.eb_lambda_min = 1.0e-8f;
        t->summary_skip.explicit_bias_prior = 1;
        t->summary_skip.inv_bias_prior_var = 1.0f;
        t->summary_skip.log_bias_prior_var = 0.0f;
        INIT_PARAM(t->summary_skip.w, 2u * (size_t)eng->summary_dim);
        INIT_PARAM(t->summary_skip.b, 2u);

        t->vov_head.in_features = eng->vov_dim;
        t->vov_head.out_features = 1;
        t->vov_head.prior_std = vov_prior_std;
        t->vov_head.inv_prior_var = 1.0f / (vov_prior_std * vov_prior_std);
        t->vov_head.log_prior_var = 2.0f * logf(vov_prior_std);
        t->vov_head.eb_a0 = 2.0f;
        t->vov_head.eb_b0 = (vov_prior_std * vov_prior_std) * 3.0f;
        t->vov_head.eb_alpha = 0.15f;
        t->vov_head.eb_lambda_min = 1.0e-8f;
        t->vov_head.explicit_bias_prior = 1;
        t->vov_head.inv_bias_prior_var = 1.0f;
        t->vov_head.log_bias_prior_var = 0.0f;
        INIT_PARAM(t->vov_head.w, (size_t)eng->vov_dim);
        INIT_PARAM(t->vov_head.b, 1u);
    }
#undef INIT_PARAM

    /* Activation & backward scratch arena (dynamically grows if a batch exceeds max_batch) */
    if (alloc_trainer_act_arena(t, max_batch) != 0) {
        npfp_trainer_destroy(t);
        return NULL;
    }
    return t;
}

void npfp_trainer_set_layer_params(
    npfp_trainer_t *t,
    int32_t layer_idx,
    const float *w_mu,
    const float *w_rho,
    const float *b_mu,
    const float *b_rho
) {
    npfp_train_layer_t *L = NULL;
    if (layer_idx >= 0 && layer_idx < t->num_layers) {
        L = &t->layers[layer_idx];
    } else if (layer_idx == -1 && t->eng->use_summary_skip) {
        L = &t->summary_skip;
    } else if (layer_idx == -2 && t->eng->use_summary_skip) {
        L = &t->vov_head;
    } else {
        return;
    }
    memcpy(L->w.mu, w_mu, (size_t)L->w.size * sizeof(float));
    memcpy(L->w.rho, w_rho, (size_t)L->w.size * sizeof(float));
    memcpy(L->b.mu, b_mu, (size_t)L->b.size * sizeof(float));
    memcpy(L->b.rho, b_rho, (size_t)L->b.size * sizeof(float));
}

void npfp_trainer_get_layer_params(
    const npfp_trainer_t *t,
    int32_t layer_idx,
    float *out_w_mu,
    float *out_w_rho,
    float *out_b_mu,
    float *out_b_rho,
    float *out_grad_w_mu,
    float *out_grad_w_rho,
    float *out_grad_b_mu,
    float *out_grad_b_rho
) {
    const npfp_train_layer_t *L = NULL;
    if (layer_idx >= 0 && layer_idx < t->num_layers) {
        L = &t->layers[layer_idx];
    } else if (layer_idx == -1 && t->eng->use_summary_skip) {
        L = &t->summary_skip;
    } else if (layer_idx == -2 && t->eng->use_summary_skip) {
        L = &t->vov_head;
    } else {
        return;
    }
    if (out_w_mu) memcpy(out_w_mu, L->w.mu, (size_t)L->w.size * sizeof(float));
    if (out_w_rho) memcpy(out_w_rho, L->w.rho, (size_t)L->w.size * sizeof(float));
    if (out_b_mu) memcpy(out_b_mu, L->b.mu, (size_t)L->b.size * sizeof(float));
    if (out_b_rho) memcpy(out_b_rho, L->b.rho, (size_t)L->b.size * sizeof(float));
    if (out_grad_w_mu) memcpy(out_grad_w_mu, L->w.grad_mu, (size_t)L->w.size * sizeof(float));
    if (out_grad_w_rho) memcpy(out_grad_w_rho, L->w.grad_rho, (size_t)L->w.size * sizeof(float));
    if (out_grad_b_mu) memcpy(out_grad_b_mu, L->b.grad_mu, (size_t)L->b.size * sizeof(float));
    if (out_grad_b_rho) memcpy(out_grad_b_rho, L->b.grad_rho, (size_t)L->b.size * sizeof(float));
}

static void refresh_train_param_moments(
    npfp_param_t *p,
    float std_floor,
    int compute_m2,
    float *tmp_exp,
    float *tmp_sp
) {
    const int32_t n = p->size;
    if (n <= 0) return;
    if (n <= 8) {
        for (int32_t i = 0; i < n; ++i) {
            float r = p->rho[i];
            float std, sig;
            if (r > 20.0f) {
                std = std_floor + r;
                sig = 1.0f;
            } else {
                float er = expf(r);
                std = std_floor + log1pf(er);
                sig = er / (1.0f + er);
            }
            float var = std * std;
            p->w_std[i] = std;
            p->w_sig[i] = sig;
            p->w_var[i] = var;
            if (compute_m2) {
                float m = p->mu[i];
                p->w_m2[i] = m * m + var;
            }
        }
        return;
    }
    int32_t i = 0;
#if defined(__aarch64__)
    const float32x4_t twenty_v = vdupq_n_f32(20.0f);
    const float32x4_t zero_v = vdupq_n_f32(0.0f);
    for (; i + 4 <= n; i += 4) {
        const float32x4_t r = vld1q_f32(p->rho + i);
        vst1q_f32(tmp_exp + i, vbslq_f32(vcgtq_f32(r, twenty_v), zero_v, r));
    }
#endif
    for (; i < n; ++i) {
        float r = p->rho[i];
        tmp_exp[i] = (r > 20.0f) ? 0.0f : r;
    }
    vec_expf(tmp_exp, tmp_exp, n);
    vec_log1pf(tmp_sp, tmp_exp, n);
    if (compute_m2) {
        i = 0;
#if defined(__aarch64__)
        const float32x4_t sf_v = vdupq_n_f32(std_floor);
        const float32x4_t one_v = vdupq_n_f32(1.0f);
        for (; i + 4 <= n; i += 4) {
            const float32x4_t r = vld1q_f32(p->rho + i);
            const float32x4_t er = vld1q_f32(tmp_exp + i);
            const uint32x4_t big = vcgtq_f32(r, twenty_v);
            const float32x4_t sp = vbslq_f32(big, r, vld1q_f32(tmp_sp + i));
            const float32x4_t std = vaddq_f32(sf_v, sp);
            const float32x4_t sig = vbslq_f32(big, one_v, vdivq_f32(er, vaddq_f32(one_v, er)));
            const float32x4_t var = vmulq_f32(std, std);
            const float32x4_t m = vld1q_f32(p->mu + i);
            vst1q_f32(p->w_std + i, std);
            vst1q_f32(p->w_sig + i, sig);
            vst1q_f32(p->w_var + i, var);
            vst1q_f32(p->w_m2 + i, vfmaq_f32(var, m, m));
        }
#endif
        for (; i < n; ++i) {
            float r = p->rho[i];
            float er = tmp_exp[i];
            float std = std_floor + ((r > 20.0f) ? r : tmp_sp[i]);
            float sig = (r > 20.0f) ? 1.0f : (er / (1.0f + er));
            float var = std * std;
            float m = p->mu[i];
            p->w_std[i] = std;
            p->w_sig[i] = sig;
            p->w_var[i] = var;
            p->w_m2[i] = m * m + var;
        }
    } else {
        i = 0;
#if defined(__aarch64__)
        const float32x4_t sf_v = vdupq_n_f32(std_floor);
        const float32x4_t one_v = vdupq_n_f32(1.0f);
        for (; i + 4 <= n; i += 4) {
            const float32x4_t r = vld1q_f32(p->rho + i);
            const float32x4_t er = vld1q_f32(tmp_exp + i);
            const uint32x4_t big = vcgtq_f32(r, twenty_v);
            const float32x4_t std = vaddq_f32(sf_v, vbslq_f32(big, r, vld1q_f32(tmp_sp + i)));
            const float32x4_t sig = vbslq_f32(big, one_v, vdivq_f32(er, vaddq_f32(one_v, er)));
            vst1q_f32(p->w_std + i, std);
            vst1q_f32(p->w_sig + i, sig);
            vst1q_f32(p->w_var + i, vmulq_f32(std, std));
        }
#endif
        for (; i < n; ++i) {
            float r = p->rho[i];
            float er = tmp_exp[i];
            float std = std_floor + ((r > 20.0f) ? r : tmp_sp[i]);
            float sig = (r > 20.0f) ? 1.0f : (er / (1.0f + er));
            p->w_std[i] = std;
            p->w_sig[i] = sig;
            p->w_var[i] = std * std;
        }
    }
}

static double accumulate_kl_and_grads(
    npfp_train_layer_t *L,
    float kl_scale,
    float *tmp_logw,
    float *tmp_logb
) {
    double kl = 0.0;
    const float inv_pv = L->inv_prior_var;
    const float log_pv = L->log_prior_var;
    const int32_t nw = L->w.size;
    if (nw <= 8) {
        for (int32_t i = 0; i < nw; ++i) {
            const float mu = L->w.mu[i];
            const float var = L->w.w_var[i];
            kl += 0.5 * ((double)log_pv - (double)logf(var) + ((double)var + (double)mu * (double)mu) * (double)inv_pv - 1.0);
            if (kl_scale != 0.0f) {
                const float std = L->w.w_std[i];
                const float sig = L->w.w_sig[i];
                L->w.grad_mu[i] += kl_scale * mu * inv_pv;
                float dkl_dvar = 0.5f * (inv_pv - 1.0f / var);
                L->w.grad_rho[i] += kl_scale * dkl_dvar * 2.0f * std * sig;
            }
        }
    } else {
        vec_logf(tmp_logw, L->w.w_var, nw);
        int32_t i = 0;
#if defined(__aarch64__)
        const float64x2_t log_pv_d = vdupq_n_f64((double)log_pv - 1.0);
        const float64x2_t inv_pv_d = vdupq_n_f64((double)inv_pv);
        const float64x2_t half_d = vdupq_n_f64(0.5);
        float64x2_t kl_acc0 = vdupq_n_f64(0.0);
        float64x2_t kl_acc1 = vdupq_n_f64(0.0);
        if (kl_scale != 0.0f) {
            const float32x4_t k_inv_pv_v = vdupq_n_f32(kl_scale * inv_pv);
            const float32x4_t kl_sc_v = vdupq_n_f32(kl_scale);
            const float32x4_t inv_pv_v = vdupq_n_f32(inv_pv);
            const float32x4_t one_v = vdupq_n_f32(1.0f);
            for (; i + 4 <= nw; i += 4) {
                const float32x4_t mu = vld1q_f32(L->w.mu + i);
                const float32x4_t var = vld1q_f32(L->w.w_var + i);
                const float32x4_t lv = vld1q_f32(tmp_logw + i);
                const float64x2_t mu0 = vcvt_f64_f32(vget_low_f32(mu));
                const float64x2_t mu1 = vcvt_high_f64_f32(mu);
                const float64x2_t v0 = vcvt_f64_f32(vget_low_f32(var));
                const float64x2_t v1 = vcvt_high_f64_f32(var);
                const float64x2_t lv0 = vcvt_f64_f32(vget_low_f32(lv));
                const float64x2_t lv1 = vcvt_high_f64_f32(lv);
                kl_acc0 = vfmaq_f64(kl_acc0, half_d, vfmaq_f64(vsubq_f64(log_pv_d, lv0), vfmaq_f64(v0, mu0, mu0), inv_pv_d));
                kl_acc1 = vfmaq_f64(kl_acc1, half_d, vfmaq_f64(vsubq_f64(log_pv_d, lv1), vfmaq_f64(v1, mu1, mu1), inv_pv_d));

                const float32x4_t std = vld1q_f32(L->w.w_std + i);
                const float32x4_t sig = vld1q_f32(L->w.w_sig + i);
                vst1q_f32(L->w.grad_mu + i, vfmaq_f32(vld1q_f32(L->w.grad_mu + i), mu, k_inv_pv_v));
                const float32x4_t dkl_dvar = vmulq_f32(vdupq_n_f32(0.5f), vsubq_f32(inv_pv_v, vdivq_f32(one_v, var)));
                const float32x4_t dr = vmulq_f32(vmulq_f32(kl_sc_v, dkl_dvar), vmulq_f32(vaddq_f32(std, std), sig));
                vst1q_f32(L->w.grad_rho + i, vaddq_f32(vld1q_f32(L->w.grad_rho + i), dr));
            }
        } else {
            for (; i + 4 <= nw; i += 4) {
                const float32x4_t mu = vld1q_f32(L->w.mu + i);
                const float32x4_t var = vld1q_f32(L->w.w_var + i);
                const float32x4_t lv = vld1q_f32(tmp_logw + i);
                const float64x2_t mu0 = vcvt_f64_f32(vget_low_f32(mu));
                const float64x2_t mu1 = vcvt_high_f64_f32(mu);
                const float64x2_t v0 = vcvt_f64_f32(vget_low_f32(var));
                const float64x2_t v1 = vcvt_high_f64_f32(var);
                const float64x2_t lv0 = vcvt_f64_f32(vget_low_f32(lv));
                const float64x2_t lv1 = vcvt_high_f64_f32(lv);
                kl_acc0 = vfmaq_f64(kl_acc0, half_d, vfmaq_f64(vsubq_f64(log_pv_d, lv0), vfmaq_f64(v0, mu0, mu0), inv_pv_d));
                kl_acc1 = vfmaq_f64(kl_acc1, half_d, vfmaq_f64(vsubq_f64(log_pv_d, lv1), vfmaq_f64(v1, mu1, mu1), inv_pv_d));
            }
        }
        kl += vaddvq_f64(vaddq_f64(kl_acc0, kl_acc1));
#endif
        for (; i < nw; ++i) {
            const float mu = L->w.mu[i];
            const float var = L->w.w_var[i];
            kl += 0.5 * ((double)log_pv - (double)tmp_logw[i] + ((double)var + (double)mu * (double)mu) * (double)inv_pv - 1.0);
            if (kl_scale != 0.0f) {
                const float std = L->w.w_std[i];
                const float sig = L->w.w_sig[i];
                L->w.grad_mu[i] += kl_scale * mu * inv_pv;
                float dkl_dvar = 0.5f * (inv_pv - 1.0f / var);
                L->w.grad_rho[i] += kl_scale * dkl_dvar * 2.0f * std * sig;
            }
        }
    }
    const float inv_bpv = L->explicit_bias_prior ? L->inv_bias_prior_var : inv_pv;
    const float log_bpv = L->explicit_bias_prior ? L->log_bias_prior_var : log_pv;
    const int32_t nb = L->b.size;
    if (nb <= 8) {
        for (int32_t i = 0; i < nb; ++i) {
            const float mu = L->b.mu[i];
            const float var = L->b.w_var[i];
            kl += 0.5 * ((double)log_bpv - (double)logf(var) + ((double)var + (double)mu * (double)mu) * (double)inv_bpv - 1.0);
            if (kl_scale != 0.0f) {
                const float std = L->b.w_std[i];
                const float sig = L->b.w_sig[i];
                L->b.grad_mu[i] += kl_scale * mu * inv_bpv;
                float dkl_dvar = 0.5f * (inv_bpv - 1.0f / var);
                L->b.grad_rho[i] += kl_scale * dkl_dvar * 2.0f * std * sig;
            }
        }
    } else {
        vec_logf(tmp_logb, L->b.w_var, nb);
        for (int32_t i = 0; i < nb; ++i) {
            const float mu = L->b.mu[i];
            const float var = L->b.w_var[i];
            kl += 0.5 * ((double)log_bpv - (double)tmp_logb[i] + ((double)var + (double)mu * (double)mu) * (double)inv_bpv - 1.0);
            if (kl_scale != 0.0f) {
                const float std = L->b.w_std[i];
                const float sig = L->b.w_sig[i];
                L->b.grad_mu[i] += kl_scale * mu * inv_bpv;
                float dkl_dvar = 0.5f * (inv_bpv - 1.0f / var);
                L->b.grad_rho[i] += kl_scale * dkl_dvar * 2.0f * std * sig;
            }
        }
    }
    return kl;
}

static void layer_backward(
    int32_t B,
    npfp_train_layer_t *L,
    const float *x,
    const float *x_sq,
    const float *prev_var, /* NULL for input layer without input variance */
    const float *d_out_m,
    const float *d_out_v,  /* already masked for output_var >= 0 */
    float *d_x,            /* NULL if not needed */
    float *d_prev_var,     /* NULL if prev_var == NULL */
    float *d_w_var_tmp,
    float *d_w_m2_tmp
) {
    const int32_t inf = L->in_features;
    const int32_t outf = L->out_features;
    const size_t nw = (size_t)outf * (size_t)inf;

    /* Bias grads: cache-sequential NEON accumulation over B */
    if (outf <= 256) {
        float sm[256] = {0};
        float sv[256] = {0};
        for (int32_t b = 0; b < B; ++b) {
            const float *dm_r = d_out_m + (size_t)b * (size_t)outf;
            const float *dv_r = d_out_v + (size_t)b * (size_t)outf;
            int32_t j = 0;
#if defined(__aarch64__)
            for (; j + 4 <= outf; j += 4) {
                vst1q_f32(sm + j, vaddq_f32(vld1q_f32(sm + j), vld1q_f32(dm_r + j)));
                vst1q_f32(sv + j, vaddq_f32(vld1q_f32(sv + j), vld1q_f32(dv_r + j)));
            }
#endif
            for (; j < outf; ++j) {
                sm[j] += dm_r[j];
                sv[j] += dv_r[j];
            }
        }
        for (int32_t j = 0; j < outf; ++j) {
            L->b.grad_mu[j] += sm[j];
            L->b.grad_rho[j] += sv[j] * 2.0f * L->b.w_std[j] * L->b.w_sig[j];
        }
    } else {
        for (int32_t j = 0; j < outf; ++j) {
            float sm = 0.0f, sv = 0.0f;
            for (int32_t b = 0; b < B; ++b) {
                sm += d_out_m[(size_t)b * (size_t)outf + (size_t)j];
                sv += d_out_v[(size_t)b * (size_t)outf + (size_t)j];
            }
            L->b.grad_mu[j] += sm;
            L->b.grad_rho[j] += sv * 2.0f * L->b.w_std[j] * L->b.w_sig[j];
        }
    }

    /* grad_mu += d_out_m^T @ x */
    matmul_tn(outf, inf, B, d_out_m, outf, x, inf, 1.0f, L->w.grad_mu, inf);
    /* d_w_var_tmp = d_out_v^T @ x_sq */
    matmul_tn(outf, inf, B, d_out_v, outf, x_sq, inf, 0.0f, d_w_var_tmp, inf);

    if (prev_var != NULL) {
        /* d_w_m2_tmp = d_out_v^T @ prev_var */
        matmul_tn(outf, inf, B, d_out_v, outf, prev_var, inf, 0.0f, d_w_m2_tmp, inf);
        size_t i = 0;
#if defined(__aarch64__)
        const float32x4_t two_v = vdupq_n_f32(2.0f);
        for (; i + 4 <= nw; i += 4) {
            const float32x4_t dm2 = vld1q_f32(d_w_m2_tmp + i);
            const float32x4_t mu = vld1q_f32(L->w.mu + i);
            const float32x4_t dvar = vaddq_f32(vld1q_f32(d_w_var_tmp + i), dm2);
            const float32x4_t ds = vmulq_f32(two_v, vmulq_f32(vld1q_f32(L->w.w_std + i), vld1q_f32(L->w.w_sig + i)));
            vst1q_f32(L->w.grad_mu + i, vfmaq_f32(vld1q_f32(L->w.grad_mu + i), vaddq_f32(mu, mu), dm2));
            vst1q_f32(L->w.grad_rho + i, vfmaq_f32(vld1q_f32(L->w.grad_rho + i), dvar, ds));
        }
#endif
        for (; i < nw; ++i) {
            float dm2 = d_w_m2_tmp[i];
            L->w.grad_mu[i] += 2.0f * L->w.mu[i] * dm2;
            float dvar = d_w_var_tmp[i] + dm2;
            L->w.grad_rho[i] += dvar * 2.0f * L->w.w_std[i] * L->w.w_sig[i];
        }
    } else {
        size_t i = 0;
#if defined(__aarch64__)
        const float32x4_t two_v = vdupq_n_f32(2.0f);
        for (; i + 4 <= nw; i += 4) {
            const float32x4_t dvar = vld1q_f32(d_w_var_tmp + i);
            const float32x4_t ds = vmulq_f32(two_v, vmulq_f32(vld1q_f32(L->w.w_std + i), vld1q_f32(L->w.w_sig + i)));
            vst1q_f32(L->w.grad_rho + i, vfmaq_f32(vld1q_f32(L->w.grad_rho + i), dvar, ds));
        }
#endif
        for (; i < nw; ++i) {
            L->w.grad_rho[i] += d_w_var_tmp[i] * 2.0f * L->w.w_std[i] * L->w.w_sig[i];
        }
    }

    if (d_x != NULL) {
        matmul_nn_beta(B, inf, outf, d_out_m, outf, L->w.mu, inf, 0.0f, d_x, inf);
        float *dx_sq_tmp = (float *)x_sq;
        matmul_nn_beta(B, inf, outf, d_out_v, outf, L->w.w_var, inf, 0.0f, dx_sq_tmp, inf);
        const size_t nbx = (size_t)B * (size_t)inf;
        size_t i = 0;
#if defined(__aarch64__)
        for (; i + 4 <= nbx; i += 4) {
            const float32x4_t xv = vld1q_f32(x + i);
            vst1q_f32(d_x + i, vfmaq_f32(vld1q_f32(d_x + i), vaddq_f32(xv, xv), vld1q_f32(dx_sq_tmp + i)));
        }
#endif
        for (; i < nbx; ++i) {
            d_x[i] += 2.0f * x[i] * dx_sq_tmp[i];
        }
    }
    if (d_prev_var != NULL && prev_var != NULL) {
        matmul_nn_beta(B, inf, outf, d_out_v, outf, L->w.w_m2, inf, 0.0f, d_prev_var, inf);
    }
}

static void trainer_npn_1d_forward_worker(
    npfp_trainer_t *t,
    int32_t l,
    int32_t b_start,
    int32_t b_end,
    size_t worker_id,
    int32_t width,
    int is_pen
) {
    const npfp_engine_t *e = t->eng;
    const size_t off = (size_t)b_start * (size_t)width;
    const int n_total = (b_end - b_start) * width;
    const float r = e->npn_r, q = e->npn_q, tau = e->npn_tau, alpha = e->stein_alpha;
    const float q_sq = q * q;

    const size_t vf_off = worker_id * t->tr_vf_stride;
    float *smean = t->tr_vf_a + vf_off;
    float *clamped_v = t->tr_vf_b + vf_off;
    float *exp_arg = t->tr_vf_c + vf_off;
    float *sec_exp = t->tr_vf_d + vf_off;
    float *log1p_arg = t->tr_vf_e + vf_off;
    float *expm1_arg = t->tr_vf_f + vf_off;

    for (int base = 0; base < n_total; base += NPFP_NPN_TILE) {
        const int n = (base + NPFP_NPN_TILE <= n_total) ? NPFP_NPN_TILE : (n_total - base);
        const size_t boff = off + (size_t)base;
        const float *zm = t->z_mean[l] + boff;
        const float *zv = t->z_var[l] + boff;
        float *hm = t->h_mean[l] + boff;
        float *hv = t->h_var[l] + boff;
        float *ee_dst = t->npn_ee[l] + boff;
        float *sec_dst = t->npn_sec[l] + boff;
        float *ovb_dst = t->npn_ov_base[l] + boff;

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
            const float32x4_t sm = vminq_f32(vmaxq_f32(vld1q_f32(zm + i), c_lo), c_hi);
            const float32x4_t cv = vmaxq_f32(vld1q_f32(zv + i), zero_v);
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
            vst1q_f32(hm + i, vmulq_f32(vmulq_f32(tmsq, inv1), tv_inv2));
            vst1q_f32(hv + i, inv2);
        }
#endif
        for (; i < n; ++i) {
            float sm = clampf(zm[i], -1.0e10f, 1.0e10f);
            float cv = fmaxf(zv[i], 0.0f);
            float tv = tau * cv;
            float inv1 = 1.0f / (1.0f + tv);
            float inv2 = 1.0f / (1.0f + 2.0f * tv);
            float tmsq = tau * sm * sm;
            float tv_inv2 = tv * inv2;
            smean[i] = sm;
            clamped_v[i] = cv;
            exp_arg[i] = -0.5f * tmsq * inv1;
            sec_exp[i] = -tmsq * inv2;
            log1p_arg[i] = tv * tv_inv2;
            hm[i] = tmsq * inv1 * tv_inv2;
            hv[i] = inv2;
        }

        vec_expf(exp_arg, exp_arg, n);
        vec_expf(sec_exp, sec_exp, n);
        vec_log1pf(log1p_arg, log1p_arg, n);

        if (is_pen) {
            float *b_sm = t->npn_smean + boff;
            float *b_v = t->npn_v + boff;
            float *b_d = t->npn_d + boff;
            float *b_msqd = t->npn_mu_sq_d + boff;
            float *b_e1d = t->npn_e1d + boff;
            float *b_evp = t->npn_evp + boff;
            i = 0;
#if defined(__ARM_NEON) || defined(__aarch64__)
            const float32x4_t q_tau_v = vdupq_n_f32(q * tau);
            for (; i + 4 <= n; i += 4) {
                const float32x4_t sm = vld1q_f32(smean + i);
                const float32x4_t cv = vld1q_f32(clamped_v + i);
                const float32x4_t d1 = vfmaq_f32(one_v, tau_v, cv);
                const float32x4_t inv1 = vdivq_f32(one_v, d1);
                const float32x4_t e1d = vmulq_f32(vsqrtq_f32(inv1), vld1q_f32(exp_arg + i));
                const float32x4_t ee = vmulq_f32(q_v, e1d);
                const float32x4_t sec = vmulq_f32(q_sq_v, vmulq_f32(vsqrtq_f32(vld1q_f32(hv + i)), vld1q_f32(sec_exp + i)));
                const float32x4_t log_rat = vfmaq_f32(vld1q_f32(hm + i), half_v, vld1q_f32(log1p_arg + i));
                vst1q_f32(expm1_arg + i, vnegq_f32(vmaxq_f32(log_rat, zero_v)));
                vst1q_f32(sec_exp + i, sec);
                vst1q_f32(ee_dst + i, ee);
                vst1q_f32(b_sm + i, sm);
                vst1q_f32(b_v + i, cv);
                vst1q_f32(b_d + i, d1);
                vst1q_f32(b_msqd + i, vmulq_f32(vmulq_f32(sm, sm), inv1));
                vst1q_f32(b_e1d + i, e1d);
                vst1q_f32(b_evp + i, vmulq_f32(q_tau_v, vmulq_f32(vmulq_f32(sm, inv1), e1d)));
            }
#endif
            for (; i < n; ++i) {
                float sm = smean[i];
                float cv = clamped_v[i];
                float d1 = 1.0f + tau * cv;
                float inv1 = 1.0f / d1;
                float e1d = sqrtf(inv1) * exp_arg[i];
                float ee = q * e1d;
                float sec = q_sq * sqrtf(hv[i]) * sec_exp[i];
                float log_rat = 0.5f * log1p_arg[i] + hm[i];
                expm1_arg[i] = -fmaxf(log_rat, 0.0f);
                sec_exp[i] = sec;
                ee_dst[i] = ee;
                b_sm[i] = sm;
                b_v[i] = cv;
                b_d[i] = d1;
                b_msqd[i] = (sm * sm) * inv1;
                b_e1d[i] = e1d;
                b_evp[i] = q * tau * sm * inv1 * e1d;
            }
        } else {
            i = 0;
#if defined(__ARM_NEON) || defined(__aarch64__)
            for (; i + 4 <= n; i += 4) {
                const float32x4_t cv = vld1q_f32(clamped_v + i);
                const float32x4_t inv1 = vdivq_f32(one_v, vfmaq_f32(one_v, tau_v, cv));
                const float32x4_t e1d = vmulq_f32(vsqrtq_f32(inv1), vld1q_f32(exp_arg + i));
                const float32x4_t sec = vmulq_f32(q_sq_v, vmulq_f32(vsqrtq_f32(vld1q_f32(hv + i)), vld1q_f32(sec_exp + i)));
                const float32x4_t log_rat = vfmaq_f32(vld1q_f32(hm + i), half_v, vld1q_f32(log1p_arg + i));
                vst1q_f32(expm1_arg + i, vnegq_f32(vmaxq_f32(log_rat, zero_v)));
                vst1q_f32(sec_exp + i, sec);
                vst1q_f32(ee_dst + i, vmulq_f32(q_v, e1d));
            }
#endif
            for (; i < n; ++i) {
                float cv = clamped_v[i];
                float inv1 = 1.0f / (1.0f + tau * cv);
                float e1d = sqrtf(inv1) * exp_arg[i];
                float sec = q_sq * sqrtf(hv[i]) * sec_exp[i];
                float log_rat = 0.5f * log1p_arg[i] + hm[i];
                expm1_arg[i] = -fmaxf(log_rat, 0.0f);
                sec_exp[i] = sec;
                ee_dst[i] = q * e1d;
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
                const float32x4_t ee = vld1q_f32(ee_dst + i);
                const float32x4_t sec = vld1q_f32(sec_exp + i);
                const float32x4_t ovb = vmulq_f32(sec, vnegq_f32(vld1q_f32(expm1_arg + i)));
                vst1q_f32(sec_dst + i, sec);
                vst1q_f32(ovb_dst + i, ovb);
                const float32x4_t om = vfmaq_f32(vsubq_f32(r_v, ee), alpha_v, sm);
                const float32x4_t evp = vmulq_f32(vdivq_f32(vmulq_f32(tau_v, sm), vfmaq_f32(one_v, tau_v, cv)), ee);
                const float32x4_t ov = vmaxq_f32(
                    vfmaq_f32(vfmaq_f32(vmaxq_f32(ovb, zero_v), alpha_sq_v, cv), two_alpha_v, vmulq_f32(cv, evp)),
                    zero_v
                );
                vst1q_f32(hm + i, om);
                vst1q_f32(hv + i, ov);
            }
#endif
            for (; i < n; ++i) {
                float sm = smean[i];
                float cv = clamped_v[i];
                float ee = ee_dst[i];
                float sec = sec_exp[i];
                float ovb = sec * (-expm1_arg[i]);
                sec_dst[i] = sec;
                ovb_dst[i] = ovb;
                float om = r - ee + alpha * sm;
                float ov = fmaxf(ovb, 0.0f);
                float evp = tau * sm / (1.0f + tau * cv) * ee;
                ov = fmaxf(ov + alpha_sq * cv + two_alpha * cv * evp, 0.0f);
                hm[i] = om;
                hv[i] = ov;
            }
        } else {
            i = 0;
#if defined(__ARM_NEON) || defined(__aarch64__)
            const float32x4_t r_v = vdupq_n_f32(r);
            for (; i + 4 <= n; i += 4) {
                const float32x4_t ee = vld1q_f32(ee_dst + i);
                const float32x4_t sec = vld1q_f32(sec_exp + i);
                const float32x4_t ovb = vmulq_f32(sec, vnegq_f32(vld1q_f32(expm1_arg + i)));
                vst1q_f32(sec_dst + i, sec);
                vst1q_f32(ovb_dst + i, ovb);
                vst1q_f32(hm + i, vsubq_f32(r_v, ee));
                vst1q_f32(hv + i, vmaxq_f32(ovb, zero_v));
            }
#endif
            for (; i < n; ++i) {
                float ee = ee_dst[i];
                float sec = sec_exp[i];
                float ovb = sec * (-expm1_arg[i]);
                sec_dst[i] = sec;
                ovb_dst[i] = ovb;
                hm[i] = r - ee;
                hv[i] = fmaxf(ovb, 0.0f);
            }
        }
    }
}

static void trainer_biv_forward_worker(
    npfp_trainer_t *t,
    int32_t b_start,
    int32_t b_end,
    size_t worker_id
) {
    const npfp_engine_t *e = t->eng;
    const int32_t pw = e->pen_width;
    const int32_t M = e->pen_utri_pairs;
    const float tau = e->npn_tau;
    const float half_tau = 0.5f * tau;
    const float tau_sq = tau * tau;
    const float q_sq = e->npn_q * e->npn_q;
    const float alpha = e->stein_alpha;
    const float alpha_sq = alpha * alpha;
    const float one_minus_eps = 1.0f - 1.0e-7f;

    const size_t vf_off = worker_id * t->tr_vf_stride;
    float *neg_ratio = t->tr_vf_a + vf_off;
    float *delta_lin = t->tr_vf_b + vf_off;
    float *scale_buf = t->tr_vf_c + vf_off;
    float *stein_buf = t->tr_vf_d + vf_off;
    float *log1p_out = t->tr_vf_e + vf_off;
    float *delta_buf = t->tr_vf_f + vf_off;

    for (int32_t b0 = b_start; b0 < b_end; b0 += NPFP_BIV_TILE) {
        const int32_t nb = (b0 + NPFP_BIV_TILE <= b_end) ? NPFP_BIV_TILE : (b_end - b0);
        const int n = nb * M;
        const size_t base_g = (size_t)b0 * (size_t)M;

        for (int32_t r = 0; r < nb; ++r) {
            const int32_t b = b0 + r;
            const float *d = t->npn_d + (size_t)b * (size_t)pw;
            const float *v = t->npn_v + (size_t)b * (size_t)pw;
            const float *sm = t->npn_smean + (size_t)b * (size_t)pw;
            const float *msqd = t->npn_mu_sq_d + (size_t)b * (size_t)pw;
            const float *e1d = t->npn_e1d + (size_t)b * (size_t)pw;
            const float *evp = t->npn_evp + (size_t)b * (size_t)pw;
            const float *cz = t->cov_z_utri + (size_t)b * (size_t)M;
            const size_t off = (size_t)r * (size_t)M;
            float inv_d[128];
            for (int32_t k = 0; k < pw; ++k) inv_d[k] = 1.0f / d[k];
            int32_t p = 0;
            for (int32_t i = 0; i < pw; ++i) {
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
                const float32x4_t zero_v = vdupq_n_f32(0.0f);
                const int has_alpha = (alpha != 0.0f);
                for (; j + 4 <= pw; j += 4, p += 4) {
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
                    const size_t loc = off + (size_t)p;
                    vst1q_f32(neg_ratio + loc, vnegq_f32(ratio_c));
                    vst1q_f32(delta_lin + loc, vmulq_f32(vdivq_f32(half_tau_v, det), num));
                    vst1q_f32(scale_buf + loc, vmulq_f32(qe1i_v, vld1q_f32(e1d + j)));
                    if (has_alpha) {
                        vst1q_f32(stein_buf + loc, vmulq_f32(cij, vfmaq_f32(alpha_sq_v, alpha_v, vaddq_f32(evpi_v, vld1q_f32(evp + j)))));
                    } else {
                        vst1q_f32(stein_buf + loc, zero_v);
                    }
                }
#endif
                for (; j < pw; ++j, ++p) {
                    const float cij = cz[p];
                    const float d_prod = di * d[j];
                    const float c_sq_raw = (tau * cij) * (tau * cij);
                    const float c_sq_cap = tau_sq * (vi * v[j]);
                    const int use_raw = (c_sq_raw <= c_sq_cap);
                    const float tau_c_sq = use_raw ? c_sq_raw : c_sq_cap;
                    const float ratio_raw = tau_c_sq * (inv_di * inv_d[j]);
                    const int ratio_unclamped = (ratio_raw < one_minus_eps);
                    const float ratio_c = ratio_unclamped ? ratio_raw : one_minus_eps;
                    const float det_raw = d_prod - tau_c_sq;
                    const int det_unclamped = (det_raw > 1.0f);
                    const float det = det_unclamped ? det_raw : 1.0f;
                    const float inv_det = 1.0f / det;
                    const float num = 2.0f * (tau * cij) * (smi * sm[j]) - tau_c_sq * (msqdi + msqd[j]);

                    const size_t loc = off + (size_t)p;
                    neg_ratio[loc] = -ratio_c;
                    delta_lin[loc] = half_tau * inv_det * num;
                    scale_buf[loc] = qe1i * e1d[j];
                    stein_buf[loc] = (alpha != 0.0f) ? (alpha_sq * cij + alpha * cij * (evpi + evp[j])) : 0.0f;
                }
            }
        }

        vec_log1pf(log1p_out, neg_ratio, n);
        uint8_t *flg_dst = t->biv_flags + base_g;
        for (int i = 0; i < n; ++i) {
            float delta_raw = -0.5f * log1p_out[i] + delta_lin[i];
            int delta_unclamped = (delta_raw < 40.0f);
            delta_buf[i] = delta_unclamped ? delta_raw : 40.0f;
            flg_dst[i] = (uint8_t)delta_unclamped;
        }
        vec_expm1f(delta_buf, delta_buf, n);

        float *ch_dst = t->cov_h_utri + base_g;
        float *ex_dst = t->biv_expm1_d + base_g;
        if (alpha != 0.0f) {
            int i = 0;
#if defined(__aarch64__)
            for (; i + 4 <= n; i += 4) {
                const float32x4_t ex = vld1q_f32(delta_buf + i);
                vst1q_f32(ex_dst + i, ex);
                vst1q_f32(ch_dst + i, vfmaq_f32(vld1q_f32(stein_buf + i), vld1q_f32(scale_buf + i), ex));
            }
#endif
            for (; i < n; ++i) {
                float ex = delta_buf[i];
                ex_dst[i] = ex;
                ch_dst[i] = scale_buf[i] * ex + stein_buf[i];
            }
        } else {
            int i = 0;
#if defined(__aarch64__)
            for (; i + 4 <= n; i += 4) {
                const float32x4_t ex = vld1q_f32(delta_buf + i);
                vst1q_f32(ex_dst + i, ex);
                vst1q_f32(ch_dst + i, vmulq_f32(vld1q_f32(scale_buf + i), ex));
            }
#endif
            for (; i < n; ++i) {
                float ex = delta_buf[i];
                ex_dst[i] = ex;
                ch_dst[i] = scale_buf[i] * ex;
            }
        }
    }
}

static void trainer_npn_1d_backward_worker(
    npfp_trainer_t *t,
    int32_t prev_l,
    int32_t b_start,
    int32_t b_end,
    int32_t pw,
    const float *next_dm,
    const float *next_dv
) {
    const npfp_engine_t *e = t->eng;
    const size_t off = (size_t)b_start * (size_t)pw;
    const int n_act = (b_end - b_start) * pw;
    const float q = e->npn_q, tau = e->npn_tau, alpha = e->stein_alpha;
    const float tau_sq = tau * tau;
    const float alpha_sq = alpha * alpha;

    const float *zm_p = t->z_mean[prev_l] + off;
    const float *zv_p = t->z_var[prev_l] + off;
    const float *ee_p = t->npn_ee[prev_l] + off;
    const float *sec_p = t->npn_sec[prev_l] + off;
    const float *ovb_p = t->npn_ov_base[prev_l] + off;
    const float *nhm = next_dm + off;
    const float *nhv = next_dv + off;
    float *dz_m = t->npn_dz_m[prev_l] + off;
    float *dz_v = t->npn_dz_v[prev_l] + off;

    if (alpha != 0.0f) {
        int i = 0;
#if defined(__ARM_NEON) || defined(__aarch64__)
        const float32x4_t c_lo = vdupq_n_f32(-1.0e10f);
        const float32x4_t c_hi = vdupq_n_f32(1.0e10f);
        const float32x4_t zero_v = vdupq_n_f32(0.0f);
        const float32x4_t one_v = vdupq_n_f32(1.0f);
        const float32x4_t two_v = vdupq_n_f32(2.0f);
        const float32x4_t half_v = vdupq_n_f32(0.5f);
        const float32x4_t tau_v = vdupq_n_f32(tau);
        const float32x4_t half_tau_v = vdupq_n_f32(0.5f * tau);
        const float32x4_t half_tau_sq_v = vdupq_n_f32(0.5f * tau_sq);
        const float32x4_t two_tau_sq_v = vdupq_n_f32(2.0f * tau_sq);
        const float32x4_t alpha_v = vdupq_n_f32(alpha);
        const float32x4_t two_alpha_v = vdupq_n_f32(2.0f * alpha);
        const float32x4_t alpha_sq_v = vdupq_n_f32(alpha_sq);
        for (; i + 4 <= n_act; i += 4) {
            const float32x4_t zm = vld1q_f32(zm_p + i);
            const float32x4_t zv = vld1q_f32(zv_p + i);
            const float32x4_t dhm = vld1q_f32(nhm + i);
            const float32x4_t dhv = vld1q_f32(nhv + i);
            const float32x4_t sm = vminq_f32(vmaxq_f32(zm, c_lo), c_hi);
            const uint32x4_t dm_m = vandq_u32(vcgeq_f32(zm, c_lo), vcleq_f32(zm, c_hi));
            const float32x4_t cv = vmaxq_f32(zv, zero_v);
            const uint32x4_t dv_m = vcgtq_f32(zv, zero_v);
            const float32x4_t tv = vmulq_f32(tau_v, cv);
            const float32x4_t inv1 = vdivq_f32(one_v, vaddq_f32(one_v, tv));
            const float32x4_t inv2 = vdivq_f32(one_v, vfmaq_f32(one_v, two_v, tv));
            const float32x4_t msq = vmulq_f32(sm, sm);
            const float32x4_t ee = vld1q_f32(ee_p + i);
            const float32x4_t sec = vld1q_f32(sec_p + i);
            const float32x4_t ov_base = vld1q_f32(ovb_p + i);

            const float32x4_t d_ee_dsm = vmulq_f32(vnegq_f32(tau_v), vmulq_f32(sm, vmulq_f32(inv1, ee)));
            const float32x4_t d_ee_dcv = vmulq_f32(
                vfmaq_f32(vmulq_f32(vnegq_f32(half_tau_v), inv1), half_tau_sq_v, vmulq_f32(msq, vmulq_f32(inv1, inv1))),
                ee
            );
            const float32x4_t dom_dsm = vsubq_f32(alpha_v, d_ee_dsm);
            const float32x4_t dom_dcv = vnegq_f32(d_ee_dcv);

            const float32x4_t d_sec_dsm = vmulq_f32(vmulq_f32(vnegq_f32(two_v), vmulq_f32(tau_v, sm)), vmulq_f32(inv2, sec));
            const float32x4_t d_sec_dcv = vmulq_f32(
                vfmaq_f32(vmulq_f32(vnegq_f32(tau_v), inv2), two_tau_sq_v, vmulq_f32(msq, vmulq_f32(inv2, inv2))),
                sec
            );
            const uint32x4_t ovb_pos = vcgtq_f32(ov_base, zero_v);
            float32x4_t dov_dsm = vbslq_f32(ovb_pos, vfmsq_f32(d_sec_dsm, two_v, vmulq_f32(ee, d_ee_dsm)), zero_v);
            float32x4_t dov_dcv = vbslq_f32(ovb_pos, vfmsq_f32(d_sec_dcv, two_v, vmulq_f32(ee, d_ee_dcv)), zero_v);

            const float32x4_t evp = vmulq_f32(tau_v, vmulq_f32(sm, vmulq_f32(inv1, ee)));
            const float32x4_t ov_raw = vfmaq_f32(vfmaq_f32(vmaxq_f32(ov_base, zero_v), alpha_sq_v, cv), two_alpha_v, vmulq_f32(cv, evp));
            const uint32x4_t ov_pos = vcgtq_f32(ov_raw, zero_v);
            const float32x4_t devp_dsm = vmulq_f32(vmulq_f32(tau_v, inv1), vfmaq_f32(ee, sm, d_ee_dsm));
            const float32x4_t devp_dcv = vmulq_f32(
                vmulq_f32(tau_v, vmulq_f32(sm, inv1)),
                vfmsq_f32(d_ee_dcv, tau_v, vmulq_f32(inv1, ee))
            );
            dov_dsm = vbslq_f32(ov_pos, vfmaq_f32(dov_dsm, two_alpha_v, vmulq_f32(cv, devp_dsm)), zero_v);
            dov_dcv = vbslq_f32(ov_pos, vfmaq_f32(vaddq_f32(dov_dcv, alpha_sq_v), two_alpha_v, vfmaq_f32(evp, cv, devp_dcv)), zero_v);

            const float32x4_t r_m = vfmaq_f32(vmulq_f32(dhm, dom_dsm), dhv, dov_dsm);
            const float32x4_t r_v = vfmaq_f32(vmulq_f32(dhm, dom_dcv), dhv, dov_dcv);
            vst1q_f32(dz_m + i, vbslq_f32(dm_m, r_m, zero_v));
            vst1q_f32(dz_v + i, vbslq_f32(dv_m, r_v, zero_v));
            (void)half_v;
        }
#endif
        for (; i < n_act; ++i) {
            const float zm = zm_p[i];
            const float zv = zv_p[i];
            const float dhm = nhm[i];
            const float dhv = nhv[i];
            const float sm = clampf(zm, -1.0e10f, 1.0e10f);
            const float dm_mask = (zm >= -1.0e10f && zm <= 1.0e10f) ? 1.0f : 0.0f;
            const float cv = fmaxf(zv, 0.0f);
            const float dv_mask = (zv > 0.0f) ? 1.0f : 0.0f;
            const float tv = tau * cv;
            const float inv1 = 1.0f / (1.0f + tv);
            const float inv2 = 1.0f / (1.0f + 2.0f * tv);
            const float msq = sm * sm;
            const float ee = ee_p[i];
            const float sec = sec_p[i];
            const float ov_base = ovb_p[i];

            const float d_ee_dsm = -tau * sm * inv1 * ee;
            const float d_ee_dcv = (-0.5f * tau * inv1 + 0.5f * tau_sq * msq * inv1 * inv1) * ee;
            const float dom_dsm = -d_ee_dsm + alpha;
            const float dom_dcv = -d_ee_dcv;

            const float d_sec_dsm = -2.0f * tau * sm * inv2 * sec;
            const float d_sec_dcv = (-tau * inv2 + 2.0f * tau_sq * msq * inv2 * inv2) * sec;
            float dov_dsm = (ov_base > 0.0f) ? (d_sec_dsm - 2.0f * ee * d_ee_dsm) : 0.0f;
            float dov_dcv = (ov_base > 0.0f) ? (d_sec_dcv - 2.0f * ee * d_ee_dcv) : 0.0f;

            const float evp = tau * sm * inv1 * ee;
            const float ov_raw = fmaxf(ov_base, 0.0f) + alpha_sq * cv + 2.0f * alpha * cv * evp;
            if (ov_raw > 0.0f) {
                const float devp_dsm = tau * inv1 * (ee + sm * d_ee_dsm);
                const float devp_dcv = tau * sm * inv1 * (d_ee_dcv - tau * inv1 * ee);
                dov_dsm += 2.0f * alpha * cv * devp_dsm;
                dov_dcv += alpha_sq + 2.0f * alpha * (evp + cv * devp_dcv);
            } else {
                dov_dsm = 0.0f;
                dov_dcv = 0.0f;
            }
            dz_m[i] = (dhm * dom_dsm + dhv * dov_dsm) * dm_mask;
            dz_v[i] = (dhm * dom_dcv + dhv * dov_dcv) * dv_mask;
        }
    } else {
        for (int i = 0; i < n_act; ++i) {
            const float zm = zm_p[i];
            const float zv = zv_p[i];
            const float dhm = nhm[i];
            const float dhv = nhv[i];
            const float sm = clampf(zm, -1.0e10f, 1.0e10f);
            const float dm_mask = (zm >= -1.0e10f && zm <= 1.0e10f) ? 1.0f : 0.0f;
            const float cv = fmaxf(zv, 0.0f);
            const float dv_mask = (zv > 0.0f) ? 1.0f : 0.0f;
            const float tv = tau * cv;
            const float inv1 = 1.0f / (1.0f + tv);
            const float inv2 = 1.0f / (1.0f + 2.0f * tv);
            const float msq = sm * sm;
            const float ee = ee_p[i];
            const float sec = sec_p[i];
            const float ov_base = ovb_p[i];

            const float d_ee_dsm = -tau * sm * inv1 * ee;
            const float d_ee_dcv = (-0.5f * tau * inv1 + 0.5f * tau_sq * msq * inv1 * inv1) * ee;
            const float d_sec_dsm = -2.0f * tau * sm * inv2 * sec;
            const float d_sec_dcv = (-tau * inv2 + 2.0f * tau_sq * msq * inv2 * inv2) * sec;
            const float dov_dsm = (ov_base > 0.0f) ? (d_sec_dsm - 2.0f * ee * d_ee_dsm) : 0.0f;
            const float dov_dcv = (ov_base > 0.0f) ? (d_sec_dcv - 2.0f * ee * d_ee_dcv) : 0.0f;
            dz_m[i] = (dhm * (-d_ee_dsm) + dhv * dov_dsm) * dm_mask;
            dz_v[i] = (dhm * (-d_ee_dcv) + dhv * dov_dcv) * dv_mask;
        }
    }
    (void)q;
}

static void trainer_biv_backward_worker(
    npfp_trainer_t *t,
    int32_t prev_l,
    int32_t b_start,
    int32_t b_end
) {
    const npfp_engine_t *e = t->eng;
    const int32_t pw = e->pen_width;
    const int32_t M_utri = e->pen_utri_pairs;
    const float q = e->npn_q, tau = e->npn_tau, alpha = e->stein_alpha;
    const float tau_sq = tau * tau;
    const float q_sq = q * q;
    const float alpha_sq = alpha * alpha;
    const float one_minus_eps = 1.0f - 1.0e-7f;

    for (int32_t b = b_start; b < b_end; ++b) {
        const float *zm = t->z_mean[prev_l] + (size_t)b * (size_t)pw;
        const float *zv = t->z_var[prev_l] + (size_t)b * (size_t)pw;
        const float *d = t->npn_d + (size_t)b * (size_t)pw;
        const float *v = t->npn_v + (size_t)b * (size_t)pw;
        const float *sm = t->npn_smean + (size_t)b * (size_t)pw;
        const float *msqd = t->npn_mu_sq_d + (size_t)b * (size_t)pw;
        const float *e1d = t->npn_e1d + (size_t)b * (size_t)pw;
        const float *evp = t->npn_evp + (size_t)b * (size_t)pw;
        const float *cz = t->cov_z_utri + (size_t)b * (size_t)M_utri;
        const float *dch = t->biv_dcov_h + (size_t)b * (size_t)M_utri;
        const float *ex_arr = t->biv_expm1_d + (size_t)b * (size_t)M_utri;
        const uint8_t *flg_arr = t->biv_flags + (size_t)b * (size_t)M_utri;
        float *dcz = t->biv_dcz + (size_t)b * (size_t)M_utri;
        float *dzm_b = t->npn_dz_m[prev_l] + (size_t)b * (size_t)pw;
        float *dzv_b = t->npn_dz_v[prev_l] + (size_t)b * (size_t)pw;

        float inv_d[128], dm_m[128], dv_m[128], dzm_loc[128], dzv_loc[128];
        for (int32_t k = 0; k < pw; ++k) {
            inv_d[k] = 1.0f / d[k];
            dm_m[k] = (zm[k] >= -1.0e10f && zm[k] <= 1.0e10f) ? 1.0f : 0.0f;
            dv_m[k] = (zv[k] > 0.0f) ? 1.0f : 0.0f;
            dzm_loc[k] = 0.0f;
            dzv_loc[k] = 0.0f;
        }

        int32_t p = 0;
#if defined(__ARM_NEON) || defined(__aarch64__)
        const float32x4_t tau_v = vdupq_n_f32(tau);
        const float32x4_t half_tau_v = vdupq_n_f32(0.5f * tau);
        const float32x4_t tau_sq_v = vdupq_n_f32(tau_sq);
        const float32x4_t two_tau_sq_v = vdupq_n_f32(2.0f * tau_sq);
        const float32x4_t q_tau_v = vdupq_n_f32(q * tau);
        const float32x4_t alpha_v = vdupq_n_f32(alpha);
        const float32x4_t alpha_sq_v = vdupq_n_f32(alpha_sq);
        const float32x4_t one_minus_eps_v = vdupq_n_f32(one_minus_eps);
        const float32x4_t one_v = vdupq_n_f32(1.0f);
        const float32x4_t half_v = vdupq_n_f32(0.5f);
        const float32x4_t two_v = vdupq_n_f32(2.0f);
        const float32x4_t three_v = vdupq_n_f32(3.0f);
        const float32x4_t zero_v = vdupq_n_f32(0.0f);
        const float32x4_t neg_tau_v = vdupq_n_f32(-tau);
        const uint32x4_t byte_masks = {0x000000ffu, 0x0000ff00u, 0x00ff0000u, 0xff000000u};
        const int has_alpha = (alpha != 0.0f);
#endif
        for (int32_t i = 0; i < pw; ++i) {
            const float di = d[i], vi = v[i], smi = sm[i], msqdi = msqd[i], e1i = e1d[i], evpi = evp[i];
            const float inv_di = inv_d[i];
            float acc_mi = 0.0f, acc_vi = 0.0f;
            int32_t j = i + 1;
#if defined(__ARM_NEON) || defined(__aarch64__)
            const float32x4_t di_v = vdupq_n_f32(di);
            const float32x4_t inv_di_v = vdupq_n_f32(inv_di);
            const float32x4_t vi_tau_sq_v = vdupq_n_f32(tau_sq * vi);
            const float32x4_t smi_v = vdupq_n_f32(smi);
            const float32x4_t two_smi_v = vdupq_n_f32(2.0f * smi);
            const float32x4_t msqdi_v = vdupq_n_f32(msqdi);
            const float32x4_t q_sq_e1i_v = vdupq_n_f32(q_sq * e1i);
            const float32x4_t evpi_v = vdupq_n_f32(evpi);
            const float32x4_t neg_tau_smi_inv_di_v = vdupq_n_f32(-tau * smi * inv_di);
            const float32x4_t two_smi_inv_di_v = vdupq_n_f32(2.0f * smi * inv_di);
            const float32x4_t vi_coeff_v = vdupq_n_f32(0.5f * tau * (msqdi - 1.0f) * inv_di);
            const float32x4_t neg_tau_msqdi_inv_di_v = vdupq_n_f32(-tau * msqdi * inv_di);
            const float32x4_t evp_dsm_i_v = vdupq_n_f32(q * tau * inv_di * e1i * (1.0f - tau * msqdi));
            const float32x4_t evp_dv_i_v = vdupq_n_f32(evpi * (0.5f * tau * (msqdi - 3.0f) * inv_di));
            float32x4_t acc_mi_v = vdupq_n_f32(0.0f);
            float32x4_t acc_vi_v = vdupq_n_f32(0.0f);

            for (; j + 4 <= pw; j += 4, p += 4) {
                const float32x4_t g = vld1q_f32(dch + p);
                if (vmaxvq_f32(vabsq_f32(g)) == 0.0f) {
                    vst1q_f32(dcz + p, zero_v);
                    continue;
                }
                const float32x4_t dj = vld1q_f32(d + j);
                const float32x4_t vj = vld1q_f32(v + j);
                const float32x4_t smj = vld1q_f32(sm + j);
                const float32x4_t msqdj = vld1q_f32(msqd + j);
                const float32x4_t e1j = vld1q_f32(e1d + j);
                const float32x4_t inv_dj = vld1q_f32(inv_d + j);
                const float32x4_t cij = vld1q_f32(cz + p);
                const float32x4_t expm1_d = vld1q_f32(ex_arr + p);
                uint32_t flg_raw;
                memcpy(&flg_raw, flg_arr + p, 4);
                const uint32x4_t delta_unclamped = vtstq_u32(vdupq_n_u32(flg_raw), byte_masks);

                const float32x4_t d_prod = vmulq_f32(di_v, dj);
                const float32x4_t inv_d_prod = vmulq_f32(inv_di_v, inv_dj);
                const float32x4_t tau_c = vmulq_f32(tau_v, cij);
                const float32x4_t c_sq_raw = vmulq_f32(tau_c, tau_c);
                const float32x4_t c_sq_cap = vmulq_f32(vi_tau_sq_v, vj);
                const uint32x4_t use_raw = vcleq_f32(c_sq_raw, c_sq_cap);
                const float32x4_t tau_c_sq = vbslq_f32(use_raw, c_sq_raw, c_sq_cap);
                const float32x4_t ratio_raw = vmulq_f32(tau_c_sq, inv_d_prod);
                const uint32x4_t ratio_unclamped = vcltq_f32(ratio_raw, one_minus_eps_v);
                const float32x4_t ratio_c = vbslq_f32(ratio_unclamped, ratio_raw, one_minus_eps_v);
                const float32x4_t det_raw = vsubq_f32(d_prod, tau_c_sq);
                const uint32x4_t det_unclamped = vcgtq_f32(det_raw, one_v);
                const float32x4_t det = vbslq_f32(det_unclamped, det_raw, one_v);
                const float32x4_t inv_det = vdivq_f32(one_v, det);
                const float32x4_t two_tau_c = vaddq_f32(tau_c, tau_c);
                const float32x4_t num = vsubq_f32(
                    vmulq_f32(two_tau_c, vmulq_f32(smi_v, smj)),
                    vmulq_f32(tau_c_sq, vaddq_f32(msqdi_v, msqdj))
                );

                const float32x4_t exp_d = vaddq_f32(expm1_d, one_v);
                const float32x4_t base_pref = vmulq_f32(q_sq_e1i_v, e1j);
                const float32x4_t g_biv = vmulq_f32(g, vmulq_f32(base_pref, expm1_d));

                float32x4_t d_smi = vmulq_f32(g_biv, neg_tau_smi_inv_di_v);
                float32x4_t d_smj = vmulq_f32(g_biv, vmulq_f32(neg_tau_v, vmulq_f32(smj, inv_dj)));
                float32x4_t d_vi = vmulq_f32(g_biv, vi_coeff_v);
                float32x4_t d_vj = vmulq_f32(g_biv, vmulq_f32(half_tau_v, vmulq_f32(vsubq_f32(msqdj, one_v), inv_dj)));

                const float32x4_t d_delta = vbslq_f32(delta_unclamped, vmulq_f32(g, vmulq_f32(base_pref, exp_d)), zero_v);
                const float32x4_t inv_1mr = (vminvq_u32(det_unclamped) != 0)
                    ? vmulq_f32(d_prod, inv_det)
                    : vdivq_f32(one_v, vsubq_f32(one_v, ratio_c));
                const float32x4_t d_ratio = vbslq_f32(ratio_unclamped, vmulq_f32(vmulq_f32(d_delta, half_v), inv_1mr), zero_v);
                const float32x4_t d_inv_det = vmulq_f32(d_delta, vmulq_f32(half_tau_v, num));
                const float32x4_t d_det = vbslq_f32(det_unclamped, vnegq_f32(vmulq_f32(d_inv_det, vmulq_f32(inv_det, inv_det))), zero_v);
                const float32x4_t d_num = vmulq_f32(d_delta, vmulq_f32(half_tau_v, inv_det));

                const float32x4_t d_tau_c = vmulq_f32(d_num, vmulq_f32(two_smi_v, smj));
                const float32x4_t d_tau_c_sq = vsubq_f32(
                    vsubq_f32(vmulq_f32(d_ratio, inv_d_prod), d_det),
                    vmulq_f32(d_num, vaddq_f32(msqdi_v, msqdj))
                );
                const float32x4_t d_d_prod = vfmsq_f32(d_det, vmulq_f32(d_ratio, ratio_raw), inv_d_prod);

                d_smi = vfmaq_f32(d_smi, d_num, vmulq_f32(two_tau_c, smj));
                d_smj = vfmaq_f32(d_smj, d_num, vmulq_f32(two_tau_c, smi_v));
                const float32x4_t d_msqd = vnegq_f32(vmulq_f32(d_num, tau_c_sq));
                d_smi = vfmaq_f32(d_smi, d_msqd, two_smi_inv_di_v);
                d_smj = vfmaq_f32(d_smj, d_msqd, vmulq_f32(two_v, vmulq_f32(smj, inv_dj)));
                d_vi = vfmaq_f32(d_vi, d_msqd, neg_tau_msqdi_inv_di_v);
                d_vj = vfmaq_f32(d_vj, d_msqd, vmulq_f32(neg_tau_v, vmulq_f32(msqdj, inv_dj)));

                d_vi = vfmaq_f32(d_vi, d_d_prod, vmulq_f32(tau_v, dj));
                d_vj = vfmaq_f32(d_vj, d_d_prod, vmulq_f32(tau_v, di_v));

                float32x4_t d_cij = vmulq_f32(tau_v, d_tau_c);
                const float32x4_t d_cij_raw = vfmaq_f32(d_cij, d_tau_c_sq, vmulq_f32(two_tau_sq_v, cij));
                d_cij = vbslq_f32(use_raw, d_cij_raw, d_cij);
                const float32x4_t d_tcsq_cap = vbslq_f32(use_raw, zero_v, d_tau_c_sq);
                d_vi = vfmaq_f32(d_vi, d_tcsq_cap, vmulq_f32(tau_sq_v, vj));
                d_vj = vfmaq_f32(d_vj, d_tcsq_cap, vi_tau_sq_v);

                if (has_alpha) {
                    const float32x4_t evpj = vld1q_f32(evp + j);
                    d_cij = vfmaq_f32(d_cij, g, vfmaq_f32(alpha_sq_v, alpha_v, vaddq_f32(evpi_v, evpj)));
                    const float32x4_t d_evp = vmulq_f32(g, vmulq_f32(alpha_v, cij));
                    d_smi = vfmaq_f32(d_smi, d_evp, evp_dsm_i_v);
                    d_smj = vfmaq_f32(d_smj, d_evp, vmulq_f32(vmulq_f32(q_tau_v, vmulq_f32(inv_dj, e1j)), vfmsq_f32(one_v, tau_v, msqdj)));
                    d_vi = vfmaq_f32(d_vi, d_evp, evp_dv_i_v);
                    d_vj = vfmaq_f32(d_vj, d_evp, vmulq_f32(evpj, vmulq_f32(half_tau_v, vmulq_f32(vsubq_f32(msqdj, three_v), inv_dj))));
                }

                vst1q_f32(dcz + p, d_cij);
                acc_mi_v = vaddq_f32(acc_mi_v, d_smi);
                acc_vi_v = vaddq_f32(acc_vi_v, d_vi);
                vst1q_f32(dzm_loc + j, vaddq_f32(vld1q_f32(dzm_loc + j), d_smj));
                vst1q_f32(dzv_loc + j, vaddq_f32(vld1q_f32(dzv_loc + j), d_vj));
            }
            acc_mi = vaddvq_f32(acc_mi_v);
            acc_vi = vaddvq_f32(acc_vi_v);
#endif
            for (; j < pw; ++j, ++p) {
                const float g = dch[p];
                if (g == 0.0f) {
                    dcz[p] = 0.0f;
                    continue;
                }
                const float dj = d[j], vj = v[j], smj = sm[j], msqdj = msqd[j], e1j = e1d[j];
                const float cij = cz[p];
                const float d_prod = di * dj;
                const float inv_dj = inv_d[j];
                const float inv_d_prod = inv_di * inv_dj;
                const float tau_c = tau * cij;
                const float c_sq_raw = tau_c * tau_c;
                const float c_sq_cap = tau_sq * vi * vj;
                const int use_raw = (c_sq_raw <= c_sq_cap);
                const float tau_c_sq = use_raw ? c_sq_raw : c_sq_cap;
                const float ratio_raw = tau_c_sq * inv_d_prod;
                const int ratio_unclamped = (ratio_raw < one_minus_eps);
                const float ratio_c = ratio_unclamped ? ratio_raw : one_minus_eps;
                const float det_raw = d_prod - tau_c_sq;
                const int det_unclamped = (det_raw > 1.0f);
                const float det = det_unclamped ? det_raw : 1.0f;
                const float inv_det = 1.0f / det;
                const float num = 2.0f * tau_c * smi * smj - tau_c_sq * (msqdi + msqdj);
                const int delta_unclamped = (flg_arr[p] != 0);

                const float expm1_d = ex_arr[p];
                const float exp_d = expm1_d + 1.0f;
                const float base_pref = q_sq * e1i * e1j;
                const float cov_h_biv = base_pref * expm1_d;

                float d_smi = g * cov_h_biv * (-tau * smi * inv_di);
                float d_smj = g * cov_h_biv * (-tau * smj * inv_dj);
                float d_vi  = g * cov_h_biv * (0.5f * tau * (msqdi - 1.0f) * inv_di);
                float d_vj  = g * cov_h_biv * (0.5f * tau * (msqdj - 1.0f) * inv_dj);

                float d_delta = delta_unclamped ? (g * base_pref * exp_d) : 0.0f;
                float d_ratio = ratio_unclamped ? (d_delta * 0.5f / (1.0f - ratio_c)) : 0.0f;
                float d_inv_det = d_delta * 0.5f * tau * num;
                float d_det = det_unclamped ? (-d_inv_det * inv_det * inv_det) : 0.0f;
                float d_num = d_delta * 0.5f * tau * inv_det;

                float d_tau_c = d_num * 2.0f * smi * smj;
                float d_tau_c_sq = d_ratio * inv_d_prod - d_det - d_num * (msqdi + msqdj);
                float d_d_prod = -d_ratio * ratio_raw * inv_d_prod + d_det;

                d_smi += d_num * 2.0f * tau_c * smj;
                d_smj += d_num * 2.0f * tau_c * smi;
                float d_msqd = -d_num * tau_c_sq;
                d_smi += d_msqd * 2.0f * smi * inv_di;
                d_smj += d_msqd * 2.0f * smj * inv_dj;
                d_vi  += d_msqd * (-tau * msqdi * inv_di);
                d_vj  += d_msqd * (-tau * msqdj * inv_dj);

                d_vi += d_d_prod * tau * dj;
                d_vj += d_d_prod * tau * di;

                float d_cij = tau * d_tau_c;
                if (use_raw) {
                    d_cij += d_tau_c_sq * 2.0f * tau_sq * cij;
                } else {
                    d_vi += d_tau_c_sq * tau_sq * vj;
                    d_vj += d_tau_c_sq * tau_sq * vi;
                }

                if (alpha != 0.0f) {
                    const float evpj = evp[j];
                    d_cij += g * (alpha_sq + alpha * (evpi + evpj));
                    const float d_evpi = g * alpha * cij;
                    const float d_evpj = g * alpha * cij;
                    d_smi += d_evpi * q * tau * inv_di * e1i * (1.0f - tau * msqdi);
                    d_smj += d_evpj * q * tau * inv_dj * e1j * (1.0f - tau * msqdj);
                    d_vi  += d_evpi * evpi * (0.5f * tau * (msqdi - 3.0f) * inv_di);
                    d_vj  += d_evpj * evpj * (0.5f * tau * (msqdj - 3.0f) * inv_dj);
                }

                dcz[p] = d_cij;
                acc_mi += d_smi;
                acc_vi += d_vi;
                dzm_loc[j] += d_smj;
                dzv_loc[j] += d_vj;
            }
            dzm_loc[i] += acc_mi;
            dzv_loc[i] += acc_vi;
        }
        int32_t k = 0;
#if defined(__aarch64__)
        for (; k + 4 <= pw; k += 4) {
            vst1q_f32(dzm_b + k, vfmaq_f32(vld1q_f32(dzm_b + k), vld1q_f32(dzm_loc + k), vld1q_f32(dm_m + k)));
            vst1q_f32(dzv_b + k, vfmaq_f32(vld1q_f32(dzv_b + k), vld1q_f32(dzv_loc + k), vld1q_f32(dv_m + k)));
        }
#endif
        for (; k < pw; ++k) {
            dzm_b[k] += dzm_loc[k] * dm_m[k];
            dzv_b[k] += dzv_loc[k] * dv_m[k];
        }
    }
}

/* Fused single mini-batch training step (forward + ELBO + KL + backward + optional AdamW).
 * loss_mode: 0 = elbo_gaussian_nll, 1 = elbo_gaussian_crps, 2 = elbo_student_t_nll.
 * Returns 0 on success, -1 on error / non-finite loss.
 */
int npfp_train_step(
    npfp_trainer_t *t,
    int32_t B,
    const float *flat_b,
    const float *sum_x,
    const float *vx,
    const float *targets,
    int32_t loss_mode,
    float student_t_df,
    float kl_scale,
    float lr,
    float skip_mu_lr_scale,
    float rho_lr_scale,
    float grad_clip,
    int32_t apply_step,
    double *out_total_loss,
    double *out_data_loss,
    double *out_kl_loss
) {
    if (t == NULL || B <= 0 || flat_b == NULL || targets == NULL) {
        return -1;
    }
    if (B > t->max_batch && alloc_trainer_act_arena(t, B) != 0) {
        return -1;
    }
    if (loss_mode == 2 && (!isfinite(student_t_df) || student_t_df <= 2.0f)) {
        return -1;
    }
    npfp_engine_t *e = t->eng;
    const int32_t last_idx = t->num_layers - 1;
    const int32_t pen_idx = e->penultimate_idx;

    /* 1. Refresh parameter variances & zero grads */
    for (int l = 0; l < t->num_layers; ++l) {
        refresh_train_param_moments(&t->layers[l].w, e->std_floor, l > 0, t->tr_vf_a, t->tr_vf_b);
        refresh_train_param_moments(&t->layers[l].b, e->std_floor, 0, t->tr_vf_a, t->tr_vf_b);
        memset(t->layers[l].w.grad_mu, 0, (size_t)t->layers[l].w.size * sizeof(float));
        memset(t->layers[l].w.grad_rho, 0, (size_t)t->layers[l].w.size * sizeof(float));
        memset(t->layers[l].b.grad_mu, 0, (size_t)t->layers[l].b.size * sizeof(float));
        memset(t->layers[l].b.grad_rho, 0, (size_t)t->layers[l].b.size * sizeof(float));
    }
    if (e->use_summary_skip) {
        refresh_train_param_moments(&t->summary_skip.w, e->std_floor, 0, t->tr_vf_a, t->tr_vf_b);
        refresh_train_param_moments(&t->summary_skip.b, e->std_floor, 0, t->tr_vf_a, t->tr_vf_b);
        refresh_train_param_moments(&t->vov_head.w, e->std_floor, 0, t->tr_vf_a, t->tr_vf_b);
        refresh_train_param_moments(&t->vov_head.b, e->std_floor, 0, t->tr_vf_a, t->tr_vf_b);
        memset(t->summary_skip.w.grad_mu, 0, (size_t)t->summary_skip.w.size * sizeof(float));
        memset(t->summary_skip.w.grad_rho, 0, (size_t)t->summary_skip.w.size * sizeof(float));
        memset(t->summary_skip.b.grad_mu, 0, (size_t)t->summary_skip.b.size * sizeof(float));
        memset(t->summary_skip.b.grad_rho, 0, (size_t)t->summary_skip.b.size * sizeof(float));
        memset(t->vov_head.w.grad_mu, 0, (size_t)t->vov_head.w.size * sizeof(float));
        memset(t->vov_head.w.grad_rho, 0, (size_t)t->vov_head.w.size * sizeof(float));
        memset(t->vov_head.b.grad_mu, 0, (size_t)t->vov_head.b.size * sizeof(float));
        memset(t->vov_head.b.grad_rho, 0, (size_t)t->vov_head.b.size * sizeof(float));
    }

    /* Build P_utri and W_out_utri for current weights */
    const int32_t M_utri = e->pen_utri_pairs;
    if (M_utri > 0) {
        const npfp_train_layer_t *pen = &t->layers[pen_idx];
        const npfp_train_layer_t *out = &t->layers[last_idx];
        const int32_t pen_in = pen->in_features;
        const int32_t pw = e->pen_width;
        for (int32_t p = 0; p < M_utri; ++p) {
            const int32_t i = e->utri_i[p];
            const int32_t j = e->utri_j[p];
            const float *wi = pen->w.mu + (size_t)i * (size_t)pen_in;
            const float *wj = pen->w.mu + (size_t)j * (size_t)pen_in;
            float *prow = t->p_utri + (size_t)p * (size_t)pen_in;
            int32_t k = 0;
#if defined(__aarch64__)
            for (; k + 4 <= pen_in; k += 4) {
                vst1q_f32(prow + k, vmulq_f32(vld1q_f32(wi + k), vld1q_f32(wj + k)));
            }
#endif
            for (; k < pen_in; ++k) prow[k] = wi[k] * wj[k];
            t->w_out_utri[p]      = 2.0f * out->w.mu[i]      * out->w.mu[j];
            t->w_out_utri[M_utri + p] = 2.0f * out->w.mu[pw + i] * out->w.mu[pw + j];
        }
    }

    /* 2. Forward pass saving intermediate activations & 1D/biv intermediates */
    const float *cur_x = flat_b;
    const float *cur_v = NULL;
    int has_offdiag = 0;

    for (int32_t l = 0; l < t->num_layers; ++l) {
        npfp_train_layer_t *L = &t->layers[l];
        const int32_t inf = L->in_features;
        const int32_t outf = L->out_features;
        vec_sqf(t->in_sq, cur_x, (size_t)B * (size_t)inf);

        linear_moments(
            B, outf, inf,
            cur_x, t->in_sq, cur_v,
            L->w.mu, L->w.w_var, L->w.w_m2, L->b.mu, L->b.w_var,
            t->z_mean[l], t->z_var[l]
        );

        if (l < last_idx) {
            const int is_pen = (l == pen_idx && cur_v != NULL && M_utri > 0);
            if (is_pen) {
                linear_nt_bias(B, M_utri, inf, cur_v, t->p_utri, NULL, t->cov_z_utri, 0);
            }
            const int32_t nw_act = npfp_num_workers(B * outf, 8192, NPFP_MAX_WORKERS);
            if (nw_act <= 1) {
                trainer_npn_1d_forward_worker(t, l, 0, B, 0, outf, is_pen);
            } else {
#if defined(__APPLE__)
                dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
                dispatch_apply((size_t)nw_act, q, ^(size_t w) {
                    int32_t b0 = (int32_t)((w * (size_t)B) / (size_t)nw_act);
                    int32_t b1 = (int32_t)(((w + 1u) * (size_t)B) / (size_t)nw_act);
                    if (b1 > b0) {
                        trainer_npn_1d_forward_worker(t, l, b0, b1, w, outf, is_pen);
                    }
                });
#endif
            }
            if (is_pen) {
                const int32_t nw_biv = npfp_num_workers(B * M_utri, 16384, NPFP_MAX_WORKERS);
                if (nw_biv <= 1) {
                    trainer_biv_forward_worker(t, 0, B, 0);
                } else {
#if defined(__APPLE__)
                    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
                    dispatch_apply((size_t)nw_biv, q, ^(size_t w) {
                        int32_t b0 = (int32_t)((w * (size_t)B) / (size_t)nw_biv);
                        int32_t b1 = (int32_t)(((w + 1u) * (size_t)B) / (size_t)nw_biv);
                        if (b1 > b0) {
                            trainer_biv_forward_worker(t, b0, b1, w);
                        }
                    });
#endif
                }
                has_offdiag = 1;
            }
            cur_x = t->h_mean[l];
            cur_v = t->h_var[l];
        } else {
            if (has_offdiag) {
                linear_nt_bias(B, 2, M_utri, t->cov_h_utri, t->w_out_utri, NULL, t->z_var[l], 1);
            }
            memcpy(t->h_mean[l], t->z_mean[l], (size_t)B * 2u * sizeof(float));
            memcpy(t->h_var[l], t->z_var[l], (size_t)B * 2u * sizeof(float));
        }
    }

    float *out_m2 = t->h_mean[last_idx];
    float *out_v2 = t->h_var[last_idx];

    if (e->use_summary_skip && sum_x != NULL) {
        const int32_t sd = e->summary_dim;
        vec_sqf(t->in_sq, sum_x, (size_t)B * (size_t)sd);
        linear_moments(
            B, 2, sd, sum_x, t->in_sq, NULL,
            t->summary_skip.w.mu, t->summary_skip.w.w_var, NULL,
            t->summary_skip.b.mu, t->summary_skip.b.w_var,
            t->skip_m, t->skip_v
        );
        for (int i = 0; i < B * 2; ++i) {
            out_m2[i] += t->skip_m[i];
            out_v2[i] += t->skip_v[i];
        }
    }
    if (e->use_summary_skip && vx != NULL) {
        const int32_t vd = e->vov_dim;
        vec_sqf(t->in_sq, vx, (size_t)B * (size_t)vd);
        linear_moments(
            B, 1, vd, vx, t->in_sq, NULL,
            t->vov_head.w.mu, t->vov_head.w.w_var, NULL,
            t->vov_head.b.mu, t->vov_head.b.w_var,
            t->vov_m, t->vov_v
        );
        for (int32_t b = 0; b < B; ++b) {
            out_m2[(size_t)b * 2u + 1u] += t->vov_m[b];
            out_v2[(size_t)b * 2u + 1u] += t->vov_v[b];
        }
    }

    /* 3. Vectorized GH11 + ELBO loss + head backward */
    double data_loss_sum = 0.0;
    const float inv_B = 1.0f / (float)B;
    const float tiny_f = 1.17549435e-38f;
    const float two_pi = 6.283185307179586f;
    const float inv_sqrt_2 = 0.7071067811865475f;
    const float inv_sqrt_2pi = 0.3989422804014327f;
    const float inv_sqrt_pi = 0.5641895835477563f;

    const int n_gh = B * 11;
    float *gh_neg = t->tr_vf_a;
    float *gh_tmp = t->tr_vf_b;
    for (int32_t b = 0; b < B; ++b) {
        const float raw_vm = out_m2[(size_t)b * 2u + 1u];
        const float cvv = fmaxf(out_v2[(size_t)b * 2u + 1u], 0.0f);
        const float std_v = safe_sqrtf(cvv);
        float *row = gh_neg + (size_t)b * 11u;
        for (int k = 0; k < 11; ++k) {
            row[k] = clampf(-(raw_vm + std_v * NPFP_GH11_Z[k]), -88.0f, 88.0f);
        }
    }
    vec_expf(gh_tmp, gh_neg, n_gh);
    for (int i = 0; i < n_gh; ++i) {
        float sig = 1.0f / (1.0f + gh_tmp[i]);
        t->gh_sig[i] = sig;
        gh_tmp[i] = NPFP_LOG_VAR_MIN + NPFP_LOG_VAR_RANGE * sig;
    }
    vec_expf(t->gh_exp, gh_tmp, n_gh);

    for (int32_t b = 0; b < B; ++b) {
        const float mu = out_m2[(size_t)b * 2u];
        const float raw_epi = out_v2[(size_t)b * 2u];
        const float raw_vv = out_v2[(size_t)b * 2u + 1u];
        const float epi = fmaxf(raw_epi, 0.0f);
        const float cvv = fmaxf(raw_vv, 0.0f);
        const float std_v = safe_sqrtf(cvv);

        const float *sig_row = t->gh_sig + (size_t)b * 11u;
        const float *exp_row = t->gh_exp + (size_t)b * 11u;
        float ale_sum = 0.0f;
#if defined(__aarch64__)
        {
            const float32x4_t w0 = vld1q_f32(NPFP_GH11_W);
            const float32x4_t w1 = vld1q_f32(NPFP_GH11_W + 4);
            const float32x4_t a0 = vmulq_f32(vld1q_f32(exp_row), w0);
            const float32x4_t a1 = vfmaq_f32(a0, vld1q_f32(exp_row + 4), w1);
            ale_sum = vaddvq_f32(a1)
                + exp_row[8] * NPFP_GH11_W[8]
                + exp_row[9] * NPFP_GH11_W[9]
                + exp_row[10] * NPFP_GH11_W[10];
        }
#else
        for (int k = 0; k < 11; ++k) {
            ale_sum += exp_row[k] * NPFP_GH11_W[k];
        }
#endif
        const float ale = fmaxf(e->variance_floor + ale_sum, tiny_f);
        const float y = targets[b];

        float d_mu = 0.0f, d_ale = 0.0f, d_epi = 0.0f;
        if (loss_mode == 0) {
            const float diff = y - mu;
            const float inv_ale = 1.0f / ale;
            const float l_b = 0.5f * (logf(two_pi * ale) + (diff * diff + epi) * inv_ale);
            data_loss_sum += (double)l_b;
            d_mu = inv_B * (mu - y) * inv_ale;
            d_epi = inv_B * 0.5f * inv_ale;
            d_ale = inv_B * 0.5f * (1.0f - (diff * diff + epi) * inv_ale) * inv_ale;
        } else if (loss_mode == 1) {
            const float tot = ale + epi;
            const float ale_std = sqrtf(ale);
            const float tot_std = sqrtf(tot);
            const float z = (y - mu) / tot_std;
            const float pdf = expf(-0.5f * z * z) * inv_sqrt_2pi;
            const float cdf = 0.5f * (1.0f + erff(z * inv_sqrt_2));
            const float crps_tot = tot_std * (z * (2.0f * cdf - 1.0f) + 2.0f * pdf - inv_sqrt_pi);
            const float l_b = crps_tot + inv_sqrt_pi * (tot_std - ale_std);
            data_loss_sum += (double)l_b;
            d_mu = inv_B * (1.0f - 2.0f * cdf);
            float d_tot = inv_B * pdf / tot_std;
            d_epi = d_tot;
            d_ale = d_tot - inv_B * inv_sqrt_pi * (0.5f / ale_std);
        } else {
            const float df = student_t_df;
            const float scale_sq = ((df - 2.0f) / df) * ale;
            const float epi_std = safe_sqrtf(epi);
            const float log_norm = lgammaf(0.5f * (df + 1.0f)) - lgammaf(0.5f * df) - 0.5f * logf(3.141592653589793f * df);
            float l_b = -log_norm + 0.5f * logf(scale_sq);
            float d_mu_acc = 0.0f, d_epistd_acc = 0.0f, d_scale_sq_acc = 0.5f / scale_sq;
            for (int k = 0; k < 7; ++k) {
                float mu_k = mu + epi_std * NPFP_GH7_Z[k];
                float diff = mu_k - y;
                float denom = df * scale_sq + diff * diff;
                float coeff = 0.5f * (df + 1.0f) * NPFP_GH7_W[k];
                l_b += coeff * log1pf((diff * diff) / (df * scale_sq));
                float d_diff = coeff * (2.0f * diff / denom);
                d_mu_acc += d_diff;
                d_epistd_acc += d_diff * NPFP_GH7_Z[k];
                d_scale_sq_acc += coeff * (-(diff * diff) / (scale_sq * denom));
            }
            data_loss_sum += (double)l_b;
            d_mu = inv_B * d_mu_acc;
            d_epi = (epi > 1.0e-24f) ? (inv_B * d_epistd_acc * 0.5f / epi_std) : 0.0f;
            d_ale = inv_B * d_scale_sq_acc * ((df - 2.0f) / df);
        }

        float d_raw_vm = 0.0f, d_raw_vv_std = 0.0f;
#if defined(__aarch64__)
        {
            const float32x4_t scale_v = vdupq_n_f32(d_ale * NPFP_LOG_VAR_RANGE);
            const float32x4_t one_v = vdupq_n_f32(1.0f);
            const float32x4_t s0 = vld1q_f32(sig_row);
            const float32x4_t s1 = vld1q_f32(sig_row + 4);
            const float32x4_t da0 = vmulq_f32(scale_v, vmulq_f32(vmulq_f32(vld1q_f32(NPFP_GH11_W), vld1q_f32(exp_row)), vmulq_f32(s0, vsubq_f32(one_v, s0))));
            const float32x4_t da1 = vmulq_f32(scale_v, vmulq_f32(vmulq_f32(vld1q_f32(NPFP_GH11_W + 4), vld1q_f32(exp_row + 4)), vmulq_f32(s1, vsubq_f32(one_v, s1))));
            const float32x4_t dz0 = vmulq_f32(da0, vld1q_f32(NPFP_GH11_Z));
            const float32x4_t dz1 = vfmaq_f32(dz0, da1, vld1q_f32(NPFP_GH11_Z + 4));
            d_raw_vm = vaddvq_f32(vaddq_f32(da0, da1));
            d_raw_vv_std = vaddvq_f32(dz1);
            for (int k = 8; k < 11; ++k) {
                float sig = sig_row[k];
                float d_arg = d_ale * NPFP_GH11_W[k] * exp_row[k] * NPFP_LOG_VAR_RANGE * sig * (1.0f - sig);
                d_raw_vm += d_arg;
                d_raw_vv_std += d_arg * NPFP_GH11_Z[k];
            }
        }
#else
        for (int k = 0; k < 11; ++k) {
            float sig = sig_row[k];
            float ex = exp_row[k];
            float d_arg = d_ale * NPFP_GH11_W[k] * ex * NPFP_LOG_VAR_RANGE * sig * (1.0f - sig);
            d_raw_vm += d_arg;
            d_raw_vv_std += d_arg * NPFP_GH11_Z[k];
        }
#endif
        t->d_out_m2[(size_t)b * 2u]      = d_mu;
        t->d_out_m2[(size_t)b * 2u + 1u] = d_raw_vm;
        t->d_out_v2[(size_t)b * 2u]      = (raw_epi > 0.0f) ? d_epi : 0.0f;
        t->d_out_v2[(size_t)b * 2u + 1u] = (cvv > 1.0e-24f) ? (d_raw_vv_std * 0.5f / std_v) : 0.0f;
    }

    const double data_loss = data_loss_sum / (double)B;
    if (!isfinite(data_loss)) {
        return -1;
    }

    /* 4. Backward through VoV head & Summary skip */
    if (e->use_summary_skip && vx != NULL) {
        const int32_t vd = e->vov_dim;
        vec_sqf(t->in_sq, vx, (size_t)B * (size_t)vd);
        for (int32_t b = 0; b < B; ++b) {
            t->vov_m[b] = t->d_out_m2[(size_t)b * 2u + 1u];
            t->vov_v[b] = t->d_out_v2[(size_t)b * 2u + 1u];
        }
        layer_backward(B, &t->vov_head, vx, t->in_sq, NULL, t->vov_m, t->vov_v, NULL, NULL, t->d_w_var_tmp, t->d_w_m2_tmp);
    }
    if (e->use_summary_skip && sum_x != NULL) {
        const int32_t sd = e->summary_dim;
        vec_sqf(t->in_sq, sum_x, (size_t)B * (size_t)sd);
        layer_backward(B, &t->summary_skip, sum_x, t->in_sq, NULL, t->d_out_m2, t->d_out_v2, NULL, NULL, t->d_w_var_tmp, t->d_w_m2_tmp);
    }

    /* 5. Backward through BNN layers (last_idx down to 0) */
    float *cur_dm = t->d_out_m2;
    float *cur_dv = t->d_out_v2;
    float *dm_bufs[2] = {t->d_act_m_a, t->d_act_m_b};
    float *dv_bufs[2] = {t->d_act_v_a, t->d_act_v_b};
    int dbuf_idx = 0;

    for (int32_t l = last_idx; l >= 0; --l) {
        npfp_train_layer_t *L = &t->layers[l];
        const int32_t inf = L->in_features;
        const float *x = (l == 0) ? flat_b : t->h_mean[l - 1];
        const float *pv = (l == 0) ? NULL : t->h_var[l - 1];
        vec_sqf(t->in_sq, x, (size_t)B * (size_t)inf);

        float *next_dm = (l == 0) ? NULL : dm_bufs[dbuf_idx];
        float *next_dv = (l == 0) ? NULL : dv_bufs[dbuf_idx];

        if (l == last_idx && has_offdiag) {
            matmul_nn(B, M_utri, 2, cur_dv, t->w_out_utri, t->biv_dcov_h);
            matmul_tn(2, M_utri, B, cur_dv, 2, t->cov_h_utri, M_utri, 0.0f, t->d_w_out_utri, M_utri);
            const int32_t pw = e->pen_width;
            for (int32_t p = 0; p < M_utri; ++p) {
                const int32_t i = e->utri_i[p];
                const int32_t j = e->utri_j[p];
                const float g0 = 2.0f * t->d_w_out_utri[p];
                const float g1 = 2.0f * t->d_w_out_utri[M_utri + p];
                L->w.grad_mu[i]      += g0 * L->w.mu[j];
                L->w.grad_mu[j]      += g0 * L->w.mu[i];
                L->w.grad_mu[pw + i] += g1 * L->w.mu[pw + j];
                L->w.grad_mu[pw + j] += g1 * L->w.mu[pw + i];
            }
        }

        layer_backward(
            B, L, x, t->in_sq, pv,
            cur_dm, cur_dv,
            next_dm, next_dv,
            t->d_w_var_tmp, t->d_w_m2_tmp
        );

        if (l == pen_idx && has_offdiag && next_dv != NULL) {
            const int32_t pen_in = t->layers[l].in_features;
            matmul_nn_beta(B, pen_in, M_utri, t->biv_dcz, M_utri, t->p_utri, pen_in, 1.0f, next_dv, pen_in);
        }

        if (l == 0) break;

        /* Backward through activation of layer (l - 1): outputs are (next_dm, next_dv) wrt h_{l-1} */
        const int32_t prev_l = l - 1;
        const int32_t pw = t->layers[prev_l].out_features;
        float *dz_m = t->npn_dz_m[prev_l];
        float *dz_v = t->npn_dz_v[prev_l];

        const int32_t nw_act_b = npfp_num_workers(B * pw, 16384, NPFP_MAX_WORKERS);
        if (nw_act_b <= 1) {
            trainer_npn_1d_backward_worker(t, prev_l, 0, B, pw, next_dm, next_dv);
        } else {
#if defined(__APPLE__)
            dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
            dispatch_apply((size_t)nw_act_b, q, ^(size_t w) {
                int32_t b0 = (int32_t)((w * (size_t)B) / (size_t)nw_act_b);
                int32_t b1 = (int32_t)(((w + 1u) * (size_t)B) / (size_t)nw_act_b);
                if (b1 > b0) {
                    trainer_npn_1d_backward_worker(t, prev_l, b0, b1, pw, next_dm, next_dv);
                }
            });
#endif
        }

        /* If prev_l == pen_idx && has_offdiag: backward through bivariate upper-tri covariance! */
        if (prev_l == pen_idx && has_offdiag) {
            const int32_t nw_biv_b = npfp_num_workers(B * M_utri, 16384, NPFP_MAX_WORKERS);
            if (nw_biv_b <= 1) {
                trainer_biv_backward_worker(t, prev_l, 0, B);
            } else {
#if defined(__APPLE__)
                dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
                dispatch_apply((size_t)nw_biv_b, q, ^(size_t w) {
                    int32_t b0 = (int32_t)((w * (size_t)B) / (size_t)nw_biv_b);
                    int32_t b1 = (int32_t)(((w + 1u) * (size_t)B) / (size_t)nw_biv_b);
                    if (b1 > b0) {
                        trainer_biv_backward_worker(t, prev_l, b0, b1);
                    }
                });
#endif
            }

            /* Propagate biv_dcz back through cov_z_utri = prev_var @ P_utri^T */
            npfp_train_layer_t *pen = &t->layers[prev_l];
            const int32_t pen_in = pen->in_features;
            const float *pen_pv = (prev_l == 0) ? NULL : t->h_var[prev_l - 1];
            if (pen_pv != NULL) {
                matmul_tn(M_utri, pen_in, B, t->biv_dcz, M_utri, pen_pv, pen_in, 0.0f, t->d_p_utri, pen_in);
                const int32_t pw_pen = e->pen_width;
                if (pen_in <= 128) {
                    int32_t p = 0;
                    for (int32_t i = 0; i < pw_pen; ++i) {
                        const float *wi = pen->w.mu + (size_t)i * (size_t)pen_in;
                        float *gi = pen->w.grad_mu + (size_t)i * (size_t)pen_in;
                        float gi_loc[128] = {0};
                        for (int32_t j = i + 1; j < pw_pen; ++j, ++p) {
                            const float *dp = t->d_p_utri + (size_t)p * (size_t)pen_in;
                            const float *wj = pen->w.mu + (size_t)j * (size_t)pen_in;
                            float *gj = pen->w.grad_mu + (size_t)j * (size_t)pen_in;
                            int32_t k = 0;
#if defined(__aarch64__)
                            for (; k + 4 <= pen_in; k += 4) {
                                const float32x4_t dpv = vld1q_f32(dp + k);
                                vst1q_f32(gi_loc + k, vfmaq_f32(vld1q_f32(gi_loc + k), dpv, vld1q_f32(wj + k)));
                                vst1q_f32(gj + k, vfmaq_f32(vld1q_f32(gj + k), dpv, vld1q_f32(wi + k)));
                            }
#endif
                            for (; k < pen_in; ++k) {
                                gi_loc[k] += dp[k] * wj[k];
                                gj[k] += dp[k] * wi[k];
                            }
                        }
                        int32_t k = 0;
#if defined(__aarch64__)
                        for (; k + 4 <= pen_in; k += 4) {
                            vst1q_f32(gi + k, vaddq_f32(vld1q_f32(gi + k), vld1q_f32(gi_loc + k)));
                        }
#endif
                        for (; k < pen_in; ++k) {
                            gi[k] += gi_loc[k];
                        }
                    }
                } else {
                    for (int32_t p = 0; p < M_utri; ++p) {
                        const int32_t i = e->utri_i[p];
                        const int32_t j = e->utri_j[p];
                        const float *dp = t->d_p_utri + (size_t)p * (size_t)pen_in;
                        const float *wi = pen->w.mu + (size_t)i * (size_t)pen_in;
                        const float *wj = pen->w.mu + (size_t)j * (size_t)pen_in;
                        float *gi = pen->w.grad_mu + (size_t)i * (size_t)pen_in;
                        float *gj = pen->w.grad_mu + (size_t)j * (size_t)pen_in;
                        int32_t k = 0;
#if defined(__aarch64__)
                        for (; k + 4 <= pen_in; k += 4) {
                            const float32x4_t dpv = vld1q_f32(dp + k);
                            vst1q_f32(gi + k, vfmaq_f32(vld1q_f32(gi + k), dpv, vld1q_f32(wj + k)));
                            vst1q_f32(gj + k, vfmaq_f32(vld1q_f32(gj + k), dpv, vld1q_f32(wi + k)));
                        }
#endif
                        for (; k < pen_in; ++k) {
                            gi[k] += dp[k] * wj[k];
                            gj[k] += dp[k] * wi[k];
                        }
                    }
                }
            }
        }

        cur_dm = dz_m;
        cur_dv = dz_v;
        dbuf_idx ^= 1;
    }

    /* 6. Analytical KL loss & gradients */
    double kl_sum = 0.0;
    for (int l = 0; l < t->num_layers; ++l) {
        kl_sum += accumulate_kl_and_grads(&t->layers[l], kl_scale, t->tr_vf_a, t->tr_vf_b);
    }
    if (e->use_summary_skip) {
        kl_sum += accumulate_kl_and_grads(&t->summary_skip, kl_scale, t->tr_vf_a, t->tr_vf_b);
        kl_sum += accumulate_kl_and_grads(&t->vov_head, kl_scale, t->tr_vf_a, t->tr_vf_b);
    }

    const double total_loss = data_loss + (double)kl_scale * kl_sum;
    if (out_data_loss) *out_data_loss = data_loss;
    if (out_kl_loss) *out_kl_loss = kl_sum;
    if (out_total_loss) *out_total_loss = total_loss;
    if (!isfinite(total_loss)) return -1;

    /* 7. Optional global L2 grad clip + AdamW step */
    if (apply_step) {
        double norm_sq = 0.0;
        npfp_param_t *plist[2 * (NPFP_MAX_LAYERS + 2)];
        float mu_scales[2 * (NPFP_MAX_LAYERS + 2)];
        int np = 0;
        for (int l = 0; l < t->num_layers; ++l) {
            plist[np] = &t->layers[l].w;
            mu_scales[np++] = 1.0f;
            plist[np] = &t->layers[l].b;
            mu_scales[np++] = 1.0f;
        }
        if (e->use_summary_skip) {
            plist[np] = &t->summary_skip.w;
            mu_scales[np++] = skip_mu_lr_scale;
            plist[np] = &t->summary_skip.b;
            mu_scales[np++] = skip_mu_lr_scale;
            plist[np] = &t->vov_head.w;
            mu_scales[np++] = 1.0f;
            plist[np] = &t->vov_head.b;
            mu_scales[np++] = 1.0f;
        }
        for (int p = 0; p < np; ++p) {
            const npfp_param_t *pr = plist[p];
            int32_t i = 0;
#if defined(__aarch64__)
            float64x2_t ns0 = vdupq_n_f64(0.0);
            float64x2_t ns1 = vdupq_n_f64(0.0);
            for (; i + 4 <= pr->size; i += 4) {
                const float32x4_t gm = vld1q_f32(pr->grad_mu + i);
                const float32x4_t gr = vld1q_f32(pr->grad_rho + i);
                const float64x2_t gm0 = vcvt_f64_f32(vget_low_f32(gm));
                const float64x2_t gm1 = vcvt_high_f64_f32(gm);
                const float64x2_t gr0 = vcvt_f64_f32(vget_low_f32(gr));
                const float64x2_t gr1 = vcvt_high_f64_f32(gr);
                ns0 = vfmaq_f64(vfmaq_f64(ns0, gm0, gm0), gr0, gr0);
                ns1 = vfmaq_f64(vfmaq_f64(ns1, gm1, gm1), gr1, gr1);
            }
            norm_sq += vaddvq_f64(vaddq_f64(ns0, ns1));
#endif
            for (; i < pr->size; ++i) {
                double gm = (double)pr->grad_mu[i];
                double gr = (double)pr->grad_rho[i];
                norm_sq += gm * gm + gr * gr;
            }
        }
        float clip_scale = 1.0f;
        if (grad_clip > 0.0f) {
            double norm = sqrt(norm_sq);
            if (norm > (double)grad_clip) {
                clip_scale = (float)((double)grad_clip / (norm + 1.0e-6));
            }
        }
        t->adam_step += 1;
        const float beta1 = 0.9f;
        const float beta2 = 0.999f;
        const float one_m_b1 = 1.0f - beta1;
        const float one_m_b2 = 1.0f - beta2;
        const float eps = 1.0e-8f;
        const float bc1 = 1.0f - powf(beta1, (float)t->adam_step);
        const float bc2 = 1.0f - powf(beta2, (float)t->adam_step);
        const float inv_sqrt_bc2 = 1.0f / sqrtf(bc2);
        const float step_size = lr / bc1;

        for (int p = 0; p < np; ++p) {
            npfp_param_t *pr = plist[p];
            const float step_mu = step_size * mu_scales[p];
            const float step_rho = step_size * rho_lr_scale;
            const int32_t sz = pr->size;
            int32_t i = 0;
#if defined(__aarch64__)
            const float32x4_t clip_v = vdupq_n_f32(clip_scale);
            const float32x4_t b1_v = vdupq_n_f32(beta1);
            const float32x4_t b2_v = vdupq_n_f32(beta2);
            const float32x4_t omb1_v = vdupq_n_f32(one_m_b1);
            const float32x4_t omb2_v = vdupq_n_f32(one_m_b2);
            const float32x4_t isbc2_v = vdupq_n_f32(inv_sqrt_bc2);
            const float32x4_t eps_v = vdupq_n_f32(eps);
            const float32x4_t smu_v = vdupq_n_f32(step_mu);
            const float32x4_t srho_v = vdupq_n_f32(step_rho);
            for (; i + 4 <= sz; i += 4) {
                const float32x4_t gm = vmulq_f32(vld1q_f32(pr->grad_mu + i), clip_v);
                const float32x4_t m1 = vfmaq_f32(vmulq_f32(b1_v, vld1q_f32(pr->m_mu + i)), omb1_v, gm);
                const float32x4_t v1 = vfmaq_f32(vmulq_f32(b2_v, vld1q_f32(pr->v_mu + i)), omb2_v, vmulq_f32(gm, gm));
                vst1q_f32(pr->m_mu + i, m1);
                vst1q_f32(pr->v_mu + i, v1);
                const float32x4_t d1 = vfmaq_f32(eps_v, vsqrtq_f32(v1), isbc2_v);
                vst1q_f32(pr->mu + i, vsubq_f32(vld1q_f32(pr->mu + i), vmulq_f32(smu_v, vdivq_f32(m1, d1))));

                const float32x4_t gr = vmulq_f32(vld1q_f32(pr->grad_rho + i), clip_v);
                const float32x4_t m2 = vfmaq_f32(vmulq_f32(b1_v, vld1q_f32(pr->m_rho + i)), omb1_v, gr);
                const float32x4_t v2 = vfmaq_f32(vmulq_f32(b2_v, vld1q_f32(pr->v_rho + i)), omb2_v, vmulq_f32(gr, gr));
                vst1q_f32(pr->m_rho + i, m2);
                vst1q_f32(pr->v_rho + i, v2);
                const float32x4_t d2 = vfmaq_f32(eps_v, vsqrtq_f32(v2), isbc2_v);
                vst1q_f32(pr->rho + i, vsubq_f32(vld1q_f32(pr->rho + i), vmulq_f32(srho_v, vdivq_f32(m2, d2))));
            }
#endif
            for (; i < sz; ++i) {
                float gm = pr->grad_mu[i] * clip_scale;
                float m1 = beta1 * pr->m_mu[i] + one_m_b1 * gm;
                float v1 = beta2 * pr->v_mu[i] + one_m_b2 * gm * gm;
                pr->m_mu[i] = m1;
                pr->v_mu[i] = v1;
                pr->mu[i] -= step_mu * m1 / (sqrtf(v1) * inv_sqrt_bc2 + eps);

                float gr = pr->grad_rho[i] * clip_scale;
                float m2 = beta1 * pr->m_rho[i] + one_m_b1 * gr;
                float v2 = beta2 * pr->v_rho[i] + one_m_b2 * gr * gr;
                pr->m_rho[i] = m2;
                pr->v_rho[i] = v2;
                pr->rho[i] -= step_rho * m2 / (sqrtf(v2) * inv_sqrt_bc2 + eps);
            }
        }
    }
    return 0;
}

/* Fused epoch loop: gathers mini-batches by perm directly into pre-allocated L2-resident
 * buffers (zero per-epoch full-dataset copy) and runs npfp_train_step over _train_ranges.
 */
int npfp_trainer_train_epoch(
    npfp_trainer_t *t,
    int32_t N,
    int32_t batch_size,
    const int32_t *perm, /* may be NULL for sequential */
    const float *flat_b,
    const float *sum_x,
    const float *vx,
    const float *targets,
    int32_t loss_mode,
    float student_t_df,
    float kl_scale,
    float lr,
    float skip_mu_lr_scale,
    float rho_lr_scale,
    float grad_clip,
    double *out_total_loss,
    double *out_data_loss,
    double *out_kl_loss
) {
    if (t == NULL || N <= 0 || batch_size <= 0 || flat_b == NULL || targets == NULL) {
        return -1;
    }
    const npfp_engine_t *e = t->eng;
    const int32_t in_w = e->in_width;
    const int32_t sd = e->summary_dim;
    const int32_t vd = e->vov_dim;
    const int has_sx = (e->use_summary_skip && sum_x != NULL);
    const int has_vx = (e->use_summary_skip && vx != NULL);

    double data_acc = 0.0, kl_acc = 0.0, tot_acc = 0.0;
    const int32_t min_tail = batch_size / 2;
    int32_t max_needed = (N < batch_size) ? N : batch_size;
    if (N > batch_size && batch_size > 1) {
        const int32_t rem = N % batch_size;
        if (rem > 0 && rem < min_tail) {
            max_needed = batch_size + rem;
        }
    }
    if (max_needed > t->max_batch && alloc_trainer_act_arena(t, max_needed) != 0) {
        return -1;
    }
    int32_t start = 0;

    while (start < N) {
        int32_t end = (start + batch_size <= N) ? (start + batch_size) : N;
        if (N > batch_size && batch_size > 1 && 0 < (N - end) && (N - end) < min_tail) {
            end = N;
        }
        const int32_t B = end - start;
        if (B > t->max_batch) {
            return -1;
        }

        const float *b_fb = NULL;
        const float *b_sx = NULL;
        const float *b_vx = NULL;
        const float *b_tgt = NULL;

        if (perm != NULL) {
            const int32_t nw_g = npfp_num_workers(B, 32, 4);
            if (nw_g <= 1) {
                for (int32_t r = 0; r < B; ++r) {
                    if (r + 4 < B) {
                        const size_t p_idx = (size_t)perm[start + r + 4];
                        __builtin_prefetch(flat_b + p_idx * (size_t)in_w, 0, 0);
                        if (has_sx) __builtin_prefetch(sum_x + p_idx * (size_t)sd, 0, 0);
                        if (has_vx) __builtin_prefetch(vx + p_idx * (size_t)vd, 0, 0);
                    }
                    const size_t src_idx = (size_t)perm[start + r];
                    memcpy(t->ep_fb + (size_t)r * (size_t)in_w, flat_b + src_idx * (size_t)in_w, (size_t)in_w * sizeof(float));
                    if (has_sx) memcpy(t->ep_sx + (size_t)r * (size_t)sd, sum_x + src_idx * (size_t)sd, (size_t)sd * sizeof(float));
                    if (has_vx) memcpy(t->ep_vx + (size_t)r * (size_t)vd, vx + src_idx * (size_t)vd, (size_t)vd * sizeof(float));
                    t->ep_tgt[r] = targets[src_idx];
                }
            } else {
#if defined(__APPLE__)
                dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
                dispatch_apply((size_t)nw_g, q, ^(size_t w) {
                    const int32_t r0 = (int32_t)((w * (size_t)B) / (size_t)nw_g);
                    const int32_t r1 = (int32_t)(((w + 1u) * (size_t)B) / (size_t)nw_g);
                    for (int32_t r = r0; r < r1; ++r) {
                        if (r + 4 < r1) {
                            const size_t p_idx = (size_t)perm[start + r + 4];
                            __builtin_prefetch(flat_b + p_idx * (size_t)in_w, 0, 0);
                            if (has_sx) __builtin_prefetch(sum_x + p_idx * (size_t)sd, 0, 0);
                            if (has_vx) __builtin_prefetch(vx + p_idx * (size_t)vd, 0, 0);
                        }
                        const size_t src_idx = (size_t)perm[start + r];
                        memcpy(t->ep_fb + (size_t)r * (size_t)in_w, flat_b + src_idx * (size_t)in_w, (size_t)in_w * sizeof(float));
                        if (has_sx) memcpy(t->ep_sx + (size_t)r * (size_t)sd, sum_x + src_idx * (size_t)sd, (size_t)sd * sizeof(float));
                        if (has_vx) memcpy(t->ep_vx + (size_t)r * (size_t)vd, vx + src_idx * (size_t)vd, (size_t)vd * sizeof(float));
                        t->ep_tgt[r] = targets[src_idx];
                    }
                });
#endif
            }
            b_fb = t->ep_fb;
            b_sx = has_sx ? t->ep_sx : NULL;
            b_vx = has_vx ? t->ep_vx : NULL;
            b_tgt = t->ep_tgt;
        } else {
            b_fb = flat_b + (size_t)start * (size_t)in_w;
            b_sx = has_sx ? (sum_x + (size_t)start * (size_t)sd) : NULL;
            b_vx = has_vx ? (vx + (size_t)start * (size_t)vd) : NULL;
            b_tgt = targets + start;
        }

        double b_tot = 0.0, b_dat = 0.0, b_kl = 0.0;
        int rc = npfp_train_step(
            t, B, b_fb, b_sx, b_vx, b_tgt,
            loss_mode, student_t_df, kl_scale, lr,
            skip_mu_lr_scale, rho_lr_scale, grad_clip, 1,
            &b_tot, &b_dat, &b_kl
        );
        if (rc != 0) {
            return rc;
        }
        const double w = (double)B / (double)N;
        data_acc += w * b_dat;
        kl_acc += w * b_kl;
        tot_acc += w * b_tot;
        start = end;
    }

    if (out_total_loss) *out_total_loss = tot_acc;
    if (out_data_loss) *out_data_loss = data_acc;
    if (out_kl_loss) *out_kl_loss = kl_acc;
    return 0;
}

/* Empirical Bayes prior update in C (matches BayesianLinear.eb_update). */
void npfp_trainer_eb_update(npfp_trainer_t *t, float beta) {
    if (t == NULL) return;
    const float half_beta = 0.5f * fmaxf(beta, 0.0f);
    npfp_train_layer_t *llist[NPFP_MAX_LAYERS + 2];
    int nl = 0;
    for (int l = 0; l < t->num_layers; ++l) llist[nl++] = &t->layers[l];
    if (t->eng->use_summary_skip) {
        llist[nl++] = &t->summary_skip;
        llist[nl++] = &t->vov_head;
    }
    for (int l = 0; l < nl; ++l) {
        npfp_train_layer_t *L = llist[l];
        double sm_sum = 0.0;
        for (int32_t i = 0; i < L->w.size; ++i) {
            double mu = (double)L->w.mu[i];
            double std = (double)t->eng->std_floor + (double)fast_softplusf(L->w.rho[i]);
            sm_sum += mu * mu + std * std;
        }
        double count = (double)L->w.size;
        double lambda_hat = ((double)L->eb_b0 + (double)half_beta * sm_sum)
            / ((double)L->eb_a0 + (double)half_beta * count + 1.0);
        if (lambda_hat < (double)L->eb_lambda_min) lambda_hat = (double)L->eb_lambda_min;
        double lambda_old = (double)L->prior_std * (double)L->prior_std;
        double lambda_new = (1.0 - (double)L->eb_alpha) * lambda_old + (double)L->eb_alpha * lambda_hat;
        if (lambda_new < (double)L->eb_lambda_min) lambda_new = (double)L->eb_lambda_min;
        float new_std = (float)sqrt(lambda_new);
        L->prior_std = new_std;
        L->inv_prior_var = (float)(1.0 / lambda_new);
        L->log_prior_var = (float)log(lambda_new);
    }
}

float npfp_trainer_get_prior_std(const npfp_trainer_t *t, int32_t layer_idx) {
    if (t == NULL) return 0.0f;
    if (layer_idx >= 0 && layer_idx < t->num_layers) {
        return t->layers[layer_idx].prior_std;
    }
    if (layer_idx == -1 && t->eng->use_summary_skip) {
        return t->summary_skip.prior_std;
    }
    if (layer_idx == -2 && t->eng->use_summary_skip) {
        return t->vov_head.prior_std;
    }
    return 0.0f;
}
