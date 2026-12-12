from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

_NATIVE_PFP_C = Path(__file__).resolve().parents[1] / "bayesian_neural" / "core" / "_native_pfp.c"

_ASAN_COMPILE_FLAGS = [
    "-std=c11",
    "-O1",
    "-g",
    "-fsanitize=address,undefined",
    "-fno-omit-frame-pointer",
    "-fno-sanitize-recover=all",
    "-Wall",
    "-Wextra",
]

_C_DRIVER_SOURCE = r"""
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct npfp_engine npfp_engine_t;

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
);
void npfp_engine_destroy(npfp_engine_t *e);
void npfp_engine_set_layer_weights(
    npfp_engine_t *e,
    int32_t layer_idx,
    const float *w_mu,
    const float *w_rho,
    const float *b_mu,
    const float *b_rho
);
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
);
void npfp_engine_finalize_weights(npfp_engine_t *e);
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
);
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
);
int npfp_precompute_inputs(
    npfp_engine_t *e,
    int32_t N,
    const float *window_inputs,
    const float *static_inputs,
    float *out_flat_bounded,
    float *out_summary_x,
    float *out_vov_x
);

#define ASSERT_TRUE(cond, msg)                                                 \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));  \
            return 1;                                                          \
        }                                                                      \
    } while (0)

typedef struct {
    const char *name;
    int32_t window_size;
    int32_t num_features;
    int32_t num_static;
    int32_t num_rv_static;
    int32_t hidden_widths[14];
    int32_t num_hidden;
    int32_t use_summary_skip;
    float std_floor;
    float variance_floor;
    float stein_alpha;
    float input_leak;
    int32_t initial_batch_cap;
} test_config_t;

/* Wrapper around npfp_engine_create so signature additions stay localized. */
static npfp_engine_t *create_engine_from_config(const test_config_t *cfg) {
    int32_t widths[17];
    int32_t num_layers = cfg->num_hidden + 1;
    if (num_layers < 2 || num_layers > 16) {
        return NULL;
    }
    widths[0] = cfg->window_size * cfg->num_features + cfg->num_static;
    for (int32_t i = 0; i < cfg->num_hidden; ++i) {
        widths[i + 1] = cfg->hidden_widths[i];
    }
    widths[num_layers] = 2;
    return npfp_engine_create(
        cfg->window_size,
        cfg->num_features,
        cfg->num_static,
        cfg->num_rv_static,
        num_layers,
        widths,
        cfg->use_summary_skip,
        cfg->std_floor,
        cfg->variance_floor,
        cfg->stein_alpha,
        cfg->input_leak,
        cfg->initial_batch_cap
    );
}

static float det_val(uint32_t seed, size_t idx, float scale) {
    uint32_t x = seed ^ (uint32_t)(idx * 2654435761u + 17u);
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    float u = (float)(x & 0xFFFFu) / 32768.0f - 1.0f;
    return u * scale;
}

static int populate_engine_weights(npfp_engine_t *e, const test_config_t *cfg) {
    int32_t widths[17];
    int32_t num_layers = cfg->num_hidden + 1;
    widths[0] = cfg->window_size * cfg->num_features + cfg->num_static;
    for (int32_t i = 0; i < cfg->num_hidden; ++i) {
        widths[i + 1] = cfg->hidden_widths[i];
    }
    widths[num_layers] = 2;

    for (int32_t l = 0; l < num_layers; ++l) {
        int32_t inf = widths[l];
        int32_t outf = widths[l + 1];
        size_t nw = (size_t)outf * (size_t)inf;
        size_t nb = (size_t)outf;

        float *w_mu = (float *)malloc(nw * sizeof(float));
        float *w_rho = (float *)malloc(nw * sizeof(float));
        float *b_mu = (float *)malloc(nb * sizeof(float));
        float *b_rho = (float *)malloc(nb * sizeof(float));
        ASSERT_TRUE(w_mu && w_rho && b_mu && b_rho, "OOM allocating layer weights");

        float scale = 0.08f / sqrtf((float)inf);
        for (size_t i = 0; i < nw; ++i) {
            w_mu[i] = det_val((uint32_t)(100 + l), i, scale);
            w_rho[i] = -2.2f + det_val((uint32_t)(200 + l), i, 0.3f);
        }
        for (size_t i = 0; i < nb; ++i) {
            b_mu[i] = det_val((uint32_t)(300 + l), i, 0.02f);
            b_rho[i] = -2.5f + det_val((uint32_t)(400 + l), i, 0.2f);
        }

        npfp_engine_set_layer_weights(e, l, w_mu, w_rho, b_mu, b_rho);
        free(w_mu);
        free(w_rho);
        free(b_mu);
        free(b_rho);
    }

    if (cfg->use_summary_skip) {
        int32_t sd = 3 * cfg->num_features + 2 * cfg->num_static;
        int32_t vd = 2 * cfg->num_features + (cfg->num_rv_static > 0 ? 3 : 0);
        size_t sdz = (size_t)sd;
        size_t vdz = (size_t)vd;

        float *sum_mean = (float *)malloc(sdz * sizeof(float));
        float *sum_whiten = (float *)malloc(sdz * sdz * sizeof(float));
        float *skip_w_mu = (float *)malloc(2u * sdz * sizeof(float));
        float *skip_w_rho = (float *)malloc(2u * sdz * sizeof(float));
        float skip_b_mu[2] = {0.01f, -0.02f};
        float skip_b_rho[2] = {-2.5f, -2.4f};
        float *vov_w_mu = (float *)malloc(vdz * sizeof(float));
        float *vov_w_rho = (float *)malloc(vdz * sizeof(float));
        float vov_b_mu[1] = {0.015f};
        float vov_b_rho[1] = {-2.6f};

        ASSERT_TRUE(
            sum_mean && sum_whiten && skip_w_mu && skip_w_rho && vov_w_mu && vov_w_rho,
            "OOM allocating summary weights"
        );

        for (size_t i = 0; i < sdz; ++i) {
            sum_mean[i] = det_val(501u, i, 0.05f);
        }
        /* Strictly diagonally dominant symmetric matrix => valid SPD summary_whiten. */
        float off_diag = 0.002f / (float)sdz;
        for (size_t i = 0; i < sdz; ++i) {
            for (size_t j = 0; j < sdz; ++j) {
                sum_whiten[i * sdz + j] = (i == j)
                    ? (1.0f + 0.05f * (float)(i % 5u))
                    : off_diag;
            }
        }
        float skip_scale = 0.05f / sqrtf((float)sdz);
        for (size_t i = 0; i < 2u * sdz; ++i) {
            skip_w_mu[i] = det_val(502u, i, skip_scale);
            skip_w_rho[i] = -2.3f + det_val(503u, i, 0.2f);
        }
        float vov_scale = 0.05f / sqrtf((float)vdz);
        for (size_t i = 0; i < vdz; ++i) {
            vov_w_mu[i] = det_val(504u, i, vov_scale);
            vov_w_rho[i] = -2.3f + det_val(505u, i, 0.2f);
        }

        npfp_engine_set_summary_weights(
            e,
            sum_mean, sum_whiten,
            skip_w_mu, skip_w_rho, skip_b_mu, skip_b_rho,
            vov_w_mu, vov_w_rho, vov_b_mu, vov_b_rho
        );
        free(sum_mean);
        free(sum_whiten);
        free(skip_w_mu);
        free(skip_w_rho);
        free(vov_w_mu);
        free(vov_w_rho);
    }

    npfp_engine_finalize_weights(e);
    return 0;
}

static int verify_outputs(
    int32_t B,
    const float *mean,
    const float *ale,
    const float *epi,
    const float *tot
) {
    for (int32_t b = 0; b < B; ++b) {
        ASSERT_TRUE(isfinite(mean[b]), "out_mean is not finite");
        ASSERT_TRUE(isfinite(ale[b]), "out_aleatoric is not finite");
        ASSERT_TRUE(isfinite(epi[b]), "out_epistemic is not finite");
        ASSERT_TRUE(isfinite(tot[b]), "out_total is not finite");
        ASSERT_TRUE(ale[b] >= 0.0f, "out_aleatoric < 0");
        ASSERT_TRUE(epi[b] >= 0.0f, "out_epistemic < 0");
        ASSERT_TRUE(tot[b] >= ale[b], "out_total < out_aleatoric");
    }
    return 0;
}

static int run_forward_scenarios(npfp_engine_t *e, const test_config_t *cfg) {
    const int32_t batches[4] = {1, 7, 64, 300};
    const int32_t wd = cfg->window_size * cfg->num_features;
    const int32_t s_dim = cfg->num_static;

    for (int bi = 0; bi < 4; ++bi) {
        const int32_t B = batches[bi];
        const size_t n_win = (size_t)B * (size_t)wd;
        const size_t n_stat = (size_t)B * (size_t)(s_dim > 0 ? s_dim : 1);

        float *win = (float *)malloc(n_win * sizeof(float));
        float *win_var = (float *)malloc(n_win * sizeof(float));
        float *stat = (s_dim > 0) ? (float *)malloc(n_stat * sizeof(float)) : NULL;
        float *stat_var = (s_dim > 0) ? (float *)malloc(n_stat * sizeof(float)) : NULL;
        float *om = (float *)malloc((size_t)B * sizeof(float));
        float *oa = (float *)malloc((size_t)B * sizeof(float));
        float *oe = (float *)malloc((size_t)B * sizeof(float));
        float *ot = (float *)malloc((size_t)B * sizeof(float));
        ASSERT_TRUE(win && win_var && om && oa && oe && ot, "OOM allocating batch buffers");
        if (s_dim > 0) {
            ASSERT_TRUE(stat && stat_var, "OOM allocating static buffers");
        }

        /* 1. Deterministic mixed inputs */
        for (size_t i = 0; i < n_win; ++i) {
            win[i] = det_val(700u + (uint32_t)B, i, 3.0f);
            win_var[i] = 0.05f + fabsf(det_val(701u + (uint32_t)B, i, 0.25f));
        }
        if (s_dim > 0) {
            for (size_t i = 0; i < n_stat; ++i) {
                stat[i] = det_val(702u + (uint32_t)B, i, 2.5f);
                stat_var[i] = 0.04f + fabsf(det_val(703u + (uint32_t)B, i, 0.2f));
            }
        }
        ASSERT_TRUE(
            npfp_forward(e, B, win, stat, NULL, NULL, om, oa, oe, ot) == 0,
            "npfp_forward deterministic failed"
        );
        ASSERT_TRUE(verify_outputs(B, om, oa, oe, ot) == 0, "deterministic outputs invalid");

        /* 2. Uncertain inputs (both win_var and stat_var) */
        ASSERT_TRUE(
            npfp_forward(e, B, win, stat, win_var, stat_var, om, oa, oe, ot) == 0,
            "npfp_forward uncertain failed"
        );
        ASSERT_TRUE(verify_outputs(B, om, oa, oe, ot) == 0, "uncertain outputs invalid");

        /* 2b. Partial variance (only win_var or only stat_var) */
        ASSERT_TRUE(
            npfp_forward(e, B, win, stat, win_var, NULL, om, oa, oe, ot) == 0,
            "npfp_forward win_var-only failed"
        );
        ASSERT_TRUE(verify_outputs(B, om, oa, oe, ot) == 0, "win_var-only outputs invalid");

        if (s_dim > 0) {
            ASSERT_TRUE(
                npfp_forward(e, B, win, stat, NULL, stat_var, om, oa, oe, ot) == 0,
                "npfp_forward stat_var-only failed"
            );
            ASSERT_TRUE(verify_outputs(B, om, oa, oe, ot) == 0, "stat_var-only outputs invalid");
        }

        /* 3. Zero-initialized inputs */
        memset(win, 0, n_win * sizeof(float));
        memset(win_var, 0, n_win * sizeof(float));
        if (s_dim > 0) {
            memset(stat, 0, n_stat * sizeof(float));
            memset(stat_var, 0, n_stat * sizeof(float));
        }
        ASSERT_TRUE(
            npfp_forward(e, B, win, stat, NULL, NULL, om, oa, oe, ot) == 0,
            "npfp_forward zeros deterministic failed"
        );
        ASSERT_TRUE(verify_outputs(B, om, oa, oe, ot) == 0, "zeros deterministic invalid");
        ASSERT_TRUE(
            npfp_forward(e, B, win, stat, win_var, stat_var, om, oa, oe, ot) == 0,
            "npfp_forward zeros uncertain failed"
        );
        ASSERT_TRUE(verify_outputs(B, om, oa, oe, ot) == 0, "zeros uncertain invalid");

        /* 4. Extreme OOD inputs: 10.0f, -10.0f, 1e4f */
        const float ood_vals[3] = {10.0f, -10.0f, 1.0e4f};
        for (int oi = 0; oi < 3; ++oi) {
            float v = ood_vals[oi];
            for (size_t i = 0; i < n_win; ++i) {
                win[i] = (i % 2u == 0u) ? v : -v;
                win_var[i] = 1.0e2f;
            }
            if (s_dim > 0) {
                for (size_t i = 0; i < n_stat; ++i) {
                    stat[i] = (i % 2u == 0u) ? v : -v;
                    stat_var[i] = 1.0e2f;
                }
            }
            ASSERT_TRUE(
                npfp_forward(e, B, win, stat, NULL, NULL, om, oa, oe, ot) == 0,
                "npfp_forward OOD deterministic failed"
            );
            ASSERT_TRUE(verify_outputs(B, om, oa, oe, ot) == 0, "OOD deterministic invalid");
            ASSERT_TRUE(
                npfp_forward(e, B, win, stat, win_var, stat_var, om, oa, oe, ot) == 0,
                "npfp_forward OOD uncertain failed"
            );
            ASSERT_TRUE(verify_outputs(B, om, oa, oe, ot) == 0, "OOD uncertain invalid");
        }

        free(win);
        free(win_var);
        free(stat);
        free(stat_var);
        free(om);
        free(oa);
        free(oe);
        free(ot);
    }
    return 0;
}

static int run_precompute_parity(const test_config_t *cfg) {
    const int32_t batches[3] = {1, 128, 300};
    const int32_t wd = cfg->window_size * cfg->num_features;
    const int32_t s_dim = cfg->num_static;
    const int32_t in_w = wd + s_dim;
    const int32_t sd = cfg->use_summary_skip ? (3 * cfg->num_features + 2 * s_dim) : 0;
    const int32_t vd =
        cfg->use_summary_skip ? (2 * cfg->num_features + (cfg->num_rv_static > 0 ? 3 : 0)) : 0;

    for (int bi = 0; bi < 3; ++bi) {
        const int32_t B = batches[bi];
        /* Fresh engine per batch so precompute & forward_precomputed exercise arena growth too. */
        npfp_engine_t *e_pre = create_engine_from_config(cfg);
        npfp_engine_t *e_fwd = create_engine_from_config(cfg);
        ASSERT_TRUE(e_pre != NULL && e_fwd != NULL, "failed creating engines for parity");
        if (populate_engine_weights(e_pre, cfg) != 0) return 1;
        if (populate_engine_weights(e_fwd, cfg) != 0) return 1;

        size_t n_win = (size_t)B * (size_t)wd;
        size_t n_stat = (size_t)B * (size_t)(s_dim > 0 ? s_dim : 1);
        float *win = (float *)malloc(n_win * sizeof(float));
        float *stat = (s_dim > 0) ? (float *)malloc(n_stat * sizeof(float)) : NULL;
        float *fb = (float *)malloc((size_t)B * (size_t)in_w * sizeof(float));
        float *sx = (sd > 0) ? (float *)malloc((size_t)B * (size_t)sd * sizeof(float)) : NULL;
        float *vx = (vd > 0) ? (float *)malloc((size_t)B * (size_t)vd * sizeof(float)) : NULL;

        float *pm = (float *)malloc((size_t)B * sizeof(float));
        float *pa = (float *)malloc((size_t)B * sizeof(float));
        float *pe = (float *)malloc((size_t)B * sizeof(float));
        float *pt = (float *)malloc((size_t)B * sizeof(float));
        float *dm = (float *)malloc((size_t)B * sizeof(float));
        float *da = (float *)malloc((size_t)B * sizeof(float));
        float *de = (float *)malloc((size_t)B * sizeof(float));
        float *dt = (float *)malloc((size_t)B * sizeof(float));

        ASSERT_TRUE(win && fb && pm && pa && pe && pt && dm && da && de && dt, "OOM parity");
        if (s_dim > 0) ASSERT_TRUE(stat != NULL, "OOM parity stat");
        if (sd > 0) ASSERT_TRUE(sx != NULL, "OOM parity sx");
        if (vd > 0) ASSERT_TRUE(vx != NULL, "OOM parity vx");

        for (size_t i = 0; i < n_win; ++i) {
            win[i] = det_val(901u + (uint32_t)B, i, 5.0f);
        }
        if (s_dim > 0) {
            for (size_t i = 0; i < n_stat; ++i) {
                stat[i] = det_val(902u + (uint32_t)B, i, 4.0f);
            }
        }

        ASSERT_TRUE(
            npfp_precompute_inputs(e_pre, B, win, stat, fb, sx, vx) == 0,
            "npfp_precompute_inputs failed"
        );
        ASSERT_TRUE(
            npfp_forward_precomputed(e_pre, B, fb, sx, vx, pm, pa, pe, pt) == 0,
            "npfp_forward_precomputed failed"
        );
        ASSERT_TRUE(
            npfp_forward(e_fwd, B, win, stat, NULL, NULL, dm, da, de, dt) == 0,
            "npfp_forward parity reference failed"
        );
        ASSERT_TRUE(verify_outputs(B, pm, pa, pe, pt) == 0, "precomputed outputs invalid");

        for (int32_t b = 0; b < B; ++b) {
            ASSERT_TRUE(fabsf(pm[b] - dm[b]) < 1.0e-4f, "precomputed mean parity mismatch");
            ASSERT_TRUE(fabsf(pa[b] - da[b]) < 1.0e-4f, "precomputed aleatoric parity mismatch");
            ASSERT_TRUE(fabsf(pe[b] - de[b]) < 1.0e-4f, "precomputed epistemic parity mismatch");
            ASSERT_TRUE(fabsf(pt[b] - dt[b]) < 1.0e-4f, "precomputed total parity mismatch");
        }

        free(win);
        free(stat);
        free(fb);
        free(sx);
        free(vx);
        free(pm);
        free(pa);
        free(pe);
        free(pt);
        free(dm);
        free(da);
        free(de);
        free(dt);
        npfp_engine_destroy(e_pre);
        npfp_engine_destroy(e_fwd);
    }
    return 0;
}

static int run_negative_tests(void) {
    int32_t valid_widths[4] = {24, 8, 4, 2};
    ASSERT_TRUE(
        npfp_engine_create(0, 6, 0, 0, 3, valid_widths, 0, 1e-4f, 1e-6f, 0.1f, 0.0f, 4) == NULL,
        "create should reject W <= 0"
    );
    ASSERT_TRUE(
        npfp_engine_create(4, 0, 0, 0, 3, valid_widths, 0, 1e-4f, 1e-6f, 0.1f, 0.0f, 4) == NULL,
        "create should reject F <= 0"
    );
    ASSERT_TRUE(
        npfp_engine_create(4, 6, -1, 0, 3, valid_widths, 0, 1e-4f, 1e-6f, 0.1f, 0.0f, 4) == NULL,
        "create should reject S < 0"
    );
    ASSERT_TRUE(
        npfp_engine_create(4, 6, 4, -1, 3, valid_widths, 0, 1e-4f, 1e-6f, 0.1f, 0.0f, 4) == NULL,
        "create should reject num_rv_static < 0"
    );
    ASSERT_TRUE(
        npfp_engine_create(4, 6, 4, 5, 3, valid_widths, 0, 1e-4f, 1e-6f, 0.1f, 0.0f, 4) == NULL,
        "create should reject num_rv_static > num_static"
    );
    ASSERT_TRUE(
        npfp_engine_create(4, 6, 0, 0, 1, valid_widths, 0, 1e-4f, 1e-6f, 0.1f, 0.0f, 4) == NULL,
        "create should reject num_layers < 2"
    );
    ASSERT_TRUE(
        npfp_engine_create(4, 6, 0, 0, 17, valid_widths, 0, 1e-4f, 1e-6f, 0.1f, 0.0f, 4) == NULL,
        "create should reject num_layers > 16"
    );
    ASSERT_TRUE(
        npfp_engine_create(4, 6, 0, 0, 3, NULL, 0, 1e-4f, 1e-6f, 0.1f, 0.0f, 4) == NULL,
        "create should reject NULL layer_widths"
    );

    npfp_engine_destroy(NULL);
    npfp_engine_set_layer_weights(NULL, 0, NULL, NULL, NULL, NULL);
    npfp_engine_set_summary_weights(
        NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL
    );
    npfp_engine_finalize_weights(NULL);

    test_config_t cfg = {
        .name = "neg_static",
        .window_size = 4,
        .num_features = 6,
        .num_static = 3,
        .num_rv_static = 3,
        .hidden_widths = {8, 4},
        .num_hidden = 2,
        .use_summary_skip = 1,
        .std_floor = 1e-4f,
        .variance_floor = 1e-6f,
        .stein_alpha = 0.1f,
        .input_leak = 0.05f,
        .initial_batch_cap = 0,
    };
    npfp_engine_t *e = create_engine_from_config(&cfg);
    ASSERT_TRUE(e != NULL, "failed creating negative test engine");
    if (populate_engine_weights(e, &cfg) != 0) return 1;

    /* Out-of-bounds layer_idx must safely no-op. */
    npfp_engine_set_layer_weights(e, -1, NULL, NULL, NULL, NULL);
    npfp_engine_set_layer_weights(e, 3, NULL, NULL, NULL, NULL);

    float win[24] = {0};
    float stat[3] = {0};
    float fb[27] = {0};
    float sx[24] = {0};
    float vx[15] = {0};
    float om[1], oa[1], oe[1], ot[1];

    ASSERT_TRUE(npfp_forward(NULL, 1, win, stat, NULL, NULL, om, oa, oe, ot) != 0, "NULL engine");
    ASSERT_TRUE(npfp_forward(e, 0, win, stat, NULL, NULL, om, oa, oe, ot) != 0, "B == 0");
    ASSERT_TRUE(npfp_forward(e, -3, win, stat, NULL, NULL, om, oa, oe, ot) != 0, "B < 0");
    ASSERT_TRUE(npfp_forward(e, 1, NULL, stat, NULL, NULL, om, oa, oe, ot) != 0, "NULL win");
    ASSERT_TRUE(npfp_forward(e, 1, win, NULL, NULL, NULL, om, oa, oe, ot) != 0, "NULL stat");
    ASSERT_TRUE(npfp_forward(e, 1, win, stat, NULL, NULL, NULL, oa, oe, ot) != 0, "NULL om");
    ASSERT_TRUE(npfp_forward(e, 1, win, stat, NULL, NULL, om, NULL, oe, ot) != 0, "NULL oa");
    ASSERT_TRUE(npfp_forward(e, 1, win, stat, NULL, NULL, om, oa, NULL, ot) != 0, "NULL oe");
    ASSERT_TRUE(npfp_forward(e, 1, win, stat, NULL, NULL, om, oa, oe, NULL) != 0, "NULL ot");

    ASSERT_TRUE(npfp_forward_precomputed(NULL, 1, fb, sx, vx, om, oa, oe, ot) != 0, "pre NULL e");
    ASSERT_TRUE(npfp_forward_precomputed(e, 0, fb, sx, vx, om, oa, oe, ot) != 0, "pre B == 0");
    ASSERT_TRUE(npfp_forward_precomputed(e, -1, fb, sx, vx, om, oa, oe, ot) != 0, "pre B < 0");
    ASSERT_TRUE(npfp_forward_precomputed(e, 1, NULL, sx, vx, om, oa, oe, ot) != 0, "pre NULL fb");
    ASSERT_TRUE(npfp_forward_precomputed(e, 1, fb, sx, vx, NULL, oa, oe, ot) != 0, "pre NULL om");
    ASSERT_TRUE(npfp_forward_precomputed(e, 1, fb, sx, vx, om, NULL, oe, ot) != 0, "pre NULL oa");
    ASSERT_TRUE(npfp_forward_precomputed(e, 1, fb, sx, vx, om, oa, NULL, ot) != 0, "pre NULL oe");
    ASSERT_TRUE(npfp_forward_precomputed(e, 1, fb, sx, vx, om, oa, oe, NULL) != 0, "pre NULL ot");

    ASSERT_TRUE(npfp_precompute_inputs(NULL, 1, win, stat, fb, sx, vx) != 0, "prec NULL e");
    ASSERT_TRUE(npfp_precompute_inputs(e, 0, win, stat, fb, sx, vx) != 0, "prec N == 0");
    ASSERT_TRUE(npfp_precompute_inputs(e, -1, win, stat, fb, sx, vx) != 0, "prec N < 0");
    ASSERT_TRUE(npfp_precompute_inputs(e, 1, NULL, stat, fb, sx, vx) != 0, "prec NULL win");
    ASSERT_TRUE(npfp_precompute_inputs(e, 1, win, NULL, fb, sx, vx) != 0, "prec NULL stat");
    ASSERT_TRUE(npfp_precompute_inputs(e, 1, win, stat, NULL, sx, vx) != 0, "prec NULL fb");

    npfp_engine_destroy(e);
    return 0;
}

int main(void) {
    const test_config_t configs[8] = {
        {
            .name = "small_no_skip",
            .window_size = 4,
            .num_features = 6,
            .num_static = 0,
            .num_rv_static = 0,
            .hidden_widths = {8, 4},
            .num_hidden = 2,
            .use_summary_skip = 0,
            .std_floor = 1e-4f,
            .variance_floor = 1e-6f,
            .stein_alpha = 0.10f,
            .input_leak = 0.0f,
            .initial_batch_cap = 4,
        },
        {
            .name = "mid_skip_leak",
            .window_size = 61,
            .num_features = 6,
            .num_static = 7,
            .num_rv_static = 7,
            .hidden_widths = {64, 32},
            .num_hidden = 2,
            .use_summary_skip = 1,
            .std_floor = 1e-4f,
            .variance_floor = 1e-6f,
            .stein_alpha = 0.10f,
            .input_leak = 0.05f,
            .initial_batch_cap = 16,
        },
        {
            .name = "rv_subset_15m",
            .window_size = 61,
            .num_features = 6,
            .num_static = 41,
            .num_rv_static = 7,
            .hidden_widths = {64, 32},
            .num_hidden = 2,
            .use_summary_skip = 1,
            .std_floor = 1e-4f,
            .variance_floor = 1e-6f,
            .stein_alpha = 0.10f,
            .input_leak = 0.05f,
            .initial_batch_cap = 16,
        },
        {
            .name = "exog_only_no_rv",
            .window_size = 16,
            .num_features = 6,
            .num_static = 4,
            .num_rv_static = 0,
            .hidden_widths = {32, 16},
            .num_hidden = 2,
            .use_summary_skip = 1,
            .std_floor = 1e-4f,
            .variance_floor = 1e-6f,
            .stein_alpha = 0.10f,
            .input_leak = 0.05f,
            .initial_batch_cap = 8,
        },
        {
            .name = "large_skip",
            .window_size = 180,
            .num_features = 6,
            .num_static = 41,
            .num_rv_static = 7,
            .hidden_widths = {128, 64},
            .num_hidden = 2,
            .use_summary_skip = 1,
            .std_floor = 1e-4f,
            .variance_floor = 1e-6f,
            .stein_alpha = 0.10f,
            .input_leak = 0.0f,
            .initial_batch_cap = 32,
        },
        {
            .name = "wide_penultimate",
            .window_size = 16,
            .num_features = 6,
            .num_static = 4,
            .num_rv_static = 4,
            .hidden_widths = {64, 160},
            .num_hidden = 2,
            .use_summary_skip = 1,
            .std_floor = 1e-4f,
            .variance_floor = 1e-6f,
            .stein_alpha = 0.10f,
            .input_leak = 0.05f,
            .initial_batch_cap = 8,
        },
        {
            .name = "mid_features_le16",
            .window_size = 4,
            .num_features = 10,
            .num_static = 1,
            .num_rv_static = 1,
            .hidden_widths = {16, 8},
            .num_hidden = 2,
            .use_summary_skip = 1,
            .std_floor = 1e-4f,
            .variance_floor = 1e-6f,
            .stein_alpha = 0.10f,
            .input_leak = 0.0f,
            .initial_batch_cap = 4,
        },
        {
            .name = "wide_features_gt16",
            .window_size = 4,
            .num_features = 20,
            .num_static = 2,
            .num_rv_static = 2,
            .hidden_widths = {16, 8},
            .num_hidden = 2,
            .use_summary_skip = 1,
            .std_floor = 1e-4f,
            .variance_floor = 1e-6f,
            .stein_alpha = 0.10f,
            .input_leak = 0.05f,
            .initial_batch_cap = 4,
        },
    };

    for (size_t ci = 0; ci < sizeof(configs) / sizeof(configs[0]); ++ci) {
        const test_config_t *cfg = &configs[ci];
        npfp_engine_t *e = create_engine_from_config(cfg);
        ASSERT_TRUE(e != NULL, "npfp_engine_create failed");
        if (populate_engine_weights(e, cfg) != 0) {
            npfp_engine_destroy(e);
            return 1;
        }
        if (run_forward_scenarios(e, cfg) != 0) {
            npfp_engine_destroy(e);
            return 1;
        }
        npfp_engine_destroy(e);

        if (run_precompute_parity(cfg) != 0) {
            return 1;
        }
        printf("PASS: config=%s\n", cfg->name);
    }

    if (run_negative_tests() != 0) {
        return 1;
    }

    printf("PASS: all native PFP ASan+UBSan checks succeeded.\n");
    return 0;
}
"""


def _find_clang() -> str | None:
    clang = shutil.which("clang")
    if clang:
        return clang
    fallback = Path("/usr/bin/clang")
    if fallback.exists():
        return str(fallback)
    return None


def _build_compile_command(
    clang: str,
    sources: list[Path],
    output_bin: Path,
    *,
    platform: str | None = None,
) -> list[str]:
    target_platform = sys.platform if platform is None else platform
    cmd = [
        clang,
        *_ASAN_COMPILE_FLAGS,
        *[str(src) for src in sources],
        "-o",
        str(output_bin),
    ]
    if target_platform == "darwin":
        cmd.extend(["-framework", "Accelerate"])
    else:
        cmd.extend(["-lm", "-pthread"])
    return cmd


def _ensure_clang_supports_sanitizers(clang: str, tmp_path: Path) -> None:
    probe_c = tmp_path / "sanitizer_probe.c"
    probe_bin = tmp_path / "sanitizer_probe"
    probe_c.write_text("int main(void) { return 0; }\n", encoding="utf-8")
    cmd = _build_compile_command(clang, [probe_c], probe_bin)
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        pytest.skip(
            f"clang does not support -fsanitize=address,undefined on this host: {res.stderr.strip()}"
        )


def test_compile_command_platform_flags(tmp_path: Path) -> None:
    """Verify explicit darwin vs non-darwin linker flags without relying on host OS."""
    src = tmp_path / "driver.c"
    out = tmp_path / "driver"
    darwin_cmd = _build_compile_command("clang", [src], out, platform="darwin")
    linux_cmd = _build_compile_command("clang", [src], out, platform="linux")

    assert "-framework" in darwin_cmd
    assert "Accelerate" in darwin_cmd
    assert "-lm" not in darwin_cmd

    assert "-lm" in linux_cmd
    assert "-pthread" in linux_cmd
    assert "-framework" not in linux_cmd


def test_native_pfp_asan_ubsan_gate(tmp_path: Path) -> None:
    """Compile and run _native_pfp.c under ASan + UBSan across configs, batches, OOD, and errors."""
    assert _NATIVE_PFP_C.is_file(), f"Missing native C source: {_NATIVE_PFP_C}"

    clang = _find_clang()
    if clang is None:
        pytest.skip("clang not found in PATH or /usr/bin/clang")

    _ensure_clang_supports_sanitizers(clang, tmp_path)

    driver_c = tmp_path / "main.c"
    driver_bin = tmp_path / "test_native_pfp_asan"
    driver_c.write_text(_C_DRIVER_SOURCE, encoding="utf-8")

    compile_cmd = _build_compile_command(clang, [driver_c, _NATIVE_PFP_C], driver_bin)
    compile_res = subprocess.run(compile_cmd, capture_output=True, text=True, check=False)
    assert compile_res.returncode == 0, (
        f"ASan/UBSan compilation failed (exit {compile_res.returncode}):\n"
        f"CMD: {' '.join(compile_cmd)}\n"
        f"STDOUT:\n{compile_res.stdout}\n"
        f"STDERR:\n{compile_res.stderr}"
    )

    env = os.environ.copy()
    env["ASAN_OPTIONS"] = "detect_leaks=0:halt_on_error=1:abort_on_error=1"
    env["UBSAN_OPTIONS"] = "print_stacktrace=1:halt_on_error=1:abort_on_error=1"

    run_res = subprocess.run(
        [str(driver_bin)], env=env, capture_output=True, text=True, check=False
    )
    assert run_res.returncode == 0, (
        f"ASan/UBSan execution failed (exit {run_res.returncode}):\n"
        f"STDOUT:\n{run_res.stdout}\n"
        f"STDERR:\n{run_res.stderr}"
    )
    assert run_res.stderr.strip() == "", (
        f"Unexpected stderr from ASan/UBSan run:\n"
        f"STDOUT:\n{run_res.stdout}\n"
        f"STDERR:\n{run_res.stderr}"
    )
    assert "PASS:" in run_res.stdout
