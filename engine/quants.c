// Reference dequantization, following the block layouts and formulas of ggml (see THIRD_PARTY_NOTICES.md).
#include "quants.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "psw.h"
#include "quant_tables.h"

_Static_assert(sizeof(block_q8_0) == 34, "q8_0");
_Static_assert(sizeof(block_q5_K) == 176, "q5_K");
_Static_assert(sizeof(block_q6_K) == 210, "q6_K");
_Static_assert(sizeof(block_iq2_xs) == 74, "iq2_xs");
_Static_assert(sizeof(block_iq3_xxs) == 98, "iq3_xxs");
_Static_assert(sizeof(block_iq4_nl) == 18, "iq4_nl");
_Static_assert(sizeof(block_iq2_ks) == 70, "iq2_ks");
_Static_assert(sizeof(block_iq2_k) == 76, "iq2_k");

int type_block_elems(int type) {
    switch (type) {
        case PSW_F32: case PSW_F16: return 1;
        case PSW_Q8_0: case PSW_IQ4_NL: case PSW_Q4_0: return 32;
        default: return QK_K;
    }
}

size_t type_block_bytes(int type) {
    switch (type) {
        case PSW_F32: return 4;
        case PSW_F16: return 2;
        case PSW_Q8_0: return sizeof(block_q8_0);
        case PSW_Q5_K: return sizeof(block_q5_K);
        case PSW_Q6_K: return sizeof(block_q6_K);
        case PSW_IQ2_XS: return sizeof(block_iq2_xs);
        case PSW_IQ3_XXS: return sizeof(block_iq3_xxs);
        case PSW_IQ4_NL: case PSW_Q4_0: return sizeof(block_iq4_nl);
        case PSW_IQ2_KS: return sizeof(block_iq2_ks);
        case PSW_IQ2_K: return sizeof(block_iq2_k);
    }
    fprintf(stderr, "unsupported tensor type %d\n", type);
    abort();
}

size_t row_bytes(int type, int64_t n) {
    return (size_t)(n / type_block_elems(type)) * type_block_bytes(type) + (type == PSW_IQ2_KS ? IQ2_KS_ROW_META : 0);
}

const char *type_name(int type) {
    switch (type) {
        case PSW_F32: return "F32";
        case PSW_F16: return "F16";
        case PSW_Q8_0: return "Q8_0";
        case PSW_Q5_K: return "Q5_K";
        case PSW_Q6_K: return "Q6_K";
        case PSW_IQ2_XS: return "IQ2_XS";
        case PSW_IQ3_XXS: return "IQ3_XXS";
        case PSW_IQ4_NL: return "IQ4_NL";
        case PSW_Q4_0: return "Q4_0";
        case PSW_IQ2_KS: return "IQ2_KS";
        case PSW_IQ2_K: return "IQ2_K";
    }
    return "?";
}

static inline void get_scale_min_k4(int j, const uint8_t *q, uint8_t *d, uint8_t *m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4);
    }
}

static void dq_q8_0(const block_q8_0 *x, float *y, int64_t nb) {
    for (int64_t i = 0; i < nb; i++) {
        const float d = fp16_to_f32(x[i].d);
        for (int j = 0; j < QK8_0; j++) y[i * QK8_0 + j] = x[i].qs[j] * d;
    }
}

static void dq_q5_K(const block_q5_K *x, float *y, int64_t nb) {
    for (int64_t i = 0; i < nb; i++) {
        const uint8_t *ql = x[i].qs, *qh = x[i].qh;
        const float d = fp16_to_f32(x[i].d), min = fp16_to_f32(x[i].dmin);
        int is = 0;
        uint8_t sc, m, u1 = 1, u2 = 2;
        for (int j = 0; j < QK_K; j += 64) {
            get_scale_min_k4(is + 0, x[i].scales, &sc, &m);
            const float d1 = d * sc, m1 = min * m;
            get_scale_min_k4(is + 1, x[i].scales, &sc, &m);
            const float d2 = d * sc, m2 = min * m;
            for (int l = 0; l < 32; ++l) *y++ = d1 * ((ql[l] & 0xF) + (qh[l] & u1 ? 16 : 0)) - m1;
            for (int l = 0; l < 32; ++l) *y++ = d2 * ((ql[l] >> 4) + (qh[l] & u2 ? 16 : 0)) - m2;
            ql += 32;
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
    }
}

static void dq_q6_K(const block_q6_K *x, float *y, int64_t nb) {
    for (int64_t i = 0; i < nb; i++) {
        const float d = fp16_to_f32(x[i].d);
        const uint8_t *ql = x[i].ql, *qh = x[i].qh;
        const int8_t *sc = x[i].scales;
        for (int n = 0; n < QK_K; n += 128) {
            for (int l = 0; l < 32; ++l) {
                const int is = l / 16;
                const int8_t q1 = (int8_t)((ql[l + 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                const int8_t q2 = (int8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                const int8_t q3 = (int8_t)((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                const int8_t q4 = (int8_t)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                y[l + 0] = d * sc[is + 0] * q1;
                y[l + 32] = d * sc[is + 2] * q2;
                y[l + 64] = d * sc[is + 4] * q3;
                y[l + 96] = d * sc[is + 6] * q4;
            }
            y += 128;
            ql += 64;
            qh += 32;
            sc += 8;
        }
    }
}

static void dq_iq2_xs(const block_iq2_xs *x, float *y, int64_t nb) {
    for (int64_t i = 0; i < nb; i++) {
        const float d = fp16_to_f32(x[i].d);
        for (int ib32 = 0; ib32 < QK_K / 32; ++ib32) {
            float db[2];
            db[0] = d * (0.5f + (x[i].scales[ib32] & 0xf)) * 0.25f;
            db[1] = d * (0.5f + (x[i].scales[ib32] >> 4)) * 0.25f;
            for (int l = 0; l < 4; ++l) {
                const uint8_t *grid = (const uint8_t *)(iq2xs_grid + (x[i].qs[4 * ib32 + l] & 511));
                const uint8_t signs = ksigns_iq2xs[x[i].qs[4 * ib32 + l] >> 9];
                for (int j = 0; j < 8; ++j) y[j] = db[l / 2] * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
                y += 8;
            }
        }
    }
}

static void dq_iq3_xxs(const block_iq3_xxs *x, float *y, int64_t nb) {
    for (int64_t i = 0; i < nb; i++) {
        const float d = fp16_to_f32(x[i].d);
        const uint8_t *qs = x[i].qs;
        const uint8_t *scales_and_signs = qs + QK_K / 4;
        for (int ib32 = 0; ib32 < QK_K / 32; ++ib32) {
            uint32_t aux32;
            memcpy(&aux32, scales_and_signs + 4 * ib32, sizeof(uint32_t));
            const float db = d * (0.5f + (aux32 >> 28)) * 0.5f;
            for (int l = 0; l < 4; ++l) {
                const uint8_t signs = ksigns_iq2xs[(aux32 >> 7 * l) & 127];
                const uint8_t *grid1 = (const uint8_t *)(iq3xxs_grid + qs[2 * l + 0]);
                const uint8_t *grid2 = (const uint8_t *)(iq3xxs_grid + qs[2 * l + 1]);
                for (int j = 0; j < 4; ++j) {
                    y[j + 0] = db * grid1[j] * (signs & kmask_iq2xs[j + 0] ? -1.f : 1.f);
                    y[j + 4] = db * grid2[j] * (signs & kmask_iq2xs[j + 4] ? -1.f : 1.f);
                }
                y += 8;
            }
            qs += 8;
        }
    }
}

static void dq_iq4_nl(const block_iq4_nl *x, float *y, int64_t nb) {
    for (int64_t i = 0; i < nb; i++) {
        const float d = fp16_to_f32(x[i].d);
        for (int j = 0; j < QK4_NL / 2; ++j) {
            y[j + 0] = d * kvalues_iq4nl[x[i].qs[j] & 0xf];
            y[j + QK4_NL / 2] = d * kvalues_iq4nl[x[i].qs[j] >> 4];
        }
        y += QK4_NL;
    }
}

static void dq_q4_0(const block_q4_0 *x, float *y, int64_t nb) {
    for (int64_t i = 0; i < nb; i++) {
        const float d = fp16_to_f32(x[i].d);
        for (int j = 0; j < QK4_NL / 2; ++j) {
            y[j + 0] = d * ((x[i].qs[j] & 0xf) - 8);
            y[j + QK4_NL / 2] = d * ((x[i].qs[j] >> 4) - 8);
        }
        y += QK4_NL;
    }
}

// src is the whole row: its fp16 scale, then the blocks
static void dq_iq2_ks(const uint8_t *src, float *y, int64_t nb) {
    uint16_t dh;
    memcpy(&dh, src, 2);
    const float d = fp16_to_f32(dh);
    const block_iq2_ks *x = (const block_iq2_ks *)(src + IQ2_KS_ROW_META);
    for (int64_t i = 0; i < nb; i++) {
        const uint16_t extra = x[i].extra;
        for (int g = 0; g < 8; g++) {  // group g of 32 weights: bits 2 (g % 4) and up of bytes 32 (g / 4) + j
            const int ls = (((x[i].scales[g / 2] >> (4 * (g & 1))) & 0xf) | (((extra >> (8 + g)) & 1) << 4)) - 16;
            const int8_t *v = iq2nl_values + ((extra >> g) & 1) * 4;
            const uint8_t *qs = x[i].qs + 32 * (g / 4);
            for (int j = 0; j < 32; j++) y[32 * g + j] = d * ls * v[(qs[j] >> (2 * (g % 4))) & 3];
        }
        y += QK_K;
    }
}

static void dq_iq2_k(const block_iq2_k *x, float *y, int64_t nb) {
    for (int64_t i = 0; i < nb; i++) {
        const float d = fp16_to_f32(x[i].d);
        for (int s = 0; s < 16; s++) {  // 16 weights: bits 2 (s / 2 % 4) and up of bytes 32 (s / 8) + 16 (s % 2) + j
            const int ls = ((x[i].scales[s / 2] >> (4 * (s & 1))) & 0xf) - 8;
            const int8_t *v = iq2nl_values + ((x[i].extra >> s) & 1) * 4;
            const uint8_t *qs = x[i].qs + 32 * (s / 8) + 16 * (s & 1);
            for (int j = 0; j < 16; j++) y[16 * s + j] = d * ls * v[(qs[j] >> (2 * (s / 2 % 4))) & 3];
        }
        y += QK_K;
    }
}

void dequant_row(int type, const void *src, float *dst, int64_t n) {
    const int64_t nb = n / type_block_elems(type);
    assert(n % type_block_elems(type) == 0);
    switch (type) {
        case PSW_F32: memcpy(dst, src, n * sizeof(float)); return;
        case PSW_F16:
            for (int64_t i = 0; i < n; i++) dst[i] = fp16_to_f32(((const uint16_t *)src)[i]);
            return;
        case PSW_Q8_0: dq_q8_0(src, dst, nb); return;
        case PSW_Q5_K: dq_q5_K(src, dst, nb); return;
        case PSW_Q6_K: dq_q6_K(src, dst, nb); return;
        case PSW_IQ2_XS: dq_iq2_xs(src, dst, nb); return;
        case PSW_IQ3_XXS: dq_iq3_xxs(src, dst, nb); return;
        case PSW_IQ4_NL: dq_iq4_nl(src, dst, nb); return;
        case PSW_Q4_0: dq_q4_0(src, dst, nb); return;
        case PSW_IQ2_KS: dq_iq2_ks(src, dst, nb); return;
        case PSW_IQ2_K: dq_iq2_k(src, dst, nb); return;
    }
    fprintf(stderr, "dequant_row: unsupported type %d\n", type);
    abort();
}

float dot_row_ref(int type, const void *row, const float *x, int64_t n) {
    if (type == PSW_IQ2_KS) {  // the row scale sits at the start: dequantize the whole row
        float *full = (float *)malloc(n * sizeof(float));
        dequant_row(type, row, full, n);
        double acc = 0.0;
        for (int64_t i = 0; i < n; i += QK_K) {
            float s = 0.f;
            for (int j = 0; j < QK_K; j++) s += full[i + j] * x[i + j];
            acc += s;
        }
        free(full);
        return (float)acc;
    }
    float buf[QK_K];
    const int be = type_block_elems(type) == 1 ? QK_K : type_block_elems(type);
    const size_t bb = row_bytes(type, be);
    double acc = 0.0;
    for (int64_t i = 0; i < n; i += be) {
        dequant_row(type, (const uint8_t *)row + (i / be) * bb, buf, be);
        float s = 0.f;
        for (int j = 0; j < be; j++) s += buf[j] * x[i + j];
        acc += s;
    }
    return (float)acc;
}
