// NEON row kernels with int8 activations.
//
// Activations are quantized the way ggml does it, so results match llama.cpp closely:
//   Q8_0 and IQ4_NL weights take Q8_0 activations (blocks of 32, fp16 scale = amax / 127);
//   Q5_K, Q6_K, IQ2_XS and IQ3_XXS weights take Q8_K activations (blocks of 256, float scale, sums per 16).
// Each dot product accumulates integer partial sums with SDOT and applies the block scales in float.
#include "kernels.h"

#include <arm_neon.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "psw.h"
#include "quant_tables.h"
#include "quants.h"

typedef struct {
    float d;
    int8_t qs[QK_K];
    int16_t bsums[QK_K / 16];
} block_q8_K;  // 292 bytes

enum { ACT_Q8_0 = 0, ACT_Q8_K = 1 };

#define MAX_SLOTS 1024

// Quantized activations: one slot per distinct (input, activation form), holding the n input rows one after the other.
static struct {
    const float *x;
    int form, n;
    int64_t nc;
    size_t row_bytes, cap, dq_cap;
    uint8_t *buf;
    float *dq;  // Q8_0 rows with n > 1: the block scales as floats, [token / 4][block][token % 4]
} S[MAX_SLOTS];
static int n_slots;

static int8_t signs64[128][8];  // ksigns_iq2xs expanded to +1 / -1 bytes
static int tables_ready;

static void init_tables(void) {
    for (int s = 0; s < 128; s++)
        for (int j = 0; j < 8; j++) signs64[s][j] = (ksigns_iq2xs[s] & kmask_iq2xs[j]) ? -1 : 1;
    tables_ready = 1;
}

static int act_form(int type) {
    switch (type) {
        case PSW_Q8_0: case PSW_IQ4_NL: case PSW_Q4_0: return ACT_Q8_0;
        case PSW_Q5_K: case PSW_Q6_K: case PSW_IQ2_XS: case PSW_IQ3_XXS: return ACT_Q8_K;
    }
    return -1;
}

static inline int nearest_int(float fval) {
    // same trick as ggml: round to nearest, ties to even
    float val = fval + 12582912.f;
    int i;
    memcpy(&i, &val, sizeof(int));
    return (i & 0x007fffff) - 0x00400000;
}

static void quantize_q8_0(const float *x, block_q8_0 *y, int64_t n) {
    for (int64_t i = 0; i < n / QK8_0; i++) {
        float amax = 0.f;
        for (int j = 0; j < QK8_0; j++) amax = fmaxf(amax, fabsf(x[i * QK8_0 + j]));
        const float d = amax / 127.f;
        const float id = d ? 1.0f / d : 0.0f;
        __fp16 dh = (__fp16)d;
        memcpy(&y[i].d, &dh, 2);
        for (int j = 0; j < QK8_0; j++) y[i].qs[j] = (int8_t)roundf(x[i * QK8_0 + j] * id);
    }
}

static void quantize_q8_K(const float *x, block_q8_K *y, int64_t n) {
    for (int64_t i = 0; i < n / QK_K; i++, x += QK_K) {
        float max = 0, amax = 0;
        for (int j = 0; j < QK_K; ++j) {
            const float ax = fabsf(x[j]);
            if (ax > amax) amax = ax, max = x[j];
        }
        if (!amax) {
            memset(&y[i], 0, sizeof(y[i]));
            continue;
        }
        const float iscale = -127.f / max;
        for (int j = 0; j < QK_K; ++j) {
            const int v = nearest_int(iscale * x[j]);
            y[i].qs[j] = (int8_t)(v < 127 ? v : 127);
        }
        for (int j = 0; j < QK_K / 16; ++j) {
            int sum = 0;
            for (int ii = 0; ii < 16; ++ii) sum += y[i].qs[j * 16 + ii];
            y[i].bsums[j] = (int16_t)sum;
        }
        y[i].d = 1 / iscale;
    }
}

static size_t act_row_bytes(int form, int64_t nc) {
    return form == ACT_Q8_0 ? (size_t)(nc / QK8_0) * sizeof(block_q8_0) : (size_t)(nc / QK_K) * sizeof(block_q8_K);
}

// rows of x an item reads: n, or the largest index in rows + 1
static int item_rows(const mv_item *it) {
    const int nt = it->n > 1 ? it->n : 1;
    if (!it->rows) return nt;
    int r = 0;
    for (int t = 0; t < nt; t++) r = it->rows[t] + 1 > r ? it->rows[t] + 1 : r;
    return r;
}

void kernel_prepare(const mv_item *items, int n) {
    if (!tables_ready) init_tables();
    n_slots = 0;
    for (int i = 0; i < n; i++) {
        const int form = act_form(items[i].w->type);
        if (form < 0) continue;
        // one slot per input: as many rows as any item on it reads
        int nt = 0;
        for (int j = 0; j < n; j++)
            if (items[j].x == items[i].x && act_form(items[j].w->type) == form) {
                const int r = item_rows(&items[j]);
                nt = r > nt ? r : nt;
            }
        int found = 0;
        for (int s = 0; s < n_slots; s++) found |= S[s].x == items[i].x && S[s].form == form && S[s].n >= nt;
        if (found) continue;
        const int64_t nc = items[i].w->ncols;
        if (n_slots == MAX_SLOTS || nc % (form == ACT_Q8_K ? QK_K : QK8_0)) continue;
        const int64_t ldx = items[i].ldx ? items[i].ldx : nc;
        S[n_slots].x = items[i].x;
        S[n_slots].form = form;
        S[n_slots].n = nt;
        S[n_slots].nc = nc;
        S[n_slots].row_bytes = act_row_bytes(form, nc);
        const size_t need = S[n_slots].row_bytes * nt;
        if (S[n_slots].cap < need) {
            _aligned_free(S[n_slots].buf);
            S[n_slots].cap = need + need / 4;
            S[n_slots].buf = (uint8_t *)_aligned_malloc(S[n_slots].cap, 64);
            if (!S[n_slots].buf) {
                fprintf(stderr, "out of memory for activations\n");
                exit(1);
            }
        }
        for (int t = 0; t < nt; t++) {
            uint8_t *dst = S[n_slots].buf + (size_t)t * S[n_slots].row_bytes;
            if (form == ACT_Q8_0) quantize_q8_0(items[i].x + t * ldx, (block_q8_0 *)dst, nc);
            else quantize_q8_K(items[i].x + t * ldx, (block_q8_K *)dst, nc);
        }
        if (form == ACT_Q8_0 && nt > 1) {
            const int64_t nb = nc / QK8_0, ng = (nt + 3) / 4;
            const size_t dneed = (size_t)ng * nb * 4;
            if (S[n_slots].dq_cap < dneed) {
                _aligned_free(S[n_slots].dq);
                S[n_slots].dq_cap = dneed + dneed / 4;
                S[n_slots].dq = (float *)_aligned_malloc(S[n_slots].dq_cap * sizeof(float), 64);
                if (!S[n_slots].dq) {
                    fprintf(stderr, "out of memory for activations\n");
                    exit(1);
                }
            }
            for (int64_t g = 0; g < ng; g++)
                for (int64_t b = 0; b < nb; b++)
                    for (int j = 0; j < 4; j++) {
                        const int t = (int)(4 * g + j);
                        const block_q8_0 *a = (const block_q8_0 *)(S[n_slots].buf + (size_t)t * S[n_slots].row_bytes);
                        S[n_slots].dq[(g * nb + b) * 4 + j] = t < nt ? fp16_to_f32(a[b].d) : 0.f;
                    }
        }
        n_slots++;
    }
}

// ---------------------------------------------------------------------------------------------------------------
// dot products: one weight row against the quantized activations, n = number of elements

static float dot_q8_0(const block_q8_0 *w, const block_q8_0 *a, int64_t n) {
    float32x4_t acc = vdupq_n_f32(0);
    const int32x4_t z = vdupq_n_s32(0);
    for (int64_t i = 0; i < n / QK8_0; i++) {
        int32x4_t p = vdotq_s32(z, vld1q_s8(w[i].qs), vld1q_s8(a[i].qs));
        p = vdotq_s32(p, vld1q_s8(w[i].qs + 16), vld1q_s8(a[i].qs + 16));
        acc = vmlaq_n_f32(acc, vcvtq_f32_s32(p), fp16_to_f32(w[i].d) * fp16_to_f32(a[i].d));
    }
    return vaddvq_f32(acc);
}

static const int8_t kvalues_q4_0[16] = {-8, -7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7};

// IQ4_NL and Q4_0: 4-bit indices into a 16-entry table (a codebook, or q - 8)
static float dot_4bit(const block_iq4_nl *w, const block_q8_0 *a, int64_t n, const int8_t *table) {
    const int8x16_t values = vld1q_s8(table);
    const uint8x16_t m4 = vdupq_n_u8(0x0f);
    const int32x4_t z = vdupq_n_s32(0);
    float32x4_t acc = vdupq_n_f32(0);
    for (int64_t i = 0; i < n / QK4_NL; i++) {
        const uint8x16_t q = vld1q_u8(w[i].qs);
        const int8x16_t lo = vqtbl1q_s8(values, vandq_u8(q, m4));
        const int8x16_t hi = vqtbl1q_s8(values, vshrq_n_u8(q, 4));
        int32x4_t p = vdotq_s32(z, lo, vld1q_s8(a[i].qs));
        p = vdotq_s32(p, hi, vld1q_s8(a[i].qs + 16));
        acc = vmlaq_n_f32(acc, vcvtq_f32_s32(p), fp16_to_f32(w[i].d) * fp16_to_f32(a[i].d));
    }
    return vaddvq_f32(acc);
}

static float dot_q6_K(const block_q6_K *w, const block_q8_K *a, int64_t n) {
    float sum = 0.f;
    const uint8x16_t m4 = vdupq_n_u8(0x0f), m3 = vdupq_n_u8(0x03);
    const int32x4_t z = vdupq_n_s32(0);
    for (int64_t i = 0; i < n / QK_K; i++) {
        const uint8_t *ql = w[i].ql, *qh = w[i].qh;
        const int8_t *sc = w[i].scales, *q8 = a[i].qs;
        int32x4_t isum = z;
        for (int half = 0; half < 2; half++) {
            for (int k = 0; k < 2; k++) {  // l in [16k, 16k + 16)
                const uint8x16_t l0 = vld1q_u8(ql + 16 * k), l1 = vld1q_u8(ql + 32 + 16 * k);
                const uint8x16_t h = vld1q_u8(qh + 16 * k);
                const int8x16_t q1 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(l0, m4), vshlq_n_u8(vandq_u8(h, m3), 4)));
                const int8x16_t q2 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(l1, m4), vshlq_n_u8(vandq_u8(vshrq_n_u8(h, 2), m3), 4)));
                const int8x16_t q3 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(l0, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(h, 4), m3), 4)));
                const int8x16_t q4 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(l1, 4), vshlq_n_u8(vshrq_n_u8(h, 6), 4)));
                isum = vmlaq_n_s32(isum, vdotq_s32(z, q1, vld1q_s8(q8 + 16 * k)), sc[k + 0]);
                isum = vmlaq_n_s32(isum, vdotq_s32(z, q2, vld1q_s8(q8 + 32 + 16 * k)), sc[k + 2]);
                isum = vmlaq_n_s32(isum, vdotq_s32(z, q3, vld1q_s8(q8 + 64 + 16 * k)), sc[k + 4]);
                isum = vmlaq_n_s32(isum, vdotq_s32(z, q4, vld1q_s8(q8 + 96 + 16 * k)), sc[k + 6]);
            }
            ql += 64;
            qh += 32;
            sc += 8;
            q8 += 128;
        }
        // the quants are stored with an offset of 32
        int32_t off = 0;
        for (int j = 0; j < 16; j++) off += w[i].scales[j] * a[i].bsums[j];
        sum += fp16_to_f32(w[i].d) * a[i].d * (float)(vaddvq_s32(isum) - 32 * off);
    }
    return sum;
}

static inline void scale_min_k4(int j, const uint8_t *q, int *d, int *m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4);
    }
}

static float dot_q5_K(const block_q5_K *w, const block_q8_K *a, int64_t n) {
    float sum = 0.f;
    const uint8x16_t m4 = vdupq_n_u8(0x0f), one = vdupq_n_u8(1);
    const int32x4_t z = vdupq_n_s32(0);
    for (int64_t i = 0; i < n / QK_K; i++) {
        int sc[8], mn[8];
        for (int j = 0; j < 8; j++) scale_min_k4(j, w[i].scales, &sc[j], &mn[j]);
        const uint8x16_t h0 = vld1q_u8(w[i].qh), h1 = vld1q_u8(w[i].qh + 16);
        const uint8_t *ql = w[i].qs;
        const int8_t *q8 = a[i].qs;
        int32x4_t isum = z;
        for (int j = 0; j < 4; j++) {  // 64 elements: low nibbles (bit 2j of qh), then high nibbles (bit 2j+1)
            const uint8x16_t l0 = vld1q_u8(ql), l1 = vld1q_u8(ql + 16);
            const int8x16_t sh0 = vdupq_n_s8((int8_t)(-2 * j)), sh1 = vdupq_n_s8((int8_t)(-2 * j - 1));
            const uint8x16_t b00 = vandq_u8(vshlq_u8(h0, sh0), one), b01 = vandq_u8(vshlq_u8(h1, sh0), one);
            const uint8x16_t b10 = vandq_u8(vshlq_u8(h0, sh1), one), b11 = vandq_u8(vshlq_u8(h1, sh1), one);
            const int8x16_t qa0 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(l0, m4), vshlq_n_u8(b00, 4)));
            const int8x16_t qa1 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(l1, m4), vshlq_n_u8(b01, 4)));
            const int8x16_t qb0 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(l0, 4), vshlq_n_u8(b10, 4)));
            const int8x16_t qb1 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(l1, 4), vshlq_n_u8(b11, 4)));
            int32x4_t pa = vdotq_s32(vdotq_s32(z, qa0, vld1q_s8(q8)), qa1, vld1q_s8(q8 + 16));
            int32x4_t pb = vdotq_s32(vdotq_s32(z, qb0, vld1q_s8(q8 + 32)), qb1, vld1q_s8(q8 + 48));
            isum = vmlaq_n_s32(isum, pa, sc[2 * j]);
            isum = vmlaq_n_s32(isum, pb, sc[2 * j + 1]);
            ql += 32;
            q8 += 64;
        }
        int32_t msum = 0;
        for (int j = 0; j < 8; j++) msum += mn[j] * (a[i].bsums[2 * j] + a[i].bsums[2 * j + 1]);
        sum += a[i].d * (fp16_to_f32(w[i].d) * (float)vaddvq_s32(isum) - fp16_to_f32(w[i].dmin) * (float)msum);
    }
    return sum;
}

// IQ2_XS: each 16-bit code is a 9-bit index into a grid of 8 magnitudes and a 7-bit index into a table of 8 signs.
// Two codes (16 weights) are decoded with two gathered loads per table and one multiply.
static inline int8x16_t iq2xs_pair(uint64_t codes, int h) {
    const uint32_t c0 = (uint32_t)(codes >> (32 * h)) & 0xffff, c1 = (uint32_t)(codes >> (32 * h + 16)) & 0xffff;
    const int8x8_t g0 = vreinterpret_s8_u64(vld1_u64(&iq2xs_grid[c0 & 511]));
    const int8x8_t g1 = vreinterpret_s8_u64(vld1_u64(&iq2xs_grid[c1 & 511]));
    return vcombine_s8(vmul_s8(g0, vld1_s8(signs64[c0 >> 9])), vmul_s8(g1, vld1_s8(signs64[c1 >> 9])));
}

// one block of 256 weights: integer dot product with the scales applied, before the block scales d
static inline int32x4_t iq2xs_block(const block_iq2_xs *w, const int8_t *q8) {
    const int32x4_t z = vdupq_n_s32(0);
    const uint16_t *qs = w->qs;
    // the 16 scales of the block (one per 16 weights, as 2s+1), in weight order
    const uint8x8_t sc = vld1_u8(w->scales);
    const uint8x8x2_t sz = vzip_u8(vand_u8(sc, vdup_n_u8(0xf)), vshr_n_u8(sc, 4));
    const uint16x8_t s01 = vmovl_u8(vorr_u8(vshl_n_u8(sz.val[0], 1), vdup_n_u8(1)));
    const uint16x8_t s23 = vmovl_u8(vorr_u8(vshl_n_u8(sz.val[1], 1), vdup_n_u8(1)));
    const int32x4_t scale[4] = {vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(s01))),
                                vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(s01))),
                                vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(s23))),
                                vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(s23)))};
    int32x4_t isum = z;
    for (int j = 0; j < 4; j++) {  // 64 weights per step
        uint64_t c01, c23;
        memcpy(&c01, qs, 8);
        memcpy(&c23, qs + 4, 8);
        const int32x4_t p0 = vdotq_s32(z, iq2xs_pair(c01, 0), vld1q_s8(q8));
        const int32x4_t p1 = vdotq_s32(z, iq2xs_pair(c01, 1), vld1q_s8(q8 + 16));
        const int32x4_t p2 = vdotq_s32(z, iq2xs_pair(c23, 0), vld1q_s8(q8 + 32));
        const int32x4_t p3 = vdotq_s32(z, iq2xs_pair(c23, 1), vld1q_s8(q8 + 48));
        // one MLA per 64 weights: the four partial sums reduced pairwise, times their four scales
        isum = vmlaq_s32(isum, vpaddq_s32(vpaddq_s32(p0, p1), vpaddq_s32(p2, p3)), scale[j]);
        qs += 8;
        q8 += 64;
    }
    return isum;
}

static float dot_iq2_xs(const block_iq2_xs *w, const block_q8_K *a, int64_t n) {
    float32x4_t acc = vdupq_n_f32(0);
    for (int64_t i = 0; i < n / QK_K; i++)
        acc = vmlaq_n_f32(acc, vcvtq_f32_s32(iq2xs_block(&w[i], a[i].qs)), fp16_to_f32(w[i].d) * a[i].d);
    return 0.125f * vaddvq_f32(acc);
}

// two rows at once: they share the activation loads
static void dot_iq2_xs_x2(const block_iq2_xs *w0, const block_iq2_xs *w1, const block_q8_K *a, int64_t n, float *y) {
    float32x4_t acc0 = vdupq_n_f32(0), acc1 = vdupq_n_f32(0);
    for (int64_t i = 0; i < n / QK_K; i++) {
        acc0 = vmlaq_n_f32(acc0, vcvtq_f32_s32(iq2xs_block(&w0[i], a[i].qs)), fp16_to_f32(w0[i].d) * a[i].d);
        acc1 = vmlaq_n_f32(acc1, vcvtq_f32_s32(iq2xs_block(&w1[i], a[i].qs)), fp16_to_f32(w1[i].d) * a[i].d);
    }
    y[0] = 0.125f * vaddvq_f32(acc0);
    y[1] = 0.125f * vaddvq_f32(acc1);
}

static float dot_iq3_xxs(const block_iq3_xxs *w, const block_q8_K *a, int64_t n) {
    float sum = 0.f;
    const int32x4_t z = vdupq_n_s32(0);
    for (int64_t i = 0; i < n / QK_K; i++) {
        const uint8_t *qs = w[i].qs;
        const uint8_t *ss = w[i].qs + QK_K / 4;
        const int8_t *q8 = a[i].qs;
        int32x4_t isum = z;
        for (int ib32 = 0; ib32 < QK_K / 32; ib32++) {
            uint32_t aux;
            memcpy(&aux, ss + 4 * ib32, 4);
            int32x4_t p = z;
            for (int k = 0; k < 2; k++) {
                int8x8_t v[2];
                for (int h = 0; h < 2; h++) {
                    const int l = 2 * k + h;
                    const uint64_t g = (uint64_t)iq3xxs_grid[qs[2 * l]] | ((uint64_t)iq3xxs_grid[qs[2 * l + 1]] << 32);
                    v[h] = vmul_s8(vreinterpret_s8_u64(vcreate_u64(g)), vld1_s8(signs64[(aux >> (7 * l)) & 127]));
                }
                p = vdotq_s32(p, vcombine_s8(v[0], v[1]), vld1q_s8(q8 + 16 * k));
            }
            isum = vmlaq_n_s32(isum, p, 2 * (int)(aux >> 28) + 1);
            qs += 8;
            q8 += 32;
        }
        sum += fp16_to_f32(w[i].d) * a[i].d * 0.25f * (float)vaddvq_s32(isum);
    }
    return sum;
}

// ---------------------------------------------------------------------------------------------------------------
// multi-token kernels: one weight row against K token rows (K <= 4) of activations. The weights are decoded once
// per block and used for every token. Integer sums are the same as in the one-token kernels and the float parts are
// accumulated in the same order, so the results are identical.

#define AI static inline __attribute__((always_inline))
#define ACT_K(t) ((const block_q8_K *)acts[t])
#define ACT_0(t) ((const block_q8_0 *)(act + (t) * astride))

// Q8_0 activations: dq holds the activation scales of the (up to) 4 tokens as floats, [block][4], so one vector
// multiply gives dw * da for all of them.
#define MT_ACC(t)                                                                                        \
    if (K > t) {                                                                                         \
        const block_q8_0 *a = &ACT_0(t)[i];                                                              \
        const int32x4_t p = vdotq_s32(vdotq_s32(z, w0, vld1q_s8(a->qs)), w1, vld1q_s8(a->qs + 16));      \
        acc[t] = vmlaq_laneq_f32(acc[t], vcvtq_f32_s32(p), s, t);                                        \
    }

AI void q8_0_mt(const block_q8_0 *w, const uint8_t *act, size_t astride, int64_t n, float *y, int64_t ys, int K,
                const float *dq) {
    const int32x4_t z = vdupq_n_s32(0);
    float32x4_t acc[4];
    for (int t = 0; t < 4; t++) acc[t] = vdupq_n_f32(0);
    for (int64_t i = 0; i < n / QK8_0; i++) {
        const int8x16_t w0 = vld1q_s8(w[i].qs), w1 = vld1q_s8(w[i].qs + 16);
        const float32x4_t s = vmulq_n_f32(vld1q_f32(dq + 4 * i), fp16_to_f32(w[i].d));
        MT_ACC(0) MT_ACC(1) MT_ACC(2) MT_ACC(3)
    }
    for (int t = 0; t < K; t++) y[t * ys] = vaddvq_f32(acc[t]);
}

AI void fourbit_mt(const block_iq4_nl *w, const uint8_t *act, size_t astride, int64_t n, float *y, int64_t ys, int K,
                   const float *dq, const int8_t *table) {
    const int8x16_t values = vld1q_s8(table);
    const uint8x16_t m4 = vdupq_n_u8(0x0f);
    const int32x4_t z = vdupq_n_s32(0);
    float32x4_t acc[4];
    for (int t = 0; t < 4; t++) acc[t] = vdupq_n_f32(0);
    for (int64_t i = 0; i < n / QK4_NL; i++) {
        const uint8x16_t q = vld1q_u8(w[i].qs);
        const int8x16_t w0 = vqtbl1q_s8(values, vandq_u8(q, m4)), w1 = vqtbl1q_s8(values, vshrq_n_u8(q, 4));
        const float32x4_t s = vmulq_n_f32(vld1q_f32(dq + 4 * i), fp16_to_f32(w[i].d));
        MT_ACC(0) MT_ACC(1) MT_ACC(2) MT_ACC(3)
    }
    for (int t = 0; t < K; t++) y[t * ys] = vaddvq_f32(acc[t]);
}

// four 16-wide partial dot products reduced to one vector [p0, p1, p2, p3]
AI int32x4_t dot4x16(int8x16_t w0, int8x16_t w1, int8x16_t w2, int8x16_t w3, const int8_t *a0, const int8_t *a1,
                     const int8_t *a2, const int8_t *a3) {
    const int32x4_t z = vdupq_n_s32(0);
    const int32x4_t p0 = vdotq_s32(z, w0, vld1q_s8(a0)), p1 = vdotq_s32(z, w1, vld1q_s8(a1));
    const int32x4_t p2 = vdotq_s32(z, w2, vld1q_s8(a2)), p3 = vdotq_s32(z, w3, vld1q_s8(a3));
    return vpaddq_s32(vpaddq_s32(p0, p1), vpaddq_s32(p2, p3));
}

AI void q6_K_mt(const block_q6_K *w, const uint8_t *const *acts, int64_t n, float *y, int64_t ys, int K) {
    const uint8x16_t m4 = vdupq_n_u8(0x0f), m3 = vdupq_n_u8(0x03);
    const int8x16_t off = vdupq_n_s8(32);
    float sum[4] = {0, 0, 0, 0};
    for (int64_t i = 0; i < n / QK_K; i++) {
        const uint8_t *ql = w[i].ql, *qh = w[i].qh;
        const int8_t *sc = w[i].scales;
        int32x4_t isum[4];
        for (int t = 0; t < K; t++) isum[t] = vdupq_n_s32(0);
        for (int half = 0; half < 2; half++) {
            for (int k = 0; k < 2; k++) {
                const uint8x16_t l0 = vld1q_u8(ql + 16 * k), l1 = vld1q_u8(ql + 32 + 16 * k);
                const uint8x16_t h = vld1q_u8(qh + 16 * k);
                // the quants are stored with an offset of 32: decoded here to -32 .. 31
                const int8x16_t q1 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(l0, m4), vshlq_n_u8(vandq_u8(h, m3), 4))), off);
                const int8x16_t q2 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(l1, m4), vshlq_n_u8(vandq_u8(vshrq_n_u8(h, 2), m3), 4))), off);
                const int8x16_t q3 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(l0, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(h, 4), m3), 4))), off);
                const int8x16_t q4 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(l1, 4), vshlq_n_u8(vshrq_n_u8(h, 6), 4))), off);
                const int32_t sv_[4] = {sc[k], sc[k + 2], sc[k + 4], sc[k + 6]};
                const int32x4_t sv = vld1q_s32(sv_);
                const int base = 128 * half + 16 * k;
                for (int t = 0; t < K; t++) {
                    const int8_t *q8 = ACT_K(t)[i].qs + base;
                    isum[t] = vmlaq_s32(isum[t], dot4x16(q1, q2, q3, q4, q8, q8 + 32, q8 + 64, q8 + 96), sv);
                }
            }
            ql += 64;
            qh += 32;
            sc += 8;
        }
        const float dw = fp16_to_f32(w[i].d);
        for (int t = 0; t < K; t++) sum[t] += dw * ACT_K(t)[i].d * (float)vaddvq_s32(isum[t]);
    }
    for (int t = 0; t < K; t++) y[t * ys] = sum[t];
}

AI void q5_K_mt(const block_q5_K *w, const uint8_t *const *acts, int64_t n, float *y, int64_t ys, int K) {
    const uint8x16_t m4 = vdupq_n_u8(0x0f), one = vdupq_n_u8(1);
    const int32x4_t z = vdupq_n_s32(0);
    float sum[4] = {0, 0, 0, 0};
    for (int64_t i = 0; i < n / QK_K; i++) {
        // the 8 6-bit scales and 8 6-bit mins (same values as scale_min_k4)
        uint32_t u[4];
        memcpy(u, w[i].scales, 12);
        u[3] = ((u[2] >> 4) & 0x0f0f0f0f) | (((u[1] >> 6) & 0x03030303) << 4);
        const uint32_t m01 = u[1] & 0x3f3f3f3f;
        u[1] = (u[2] & 0x0f0f0f0f) | (((u[0] >> 6) & 0x03030303) << 4);
        u[0] &= 0x3f3f3f3f;
        u[2] = m01;
        const uint8_t *sc = (const uint8_t *)u, *mnb = (const uint8_t *)(u + 2);
        const int16x8_t mn = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(mnb)));
        const uint8x16_t h0 = vld1q_u8(w[i].qh), h1 = vld1q_u8(w[i].qh + 16);
        const uint8_t *ql = w[i].qs;
        int32x4_t isum[4];
        for (int t = 0; t < K; t++) isum[t] = vdupq_n_s32(0);
        for (int j = 0; j < 4; j++) {
            const uint8x16_t l0 = vld1q_u8(ql), l1 = vld1q_u8(ql + 16);
            const int8x16_t sh0 = vdupq_n_s8((int8_t)(-2 * j)), sh1 = vdupq_n_s8((int8_t)(-2 * j - 1));
            const uint8x16_t b00 = vandq_u8(vshlq_u8(h0, sh0), one), b01 = vandq_u8(vshlq_u8(h1, sh0), one);
            const uint8x16_t b10 = vandq_u8(vshlq_u8(h0, sh1), one), b11 = vandq_u8(vshlq_u8(h1, sh1), one);
            const int8x16_t qa0 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(l0, m4), vshlq_n_u8(b00, 4)));
            const int8x16_t qa1 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(l1, m4), vshlq_n_u8(b01, 4)));
            const int8x16_t qb0 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(l0, 4), vshlq_n_u8(b10, 4)));
            const int8x16_t qb1 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(l1, 4), vshlq_n_u8(b11, 4)));
            const int32_t sa = sc[2 * j], sb = sc[2 * j + 1];
            for (int t = 0; t < K; t++) {
                const int8_t *q8 = ACT_K(t)[i].qs + 64 * j;
                const int32x4_t pa = vdotq_s32(vdotq_s32(z, qa0, vld1q_s8(q8)), qa1, vld1q_s8(q8 + 16));
                const int32x4_t pb = vdotq_s32(vdotq_s32(z, qb0, vld1q_s8(q8 + 32)), qb1, vld1q_s8(q8 + 48));
                isum[t] = vmlaq_n_s32(vmlaq_n_s32(isum[t], pa, sa), pb, sb);
            }
            ql += 32;
        }
        const float dw = fp16_to_f32(w[i].d), dmin = fp16_to_f32(w[i].dmin);
        for (int t = 0; t < K; t++) {
            const block_q8_K *a = &ACT_K(t)[i];
            // sums of the activations per 32, times the mins
            const int16x8_t bs = vpaddq_s16(vld1q_s16(a->bsums), vld1q_s16(a->bsums + 8));
            const int32_t msum = vaddvq_s32(vmlal_high_s16(vmull_s16(vget_low_s16(bs), vget_low_s16(mn)), bs, mn));
            sum[t] += a->d * (dw * (float)vaddvq_s32(isum[t]) - dmin * (float)msum);
        }
    }
    for (int t = 0; t < K; t++) y[t * ys] = sum[t];
}

#define MT_DISPATCH(name, fn, btype)                                                                              \
    static void name(const btype *w, const uint8_t *const *acts, int nt, int64_t n, float *y, int64_t ys) {     \
        int t = 0;                                                                                                \
        for (; t + 4 <= nt; t += 4) fn(w, acts + t, n, y + t * ys, ys, 4);                                        \
        switch (nt - t) {                                                                                         \
            case 3: fn(w, acts + t, n, y + t * ys, ys, 3); break;                                                 \
            case 2: fn(w, acts + t, n, y + t * ys, ys, 2); break;                                                 \
            case 1: fn(w, acts + t, n, y + t * ys, ys, 1); break;                                                 \
        }                                                                                                         \
    }

// the same for kernels on Q8_0 activations, which also take the float scales dq ([token / 4][block][4])
#define MT_DISPATCH_0(name, fn, btype)                                                                              \
    static void name(const btype *w, const uint8_t *act, size_t astride, int nt, int64_t n, float *y, int64_t ys,   \
                     const float *dq) {                                                                             \
        const int64_t g = 4 * (n / QK8_0);                                                                          \
        int t = 0;                                                                                                  \
        for (; t + 4 <= nt; t += 4) fn(w, act + t * astride, astride, n, y + t * ys, ys, 4, dq + (t / 4) * g);      \
        switch (nt - t) {                                                                                           \
            case 3: fn(w, act + t * astride, astride, n, y + t * ys, ys, 3, dq + (t / 4) * g); break;               \
            case 2: fn(w, act + t * astride, astride, n, y + t * ys, ys, 2, dq + (t / 4) * g); break;               \
            case 1: fn(w, act + t * astride, astride, n, y + t * ys, ys, 1, dq + (t / 4) * g); break;               \
        }                                                                                                           \
    }

AI void iq4_nl_mt(const block_iq4_nl *w, const uint8_t *act, size_t astride, int64_t n, float *y, int64_t ys, int K,
                  const float *dq) {
    fourbit_mt(w, act, astride, n, y, ys, K, dq, kvalues_iq4nl);
}
AI void q4_0_mt(const block_iq4_nl *w, const uint8_t *act, size_t astride, int64_t n, float *y, int64_t ys, int K,
                const float *dq) {
    fourbit_mt(w, act, astride, n, y, ys, K, dq, kvalues_q4_0);
}
MT_DISPATCH_0(dot_q8_0_mt, q8_0_mt, block_q8_0)
MT_DISPATCH_0(dot_iq4_nl_mt, iq4_nl_mt, block_iq4_nl)
MT_DISPATCH_0(dot_q4_0_mt, q4_0_mt, block_iq4_nl)
MT_DISPATCH(dot_q6_K_mt, q6_K_mt, block_q6_K)
MT_DISPATCH(dot_q5_K_mt, q5_K_mt, block_q5_K)

// IQ2_XS against K token rows at once: each 64 weights are decoded once and used for every token.
// Same integer sums and the same float accumulation order as dot_iq2_xs, so the results are identical.
static inline __attribute__((always_inline)) void iq2xs_mt(const block_iq2_xs *w, const uint8_t *const *acts,
                                                          int64_t n, float *y, int64_t ystride, int K) {
    const int32x4_t z = vdupq_n_s32(0);
    float32x4_t acc[4];
    for (int t = 0; t < K; t++) acc[t] = vdupq_n_f32(0);
    for (int64_t i = 0; i < n / QK_K; i++) {
        const uint16_t *qs = w[i].qs;
        const uint8x8_t sc = vld1_u8(w[i].scales);
        const uint8x8x2_t sz = vzip_u8(vand_u8(sc, vdup_n_u8(0xf)), vshr_n_u8(sc, 4));
        const uint16x8_t s01 = vmovl_u8(vorr_u8(vshl_n_u8(sz.val[0], 1), vdup_n_u8(1)));
        const uint16x8_t s23 = vmovl_u8(vorr_u8(vshl_n_u8(sz.val[1], 1), vdup_n_u8(1)));
        const int32x4_t scale[4] = {vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(s01))),
                                    vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(s01))),
                                    vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(s23))),
                                    vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(s23)))};
        int32x4_t isum[4];
        for (int t = 0; t < K; t++) isum[t] = z;
        for (int j = 0; j < 4; j++) {
            uint64_t c01, c23;
            memcpy(&c01, qs, 8);
            memcpy(&c23, qs + 4, 8);
            const int8x16_t g0 = iq2xs_pair(c01, 0), g1 = iq2xs_pair(c01, 1), g2 = iq2xs_pair(c23, 0),
                            g3 = iq2xs_pair(c23, 1);
            for (int t = 0; t < K; t++) {
                const int8_t *q8 = ACT_K(t)[i].qs + 64 * j;
                const int32x4_t p0 = vdotq_s32(z, g0, vld1q_s8(q8));
                const int32x4_t p1 = vdotq_s32(z, g1, vld1q_s8(q8 + 16));
                const int32x4_t p2 = vdotq_s32(z, g2, vld1q_s8(q8 + 32));
                const int32x4_t p3 = vdotq_s32(z, g3, vld1q_s8(q8 + 48));
                isum[t] = vmlaq_s32(isum[t], vpaddq_s32(vpaddq_s32(p0, p1), vpaddq_s32(p2, p3)), scale[j]);
            }
            qs += 8;
        }
        const float dw = fp16_to_f32(w[i].d);
        for (int t = 0; t < K; t++)
            acc[t] = vmlaq_n_f32(acc[t], vcvtq_f32_s32(isum[t]), dw * ACT_K(t)[i].d);
    }
    for (int t = 0; t < K; t++) y[t * ystride] = 0.125f * vaddvq_f32(acc[t]);
}

MT_DISPATCH(dot_iq2_xs_mt, iq2xs_mt, block_iq2_xs)

static inline float dot_row(int type, const uint8_t *row, const void *act, int64_t nc) {
    switch (type) {
        case PSW_Q8_0: return dot_q8_0((const block_q8_0 *)row, act, nc);
        case PSW_IQ4_NL: return dot_4bit((const block_iq4_nl *)row, act, nc, kvalues_iq4nl);
        case PSW_Q4_0: return dot_4bit((const block_iq4_nl *)row, act, nc, kvalues_q4_0);
        case PSW_Q5_K: return dot_q5_K((const block_q5_K *)row, act, nc);
        case PSW_Q6_K: return dot_q6_K((const block_q6_K *)row, act, nc);
        case PSW_IQ2_XS: return dot_iq2_xs((const block_iq2_xs *)row, act, nc);
        case PSW_IQ3_XXS: return dot_iq3_xxs((const block_iq3_xxs *)row, act, nc);
    }
    return 0.f;
}

int kernel_rows(const mv_item *it, int64_t r0, int64_t r1) {
    const weight *w = it->w;
    const int form = act_form(w->type);
    if (form < 0) return 0;
    const int nt = it->n > 1 ? it->n : 1;
    const uint8_t *act = NULL;
    const float *dq = NULL;
    size_t astride = 0;
    for (int s = 0; s < n_slots; s++)
        if (S[s].x == it->x && S[s].form == form && S[s].n >= item_rows(it))
            act = S[s].buf, astride = S[s].row_bytes, dq = S[s].dq;
    if (!act) return 0;
    // the Q8_0 kernels read the float scales of 4 consecutive tokens: no row indirection there
    if (it->rows && form == ACT_Q8_0) return 0;
    const uint8_t *acts[PSL_MAX_BATCH];
    for (int t = 0; t < nt; t++) acts[t] = act + (size_t)(it->rows ? it->rows[t] : t) * astride;
    const int64_t nc = w->ncols, ldy = it->ldy ? it->ldy : w->nrows;
    float *y = it->y;
    const uint8_t *row = w->data + (size_t)r0 * w->row_bytes;
    int64_t r = r0;
    if (nt == 1) {
        if (w->type == PSW_IQ2_XS) {
            for (; r + 2 <= r1; r += 2, row += 2 * w->row_bytes)
                dot_iq2_xs_x2((const block_iq2_xs *)row, (const block_iq2_xs *)(row + w->row_bytes),
                              (const block_q8_K *)acts[0], nc, y + r);
        }
        for (; r < r1; r++, row += w->row_bytes) y[r] = dot_row(w->type, row, acts[0], nc);
        return 1;
    }
    // several tokens: each weight row is read from memory once and used for all of them
    for (; r < r1; r++, row += w->row_bytes) {
        switch (w->type) {
            case PSW_IQ2_XS: dot_iq2_xs_mt((const block_iq2_xs *)row, acts, nt, nc, y + r, ldy); break;
            case PSW_Q5_K: dot_q5_K_mt((const block_q5_K *)row, acts, nt, nc, y + r, ldy); break;
            case PSW_Q6_K: dot_q6_K_mt((const block_q6_K *)row, acts, nt, nc, y + r, ldy); break;
            case PSW_Q8_0: dot_q8_0_mt((const block_q8_0 *)row, act, astride, nt, nc, y + r, ldy, dq); break;
            case PSW_IQ4_NL: dot_iq4_nl_mt((const block_iq4_nl *)row, act, astride, nt, nc, y + r, ldy, dq); break;
            case PSW_Q4_0: dot_q4_0_mt((const block_iq4_nl *)row, act, astride, nt, nc, y + r, ldy, dq); break;
            default:
                for (int t = 0; t < nt; t++) y[t * ldy + r] = dot_row(w->type, row, acts[t], nc);
        }
    }
    return 1;
}
