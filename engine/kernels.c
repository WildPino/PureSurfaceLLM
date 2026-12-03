// NEON row kernels with int8 activations.
//
// Activations are quantized the way ggml does it, so results match llama.cpp closely:
//   Q8_0 and IQ4_NL weights take Q8_0 activations (blocks of 32, fp16 scale = amax / 127);
//   Q5_K, Q6_K, IQ2_XS, IQ2_K, IQ2_KS and IQ3_XXS weights take Q8_K activations (blocks of 256, float scale,
//   sums per 16).
// Each dot product accumulates integer partial sums with SDOT and applies the block scales in float.
#include "kernels.h"

#include <arm_neon.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "pool.h"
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
    int64_t nc, ldx;
    size_t row_bytes, cap, dq_cap;
    uint8_t *buf;
    float *dq;     // Q8_0 rows with n > 1: the block scales as floats, [token / 4][block][token % 4]; else NULL
    float *dqbuf;  // storage of dq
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
        case PSW_Q5_K: case PSW_Q6_K: case PSW_IQ2_XS: case PSW_IQ2_K: case PSW_IQ2_KS: case PSW_IQ3_XXS:
            return ACT_Q8_K;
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

// quantizes token row t of slot s (and its float scales for the Q8_0 multi-token kernels)
static void quantize_token(int s, int t) {
    const int64_t nc = S[s].nc;
    uint8_t *dst = S[s].buf + (size_t)t * S[s].row_bytes;
    if (S[s].form == ACT_Q8_0) quantize_q8_0(S[s].x + t * S[s].ldx, (block_q8_0 *)dst, nc);
    else quantize_q8_K(S[s].x + t * S[s].ldx, (block_q8_K *)dst, nc);
    if (S[s].dq) {
        const int64_t nb = nc / QK8_0, g = t / 4;
        const block_q8_0 *a = (const block_q8_0 *)dst;
        for (int64_t b = 0; b < nb; b++) S[s].dq[(g * nb + b) * 4 + t % 4] = fp16_to_f32(a[b].d);
    }
}

static struct {
    int slot[MAX_SLOTS], first[MAX_SLOTS + 1], n;  // slots to quantize; first: index of their first token row
} Q;

static void quantize_worker(void *arg, int ith, int nth) {
    (void)arg;
    const int total = Q.first[Q.n];
    const int t0 = (int)((int64_t)total * ith / nth), t1 = (int)((int64_t)total * (ith + 1) / nth);
    int k = 0;
    for (int u = t0; u < t1; u++) {
        while (u >= Q.first[k + 1]) k++;
        quantize_token(Q.slot[k], u - Q.first[k]);
    }
}

void kernel_prepare(const mv_item *items, int n) {
    if (!tables_ready) init_tables();
    n_slots = 0;
    Q.n = 0;
    Q.first[0] = 0;
    size_t work = 0;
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
        S[n_slots].x = items[i].x;
        S[n_slots].ldx = items[i].ldx ? items[i].ldx : nc;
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
        S[n_slots].dq = NULL;
        if (form == ACT_Q8_0 && nt > 1) {
            const int64_t nb = nc / QK8_0, ng = (nt + 3) / 4;
            const size_t dneed = (size_t)ng * nb * 4;
            if (S[n_slots].dq_cap < dneed) {
                _aligned_free(S[n_slots].dqbuf);
                S[n_slots].dq_cap = dneed + dneed / 4;
                S[n_slots].dqbuf = (float *)_aligned_malloc(S[n_slots].dq_cap * sizeof(float), 64);
                if (!S[n_slots].dqbuf) {
                    fprintf(stderr, "out of memory for activations\n");
                    exit(1);
                }
            }
            S[n_slots].dq = S[n_slots].dqbuf;
            memset(S[n_slots].dq, 0, dneed * sizeof(float));  // the scales of the missing tokens of the last group
        }
        Q.slot[Q.n] = n_slots;
        Q.first[Q.n + 1] = Q.first[Q.n] + nt;
        Q.n++;
        work += (size_t)nt * nc;
        n_slots++;
    }
    // one token is cheaper to quantize on this thread than to hand out
    if (work >= 16384 && pool_size() > 1) pool_run(quantize_worker, NULL);
    else
        for (int k = 0; k < Q.n; k++)
            for (int t = 0; t < Q.first[k + 1] - Q.first[k]; t++) quantize_token(Q.slot[k], t);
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

// ---------------------------------------------------------------------------------------------------------------
// IQ2_KS (ik_llama.cpp): a row is an fp16 scale and blocks of 256 weights. Each 2-bit index picks one of 4 values
// from one of two tables (a bit per 32 weights chooses), so decoding is one table lookup per 16 weights; each 32
// weights have a signed 5-bit integer scale. The row scale is applied once, at the end of the row.

static const uint8_t bit8[8] = {1, 2, 4, 8, 16, 32, 64, 128};

// the 8 scales of a block (one per 32 weights), as two vectors of int32 in weight order
AI void iq2ks_scales(const block_iq2_ks *w, int32x4_t sc[2]) {
    uint32_t s4;
    memcpy(&s4, w->scales, 4);
    const uint8x8_t b = vreinterpret_u8_u32(vdup_n_u32(s4));
    const uint8x8_t lo = vzip1_u8(vand_u8(b, vdup_n_u8(0xf)), vshr_n_u8(b, 4));
    const uint8x8_t hi = vand_u8(vtst_u8(vdup_n_u8((uint8_t)(w->extra >> 8)), vld1_u8(bit8)), vdup_n_u8(16));
    const int16x8_t s = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vorr_u8(lo, hi))), vdupq_n_s16(16));
    sc[0] = vmovl_s16(vget_low_s16(s));
    sc[1] = vmovl_high_s16(s);
}

// the 128 weights of half h of a block (groups 4h .. 4h + 3) as 8 vectors: group 4h + k is v[2k], v[2k + 1]
AI void iq2ks_half(const block_iq2_ks *w, int h, int8x16_t v[8]) {
    const int8x16_t tab = vld1q_s8(iq2nl_values);
    const uint8x16_t m3 = vdupq_n_u8(3);
    const uint8x16_t q0 = vld1q_u8(w->qs + 32 * h), q1 = vld1q_u8(w->qs + 32 * h + 16);
    const unsigned ex = w->extra >> (4 * h);
#define IQ2KS_G(k, a0, a1)                                                   \
    {                                                                        \
        const uint8x16_t s = vdupq_n_u8((uint8_t)(((ex >> (k)) & 1) << 2)); \
        v[2 * (k)] = vqtbl1q_s8(tab, vorrq_u8(vandq_u8(a0, m3), s));         \
        v[2 * (k) + 1] = vqtbl1q_s8(tab, vorrq_u8(vandq_u8(a1, m3), s));     \
    }
    IQ2KS_G(0, q0, q1)
    IQ2KS_G(1, vshrq_n_u8(q0, 2), vshrq_n_u8(q1, 2))
    IQ2KS_G(2, vshrq_n_u8(q0, 4), vshrq_n_u8(q1, 4))
    IQ2KS_G(3, vshrq_n_u8(q0, 6), vshrq_n_u8(q1, 6))
#undef IQ2KS_G
}

// the 4 group sums of one half against its 128 activations, as one vector [g0, g1, g2, g3]
AI int32x4_t iq2ks_half_dot(const int8x16_t v[8], const int8_t *q8) {
    const int32x4_t z = vdupq_n_s32(0);
    int32x4_t p[4];
    for (int k = 0; k < 4; k++)
        p[k] = vdotq_s32(vdotq_s32(z, v[2 * k], vld1q_s8(q8 + 32 * k)), v[2 * k + 1], vld1q_s8(q8 + 32 * k + 16));
    return vpaddq_s32(vpaddq_s32(p[0], p[1]), vpaddq_s32(p[2], p[3]));
}

// one block: integer dot product with the scales applied, before the row scale and the activation scale
AI int32x4_t iq2ks_block(const block_iq2_ks *w, const int8_t *q8) {
    int32x4_t sc[2];
    iq2ks_scales(w, sc);
    int8x16_t v[8];
    iq2ks_half(w, 0, v);
    const int32x4_t isum = vmulq_s32(iq2ks_half_dot(v, q8), sc[0]);
    iq2ks_half(w, 1, v);
    return vmlaq_s32(isum, iq2ks_half_dot(v, q8 + 128), sc[1]);
}

AI float iq2ks_row_d(const uint8_t *row) {
    uint16_t dh;
    memcpy(&dh, row, 2);
    return fp16_to_f32(dh);
}

static float dot_iq2_ks(const uint8_t *row, const block_q8_K *a, int64_t n) {
    const block_iq2_ks *w = (const block_iq2_ks *)(row + IQ2_KS_ROW_META);
    float32x4_t acc = vdupq_n_f32(0);
    for (int64_t i = 0; i < n / QK_K; i++) acc = vmlaq_n_f32(acc, vcvtq_f32_s32(iq2ks_block(&w[i], a[i].qs)), a[i].d);
    return iq2ks_row_d(row) * vaddvq_f32(acc);
}

// two rows at once: they share the activation loads
static void dot_iq2_ks_x2(const uint8_t *r0, const uint8_t *r1, const block_q8_K *a, int64_t n, float *y) {
    const block_iq2_ks *w0 = (const block_iq2_ks *)(r0 + IQ2_KS_ROW_META);
    const block_iq2_ks *w1 = (const block_iq2_ks *)(r1 + IQ2_KS_ROW_META);
    float32x4_t acc0 = vdupq_n_f32(0), acc1 = vdupq_n_f32(0);
    for (int64_t i = 0; i < n / QK_K; i++) {
        acc0 = vmlaq_n_f32(acc0, vcvtq_f32_s32(iq2ks_block(&w0[i], a[i].qs)), a[i].d);
        acc1 = vmlaq_n_f32(acc1, vcvtq_f32_s32(iq2ks_block(&w1[i], a[i].qs)), a[i].d);
    }
    y[0] = iq2ks_row_d(r0) * vaddvq_f32(acc0);
    y[1] = iq2ks_row_d(r1) * vaddvq_f32(acc1);
}

// against K token rows at once, with the same integer sums and float order as dot_iq2_ks
AI void iq2ks_mt(const uint8_t *row, const uint8_t *const *acts, int64_t n, float *y, int64_t ystride, int K) {
    const block_iq2_ks *w = (const block_iq2_ks *)(row + IQ2_KS_ROW_META);
    float32x4_t acc[4];
    for (int t = 0; t < K; t++) acc[t] = vdupq_n_f32(0);
    for (int64_t i = 0; i < n / QK_K; i++) {
        int32x4_t sc[2], isum[4];
        int8x16_t v[8];
        iq2ks_scales(&w[i], sc);
        iq2ks_half(&w[i], 0, v);
        for (int t = 0; t < K; t++) isum[t] = vmulq_s32(iq2ks_half_dot(v, ACT_K(t)[i].qs), sc[0]);
        iq2ks_half(&w[i], 1, v);
        for (int t = 0; t < K; t++) isum[t] = vmlaq_s32(isum[t], iq2ks_half_dot(v, ACT_K(t)[i].qs + 128), sc[1]);
        for (int t = 0; t < K; t++) acc[t] = vmlaq_n_f32(acc[t], vcvtq_f32_s32(isum[t]), ACT_K(t)[i].d);
    }
    const float d = iq2ks_row_d(row);
    for (int t = 0; t < K; t++) y[t * ystride] = d * vaddvq_f32(acc[t]);
}

MT_DISPATCH(dot_iq2_ks_mt, iq2ks_mt, uint8_t)

// IQ2_K (ik_llama.cpp): blocks of 256 weights with an fp16 scale; the 2-bit layout and the two tables of IQ2_KS, but a
// 4-bit scale (minus 8) and a table choice per 16 weights.

// the 16 scales of a block (one per 16 weights), as four vectors of int32 in weight order
AI void iq2k_scales(const block_iq2_k *w, int32x4_t sc[4]) {
    const uint8x8_t b = vld1_u8(w->scales);
    const uint8x8x2_t z = vzip_u8(vand_u8(b, vdup_n_u8(0xf)), vshr_n_u8(b, 4));
    const int16x8_t s0 = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(z.val[0])), vdupq_n_s16(8));
    const int16x8_t s1 = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(z.val[1])), vdupq_n_s16(8));
    sc[0] = vmovl_s16(vget_low_s16(s0));
    sc[1] = vmovl_high_s16(s0);
    sc[2] = vmovl_s16(vget_low_s16(s1));
    sc[3] = vmovl_high_s16(s1);
}

// the 128 weights of half h of a block as 8 vectors of 16, in weight order
AI void iq2k_half(const block_iq2_k *w, int h, int8x16_t v[8]) {
    const int8x16_t tab = vld1q_s8(iq2nl_values);
    const uint8x16_t m3 = vdupq_n_u8(3);
    const uint8x16_t q0 = vld1q_u8(w->qs + 32 * h), q1 = vld1q_u8(w->qs + 32 * h + 16);
    const unsigned ex = w->extra >> (8 * h);
#define IQ2K_G(k, a0, a1)                                                              \
    {                                                                                  \
        const uint8x16_t s0 = vdupq_n_u8((uint8_t)(((ex >> (2 * (k))) & 1) << 2));     \
        const uint8x16_t s1 = vdupq_n_u8((uint8_t)(((ex >> (2 * (k) + 1)) & 1) << 2)); \
        v[2 * (k)] = vqtbl1q_s8(tab, vorrq_u8(vandq_u8(a0, m3), s0));                  \
        v[2 * (k) + 1] = vqtbl1q_s8(tab, vorrq_u8(vandq_u8(a1, m3), s1));              \
    }
    IQ2K_G(0, q0, q1)
    IQ2K_G(1, vshrq_n_u8(q0, 2), vshrq_n_u8(q1, 2))
    IQ2K_G(2, vshrq_n_u8(q0, 4), vshrq_n_u8(q1, 4))
    IQ2K_G(3, vshrq_n_u8(q0, 6), vshrq_n_u8(q1, 6))
#undef IQ2K_G
}

// one half against its 128 activations, the scales of its 8 groups of 16 applied
AI int32x4_t iq2k_half_dot(const int8x16_t v[8], const int8_t *q8, int32x4_t s0, int32x4_t s1, int32x4_t acc) {
    const int32x4_t z = vdupq_n_s32(0);
    int32x4_t p[8];
    for (int k = 0; k < 8; k++) p[k] = vdotq_s32(z, v[k], vld1q_s8(q8 + 16 * k));
    acc = vmlaq_s32(acc, vpaddq_s32(vpaddq_s32(p[0], p[1]), vpaddq_s32(p[2], p[3])), s0);
    return vmlaq_s32(acc, vpaddq_s32(vpaddq_s32(p[4], p[5]), vpaddq_s32(p[6], p[7])), s1);
}

AI int32x4_t iq2k_block(const block_iq2_k *w, const int8_t *q8) {
    int32x4_t sc[4];
    iq2k_scales(w, sc);
    int8x16_t v[8];
    iq2k_half(w, 0, v);
    const int32x4_t isum = iq2k_half_dot(v, q8, sc[0], sc[1], vdupq_n_s32(0));
    iq2k_half(w, 1, v);
    return iq2k_half_dot(v, q8 + 128, sc[2], sc[3], isum);
}

static float dot_iq2_k(const block_iq2_k *w, const block_q8_K *a, int64_t n) {
    float32x4_t acc = vdupq_n_f32(0);
    for (int64_t i = 0; i < n / QK_K; i++)
        acc = vmlaq_n_f32(acc, vcvtq_f32_s32(iq2k_block(&w[i], a[i].qs)), fp16_to_f32(w[i].d) * a[i].d);
    return vaddvq_f32(acc);
}

static void dot_iq2_k_x2(const block_iq2_k *w0, const block_iq2_k *w1, const block_q8_K *a, int64_t n, float *y) {
    float32x4_t acc0 = vdupq_n_f32(0), acc1 = vdupq_n_f32(0);
    for (int64_t i = 0; i < n / QK_K; i++) {
        acc0 = vmlaq_n_f32(acc0, vcvtq_f32_s32(iq2k_block(&w0[i], a[i].qs)), fp16_to_f32(w0[i].d) * a[i].d);
        acc1 = vmlaq_n_f32(acc1, vcvtq_f32_s32(iq2k_block(&w1[i], a[i].qs)), fp16_to_f32(w1[i].d) * a[i].d);
    }
    y[0] = vaddvq_f32(acc0);
    y[1] = vaddvq_f32(acc1);
}

AI void iq2k_mt(const block_iq2_k *w, const uint8_t *const *acts, int64_t n, float *y, int64_t ystride, int K) {
    float32x4_t acc[4];
    for (int t = 0; t < K; t++) acc[t] = vdupq_n_f32(0);
    for (int64_t i = 0; i < n / QK_K; i++) {
        int32x4_t sc[4], isum[4];
        int8x16_t v[8];
        iq2k_scales(&w[i], sc);
        iq2k_half(&w[i], 0, v);
        for (int t = 0; t < K; t++) isum[t] = iq2k_half_dot(v, ACT_K(t)[i].qs, sc[0], sc[1], vdupq_n_s32(0));
        iq2k_half(&w[i], 1, v);
        for (int t = 0; t < K; t++) isum[t] = iq2k_half_dot(v, ACT_K(t)[i].qs + 128, sc[2], sc[3], isum[t]);
        const float dw = fp16_to_f32(w[i].d);
        for (int t = 0; t < K; t++) acc[t] = vmlaq_n_f32(acc[t], vcvtq_f32_s32(isum[t]), dw * ACT_K(t)[i].d);
    }
    for (int t = 0; t < K; t++) y[t * ystride] = vaddvq_f32(acc[t]);
}

MT_DISPATCH(dot_iq2_k_mt, iq2k_mt, block_iq2_k)

// ---------------------------------------------------------------------------------------------------------------
// GEMM for batches of GEMM_MIN tokens or more (prompt prefill): 4 weight rows are decoded once into int8 values with
// integer sub-block scales and float block scales (a "panel", in per-thread memory), then multiplied with every token
// of the batch, 4 at a time, with SMMLA (2 rows x 8 bytes times 2 tokens x 8 bytes, 32 multiply-adds per
// instruction). The integer sums per sub-block are exact; the float accumulation order differs from the row kernels,
// so results match them up to float rounding. Batches of up to 4 tokens (MTP verification) keep the row kernels,
// whose results are identical to the one-token path.

#define GEMM_MIN 5
static int g_gemm = 1;  // 0: the row kernels for every batch size (tests); 2: decode the panels only (timing)
void kernel_set_gemm(int on) { g_gemm = on; }
#define GEMM_MAX_COLS 16384

typedef struct {
    _Alignas(16) int8_t qp[2][2 * GEMM_MAX_COLS];      // decoded weights as row pairs: 8 bytes of row 2p, 8 of 2p + 1, ...
    _Alignas(16) int32_t sc[GEMM_MAX_COLS / 16][2][4]; // Q8_K form: per 16 weights and row pair, [s_r0, s_r0, s_r1, s_r1]
    _Alignas(16) float d[GEMM_MAX_COLS / 32][2][4];    // block scales (per 256 or per 32) per row pair, same pattern
    _Alignas(16) float mins[GEMM_MAX_COLS / 32][4];    // Q5_K: dmin * min per 32 weights, [group][row]
    int has_mins;
    int sc32;  // the sub-block scales go per 32 weights (Q5_K; sc holds each one twice)
} gemm_panel;

static _Thread_local gemm_panel *g_panel;

static inline void panel_d(gemm_panel *P, int64_t b, int r, float d) {
    P->d[b][r >> 1][(r & 1) * 2] = d;
    P->d[b][r >> 1][(r & 1) * 2 + 1] = d;
}
static inline void panel_sc(gemm_panel *P, int64_t s, int r, int32_t sc) {
    P->sc[s][r >> 1][(r & 1) * 2] = sc;
    P->sc[s][r >> 1][(r & 1) * 2 + 1] = sc;
}

// 16 decoded weights at column c (relative to qp) into the row-pair layout: two runs of 8
static inline void put16(int8_t *qp, int c, int8x16_t v) {
    vst1_s8(qp + 2 * c, vget_low_s8(v));
    vst1_s8(qp + 2 * c + 16, vget_high_s8(v));
}

// decodes weight row `row` (nc columns) into slot r of the panel; returns 0 for types without a GEMM path
static int panel_decode(gemm_panel *P, int r, int type, const uint8_t *row, int64_t nc) {
    // column c of row r goes to qp[r / 2][2 * c + 8 * (r % 2)] in 8-byte runs (the SMMLA operand layout)
    int8_t *qp = P->qp[r >> 1] + 8 * (r & 1);
    switch (type) {
        case PSW_IQ2_XS: {
            const block_iq2_xs *w = (const block_iq2_xs *)row;
            for (int64_t i = 0; i < nc / QK_K; i++, qp += 2 * QK_K) {
                panel_d(P, i, r, 0.125f * fp16_to_f32(w[i].d));
                for (int s = 0; s < 16; s++) {
                    const int nib = (w[i].scales[s / 2] >> (4 * (s & 1))) & 0xf;
                    panel_sc(P, i * 16 + s, r, 2 * nib + 1);
                }
                for (int j = 0; j < 4; j++) {
                    uint64_t c01, c23;
                    memcpy(&c01, w[i].qs + 8 * j, 8);
                    memcpy(&c23, w[i].qs + 8 * j + 4, 8);
                    put16(qp, 64 * j, iq2xs_pair(c01, 0));
                    put16(qp, 64 * j + 16, iq2xs_pair(c01, 1));
                    put16(qp, 64 * j + 32, iq2xs_pair(c23, 0));
                    put16(qp, 64 * j + 48, iq2xs_pair(c23, 1));
                }
            }
            P->has_mins = 0;
            P->sc32 = 0;
            return 1;
        }
        case PSW_IQ2_K: {
            const block_iq2_k *w = (const block_iq2_k *)row;
            for (int64_t i = 0; i < nc / QK_K; i++, qp += 2 * QK_K) {
                panel_d(P, i, r, fp16_to_f32(w[i].d));
                int32_t s[16];
                int32x4_t sc[4];
                iq2k_scales(&w[i], sc);
                for (int q = 0; q < 4; q++) vst1q_s32(s + 4 * q, sc[q]);
                for (int g = 0; g < 16; g++) panel_sc(P, i * 16 + g, r, s[g]);
                for (int h = 0; h < 2; h++) {
                    int8x16_t v[8];
                    iq2k_half(&w[i], h, v);
                    for (int q = 0; q < 8; q++) put16(qp, 128 * h + 16 * q, v[q]);
                }
            }
            P->has_mins = 0;
            P->sc32 = 0;
            return 1;
        }
        case PSW_IQ2_KS: {
            const block_iq2_ks *w = (const block_iq2_ks *)(row + IQ2_KS_ROW_META);
            const float d = iq2ks_row_d(row);
            for (int64_t i = 0; i < nc / QK_K; i++, qp += 2 * QK_K) {
                panel_d(P, i, r, d);
                int32_t s[8];
                int32x4_t sc[2];
                iq2ks_scales(&w[i], sc);
                vst1q_s32(s, sc[0]);
                vst1q_s32(s + 4, sc[1]);
                for (int g = 0; g < 8; g++) {
                    panel_sc(P, i * 16 + 2 * g, r, s[g]);
                    panel_sc(P, i * 16 + 2 * g + 1, r, s[g]);
                }
                for (int h = 0; h < 2; h++) {
                    int8x16_t v[8];
                    iq2ks_half(&w[i], h, v);
                    for (int k = 0; k < 8; k++) put16(qp, 128 * h + 16 * k, v[k]);
                }
            }
            P->has_mins = 0;
            P->sc32 = 1;
            return 1;
        }
        case PSW_Q6_K: {
            const block_q6_K *w = (const block_q6_K *)row;
            const uint8x16_t m4 = vdupq_n_u8(0x0f), m3 = vdupq_n_u8(0x03);
            const int8x16_t off = vdupq_n_s8(32);
            for (int64_t i = 0; i < nc / QK_K; i++, qp += 2 * QK_K) {
                panel_d(P, i, r, fp16_to_f32(w[i].d));
                for (int s = 0; s < 16; s++) panel_sc(P, i * 16 + s, r, w[i].scales[s]);
                const uint8_t *ql = w[i].ql, *qh = w[i].qh;
                for (int half = 0; half < 2; half++) {
                    for (int k = 0; k < 2; k++) {
                        const uint8x16_t l0 = vld1q_u8(ql + 16 * k), l1 = vld1q_u8(ql + 32 + 16 * k);
                        const uint8x16_t h = vld1q_u8(qh + 16 * k);
                        const int o = 128 * half + 16 * k;
                        put16(qp, o, vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(l0, m4), vshlq_n_u8(vandq_u8(h, m3), 4))), off));
                        put16(qp, o + 32, vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(l1, m4), vshlq_n_u8(vandq_u8(vshrq_n_u8(h, 2), m3), 4))), off));
                        put16(qp, o + 64, vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(l0, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(h, 4), m3), 4))), off));
                        put16(qp, o + 96, vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(l1, 4), vshlq_n_u8(vshrq_n_u8(h, 6), 4))), off));
                    }
                    ql += 64;
                    qh += 32;
                }
            }
            P->has_mins = 0;
            P->sc32 = 0;
            return 1;
        }
        case PSW_Q5_K: {
            const block_q5_K *w = (const block_q5_K *)row;
            const uint8x16_t m4 = vdupq_n_u8(0x0f), one = vdupq_n_u8(1);
            for (int64_t i = 0; i < nc / QK_K; i++, qp += 2 * QK_K) {
                uint32_t u[4];
                memcpy(u, w[i].scales, 12);
                u[3] = ((u[2] >> 4) & 0x0f0f0f0f) | (((u[1] >> 6) & 0x03030303) << 4);
                const uint32_t m01 = u[1] & 0x3f3f3f3f;
                u[1] = (u[2] & 0x0f0f0f0f) | (((u[0] >> 6) & 0x03030303) << 4);
                u[0] &= 0x3f3f3f3f;
                u[2] = m01;
                const uint8_t *sc = (const uint8_t *)u, *mn = (const uint8_t *)(u + 2);
                const float dmin = fp16_to_f32(w[i].dmin);
                panel_d(P, i, r, fp16_to_f32(w[i].d));
                for (int g = 0; g < 8; g++) {
                    panel_sc(P, i * 16 + 2 * g, r, sc[g]);
                    panel_sc(P, i * 16 + 2 * g + 1, r, sc[g]);
                    P->mins[i * 8 + g][r] = dmin * (float)mn[g];
                }
                const uint8x16_t h0 = vld1q_u8(w[i].qh), h1 = vld1q_u8(w[i].qh + 16);
                const uint8_t *ql = w[i].qs;
                for (int j = 0; j < 4; j++, ql += 32) {
                    const uint8x16_t l0 = vld1q_u8(ql), l1 = vld1q_u8(ql + 16);
                    const int8x16_t sh0 = vdupq_n_s8((int8_t)(-2 * j)), sh1 = vdupq_n_s8((int8_t)(-2 * j - 1));
                    const uint8x16_t b00 = vandq_u8(vshlq_u8(h0, sh0), one), b01 = vandq_u8(vshlq_u8(h1, sh0), one);
                    const uint8x16_t b10 = vandq_u8(vshlq_u8(h0, sh1), one), b11 = vandq_u8(vshlq_u8(h1, sh1), one);
                    put16(qp, 64 * j, vreinterpretq_s8_u8(vorrq_u8(vandq_u8(l0, m4), vshlq_n_u8(b00, 4))));
                    put16(qp, 64 * j + 16, vreinterpretq_s8_u8(vorrq_u8(vandq_u8(l1, m4), vshlq_n_u8(b01, 4))));
                    put16(qp, 64 * j + 32, vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(l0, 4), vshlq_n_u8(b10, 4))));
                    put16(qp, 64 * j + 48, vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(l1, 4), vshlq_n_u8(b11, 4))));
                }
            }
            P->has_mins = 1;
            P->sc32 = 1;
            return 1;
        }
        case PSW_Q8_0: {
            const block_q8_0 *w = (const block_q8_0 *)row;
            for (int64_t i = 0; i < nc / QK8_0; i++, qp += 2 * QK8_0) {
                panel_d(P, i, r, fp16_to_f32(w[i].d));
                put16(qp, 0, vld1q_s8(w[i].qs));
                put16(qp, 16, vld1q_s8(w[i].qs + 16));
            }
            P->has_mins = 0;
            P->sc32 = 0;
            return 1;
        }
        case PSW_IQ4_NL:
        case PSW_Q4_0: {
            const block_iq4_nl *w = (const block_iq4_nl *)row;
            const int8x16_t values = vld1q_s8(type == PSW_Q4_0 ? kvalues_q4_0 : kvalues_iq4nl);
            const uint8x16_t m4 = vdupq_n_u8(0x0f);
            for (int64_t i = 0; i < nc / QK4_NL; i++, qp += 2 * QK4_NL) {
                panel_d(P, i, r, fp16_to_f32(w[i].d));
                const uint8x16_t b = vld1q_u8(w[i].qs);
                put16(qp, 0, vqtbl1q_s8(values, vandq_u8(b, m4)));
                put16(qp, 16, vqtbl1q_s8(values, vshrq_n_u8(b, 4)));
            }
            P->has_mins = 0;
            P->sc32 = 0;
            return 1;
        }
    }
    return 0;
}

// two 8-byte halves from two rows into one SMMLA operand
#define PAIR(a, b) vcombine_s8(vld1_s8(a), vld1_s8(b))

// 4 decoded rows x 4 tokens with Q8_K activations: out[t][r]. `per` is the number of weights per integer sub-block
// scale (16, or 32 for Q5_K): each 2 x 2 SMMLA result is multiplied by its scales once per sub-block, and those
// integer multiplies compete with SMMLA for the same pipe, so fewer sub-blocks are faster.
static inline __attribute__((always_inline)) void tile_k_body(const gemm_panel *P, const block_q8_K *const *a,
                                                              int64_t nb, float out[4][4], const int per) {
    float32x4_t f[4] = {vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0)};  // [rowpair * 2 + tokpair]
    float32x4_t mt[4] = {vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0)}; // mins, per token, [row]
    const int32x4_t z = vdupq_n_s32(0);
    for (int64_t i = 0; i < nb; i++) {
        int32x4_t acc[4] = {z, z, z, z};
        const int8_t *qa = P->qp[0] + 2 * i * QK_K, *qb = P->qp[1] + 2 * i * QK_K;
        const int8_t *a0 = a[0][i].qs, *a1 = a[1][i].qs, *a2 = a[2][i].qs, *a3 = a[3][i].qs;
        for (int o = 0; o < QK_K; o += per) {
            int32x4_t p00 = z, p01 = z, p10 = z, p11 = z;
            for (int k = o; k < o + per; k += 8) {
                const int8x16_t A0 = vld1q_s8(qa + 2 * k), A1 = vld1q_s8(qb + 2 * k);
                const int8x16_t B0 = PAIR(a0 + k, a1 + k), B1 = PAIR(a2 + k, a3 + k);
                p00 = vmmlaq_s32(p00, A0, B0);
                p01 = vmmlaq_s32(p01, A0, B1);
                p10 = vmmlaq_s32(p10, A1, B0);
                p11 = vmmlaq_s32(p11, A1, B1);
            }
            const int32x4_t s0 = vld1q_s32(P->sc[i * 16 + o / 16][0]), s1 = vld1q_s32(P->sc[i * 16 + o / 16][1]);
            acc[0] = vmlaq_s32(acc[0], p00, s0);
            acc[1] = vmlaq_s32(acc[1], p01, s0);
            acc[2] = vmlaq_s32(acc[2], p10, s1);
            acc[3] = vmlaq_s32(acc[3], p11, s1);
        }
        const float32x4_t d0 = vld1q_f32(P->d[i][0]), d1 = vld1q_f32(P->d[i][1]);
        const float da[4] = {a[0][i].d, a[1][i].d, a[2][i].d, a[3][i].d};
        const float da01_[4] = {da[0], da[1], da[0], da[1]}, da23_[4] = {da[2], da[3], da[2], da[3]};
        const float32x4_t da01 = vld1q_f32(da01_), da23 = vld1q_f32(da23_);
        f[0] = vfmaq_f32(f[0], vcvtq_f32_s32(acc[0]), vmulq_f32(d0, da01));
        f[1] = vfmaq_f32(f[1], vcvtq_f32_s32(acc[1]), vmulq_f32(d0, da23));
        f[2] = vfmaq_f32(f[2], vcvtq_f32_s32(acc[2]), vmulq_f32(d1, da01));
        f[3] = vfmaq_f32(f[3], vcvtq_f32_s32(acc[3]), vmulq_f32(d1, da23));
        if (P->has_mins) {
            for (int t = 0; t < 4; t++) {
                // the activation sums per 32, times the token's scale
                const int16x8_t bs = vpaddq_s16(vld1q_s16(a[t][i].bsums), vld1q_s16(a[t][i].bsums + 8));
                const float32x4_t lo = vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(bs))), da[t]);
                const float32x4_t hi = vmulq_n_f32(vcvtq_f32_s32(vmovl_high_s16(bs)), da[t]);
                const float (*mn)[4] = P->mins + i * 8;
                mt[t] = vfmaq_laneq_f32(mt[t], vld1q_f32(mn[0]), lo, 0);
                mt[t] = vfmaq_laneq_f32(mt[t], vld1q_f32(mn[1]), lo, 1);
                mt[t] = vfmaq_laneq_f32(mt[t], vld1q_f32(mn[2]), lo, 2);
                mt[t] = vfmaq_laneq_f32(mt[t], vld1q_f32(mn[3]), lo, 3);
                mt[t] = vfmaq_laneq_f32(mt[t], vld1q_f32(mn[4]), hi, 0);
                mt[t] = vfmaq_laneq_f32(mt[t], vld1q_f32(mn[5]), hi, 1);
                mt[t] = vfmaq_laneq_f32(mt[t], vld1q_f32(mn[6]), hi, 2);
                mt[t] = vfmaq_laneq_f32(mt[t], vld1q_f32(mn[7]), hi, 3);
            }
        }
    }
    for (int rp = 0; rp < 2; rp++)
        for (int tp = 0; tp < 2; tp++) {
            float v[4];
            vst1q_f32(v, f[rp * 2 + tp]);
            out[2 * tp][2 * rp] = v[0];
            out[2 * tp + 1][2 * rp] = v[1];
            out[2 * tp][2 * rp + 1] = v[2];
            out[2 * tp + 1][2 * rp + 1] = v[3];
        }
    if (P->has_mins)
        for (int t = 0; t < 4; t++) {
            float m[4];
            vst1q_f32(m, mt[t]);
            for (int r = 0; r < 4; r++) out[t][r] -= m[r];
        }
}

static void gemm_tile_k(const gemm_panel *P, const block_q8_K *const *a, int64_t nb, float out[4][4]) {
    if (P->sc32) tile_k_body(P, a, nb, out, 32);
    else tile_k_body(P, a, nb, out, 16);
}

// 4 decoded rows x 4 tokens with Q8_0 activations (blocks of 32): out[t][r]
static void gemm_tile_0(const gemm_panel *P, const block_q8_0 *const *a, int64_t nb, float out[4][4]) {
    float32x4_t f[4] = {vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0)};
    const int32x4_t z = vdupq_n_s32(0);
    for (int64_t i = 0; i < nb; i++) {
        const int8_t *qa = P->qp[0] + 2 * i * QK8_0, *qb = P->qp[1] + 2 * i * QK8_0;
        const int8_t *a0 = a[0][i].qs, *a1 = a[1][i].qs, *a2 = a[2][i].qs, *a3 = a[3][i].qs;
        int32x4_t p00 = z, p01 = z, p10 = z, p11 = z;
        for (int o = 0; o < QK8_0; o += 8) {
            const int8x16_t A0 = vld1q_s8(qa + 2 * o), A1 = vld1q_s8(qb + 2 * o);
            const int8x16_t B0 = PAIR(a0 + o, a1 + o), B1 = PAIR(a2 + o, a3 + o);
            p00 = vmmlaq_s32(p00, A0, B0);
            p01 = vmmlaq_s32(p01, A0, B1);
            p10 = vmmlaq_s32(p10, A1, B0);
            p11 = vmmlaq_s32(p11, A1, B1);
        }
        const float da01_[4] = {fp16_to_f32(a[0][i].d), fp16_to_f32(a[1][i].d), 0, 0};
        const float da23_[4] = {fp16_to_f32(a[2][i].d), fp16_to_f32(a[3][i].d), 0, 0};
        float32x4_t da01 = vld1q_f32(da01_), da23 = vld1q_f32(da23_);
        da01 = vcombine_f32(vget_low_f32(da01), vget_low_f32(da01));
        da23 = vcombine_f32(vget_low_f32(da23), vget_low_f32(da23));
        const float32x4_t d0 = vld1q_f32(P->d[i][0]), d1 = vld1q_f32(P->d[i][1]);
        f[0] = vfmaq_f32(f[0], vcvtq_f32_s32(p00), vmulq_f32(d0, da01));
        f[1] = vfmaq_f32(f[1], vcvtq_f32_s32(p01), vmulq_f32(d0, da23));
        f[2] = vfmaq_f32(f[2], vcvtq_f32_s32(p10), vmulq_f32(d1, da01));
        f[3] = vfmaq_f32(f[3], vcvtq_f32_s32(p11), vmulq_f32(d1, da23));
    }
    for (int rp = 0; rp < 2; rp++)
        for (int tp = 0; tp < 2; tp++) {
            float v[4];
            vst1q_f32(v, f[rp * 2 + tp]);
            out[2 * tp][2 * rp] = v[0];
            out[2 * tp + 1][2 * rp] = v[1];
            out[2 * tp][2 * rp + 1] = v[2];
            out[2 * tp + 1][2 * rp + 1] = v[3];
        }
}

// out[t][r] from the float accumulators of a tile, f[rowpair * ntp + tokpair] = [t0r0, t1r0, t0r1, t1r1]
static inline void tile_store(const float32x4_t *f, int ntp, float (*out)[4]) {
    for (int rp = 0; rp < 2; rp++)
        for (int tp = 0; tp < ntp; tp++) {
            float v[4];
            vst1q_f32(v, f[rp * ntp + tp]);
            out[2 * tp][2 * rp] = v[0];
            out[2 * tp + 1][2 * rp] = v[1];
            out[2 * tp][2 * rp + 1] = v[2];
            out[2 * tp + 1][2 * rp + 1] = v[3];
        }
}

// 4 decoded rows x 8 tokens with Q8_K activations: every weight operand loaded feeds 8 SMMLA instead of 4
static inline __attribute__((always_inline)) void tile_k8_body(const gemm_panel *P, const block_q8_K *const *a,
                                                               int64_t nb, float out[8][4], const int per) {
    const int32x4_t z = vdupq_n_s32(0);
    float32x4_t f[8], mt[8];
    for (int k = 0; k < 8; k++) f[k] = mt[k] = vdupq_n_f32(0);
    for (int64_t i = 0; i < nb; i++) {
        int32x4_t acc[8] = {z, z, z, z, z, z, z, z};
        const int8_t *qa = P->qp[0] + 2 * i * QK_K, *qb = P->qp[1] + 2 * i * QK_K;
        const int8_t *at[8];
        for (int k = 0; k < 8; k++) at[k] = a[k][i].qs;
        for (int o = 0; o < QK_K; o += per) {
            int32x4_t p[8] = {z, z, z, z, z, z, z, z};
            for (int k = o; k < o + per; k += 8) {
                const int8x16_t A0 = vld1q_s8(qa + 2 * k), A1 = vld1q_s8(qb + 2 * k);
                for (int tp = 0; tp < 4; tp++) {
                    const int8x16_t B = PAIR(at[2 * tp] + k, at[2 * tp + 1] + k);
                    p[tp] = vmmlaq_s32(p[tp], A0, B);
                    p[4 + tp] = vmmlaq_s32(p[4 + tp], A1, B);
                }
            }
            const int32x4_t s0 = vld1q_s32(P->sc[i * 16 + o / 16][0]), s1 = vld1q_s32(P->sc[i * 16 + o / 16][1]);
            for (int tp = 0; tp < 4; tp++) {
                acc[tp] = vmlaq_s32(acc[tp], p[tp], s0);
                acc[4 + tp] = vmlaq_s32(acc[4 + tp], p[4 + tp], s1);
            }
        }
        const float32x4_t d0 = vld1q_f32(P->d[i][0]), d1 = vld1q_f32(P->d[i][1]);
        float da[8];
        for (int k = 0; k < 8; k++) da[k] = a[k][i].d;
        for (int tp = 0; tp < 4; tp++) {
            const float dp_[4] = {da[2 * tp], da[2 * tp + 1], da[2 * tp], da[2 * tp + 1]};
            const float32x4_t dp = vld1q_f32(dp_);
            f[tp] = vfmaq_f32(f[tp], vcvtq_f32_s32(acc[tp]), vmulq_f32(d0, dp));
            f[4 + tp] = vfmaq_f32(f[4 + tp], vcvtq_f32_s32(acc[4 + tp]), vmulq_f32(d1, dp));
        }
        if (P->has_mins) {
            const float (*mn)[4] = P->mins + i * 8;
            for (int t = 0; t < 8; t++) {
                const int16x8_t bs = vpaddq_s16(vld1q_s16(a[t][i].bsums), vld1q_s16(a[t][i].bsums + 8));
                const float32x4_t lo = vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(bs))), da[t]);
                const float32x4_t hi = vmulq_n_f32(vcvtq_f32_s32(vmovl_high_s16(bs)), da[t]);
                mt[t] = vfmaq_laneq_f32(mt[t], vld1q_f32(mn[0]), lo, 0);
                mt[t] = vfmaq_laneq_f32(mt[t], vld1q_f32(mn[1]), lo, 1);
                mt[t] = vfmaq_laneq_f32(mt[t], vld1q_f32(mn[2]), lo, 2);
                mt[t] = vfmaq_laneq_f32(mt[t], vld1q_f32(mn[3]), lo, 3);
                mt[t] = vfmaq_laneq_f32(mt[t], vld1q_f32(mn[4]), hi, 0);
                mt[t] = vfmaq_laneq_f32(mt[t], vld1q_f32(mn[5]), hi, 1);
                mt[t] = vfmaq_laneq_f32(mt[t], vld1q_f32(mn[6]), hi, 2);
                mt[t] = vfmaq_laneq_f32(mt[t], vld1q_f32(mn[7]), hi, 3);
            }
        }
    }
    tile_store(f, 4, out);
    if (P->has_mins)
        for (int t = 0; t < 8; t++) {
            float m[4];
            vst1q_f32(m, mt[t]);
            for (int r = 0; r < 4; r++) out[t][r] -= m[r];
        }
}

static void gemm_tile_k8(const gemm_panel *P, const block_q8_K *const *a, int64_t nb, float out[8][4]) {
    if (P->sc32) tile_k8_body(P, a, nb, out, 32);
    else tile_k8_body(P, a, nb, out, 16);
}

// 4 decoded rows x 8 tokens with Q8_0 activations
static void gemm_tile_08(const gemm_panel *P, const block_q8_0 *const *a, int64_t nb, float out[8][4]) {
    const int32x4_t z = vdupq_n_s32(0);
    float32x4_t f[8];
    for (int k = 0; k < 8; k++) f[k] = vdupq_n_f32(0);
    for (int64_t i = 0; i < nb; i++) {
        const int8_t *qa = P->qp[0] + 2 * i * QK8_0, *qb = P->qp[1] + 2 * i * QK8_0;
        const int8_t *at[8];
        for (int k = 0; k < 8; k++) at[k] = a[k][i].qs;
        int32x4_t p[8] = {z, z, z, z, z, z, z, z};
        for (int o = 0; o < QK8_0; o += 8) {
            const int8x16_t A0 = vld1q_s8(qa + 2 * o), A1 = vld1q_s8(qb + 2 * o);
            for (int tp = 0; tp < 4; tp++) {
                const int8x16_t B = PAIR(at[2 * tp] + o, at[2 * tp + 1] + o);
                p[tp] = vmmlaq_s32(p[tp], A0, B);
                p[4 + tp] = vmmlaq_s32(p[4 + tp], A1, B);
            }
        }
        const float32x4_t d0 = vld1q_f32(P->d[i][0]), d1 = vld1q_f32(P->d[i][1]);
        for (int tp = 0; tp < 4; tp++) {
            const float x0 = fp16_to_f32(a[2 * tp][i].d), x1 = fp16_to_f32(a[2 * tp + 1][i].d);
            const float dp_[4] = {x0, x1, x0, x1};
            const float32x4_t dp = vld1q_f32(dp_);
            f[tp] = vfmaq_f32(f[tp], vcvtq_f32_s32(p[tp]), vmulq_f32(d0, dp));
            f[4 + tp] = vfmaq_f32(f[4 + tp], vcvtq_f32_s32(p[4 + tp]), vmulq_f32(d1, dp));
        }
    }
    tile_store(f, 4, out);
}

static int g_tile8 = 1;  // the 4 x 8 tiles (0: 4 x 4 only, for A/B tests)
void kernel_set_tile8(int on) { g_tile8 = on; }

// rows [r0, r1) of item `it` against its nt tokens; acts[t] are the token rows of activations. Returns the first row
// not done (rows past the last multiple of 4, or all of them for types without a GEMM path).
static int64_t gemm_rows(const mv_item *it, const uint8_t *const *acts, int nt, int form, int64_t r0, int64_t r1) {
    const weight *w = it->w;
    const int64_t nc = w->ncols, ldy = it->ldy ? it->ldy : w->nrows;
    if (nc > GEMM_MAX_COLS) return r0;
    if (!g_panel) {
        g_panel = (gemm_panel *)_aligned_malloc(sizeof(gemm_panel), 64);
        if (!g_panel) return r0;
    }
    gemm_panel *P = g_panel;
    const int64_t nb = form == ACT_Q8_K ? nc / QK_K : nc / QK8_0;
    int64_t r = r0;
    for (; r + 4 <= r1; r += 4) {
        for (int k = 0; k < 4; k++)
            if (!panel_decode(P, k, w->type, w->data + (size_t)(r + k) * w->row_bytes, nc)) return r;
        if (g_gemm == 2) continue;  // timing of the panel decoding alone (--gemm-bench)
        int t = 0;
        if (g_tile8)
            for (; nt - t > 4; t += 8) {  // 5 to 7 tokens left: one 8-token tile with repeats beats two 4-token tiles
                const uint8_t *a8[8];
                for (int k = 0; k < 8; k++) a8[k] = acts[t + k < nt ? t + k : nt - 1];
                float out[8][4];
                if (form == ACT_Q8_K) gemm_tile_k8(P, (const block_q8_K *const *)a8, nb, out);
                else gemm_tile_08(P, (const block_q8_0 *const *)a8, nb, out);
                for (int k = 0; k < 8 && t + k < nt; k++) memcpy(it->y + (t + k) * ldy + r, out[k], sizeof(float) * 4);
            }
        for (; t < nt; t += 4) {
            const uint8_t *a4[4];
            for (int k = 0; k < 4; k++) a4[k] = acts[t + k < nt ? t + k : nt - 1];  // the last tile repeats a token
            float out[4][4];
            if (form == ACT_Q8_K) gemm_tile_k(P, (const block_q8_K *const *)a4, nb, out);
            else gemm_tile_0(P, (const block_q8_0 *const *)a4, nb, out);
            for (int k = 0; k < 4 && t + k < nt; k++) memcpy(it->y + (t + k) * ldy + r, out[k], sizeof(float) * 4);
        }
    }
    return r;
}

static inline float dot_row(int type, const uint8_t *row, const void *act, int64_t nc) {
    switch (type) {
        case PSW_Q8_0: return dot_q8_0((const block_q8_0 *)row, act, nc);
        case PSW_IQ4_NL: return dot_4bit((const block_iq4_nl *)row, act, nc, kvalues_iq4nl);
        case PSW_Q4_0: return dot_4bit((const block_iq4_nl *)row, act, nc, kvalues_q4_0);
        case PSW_Q5_K: return dot_q5_K((const block_q5_K *)row, act, nc);
        case PSW_Q6_K: return dot_q6_K((const block_q6_K *)row, act, nc);
        case PSW_IQ2_XS: return dot_iq2_xs((const block_iq2_xs *)row, act, nc);
        case PSW_IQ2_KS: return dot_iq2_ks(row, act, nc);
        case PSW_IQ2_K: return dot_iq2_k((const block_iq2_k *)row, act, nc);
        case PSW_IQ3_XXS: return dot_iq3_xxs((const block_iq3_xxs *)row, act, nc);
    }
    return 0.f;
}

// F32 weights (the router) against GEMM_MIN or more tokens: 4 rows x 4 tokens per tile, the x rows read once per tile
static int f32_rows(const mv_item *it, int nt, int64_t r0, int64_t r1) {
    const weight *w = it->w;
    const int64_t nc = w->ncols, ldx = it->ldx ? it->ldx : nc, ldy = it->ldy ? it->ldy : w->nrows;
    if (nc % 4 || (r1 - r0) % 4) return 0;
    for (int64_t r = r0; r < r1; r += 4) {
        const float *wr = (const float *)(w->data + (size_t)r * w->row_bytes);
        for (int t = 0; t < nt; t += 4) {
            const float *x[4];
            for (int k = 0; k < 4; k++) {
                const int tk = t + k < nt ? t + k : nt - 1;
                x[k] = it->x + (it->rows ? it->rows[tk] : tk) * ldx;
            }
            float32x4_t acc[4][4];
            for (int i = 0; i < 4; i++)
                for (int k = 0; k < 4; k++) acc[i][k] = vdupq_n_f32(0);
            for (int64_t j = 0; j < nc; j += 4) {
                const float32x4_t x0 = vld1q_f32(x[0] + j), x1 = vld1q_f32(x[1] + j), x2 = vld1q_f32(x[2] + j),
                                  x3 = vld1q_f32(x[3] + j);
                for (int i = 0; i < 4; i++) {
                    const float32x4_t wv = vld1q_f32(wr + (size_t)i * nc + j);
                    acc[i][0] = vfmaq_f32(acc[i][0], wv, x0);
                    acc[i][1] = vfmaq_f32(acc[i][1], wv, x1);
                    acc[i][2] = vfmaq_f32(acc[i][2], wv, x2);
                    acc[i][3] = vfmaq_f32(acc[i][3], wv, x3);
                }
            }
            for (int k = 0; k < 4 && t + k < nt; k++)
                for (int i = 0; i < 4; i++) it->y[(t + k) * ldy + r + i] = vaddvq_f32(acc[i][k]);
        }
    }
    return 1;
}

int kernel_rows(const mv_item *it, int64_t r0, int64_t r1) {
    const weight *w = it->w;
    const int form = act_form(w->type);
    const int nt = it->n > 1 ? it->n : 1;
    if (w->type == PSW_F32 && nt >= GEMM_MIN && g_gemm) return f32_rows(it, nt, r0, r1);
    if (form < 0) return 0;
    const uint8_t *act = NULL;
    const float *dq = NULL;
    size_t astride = 0;
    for (int s = 0; s < n_slots; s++)
        if (S[s].x == it->x && S[s].form == form && S[s].n >= item_rows(it))
            act = S[s].buf, astride = S[s].row_bytes, dq = S[s].dq;
    if (!act) return 0;
    const uint8_t *acts[PSL_MAX_BATCH];
    for (int t = 0; t < nt; t++) acts[t] = act + (size_t)(it->rows ? it->rows[t] : t) * astride;
    const int64_t nc = w->ncols, ldy = it->ldy ? it->ldy : w->nrows;
    float *y = it->y;
    int64_t r = r0;
    if (nt >= GEMM_MIN && g_gemm) {
        r = gemm_rows(it, acts, nt, form, r0, r1);
        if (r == r1) return 1;
    }
    const uint8_t *row = w->data + (size_t)r * w->row_bytes;
    // the Q8_0 kernels read the float scales of 4 consecutive tokens: with row indirection, one token at a time
    if (it->rows && form == ACT_Q8_0) {
        for (; r < r1; r++, row += w->row_bytes)
            for (int t = 0; t < nt; t++) y[t * ldy + r] = dot_row(w->type, row, acts[t], nc);
        return 1;
    }
    if (nt == 1) {
        if (w->type == PSW_IQ2_XS) {
            for (; r + 2 <= r1; r += 2, row += 2 * w->row_bytes)
                dot_iq2_xs_x2((const block_iq2_xs *)row, (const block_iq2_xs *)(row + w->row_bytes),
                              (const block_q8_K *)acts[0], nc, y + r);
        } else if (w->type == PSW_IQ2_KS) {
            for (; r + 2 <= r1; r += 2, row += 2 * w->row_bytes)
                dot_iq2_ks_x2(row, row + w->row_bytes, (const block_q8_K *)acts[0], nc, y + r);
        } else if (w->type == PSW_IQ2_K) {
            for (; r + 2 <= r1; r += 2, row += 2 * w->row_bytes)
                dot_iq2_k_x2((const block_iq2_k *)row, (const block_iq2_k *)(row + w->row_bytes),
                             (const block_q8_K *)acts[0], nc, y + r);
        }
        for (; r < r1; r++, row += w->row_bytes) y[r] = dot_row(w->type, row, acts[0], nc);
        return 1;
    }
    // several tokens: each weight row is read from memory once and used for all of them
    for (; r < r1; r++, row += w->row_bytes) {
        switch (w->type) {
            case PSW_IQ2_XS: dot_iq2_xs_mt((const block_iq2_xs *)row, acts, nt, nc, y + r, ldy); break;
            case PSW_IQ2_KS: dot_iq2_ks_mt(row, acts, nt, nc, y + r, ldy); break;
            case PSW_IQ2_K: dot_iq2_k_mt((const block_iq2_k *)row, acts, nt, nc, y + r, ldy); break;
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
