#include "ops.h"

#include <arm_neon.h>
#include <math.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include "kernels.h"
#include "pool.h"
#include "quants.h"

static int g_mode = 1;

void matvec_set_mode(int mode) { g_mode = mode; }

// Work is cut into chunks of rows of roughly equal byte size and handed out through an atomic counter, so that items
// of different weight types (a dense Q8_0 row costs several expert rows) do not leave threads idle.
typedef struct {
    const mv_item *it;
    int64_t r0, r1;
} mv_chunk;

#define MAX_CHUNKS 4096

static struct {
    mv_chunk chunks[MAX_CHUNKS];
    int n_chunks;
    _Alignas(64) atomic_int next;
} J;

static void run_chunk(const mv_chunk *c) {
    const mv_item *it = c->it;
    if (g_mode == 0 || !kernel_rows(it, c->r0, c->r1)) {
        const int nt = it->n > 1 ? it->n : 1;
        const int64_t ldx = it->ldx ? it->ldx : it->w->ncols, ldy = it->ldy ? it->ldy : it->w->nrows;
        for (int64_t r = c->r0; r < c->r1; r++) {
            const uint8_t *row = it->w->data + (size_t)r * it->w->row_bytes;
            for (int t = 0; t < nt; t++) {
                const float *x = it->x + (it->rows ? it->rows[t] : t) * ldx;
                it->y[t * ldy + r] = it->w->type == 0 ? vec_dot_f32((const float *)row, x, (int)it->w->ncols)
                                                      : dot_row_ref(it->w->type, row, x, it->w->ncols);
            }
        }
    }
}

// --profile statistics: time spent quantizing activations, and the mean time threads wait for the last one
static int g_stats;
static double st_prep, st_idle, st_total;
static int64_t mv_done[64];

static inline int64_t ticks(void) {
    LARGE_INTEGER t;
    QueryPerformanceCounter(&t);
    return t.QuadPart;
}

void matvec_stats(int on) { g_stats = on; }

void matvec_stats_get(double *prep, double *idle, double *total) {
    *prep = st_prep, *idle = st_idle, *total = st_total;
    st_prep = st_idle = st_total = 0;
}

static void mv_worker(void *arg, int ith, int nth) {
    (void)arg, (void)nth;
    for (;;) {
        const int c = atomic_fetch_add_explicit(&J.next, 1, memory_order_relaxed);
        if (c >= J.n_chunks) break;
        run_chunk(&J.chunks[c]);
    }
    if (g_stats && ith < 64) mv_done[ith] = ticks();
}

// relative cost of one row of an item: its bytes for up to 4 tokens (the row kernels read each row once), and
// growing with the tokens in the GEMM (decode once, then compute per token)
static double row_cost(const mv_item *it) {
    const int nt = it->n > 1 ? it->n : 1;
    return (double)it->w->row_bytes * (nt >= 5 ? (2 + nt) / 4.0 : 1.0);
}

void matvec_multi(const mv_item *items, int n) {
    double total = 0;
    for (int i = 0; i < n; i++) total += (double)items[i].w->nrows * row_cost(&items[i]);
    // about 16 chunks per thread, at least 16 KB of weights each
    double target = total / ((double)pool_size() * 16);
    if (target < (16 << 10)) target = 16 << 10;
    // items with the costliest rows first, so that the last chunks handed out are cheap ones
    int order[2 + 512];
    const int no = n < (int)(sizeof order / sizeof order[0]) ? n : (int)(sizeof order / sizeof order[0]);
    for (int i = 0; i < no; i++) order[i] = i;
    for (int i = 1; i < no; i++)
        for (int k = i; k > 0 && row_cost(&items[order[k]]) > row_cost(&items[order[k - 1]]); k--) {
            const int tmp = order[k];
            order[k] = order[k - 1];
            order[k - 1] = tmp;
        }
    J.n_chunks = 0;
    for (int oi = 0; oi < n; oi++) {
        const int i = oi < no ? order[oi] : oi;
        const weight *w = items[i].w;
        int64_t rows = (int64_t)(target / row_cost(&items[i]));
        rows = rows < 4 ? 4 : rows & ~(int64_t)3;
        for (int64_t r = 0; r < w->nrows; r += rows) {
            if (J.n_chunks == MAX_CHUNKS) {  // cannot happen: at most 16 per thread plus one per item
                fprintf(stderr, "matvec_multi: too many chunks\n");
                exit(1);
            }
            J.chunks[J.n_chunks++] = (mv_chunk){&items[i], r, r + rows < w->nrows ? r + rows : w->nrows};
        }
    }
    atomic_store_explicit(&J.next, 0, memory_order_relaxed);
    const int64_t t0 = g_stats ? ticks() : 0;
    if (g_mode == 1) kernel_prepare(items, n);  // quantize the activations once per distinct input
    const int64_t t1 = g_stats ? ticks() : 0;
    pool_run(mv_worker, NULL);
    if (g_stats) {
        LARGE_INTEGER f;
        QueryPerformanceFrequency(&f);
        const int nth = pool_size() < 64 ? pool_size() : 64;
        int64_t last = 0;
        double sum = 0;
        for (int i = 0; i < nth; i++) last = mv_done[i] > last ? mv_done[i] : last;
        for (int i = 0; i < nth; i++) sum += (double)(last - mv_done[i]);
        st_prep += (double)(t1 - t0) / f.QuadPart;
        st_idle += sum / nth / f.QuadPart;
        st_total += (double)(ticks() - t0) / f.QuadPart;
    }
}

float vec_dot_f32(const float *a, const float *b, int n) {
    float32x4_t s0 = vdupq_n_f32(0), s1 = vdupq_n_f32(0), s2 = vdupq_n_f32(0), s3 = vdupq_n_f32(0);
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        s0 = vfmaq_f32(s0, vld1q_f32(a + i), vld1q_f32(b + i));
        s1 = vfmaq_f32(s1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
        s2 = vfmaq_f32(s2, vld1q_f32(a + i + 8), vld1q_f32(b + i + 8));
        s3 = vfmaq_f32(s3, vld1q_f32(a + i + 12), vld1q_f32(b + i + 12));
    }
    float s = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
    for (; i < n; i++) s += a[i] * b[i];
    return s;
}

float vec_dot_f32_f16(const float *a, const uint16_t *b, int n) {
    float32x4_t s0 = vdupq_n_f32(0), s1 = vdupq_n_f32(0);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        const float16x8_t h = vreinterpretq_f16_u16(vld1q_u16(b + i));
        s0 = vfmaq_f32(s0, vld1q_f32(a + i), vcvt_f32_f16(vget_low_f16(h)));
        s1 = vfmaq_f32(s1, vld1q_f32(a + i + 4), vcvt_high_f32_f16(h));
    }
    float s = vaddvq_f32(vaddq_f32(s0, s1));
    for (; i < n; i++) s += a[i] * fp16_to_f32(b[i]);
    return s;
}

void vec_mad_f16(float *y, const uint16_t *x, float s, int n) {
    const float32x4_t vs = vdupq_n_f32(s);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        const float16x8_t h = vreinterpretq_f16_u16(vld1q_u16(x + i));
        vst1q_f32(y + i, vfmaq_f32(vld1q_f32(y + i), vcvt_f32_f16(vget_low_f16(h)), vs));
        vst1q_f32(y + i + 4, vfmaq_f32(vld1q_f32(y + i + 4), vcvt_high_f32_f16(h), vs));
    }
    for (; i < n; i++) y[i] += s * fp16_to_f32(x[i]);
}

void f32_to_f16_row(uint16_t *dst, const float *src, int n) {
    for (int i = 0; i < n; i++) {
        __fp16 h = (__fp16)src[i];
        memcpy(&dst[i], &h, 2);
    }
}

void vec_mad_f32(float *y, const float *x, float s, int n) {
    int i = 0;
    const float32x4_t vs = vdupq_n_f32(s);
    for (; i + 4 <= n; i += 4) vst1q_f32(y + i, vfmaq_f32(vld1q_f32(y + i), vld1q_f32(x + i), vs));
    for (; i < n; i++) y[i] += s * x[i];
}

void vec_scale(float *x, float s, int n) {
    for (int i = 0; i < n; i++) x[i] *= s;
}

void vec_add(float *y, const float *a, const float *b, int n) {
    for (int i = 0; i < n; i++) y[i] = a[i] + b[i];
}

void rmsnorm(float *out, const float *in, const float *w, int n, float eps) {
    const float ss = vec_dot_f32(in, in, n);
    const float scale = 1.0f / sqrtf(ss / n + eps);
    if (w) {
        for (int i = 0; i < n; i++) out[i] = in[i] * scale * w[i];
    } else {
        for (int i = 0; i < n; i++) out[i] = in[i] * scale;
    }
}

void softmax(float *x, int n) {
    float mx = x[0];
    for (int i = 1; i < n; i++) mx = x[i] > mx ? x[i] : mx;
    double sum = 0;
    for (int i = 0; i < n; i++) sum += (x[i] = expf(x[i] - mx));
    const float inv = (float)(1.0 / sum);
    for (int i = 0; i < n; i++) x[i] *= inv;
}

// GELU (tanh approximation) through a table indexed by the f16 bits of the input, as ggml does on the CPU, so that
// the results match llama.cpp bit for bit; it is also faster than tanhf.
static uint16_t gelu_tab[65536];
static int gelu_ready;

static void gelu_init(void) {
    const float c = 0.79788456080286535587989211986876f;
    for (int i = 0; i < 65536; i++) {
        const uint16_t h = (uint16_t)i;
        const float x = fp16_to_f32(h);
        const __fp16 y = (__fp16)(0.5f * x * (1.0f + tanhf(c * x * (1.0f + 0.044715f * x * x))));
        memcpy(&gelu_tab[i], &y, 2);
    }
    gelu_ready = 1;
}

void geglu(float *out, const float *gate, const float *up, int n) {
    if (!gelu_ready) gelu_init();
    for (int i = 0; i < n; i++) {
        const float g = gate[i];
        if (g <= -10.0f) {
            out[i] = 0.0f;
        } else if (g >= 10.0f) {
            out[i] = g * up[i];
        } else {
            const __fp16 h = (__fp16)g;
            uint16_t t;
            memcpy(&t, &h, 2);
            out[i] = fp16_to_f32(gelu_tab[t]) * up[i];
        }
    }
}

void rope_neox(float *x, int n_head, int head_dim, int pos, float base, const float *freq_factors) {
    const int half = head_dim / 2;
    float cs[512], sn[512];
    for (int i = 0; i < half; i++) {
        float theta = (float)pos * powf(base, -2.0f * i / head_dim);
        if (freq_factors) theta /= freq_factors[i];
        cs[i] = cosf(theta);
        sn[i] = sinf(theta);
    }
    for (int h = 0; h < n_head; h++) {
        float *v = x + (size_t)h * head_dim;
        for (int i = 0; i < half; i++) {
            const float x0 = v[i], x1 = v[i + half];
            v[i] = x0 * cs[i] - x1 * sn[i];
            v[i + half] = x0 * sn[i] + x1 * cs[i];
        }
    }
}
