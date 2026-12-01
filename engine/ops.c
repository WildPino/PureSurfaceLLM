#include "ops.h"

#include <arm_neon.h>
#include <math.h>
#include <string.h>

#include "kernels.h"
#include "pool.h"
#include "quants.h"

static int g_mode = 1;

void matvec_set_mode(int mode) { g_mode = mode; }

typedef struct {
    const mv_item *items;
    int n;
    int64_t total_rows;
} mv_job;

static void mv_worker(void *arg, int ith, int nth) {
    const mv_job *j = arg;
    // split the flattened rows in nth contiguous chunks, rounded to 4 rows for the kernels
    int64_t r0 = (j->total_rows * ith / nth) & ~(int64_t)3;
    int64_t r1 = ith == nth - 1 ? j->total_rows : (j->total_rows * (ith + 1) / nth) & ~(int64_t)3;
    int64_t base = 0;
    for (int i = 0; i < j->n && r0 < r1; i++) {
        const mv_item *it = &j->items[i];
        const int64_t nr = it->w->nrows;
        if (r0 < base + nr) {
            const int64_t a = r0 - base, b = (r1 < base + nr ? r1 : base + nr) - base;
            if (g_mode == 0 || !kernel_rows(it->w, it->x, it->y, a, b)) {
                for (int64_t r = a; r < b; r++) {
                    const uint8_t *row = it->w->data + (size_t)r * it->w->row_bytes;
                    it->y[r] = it->w->type == 0 ? vec_dot_f32((const float *)row, it->x, (int)it->w->ncols)
                                                : dot_row_ref(it->w->type, row, it->x, it->w->ncols);
                }
            }
            r0 = base + b;
        }
        base += nr;
    }
}

void matvec_multi(const mv_item *items, int n) {
    mv_job j = {items, n, 0};
    for (int i = 0; i < n; i++) j.total_rows += items[i].w->nrows;
    if (g_mode == 1) kernel_prepare(items, n);  // quantize the activations once per distinct input
    pool_run(mv_worker, &j);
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

void geglu(float *out, const float *gate, const float *up, int n) {
    const float c = 0.7978845608028654f;  // sqrt(2 / pi)
    for (int i = 0; i < n; i++) {
        const float g = gate[i];
        out[i] = 0.5f * g * (1.0f + tanhf(c * g * (1.0f + 0.044715f * g * g))) * up[i];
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
