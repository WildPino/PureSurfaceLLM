// Kernel throughput: matrix-vector products over large weight sets of each type, reported in GB/s of weights read.
#include "bench.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include "kernels.h"
#include "ops.h"
#include "pool.h"
#include "quants.h"

static double now_s(void) {
    static LARGE_INTEGER freq;
    LARGE_INTEGER t;
    if (!freq.QuadPart) QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&t);
    return (double)t.QuadPart / (double)freq.QuadPart;
}

typedef struct {
    const char *label;
    weight w[64];
    int n;
} wset;

static void run_set(const wset *s, int reps, int nt) {
    if (s->n == 0) return;
    mv_item it[64];
    float *xs[64], *ys[64];
    double bytes = 0;
    // items with the same row length share one input, as in the model (and the kernels quantize each input once)
    for (int i = 0; i < s->n; i++) {
        xs[i] = NULL;
        for (int k = 0; k < i; k++)
            if (xs[k] && s->w[k].ncols == s->w[i].ncols) {
                xs[i] = xs[k];
                break;
            }
        if (!xs[i]) {
            xs[i] = (float *)malloc(sizeof(float) * s->w[i].ncols * nt);
            for (int64_t j = 0; j < s->w[i].ncols * nt; j++) xs[i][j] = (float)((j * 7919 % 2003) - 1001) / 1001.0f;
        }
        ys[i] = (float *)malloc(sizeof(float) * s->w[i].nrows * nt);
        it[i] = (mv_item){&s->w[i], xs[i], ys[i], nt};
        bytes += (double)s->w[i].nrows * s->w[i].row_bytes;
    }
    double best = 1e9;
    for (int r = 0; r < reps; r++) {
        const double t0 = now_s();
        matvec_multi(it, s->n);
        const double dt = now_s() - t0;
        if (dt < best) best = dt;
    }
    printf("%-34s %d tok %8.1f MB  best %7.2f ms  %6.1f GB/s\n", s->label, nt, bytes / 1e6, best * 1e3,
           bytes / best / 1e9);
    for (int i = 0; i < s->n; i++) {
        int owner = 1;
        for (int k = 0; k < i; k++) owner &= xs[k] != xs[i];
        if (owner) free(xs[i]);
        free(ys[i]);
    }
}

static void empty_job(void *arg, int ith, int nth) { (void)arg, (void)ith, (void)nth; }

void run_kernel_bench(model *m, int reps) {
    {  // cost of one parallel region (wake the workers, wait for all of them)
        LARGE_INTEGER f, a, b;
        QueryPerformanceFrequency(&f);
        for (int i = 0; i < 1000; i++) pool_run(empty_job, NULL);
        QueryPerformanceCounter(&a);
        for (int i = 0; i < 100000; i++) pool_run(empty_job, NULL);
        QueryPerformanceCounter(&b);
        fprintf(stderr, "empty parallel region: %.2f us\n",(double)(b.QuadPart - a.QuadPart) / f.QuadPart * 1e6 / 100000);
    }
    static wset sets[6];
    memset(sets, 0, sizeof sets);
    sets[0].label = "LM head (Q5_K)";
    sets[0].w[sets[0].n++] = m->tok_embd;
    sets[1].label = "attn_q+attn_output, 30 layers";
    sets[2].label = "attn_k, 30 layers (Q6_K)";
    sets[3].label = "ffn_down dense, 30 layers (Q8_0)";
    sets[4].label = "expert gate_up, 4 layers (IQ2_*)";
    sets[5].label = "expert down, 4 layers (IQ4_NL)";
    for (int il = 0; il < (int)m->hp.n_layer; il++) {
        layer *L = &m->L[il];
        if (sets[1].n < 62) sets[1].w[sets[1].n++] = L->wq, sets[1].w[sets[1].n++] = L->wo;
        if (L->wk.type == 14) sets[2].w[sets[2].n++] = L->wk;
        if (L->ffn_down.type == 8) sets[3].w[sets[3].n++] = L->ffn_down;
        if (il < 4 && (L->gate_up_exps.type == PSW_IQ2_XS || L->gate_up_exps.type == PSW_IQ2_K ||
                         L->gate_up_exps.type == PSW_IQ2_KS))
            sets[4].w[sets[4].n++] = L->gate_up_exps;
        if (il < 4 && L->down_exps.type == 20) sets[5].w[sets[5].n++] = L->down_exps;
    }
    for (int i = 0; i < 6; i++)
        for (int nt = 1; nt <= 4; nt++) run_set(&sets[i], reps, nt);

    // the gate/up step of decoding: one dispatch per layer with the dense gate and up and 8 expert slices
    const int E = (int)m->hp.n_embd, n_ffe = (int)m->hp.n_ff_exp;
    float *x = (float *)malloc(sizeof(float) * E), *y = (float *)malloc(sizeof(float) * 32 * 2 * n_ffe);
    for (int j = 0; j < E; j++) x[j] = (float)((j * 7919 % 2003) - 1001) / 1001.0f;
    for (int mode = 0; mode < 3; mode++) {  // 0: dense + experts, 1: experts only, 2: dense only
        double best = 1e9, bytes = 0;
        for (int r = 0; r < reps * 4; r++) {
            bytes = 0;
            const double t0 = now_s();
            for (int il = 0; il < (int)m->hp.n_layer; il++) {
                layer *L = &m->L[il];
                weight eg[8];
                mv_item it[10];
                int n = 0;
                if (mode != 1) {
                    it[n++] = (mv_item){&L->ffn_gate, x, y + (size_t)16 * 2 * n_ffe};
                    it[n++] = (mv_item){&L->ffn_up, x, y + (size_t)24 * 2 * n_ffe};
                }
                for (int k = 0; mode != 2 && k < 8; k++) {
                    eg[k] = L->gate_up_exps;
                    eg[k].nrows = 2 * n_ffe;
                    eg[k].data += (size_t)((il * 37 + k * 16) % 128) * eg[k].nrows * eg[k].row_bytes;
                    it[n++] = (mv_item){&eg[k], x, y + (size_t)k * 2 * n_ffe};
                }
                for (int k = 0; k < n; k++) bytes += (double)it[k].w->nrows * it[k].w->row_bytes;
                matvec_multi(it, n);
            }
            const double dt = now_s() - t0;
            if (dt < best) best = dt;
        }
        static const char *names[3] = {"decode gate/up (dense + 8 experts)", "decode gate/up, experts only",
                                       "decode gate/up, dense only"};
        printf("%-34s       %8.1f MB  best %7.2f ms  %6.1f GB/s\n", names[mode], bytes / 1e6, best * 1e3,
               bytes / best / 1e9);
    }
    free(x);
    free(y);
}

// The GEMM (batches of 5+ tokens) against the row kernels on the same inputs, per weight type: the largest
// difference relative to the largest output.
void run_gemm_check(model *m) {
    const layer *L = &m->L[0];
    const weight *ws[] = {&m->tok_embd, &L->wq, &L->wo, &L->wk, &L->ffn_gate, &L->ffn_down, &L->gate_up_exps,
                          &L->down_exps, &m->L[29].gate_up_exps, &L->router};
    const char *names[] = {"tok_embd", "wq", "wo", "wk", "ffn_gate", "ffn_down", "gate_up_exps", "down_exps",
                           "gate_up_exps L29", "router (F32)"};
    for (int nt = 5; nt <= 9; nt += 4)
        for (size_t k = 0; k < sizeof ws / sizeof ws[0]; k++) {
            weight w = *ws[k];
            if (w.nrows > 1024) w.nrows = 1024;
            float *x = (float *)malloc(sizeof(float) * w.ncols * nt);
            float *y0 = (float *)malloc(sizeof(float) * w.nrows * nt), *y1 = (float *)malloc(sizeof(float) * w.nrows * nt);
            for (int t = 0; t < nt; t++)
                for (int64_t j = 0; j < w.ncols; j++)
                    x[t * w.ncols + j] = (float)(((j + 31 * t) * 7919 % 2003) - 1001) / 1001.0f * (1 + t % 3);
            mv_item it = {&w, x, y0, nt};
            kernel_set_gemm(0);
            matvec_multi(&it, 1);
            it.y = y1;
            kernel_set_gemm(1);
            matvec_multi(&it, 1);
            double dmax = 0, ymax = 0;
            for (int64_t i = 0; i < w.nrows * nt; i++) {
                const double d = y1[i] - y0[i];
                dmax = d < 0 ? (-d > dmax ? -d : dmax) : (d > dmax ? d : dmax);
                ymax = y0[i] < 0 ? (-y0[i] > ymax ? -y0[i] : ymax) : (y0[i] > ymax ? y0[i] : ymax);
            }
            printf("gemm check %-18s type %2d  %d tokens  max |diff| %.3g  max |y| %.3g  rel %.2g\n", names[k], w.type, nt,
                   dmax, ymax, dmax / ymax);
            free(x), free(y0), free(y1);
        }
}

// GEMM throughput (batches of many tokens, as in prefill), in multiply-adds per second
void run_gemm_bench(model *m) {
    const layer *L = &m->L[0];
    struct {
        const char *name;
        const weight *w;
        int64_t rows;
        int nt;
    } cases[] = {{"ffn_gate 4 rows (quantize)", &L->ffn_gate, 4, 128}, {"ffn_down 4 rows (quantize)", &L->ffn_down, 4, 128},
                 {"ffn_gate (Q5_K)", &L->ffn_gate, 0, 128}, {"wq (Q5_K)", &L->wq, 0, 128},
                 {"wk (Q6_K)", &L->wk, 0, 128}, {"ffn_down (Q8_0)", &L->ffn_down, 0, 128},
                 {"4 experts gate_up", &L->gate_up_exps, 4 * 2 * 704, 8},
                 {"4 experts gate_up", &L->gate_up_exps, 4 * 2 * 704, 32},
                 {"4 experts down (IQ4_NL)", &L->down_exps, 4 * 2816, 8},
                 {"4 experts down (IQ4_NL)", &L->down_exps, 4 * 2816, 32}};
    for (size_t k = 0; k < sizeof cases / sizeof cases[0]; k++) {
        weight w = *cases[k].w;
        if (cases[k].rows) w.nrows = cases[k].rows;
        const int nt = cases[k].nt;
        float *x = (float *)malloc(sizeof(float) * w.ncols * nt), *y = (float *)malloc(sizeof(float) * w.nrows * nt);
        for (int64_t j = 0; j < w.ncols * nt; j++) x[j] = (float)((j * 7919 % 2003) - 1001) / 1001.0f;
        mv_item it = {&w, x, y, nt};
        double best[2] = {1e9, 1e9};
        for (int r = 0; r < 40; r++) {  // 8-token and 4-token tiles alternated
            kernel_set_tile8(r % 2 == 0);
            const double t0 = now_s();
            matvec_multi(&it, 1);
            const double dt = now_s() - t0;
            if (dt < best[r % 2]) best[r % 2] = dt;
        }
        kernel_set_tile8(1);
        double bd = 1e9;  // the panel decoding alone (with the activation quantization and dispatch)
        kernel_set_gemm(2);
        for (int r = 0; r < 20; r++) {
            const double t0 = now_s();
            matvec_multi(&it, 1);
            const double dt = now_s() - t0;
            if (dt < bd) bd = dt;
        }
        kernel_set_gemm(1);
        const double macs = (double)w.nrows * w.ncols * nt;
        printf("gemm %-28s %5lld x %5lld, %3d tokens: %7.3f ms  %6.1f GMAC/s (4-token tiles %6.1f), decoding alone "
               "%.3f ms\n", cases[k].name, (long long)w.nrows, (long long)w.ncols, nt, best[0] * 1e3,
               macs / best[0] / 1e9, macs / best[1] / 1e9, bd * 1e3);
        free(x), free(y);
    }
}

#include <arm_neon.h>
// peak throughput of independent SMMLA and SDOT instructions on one core (operands stay in registers)
void run_peak_bench(void) {
    int8x16_t a = vdupq_n_s8(1), b = vdupq_n_s8(2);
    int32x4_t acc[16];
    for (int k = 0; k < 16; k++) acc[k] = vdupq_n_s32(k);
    const long n = 50000000;
    for (int pass = 0; pass < 2; pass++) {
        double t0 = now_s();
        for (long i = 0; i < n; i++) {
            for (int k = 0; k < 16; k++) acc[k] = pass ? vdotq_s32(acc[k], a, b) : vmmlaq_s32(acc[k], a, b);
            __asm__ volatile("" : "+w"(a), "+w"(b));
        }
        const double dt = now_s() - t0;
        int32x4_t s = acc[0];
        for (int k = 1; k < 16; k++) s = vaddq_s32(s, acc[k]);
        printf("%s: %.3f ns per instruction, %.1f G instructions/s (%d)\n", pass ? "SDOT" : "SMMLA", dt / (n * 16) * 1e9,
               n * 16 / dt / 1e9, vgetq_lane_s32(s, 0));
    }
}

// small pseudo-random cache contents, f16 or 8-bit
static void fill_cache(const layer *L) {
    const size_t n = (size_t)L->kv_len * L->n_kv * L->head_dim;
    for (size_t i = 0; i < n; i++) {
        const float a = (float)((i * 7919) % 2001 - 1000) / 4000.0f, b = (float)((i * 104729) % 2001 - 1000) / 4000.0f;
        if (L->kq) {
            L->kq[i] = (int8_t)(a * 500), L->vq[i] = (int8_t)(b * 500);
        } else {
            const __fp16 ha = (__fp16)a, hb = (__fp16)b;
            memcpy(&L->k_cache[i], &ha, 2);
            memcpy(&L->v_cache[i], &hb, 2);
        }
    }
    if (L->kq) {
        const __fp16 d = (__fp16)(1.0f / 500);
        for (size_t i = 0; i < n / 32; i++) memcpy(&L->kd[i], &d, 2), memcpy(&L->vd[i], &d, 2);
    }
}

// decode attention (one token against the cache) on a sliding-window layer and a global layer, at several depths,
// with the cache filled with small random values: time per call, the cache bytes it reads, and the multiply-adds
void run_att_bench(model *m) {
    const int nh = (int)m->hp.n_head;
    for (int pass = 0; pass < 2; pass++) {
        const layer *L = NULL;
        for (int il = 0; il < (int)m->hp.n_layer && !L; il++)
            if (m->L[il].swa == (pass == 0)) L = &m->L[il];
        if (!L) continue;
        const int hd = L->head_dim, nkv = L->n_kv;
        fill_cache(L);
        float *q = (float *)malloc(sizeof(float) * nh * hd), *out = (float *)malloc(sizeof(float) * nh * hd);
        for (int i = 0; i < nh * hd; i++) q[i] = (float)((i * 31) % 17 - 8) / 8.0f;
        const int depths[] = {1024, 4096, 16384, 32768};
        for (size_t d = 0; d < sizeof depths / sizeof depths[0]; d++) {
            const int n_pos = depths[d] < L->window ? depths[d] : L->window;
            if (n_pos > L->kv_len || (pass == 0 && d > 0)) continue;
            double best = 1e9;
            for (int r = 0; r < 30; r++) {
                const double t0 = now_s();
                model_attention(L, nh, 0, n_pos - 1, q, out);
                const double dt = now_s() - t0;
                if (dt < best) best = dt;
            }
            const double bytes = 2.0 * n_pos * nkv * hd * (L->kq ? 1.0625 : 2), fma = 2.0 * n_pos * nh * hd;
            printf("attention %s layer (%d kv heads x %d): %6d positions %8.3f ms  %6.1f GB/s  %6.1f GFMA/s\n",
                   pass == 0 ? "sliding-window" : "global", nkv, hd, n_pos, best * 1e3, bytes / best / 1e9,
                   fma / best / 1e9);
        }
        free(q), free(out);
    }
}

// one decode step's attention over all layers (each with its own cache, filled), at a given depth: per-token cost
void run_att_bench_all(model *m, int depth) {
    const int nh = (int)m->hp.n_head;
    float *q = (float *)malloc(sizeof(float) * nh * 512), *out = (float *)malloc(sizeof(float) * nh * 512);
    for (int i = 0; i < nh * 512; i++) q[i] = (float)((i * 31) % 17 - 8) / 8.0f;
    for (int il = 0; il < (int)m->hp.n_layer; il++) {
        fill_cache(&m->L[il]);
    }
    double best = 1e9, swa_s = 0, glob_s = 0;
    for (int r = 0; r < 10; r++) {
        double t_swa = 0, t_glob = 0;
        const double t0 = now_s();
        for (int il = 0; il < (int)m->hp.n_layer; il++) {
            const layer *L = &m->L[il];
            const int pos = depth - 1, lo = L->swa && pos - L->window + 1 > 0 ? pos - L->window + 1 : 0;
            const double a = now_s();
            model_attention(L, nh, lo, pos, q, out);
            const double b = now_s() - a;
            if (L->swa) t_swa += b;
            else t_glob += b;
        }
        const double dt = now_s() - t0;
        if (dt < best) best = dt, swa_s = t_swa, glob_s = t_glob;
    }
    printf("attention, all layers, depth %d: %.3f ms per token (sliding-window layers %.3f, global layers %.3f)\n", depth,
           best * 1e3, swa_s * 1e3, glob_s * 1e3);
    free(q), free(out);
}
