// Kernel throughput: matrix-vector products over large weight sets of each type, reported in GB/s of weights read.
#include "bench.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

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
    sets[4].label = "expert gate_up, 4 layers (IQ2_XS)";
    sets[5].label = "expert down, 4 layers (IQ4_NL)";
    for (int il = 0; il < (int)m->hp.n_layer; il++) {
        layer *L = &m->L[il];
        if (sets[1].n < 62) sets[1].w[sets[1].n++] = L->wq, sets[1].w[sets[1].n++] = L->wo;
        if (L->wk.type == 14) sets[2].w[sets[2].n++] = L->wk;
        if (L->ffn_down.type == 8) sets[3].w[sets[3].n++] = L->ffn_down;
        if (il < 4 && L->gate_up_exps.type == 17) sets[4].w[sets[4].n++] = L->gate_up_exps;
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
