#include "gemma4.h"

#include <arm_neon.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "ops.h"
#include "pool.h"
#include "quants.h"
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

// ---------------------------------------------------------------------------------------------------------------
// loading

static const psw_tensor *need(model *m, const char *name) {
    const psw_tensor *t = psw_find(&m->f, name);
    if (!t) {
        fprintf(stderr, "missing tensor %s\n", name);
        exit(1);
    }
    return t;
}

static weight get_weight(model *m, const char *name, int optional) {
    weight w = {0};
    const psw_tensor *t = psw_find(&m->f, name);
    if (!t) {
        if (optional) return w;
        fprintf(stderr, "missing tensor %s\n", name);
        exit(1);
    }
    w.type = (int)t->type;
    w.ncols = (int64_t)t->ne[0];
    w.nrows = (int64_t)(t->ne[1] * t->ne[2] * t->ne[3]);
    w.row_bytes = row_bytes(w.type, w.ncols);
    w.data = psw_data(&m->f, t);
    return w;
}

static const float *get_f32(model *m, const char *name) {
    const psw_tensor *t = need(m, name);
    if (t->type != PSW_F32) {
        fprintf(stderr, "%s: expected F32\n", name);
        exit(1);
    }
    return (const float *)psw_data(&m->f, t);
}

static float *alloc_f32(size_t n) {
    float *p = (float *)_aligned_malloc(n * sizeof(float), 64);
    if (!p) {
        fprintf(stderr, "out of memory (%zu floats)\n", n);
        exit(1);
    }
    memset(p, 0, n * sizeof(float));
    return p;
}

int model_load(model *m, const char *path, int max_ctx) {
    memset(m, 0, sizeof(*m));
    if (psw_open(&m->f, path) != 0) return -1;
    m->hp = m->f.hdr->hp;
    const psw_hparams *hp = &m->hp;
    m->max_ctx = max_ctx;
    char nm[PSW_NAME_LEN];

    m->tok_embd = get_weight(m, "token_embd.weight", 0);
    m->output_norm = get_f32(m, "output_norm.weight");
    m->rope_freqs = get_f32(m, "rope_freqs.weight");

    for (uint32_t il = 0; il < hp->n_layer; il++) {
        layer *L = &m->L[il];
#define W(field, suffix, opt) snprintf(nm, sizeof nm, "blk.%u." suffix, il), L->field = get_weight(m, nm, opt)
#define F(field, suffix) snprintf(nm, sizeof nm, "blk.%u." suffix, il), L->field = get_f32(m, nm)
        W(wq, "attn_q.weight", 0);
        W(wk, "attn_k.weight", 0);
        W(wv, "attn_v.weight", 1);
        W(wo, "attn_output.weight", 0);
        F(attn_norm, "attn_norm.weight");
        F(q_norm, "attn_q_norm.weight");
        F(k_norm, "attn_k_norm.weight");
        F(post_attn_norm, "post_attention_norm.weight");
        W(ffn_gate, "ffn_gate.weight", 0);
        W(ffn_up, "ffn_up.weight", 0);
        W(ffn_down, "ffn_down.weight", 0);
        F(ffn_norm, "ffn_norm.weight");
        F(post_ffw_norm_1, "post_ffw_norm_1.weight");
        F(pre_ffw_norm_2, "pre_ffw_norm_2.weight");
        F(post_ffw_norm_2, "post_ffw_norm_2.weight");
        F(post_ffw_norm, "post_ffw_norm.weight");
        W(router, "ffn_gate_inp.weight", 0);
        F(router_scale, "ffn_gate_inp.scale");
        W(gate_up_exps, "ffn_gate_up_exps.weight", 0);
        W(down_exps, "ffn_down_exps.weight", 0);
        F(down_exps_scale, "ffn_down_exps.scale");
        snprintf(nm, sizeof nm, "blk.%u.layer_output_scale.weight", il);
        const psw_tensor *os = psw_find(&m->f, nm);
        L->out_scale = os ? *(const float *)psw_data(&m->f, os) : 1.0f;
#undef W
#undef F
        L->swa = hp->is_swa[il];
        L->n_kv = (int)hp->n_head_kv[il];
        L->head_dim = (int)(L->swa ? hp->head_dim_swa : hp->head_dim_full);
        L->kv_len = L->swa ? (int)hp->swa_window : max_ctx;
        if (L->kv_len > max_ctx) L->kv_len = max_ctx;
        const size_t kv_n = (size_t)L->kv_len * L->n_kv * L->head_dim;
        L->k_cache = (uint16_t *)alloc_f32((kv_n + 1) / 2);
        L->v_cache = (uint16_t *)alloc_f32((kv_n + 1) / 2);
    }

    const size_t E = hp->n_embd, HQ = (size_t)hp->n_head * hp->head_dim_full;
    m->x = alloc_f32(E);
    m->h = alloc_f32(E);
    m->q = alloc_f32(HQ);
    m->k = alloc_f32(HQ);
    m->v = alloc_f32(HQ);
    m->att = alloc_f32(HQ);
    m->a = alloc_f32(E);
    m->x1 = alloc_f32(E);
    m->mlp_g = alloc_f32(hp->n_ff);
    m->mlp_u = alloc_f32(hp->n_ff);
    m->mlp = alloc_f32(E);
    m->moe_in = alloc_f32(E);
    m->router_in = alloc_f32(E);
    m->router_logits = alloc_f32(hp->n_expert);
    m->eg = alloc_f32((size_t)hp->n_expert_used * 2 * hp->n_ff_exp);
    m->ed = alloc_f32((size_t)hp->n_expert_used * E);
    m->moe = alloc_f32(E);
    m->logits = alloc_f32(hp->n_vocab);

    // vocab: n_vocab x (u32 len, bytes)
    m->tok_text = (const char **)malloc(sizeof(char *) * hp->n_vocab);
    m->tok_len = (uint32_t *)malloc(sizeof(uint32_t) * hp->n_vocab);
    const uint8_t *p = m->f.base + m->f.hdr->vocab_offset;
    for (uint32_t i = 0; i < hp->n_vocab; i++) {
        memcpy(&m->tok_len[i], p, 4);
        m->tok_text[i] = (const char *)p + 4;
        p += 4 + m->tok_len[i];
    }
    return 0;
}

void model_free(model *m) {
    for (uint32_t il = 0; il < m->hp.n_layer; il++) {
        _aligned_free(m->L[il].k_cache);
        _aligned_free(m->L[il].v_cache);
    }
    float *bufs[] = {m->x, m->h, m->q, m->k, m->v, m->att, m->a, m->x1, m->mlp_g, m->mlp_u, m->mlp, m->moe_in,
                     m->router_in, m->router_logits, m->eg, m->ed, m->moe, m->logits};
    for (size_t i = 0; i < sizeof bufs / sizeof bufs[0]; i++) _aligned_free(bufs[i]);
    free((void *)m->tok_text);
    free(m->tok_len);
    psw_close(&m->f);
}

// ---------------------------------------------------------------------------------------------------------------
// dumps (same record format as tools/llama-dump)

static int g_pos;

static void dump(model *m, const char *name, int il, const float *d, int64_t ne0, int64_t ne1) {
    if (!m->dump) return;
    char nm[64];
    if (il >= 0) snprintf(nm, sizeof nm, "%s-%d", name, il);
    else snprintf(nm, sizeof nm, "%s", name);
    const uint32_t len = (uint32_t)strlen(nm);
    const int64_t ne[4] = {ne0, ne1, 1, 1};
    const uint32_t nd = ne1 > 1 ? 2 : 1;
    const uint64_t n = (uint64_t)(ne0 * ne1);
    fwrite(&len, 4, 1, m->dump);
    fwrite(nm, 1, len, m->dump);
    fwrite(&g_pos, 4, 1, m->dump);
    fwrite(&nd, 4, 1, m->dump);
    fwrite(ne, 8, 4, m->dump);
    fwrite(&n, 8, 1, m->dump);
    fwrite(d, 4, n, m->dump);
}

// ---------------------------------------------------------------------------------------------------------------
// attention (one token against the cache), flash-decoding style: a task is one KV head and one block of cache slots,
// it reads every K and V row once for all the query heads that share the KV head, and keeps a partial softmax
// (max, sum, weighted V) that the caller merges. The slots in use are 0 .. n_pos-1 (the order does not matter for
// the softmax): the sliding-window ring holds exactly the last kv_len positions.

#define ATT_MAX_TASKS 128
#define ATT_MAX_GROUP 16

static float att_o[ATT_MAX_TASKS][ATT_MAX_GROUP][512];
static float att_m[ATT_MAX_TASKS][ATT_MAX_GROUP], att_l[ATT_MAX_TASKS][ATT_MAX_GROUP];

typedef struct {
    const layer *L;
    const float *q;  // [n_head][hd], already rounded to f16 precision
    int n_head, n_pos, n_blocks, block;
} attn_job;

// Scores of P consecutive cache rows against the G query heads of one KV head: s[g * ld + t] = q_g . k_t.
// P * G = 8 dot products run side by side, two accumulators each, so the FMAs are not latency bound.
static inline __attribute__((always_inline)) void att_scores(const float *q, const uint16_t *k, size_t k_stride,
                                                              int hd, int P, int G, float *s, int ld) {
    float32x4_t acc[8][2];
    for (int i = 0; i < P * G; i++) acc[i][0] = acc[i][1] = vdupq_n_f32(0);
    for (int i = 0; i < hd; i += 8) {
        for (int p = 0; p < P; p++) {
            const float16x8_t h = vreinterpretq_f16_u16(vld1q_u16(k + p * k_stride + i));
            const float32x4_t k0 = vcvt_f32_f16(vget_low_f16(h)), k1 = vcvt_high_f32_f16(h);
            for (int g = 0; g < G; g++) {
                acc[p * G + g][0] = vfmaq_f32(acc[p * G + g][0], vld1q_f32(q + (size_t)g * hd + i), k0);
                acc[p * G + g][1] = vfmaq_f32(acc[p * G + g][1], vld1q_f32(q + (size_t)g * hd + i + 4), k1);
            }
        }
    }
    for (int p = 0; p < P; p++)
        for (int g = 0; g < G; g++) s[g * ld + p] = vaddvq_f32(vaddq_f32(acc[p * G + g][0], acc[p * G + g][1]));
}

// o_g[c0 .. c0 + C) = sum over t of w_g[t] * v_t[c0 .. c0 + C), for the G heads, with the outputs kept in registers
static inline __attribute__((always_inline)) void att_values(const uint16_t *v, size_t v_stride, int nt, const float *w,
                                                              int ld, int G, int C, int c0, float *o, int hd) {
    float32x4_t acc[16];
    for (int i = 0; i < G * C / 4; i++) acc[i] = vdupq_n_f32(0);
    for (int t = 0; t < nt; t++) {
        const uint16_t *vt = v + t * v_stride + c0;
        float32x4_t vf[8];
        for (int c = 0; c < C / 8; c++) {
            const float16x8_t h = vreinterpretq_f16_u16(vld1q_u16(vt + 8 * c));
            vf[2 * c] = vcvt_f32_f16(vget_low_f16(h));
            vf[2 * c + 1] = vcvt_high_f32_f16(h);
        }
        for (int g = 0; g < G; g++) {
            const float wg = w[g * ld + t];
            for (int c = 0; c < C / 4; c++) acc[g * (C / 4) + c] = vfmaq_n_f32(acc[g * (C / 4) + c], vf[c], wg);
        }
    }
    for (int g = 0; g < G; g++)
        for (int c = 0; c < C / 4; c++) vst1q_f32(o + (size_t)g * 512 + c0 + 4 * c, acc[g * (C / 4) + c]);
    (void)hd;
}

static void attn_worker(void *arg, int ith, int nth) {
    const attn_job *j = arg;
    const layer *L = j->L;
    const int hd = L->head_dim, n_kv = L->n_kv, group = j->n_head / n_kv;
    const size_t stride = (size_t)n_kv * hd;  // between consecutive cache rows of one KV head
    float *s = (float *)_alloca(sizeof(float) * group * (j->block + 4));
    for (int task = ith; task < n_kv * j->n_blocks; task += nth) {
        const int hk = task / j->n_blocks, b = task % j->n_blocks;
        const int t0 = b * j->block, t1 = t0 + j->block < j->n_pos ? t0 + j->block : j->n_pos;
        const int nt = t1 - t0, ld = nt + 4;
        const float *q = j->q + (size_t)hk * group * hd;
        const uint16_t *k = L->k_cache + (size_t)t0 * stride + (size_t)hk * hd;
        const uint16_t *v = L->v_cache + (size_t)t0 * stride + (size_t)hk * hd;
        // scores (attention scale is 1: q_norm and k_norm take its place)
        int t = 0;
        if (group == 2) {
            for (; t + 4 <= nt; t += 4) att_scores(q, k + t * stride, stride, hd, 4, 2, s + t, ld);
            for (; t < nt; t++) att_scores(q, k + t * stride, stride, hd, 1, 2, s + t, ld);
        } else if (group == 8) {
            for (; t < nt; t++) att_scores(q, k + t * stride, stride, hd, 1, 8, s + t, ld);
        } else {
            for (; t < nt; t++)
                for (int g = 0; g < group; g++) s[g * ld + t] = vec_dot_f32_f16(q + (size_t)g * hd, k + t * stride, hd);
        }
        // partial softmax of the block
        for (int g = 0; g < group; g++) {
            float *sg = s + (size_t)g * ld, mx = -INFINITY;
            for (t = 0; t < nt; t++) mx = sg[t] > mx ? sg[t] : mx;
            double sum = 0;
            for (t = 0; t < nt; t++) sum += (sg[t] = expf(sg[t] - mx));
            att_m[task][g] = mx;
            att_l[task][g] = (float)sum;
        }
        // weighted sum of the values
        float *o = att_o[task][0];
        if (group == 2) {
            for (int c0 = 0; c0 < hd; c0 += 32) att_values(v, stride, nt, s, ld, 2, 32, c0, o, hd);
        } else if (group == 8) {
            for (int c0 = 0; c0 < hd; c0 += 8) att_values(v, stride, nt, s, ld, 8, 8, c0, o, hd);
        } else {
            for (int g = 0; g < group; g++) memset(att_o[task][g], 0, sizeof(float) * hd);
            for (t = 0; t < nt; t++)
                for (int g = 0; g < group; g++) vec_mad_f16(att_o[task][g], v + t * stride, s[g * ld + t], hd);
        }
    }
}

static void prof_add(int k);

static void attention(model *m, const layer *L, int pos) {
    const int hd = L->head_dim, n_kv = L->n_kv, nh = (int)m->hp.n_head, group = nh / n_kv;
    const int n_pos = pos + 1 < L->kv_len ? pos + 1 : L->kv_len;
    // enough tasks to keep every thread busy, blocks of at least 64 slots
    int n_blocks = (2 * pool_size() + n_kv - 1) / n_kv;
    if (n_blocks > (n_pos + 63) / 64) n_blocks = (n_pos + 63) / 64;
    if (n_blocks < 1) n_blocks = 1;
    if (n_blocks * n_kv > ATT_MAX_TASKS) n_blocks = ATT_MAX_TASKS / n_kv;
    const int block = (n_pos + n_blocks - 1) / n_blocks;
    // Q is rounded to f16 like the K cache, as llama.cpp does for the QK product
    static float q16[ATT_MAX_GROUP * 16 * 512];
    for (int i = 0; i < nh * hd; i++) q16[i] = (float)(__fp16)m->q[i];
    attn_job aj = {L, q16, nh, n_pos, n_blocks, block};
    prof_add(1);
    pool_run(attn_worker, &aj);
    prof_add(2);
    for (int hq = 0; hq < nh; hq++) {
        const int hk = hq / group, g = hq % group;
        float M = -INFINITY;
        for (int b = 0; b < n_blocks; b++) M = att_m[hk * n_blocks + b][g] > M ? att_m[hk * n_blocks + b][g] : M;
        float *o = m->att + (size_t)hq * hd, Lsum = 0;
        memset(o, 0, sizeof(float) * hd);
        for (int b = 0; b < n_blocks; b++) {
            const int task = hk * n_blocks + b;
            const float w = expf(att_m[task][g] - M);
            Lsum += att_l[task][g] * w;
            vec_mad_f32(o, att_o[task][g], w, hd);
        }
        vec_scale(o, 1.0f / Lsum, hd);
    }
    prof_add(7);
}

// ---------------------------------------------------------------------------------------------------------------
// profiling: time per phase of the forward pass, accumulated over calls

static double prof_acc[16];
static LARGE_INTEGER prof_last, prof_freq;

static void prof_mark(void) {
    if (!prof_freq.QuadPart) QueryPerformanceFrequency(&prof_freq);
    QueryPerformanceCounter(&prof_last);
}

static void prof_add(int k) {
    LARGE_INTEGER t;
    QueryPerformanceCounter(&t);
    prof_acc[k] += (double)(t.QuadPart - prof_last.QuadPart) / (double)prof_freq.QuadPart;
    prof_last = t;
}
#define PROF(k) prof_add(k)

void model_profile_print(int n_tokens) {
    static const char *names[16] = {"qkv matvec", "qk norm, rope, kv write", "attention", "attn output matvec",
                                    "router matvec", "softmax, top-k, prefetch", "gate/up matvec (dense+experts)",
                                    "attention merge", "geglu + down matvec", "norms, residual", "LM head", "embedding"};
    double total = 0;
    for (int k = 0; k < 16; k++) total += prof_acc[k];
    fprintf(stderr, "profile over %d tokens (%.2f ms per token):\n", n_tokens, total * 1e3 / n_tokens);
    for (int k = 0; k < 16; k++)
        if (prof_acc[k] > 0)
            fprintf(stderr, "  %-32s %7.2f ms  %5.1f%%\n", names[k], prof_acc[k] * 1e3 / n_tokens,
                    100 * prof_acc[k] / total);
}

void model_profile_reset(void) { memset(prof_acc, 0, sizeof prof_acc); }

// ---------------------------------------------------------------------------------------------------------------
// forward

// indices of the k largest values, in descending order
static void top_k(const float *p, int n, int k, int *idx) {
    for (int i = 0; i < k; i++) {
        int best = -1;
        for (int e = 0; e < n; e++) {
            int taken = 0;
            for (int j = 0; j < i; j++) taken |= idx[j] == e;
            if (!taken && (best < 0 || p[e] > p[best])) best = e;
        }
        idx[i] = best;
    }
}

const float *model_forward(model *m, int token, int pos) {
    const psw_hparams *hp = &m->hp;
    const int E = (int)hp->n_embd;
    const float eps = hp->rms_eps;
    g_pos = pos;
    prof_mark();

    // embedding, scaled by sqrt(n_embd)
    dequant_row(m->tok_embd.type, m->tok_embd.data + (size_t)token * m->tok_embd.row_bytes, m->x, E);
    vec_scale(m->x, sqrtf((float)E), E);
    dump(m, "inp_scaled", -1, m->x, E, 1);
    PROF(11);

    for (int il = 0; il < (int)hp->n_layer; il++) {
        layer *L = &m->L[il];
        const int hd = L->head_dim, nh = (int)hp->n_head, nkv = L->n_kv;

        // --- attention
        rmsnorm(m->h, m->x, L->attn_norm, E, eps);
        dump(m, "attn_norm", il, m->h, E, 1);
        {
            mv_item it[3] = {{&L->wq, m->h, m->q}, {&L->wk, m->h, m->k}, {&L->wv, m->h, m->v}};
            matvec_multi(it, L->wv.data ? 3 : 2);
            PROF(0);
        }
        dump(m, "Qcur", il, m->q, (int64_t)hd * nh, 1);
        if (!L->wv.data) memcpy(m->v, m->k, sizeof(float) * hd * nkv);  // global layers: V comes from K
        for (int h = 0; h < nh; h++) rmsnorm(m->q + h * hd, m->q + h * hd, L->q_norm, hd, eps);
        dump(m, "Qcur_normed", il, m->q, hd, nh);
        for (int h = 0; h < nkv; h++) {
            rmsnorm(m->k + h * hd, m->k + h * hd, L->k_norm, hd, eps);
            rmsnorm(m->v + h * hd, m->v + h * hd, NULL, hd, eps);
        }
        dump(m, "Kcur_normed", il, m->k, hd, nkv);
        dump(m, "Vcur_normed", il, m->v, hd, nkv);
        const float base = L->swa ? hp->rope_base_swa : hp->rope_base;
        const float *ff = L->swa ? NULL : m->rope_freqs;
        rope_neox(m->q, nh, hd, pos, base, ff);
        rope_neox(m->k, nkv, hd, pos, base, ff);
        dump(m, "Qcur_pos", il, m->q, hd, nh);
        dump(m, "Kcur_pos", il, m->k, hd, nkv);

        const int slot = L->swa ? pos % L->kv_len : pos;
        f32_to_f16_row(L->k_cache + (size_t)slot * nkv * hd, m->k, nkv * hd);
        f32_to_f16_row(L->v_cache + (size_t)slot * nkv * hd, m->v, nkv * hd);
        attention(m, L, pos);  // adds its own phases
        dump(m, "kqv_out", il, m->att, (int64_t)hd * nh, 1);
        {
            mv_item it = {&L->wo, m->att, m->a};
            matvec_multi(&it, 1);
            PROF(3);
        }
        rmsnorm(m->a, m->a, L->post_attn_norm, E, eps);
        dump(m, "attn_post_norm", il, m->a, E, 1);
        vec_add(m->x1, m->a, m->x, E);
        dump(m, "attn_out", il, m->x1, E, 1);

        // --- router (on attn_out): rmsnorm without weight, / sqrt(n_embd), * router scale, F32 matvec, softmax
        rmsnorm(m->router_in, m->x1, NULL, E, eps);
        const float rs = 1.0f / sqrtf((float)E);
        for (int i = 0; i < E; i++) m->router_in[i] *= rs * L->router_scale[i];
        const int n_exp = (int)hp->n_expert, n_used = (int)hp->n_expert_used, n_ffe = (int)hp->n_ff_exp;
        {
            mv_item it = {&L->router, m->router_in, m->router_logits};
            matvec_multi(&it, 1);
            PROF(4);
        }
        dump(m, "ffn_moe_logits", il, m->router_logits, n_exp, 1);
        float probs[256];
        memcpy(probs, m->router_logits, sizeof(float) * n_exp);
        softmax(probs, n_exp);
        dump(m, "ffn_moe_probs", il, probs, n_exp, 1);
        int idx[16];
        top_k(probs, n_exp, n_used, idx);
        PROF(5);
        if (m->prefetch) {
            // ask the OS to bring the selected experts in while the dense MLP runs
            WIN32_MEMORY_RANGE_ENTRY ranges[32];
            const size_t gu = (size_t)2 * n_ffe * L->gate_up_exps.row_bytes, dn = (size_t)E * L->down_exps.row_bytes;
            for (int i = 0; i < n_used; i++) {
                ranges[2 * i] = (WIN32_MEMORY_RANGE_ENTRY){(PVOID)(L->gate_up_exps.data + idx[i] * gu), gu};
                ranges[2 * i + 1] = (WIN32_MEMORY_RANGE_ENTRY){(PVOID)(L->down_exps.data + idx[i] * dn), dn};
            }
            PrefetchVirtualMemory(GetCurrentProcess(), (ULONG_PTR)(2 * n_used), ranges, 0);
        }
        float w[16], wsum = 0.f;
        for (int i = 0; i < n_used; i++) wsum += (w[i] = probs[idx[i]]);
        for (int i = 0; i < n_used; i++) w[i] /= wsum;
        dump(m, "ffn_moe_weights_norm", il, w, n_used, 1);

        // --- dense MLP and experts: gate/up of both in one dispatch, then both down projections
        rmsnorm(m->h, m->x1, L->ffn_norm, E, eps);
        dump(m, "ffn_norm_1", il, m->h, E, 1);
        rmsnorm(m->moe_in, m->x1, L->pre_ffw_norm_2, E, eps);
        dump(m, "ffn_norm_2", il, m->moe_in, E, 1);
        weight eg[16], ed[16];
        mv_item it[2 + 16];
        int n_it = 0;
        it[n_it++] = (mv_item){&L->ffn_gate, m->h, m->mlp_g};
        it[n_it++] = (mv_item){&L->ffn_up, m->h, m->mlp_u};
        for (int i = 0; i < n_used; i++) {
            eg[i] = L->gate_up_exps;
            eg[i].nrows = 2 * n_ffe;
            eg[i].data = L->gate_up_exps.data + (size_t)idx[i] * eg[i].nrows * eg[i].row_bytes;
            it[n_it++] = (mv_item){&eg[i], m->moe_in, m->eg + (size_t)i * 2 * n_ffe};
        }
        matvec_multi(it, n_it);
        PROF(6);
        dump(m, "ffn_moe_gate_up", il, m->eg, 2 * n_ffe, n_used);
        // gate is the first half of each expert's output, up the second
        geglu(m->mlp_g, m->mlp_g, m->mlp_u, (int)hp->n_ff);
        for (int i = 0; i < n_used; i++) {
            float *g = m->eg + (size_t)i * 2 * n_ffe;
            geglu(g, g, g + n_ffe, n_ffe);
        }
        n_it = 0;
        it[n_it++] = (mv_item){&L->ffn_down, m->mlp_g, m->mlp};
        for (int i = 0; i < n_used; i++) {
            ed[i] = L->down_exps;
            ed[i].nrows = E;
            ed[i].data = L->down_exps.data + (size_t)idx[i] * E * ed[i].row_bytes;
            it[n_it++] = (mv_item){&ed[i], m->eg + (size_t)i * 2 * n_ffe, m->ed + (size_t)i * E};
        }
        matvec_multi(it, n_it);
        PROF(8);
        memset(m->moe, 0, sizeof(float) * E);
        for (int i = 0; i < n_used; i++) {
            float *d = m->ed + (size_t)i * E;
            vec_scale(d, L->down_exps_scale[idx[i]], E);  // per-expert output scale
            vec_mad_f32(m->moe, d, w[i], E);
        }
        dump(m, "ffn_moe_down", il, m->ed, E, n_used);
        dump(m, "ffn_moe_out", il, m->moe, E, 1);
        rmsnorm(m->mlp, m->mlp, L->post_ffw_norm_1, E, eps);
        dump(m, "ffn_mlp", il, m->mlp, E, 1);
        rmsnorm(m->moe, m->moe, L->post_ffw_norm_2, E, eps);
        dump(m, "ffn_moe", il, m->moe, E, 1);
        vec_add(m->a, m->mlp, m->moe, E);
        dump(m, "ffn_moe_combined", il, m->a, E, 1);
        rmsnorm(m->a, m->a, L->post_ffw_norm, E, eps);
        dump(m, "ffn_post_norm", il, m->a, E, 1);
        vec_add(m->x, m->a, m->x1, E);
        vec_scale(m->x, L->out_scale, E);
        dump(m, "l_out", il, m->x, E, 1);
        PROF(9);
    }

    rmsnorm(m->h, m->x, m->output_norm, E, eps);
    dump(m, "result_norm", -1, m->h, E, 1);
    {
        mv_item it = {&m->tok_embd, m->h, m->logits};
        matvec_multi(&it, 1);
            PROF(10);
    }
    if (hp->softcap > 0.f) {
        const float c = hp->softcap;
        for (uint32_t i = 0; i < hp->n_vocab; i++) m->logits[i] = c * tanhf(m->logits[i] / c);
    }
    dump(m, "result_output", -1, m->logits, hp->n_vocab, 1);
    return m->logits;
}
