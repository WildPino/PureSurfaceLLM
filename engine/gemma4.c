#include "gemma4.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "ops.h"
#include "pool.h"
#include "quants.h"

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
        F(router, "ffn_gate_inp.weight");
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
        L->k_cache = alloc_f32((size_t)L->kv_len * L->n_kv * L->head_dim);
        L->v_cache = alloc_f32((size_t)L->kv_len * L->n_kv * L->head_dim);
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
// attention (one token against the cache), parallel over query heads

typedef struct {
    const layer *L;
    const float *q;
    float *out;
    int n_head, pos;
} attn_job;

static void attn_worker(void *arg, int ith, int nth) {
    const attn_job *j = arg;
    const layer *L = j->L;
    const int hd = L->head_dim, n_kv = L->n_kv, group = j->n_head / n_kv;
    // positions in the cache: the last min(pos + 1, kv_len) tokens
    const int n_pos = j->pos + 1 < L->kv_len ? j->pos + 1 : L->kv_len;
    float *scores = (float *)_alloca(sizeof(float) * n_pos);
    for (int hq = ith; hq < j->n_head; hq += nth) {
        const int hk = hq / group;
        const float *q = j->q + (size_t)hq * hd;
        float mx = -INFINITY;
        for (int t = 0; t < n_pos; t++) {
            const int p = j->pos - t;  // absolute position
            const int slot = L->swa ? p % L->kv_len : p;
            const float *k = L->k_cache + ((size_t)slot * n_kv + hk) * hd;
            const float s = vec_dot_f32(q, k, hd);  // attention scale is 1 (q_norm and k_norm take its place)
            scores[t] = s;
            if (s > mx) mx = s;
        }
        double sum = 0.0;
        for (int t = 0; t < n_pos; t++) {
            scores[t] = expf(scores[t] - mx);
            sum += scores[t];
        }
        const float inv = (float)(1.0 / sum);
        float *o = j->out + (size_t)hq * hd;
        memset(o, 0, sizeof(float) * hd);
        for (int t = 0; t < n_pos; t++) {
            const int p = j->pos - t;
            const int slot = L->swa ? p % L->kv_len : p;
            const float *v = L->v_cache + ((size_t)slot * n_kv + hk) * hd;
            vec_mad_f32(o, v, scores[t] * inv, hd);
        }
    }
}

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

    // embedding, scaled by sqrt(n_embd)
    dequant_row(m->tok_embd.type, m->tok_embd.data + (size_t)token * m->tok_embd.row_bytes, m->x, E);
    vec_scale(m->x, sqrtf((float)E), E);
    dump(m, "inp_scaled", -1, m->x, E, 1);

    for (int il = 0; il < (int)hp->n_layer; il++) {
        layer *L = &m->L[il];
        const int hd = L->head_dim, nh = (int)hp->n_head, nkv = L->n_kv;

        // --- attention
        rmsnorm(m->h, m->x, L->attn_norm, E, eps);
        dump(m, "attn_norm", il, m->h, E, 1);
        {
            mv_item it[3] = {{&L->wq, m->h, m->q}, {&L->wk, m->h, m->k}, {&L->wv, m->h, m->v}};
            matvec_multi(it, L->wv.data ? 3 : 2);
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
        memcpy(L->k_cache + (size_t)slot * nkv * hd, m->k, sizeof(float) * nkv * hd);
        memcpy(L->v_cache + (size_t)slot * nkv * hd, m->v, sizeof(float) * nkv * hd);
        attn_job aj = {L, m->q, m->att, nh, pos};
        pool_run(attn_worker, &aj);
        dump(m, "kqv_out", il, m->att, (int64_t)hd * nh, 1);
        {
            mv_item it = {&L->wo, m->att, m->a};
            matvec_multi(&it, 1);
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
        for (int e = 0; e < n_exp; e++) m->router_logits[e] = vec_dot_f32(L->router + (size_t)e * E, m->router_in, E);
        dump(m, "ffn_moe_logits", il, m->router_logits, n_exp, 1);
        float probs[256];
        memcpy(probs, m->router_logits, sizeof(float) * n_exp);
        softmax(probs, n_exp);
        dump(m, "ffn_moe_probs", il, probs, n_exp, 1);
        int idx[16];
        top_k(probs, n_exp, n_used, idx);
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
    }

    rmsnorm(m->h, m->x, m->output_norm, E, eps);
    dump(m, "result_norm", -1, m->h, E, 1);
    {
        mv_item it = {&m->tok_embd, m->h, m->logits};
        matvec_multi(&it, 1);
    }
    if (hp->softcap > 0.f) {
        const float c = hp->softcap;
        for (uint32_t i = 0; i < hp->n_vocab; i++) m->logits[i] = c * tanhf(m->logits[i] / c);
    }
    dump(m, "result_output", -1, m->logits, hp->n_vocab, 1);
    return m->logits;
}
