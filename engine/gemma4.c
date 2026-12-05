#include "gemma4.h"

#include <arm_neon.h>
#include <stdatomic.h>
#include <limits.h>
#include <stdio.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "ops.h"
#include "pool.h"
#include "quants.h"
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <psapi.h>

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

static int g_kv_q8 = 1;  // 8-bit KV cache by default (--kv f16 for the f16 cache)
void model_set_kv_q8(int on) { g_kv_q8 = on; }

static FILE *g_stats;
void model_set_stats(FILE *f) { g_stats = f; }

static float *alloc_f32(size_t n) {
    float *p = (float *)_aligned_malloc(n * sizeof(float), 64);
    if (!p) {
        fprintf(stderr, "out of memory (%zu floats)\n", n);
        exit(1);
    }
    memset(p, 0, n * sizeof(float));
    return p;
}

// buffers of the batched forward pass, [token][...] unless noted; all float pointers, freed as an array
struct batch_scratch {
    float *x, *h, *q, *k, *v, *att, *a, *x1, *mlp_g, *mlp_u, *mlp, *moe_in, *router_in, *router_logits, *moe;
    float *eg;      // [token, expert slot] grouped by expert: gate/up outputs, then GEGLU in the first half
    float *ed;      // same order: down outputs
    float *logits;  // [PSL_MAX_LOGITS][n_vocab]
};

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
        L->window = L->swa ? (int)hp->swa_window : max_ctx;
        L->kv_len = L->swa ? (int)hp->swa_window + PSL_MAX_BATCH : max_ctx;
        if (L->kv_len > max_ctx) L->kv_len = max_ctx;
        const size_t kv_n = (size_t)L->kv_len * L->n_kv * L->head_dim;
        if (g_kv_q8) {
            L->kq = (int8_t *)alloc_f32((kv_n + 3) / 4);
            L->vq = (int8_t *)alloc_f32((kv_n + 3) / 4);
            L->kd = (uint16_t *)alloc_f32((kv_n / 32 + 1) / 2);
            L->vd = (uint16_t *)alloc_f32((kv_n / 32 + 1) / 2);
        } else {
            L->k_cache = (uint16_t *)alloc_f32((kv_n + 1) / 2);
            L->v_cache = (uint16_t *)alloc_f32((kv_n + 1) / 2);
        }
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

// ---------------------------------------------------------------------------------------------------------------
// prompt cache: the KV cache of the first n positions in a file. Header, the n tokens, then per layer the first
// position it holds (sliding-window layers keep only their last kv_len positions) and, per cache array and KV head,
// the rows of positions s0 .. n - 1 in order.

typedef struct {
    char magic[8];
    uint32_t version, n_layer, n_embd, n_vocab, kv_q8;
    int32_t n;
    uint64_t model_size;
} state_hdr;

static const char STATE_MAGIC[8] = {'P', 'S', 'L', 'K', 'V', 'S', 'T', '1'};

// the cache arrays of a layer ([n_kv][kv_len][row bytes] each): K and V rows, and with the 8-bit cache their scales
static int layer_arrays(const layer *L, uint8_t *base[4], size_t row[4]) {
    const int hd = L->head_dim;
    if (L->kq) {
        base[0] = (uint8_t *)L->kq, base[1] = (uint8_t *)L->kd, base[2] = (uint8_t *)L->vq, base[3] = (uint8_t *)L->vd;
        row[0] = row[2] = (size_t)hd, row[1] = row[3] = (size_t)hd / 32 * 2;
        return 4;
    }
    base[0] = (uint8_t *)L->k_cache, base[1] = (uint8_t *)L->v_cache;
    row[0] = row[1] = (size_t)hd * 2;
    return 2;
}

int model_state_save(const model *m, const char *path, const int *tokens, int n) {
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    state_hdr h = {{0}, 1, m->hp.n_layer, m->hp.n_embd, m->hp.n_vocab, m->L[0].kq != NULL, n, (uint64_t)m->f.size};
    memcpy(h.magic, STATE_MAGIC, 8);
    int ok = fwrite(&h, sizeof h, 1, f) == 1 && fwrite(tokens, sizeof(int), (size_t)n, f) == (size_t)n;
    for (uint32_t il = 0; il < m->hp.n_layer && ok; il++) {
        const layer *L = &m->L[il];
        const int R = L->kv_len, s0 = n - R > 0 ? n - R : 0;
        ok = fwrite(&s0, sizeof s0, 1, f) == 1;
        uint8_t *base[4];
        size_t row[4];
        const int na = layer_arrays(L, base, row);
        for (int a = 0; a < na && ok; a++)
            for (int hk = 0; hk < L->n_kv && ok; hk++) {
                const uint8_t *hb = base[a] + (size_t)hk * R * row[a];
                // positions s0 .. n - 1 from their ring slots, in at most two contiguous pieces
                for (int p = s0; p < n && ok;) {
                    const int slot = p % R, cnt = n - p < R - slot ? n - p : R - slot;
                    ok = fwrite(hb + (size_t)slot * row[a], row[a], (size_t)cnt, f) == (size_t)cnt;
                    p += cnt;
                }
            }
    }
    if (fclose(f) != 0) ok = 0;
    return ok ? 0 : -1;
}

int model_state_load(model *m, const char *path, const int *tokens, int n) {
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    state_hdr h;
    if (fread(&h, sizeof h, 1, f) != 1 || memcmp(h.magic, STATE_MAGIC, 8) || h.version != 1 ||
        h.n_layer != m->hp.n_layer || h.n_embd != m->hp.n_embd || h.n_vocab != m->hp.n_vocab ||
        h.kv_q8 != (m->L[0].kq != NULL) || h.model_size != (uint64_t)m->f.size || h.n <= 0) {
        fclose(f);
        return 0;
    }
    int *saved = (int *)malloc(sizeof(int) * (size_t)h.n);
    if (!saved || fread(saved, sizeof(int), (size_t)h.n, f) != (size_t)h.n) {
        free(saved);
        fclose(f);
        return -1;
    }
    int k = 0;  // positions to reuse: the common prefix, short of the prompt's last token
    while (k < h.n && k < n - 1 && saved[k] == tokens[k]) k++;
    free(saved);
    int ok = 1;
    for (uint32_t il = 0; il < m->hp.n_layer && ok && k > 0; il++) {
        layer *L = &m->L[il];
        const int R = L->kv_len;
        int s0;
        if (fread(&s0, sizeof s0, 1, f) != 1) {
            ok = 0;
            break;
        }
        // positions the prompt's continuation can see: from k - window + 1 (sliding-window layers), else from 0
        const int need0 = L->swa && k - L->window + 1 > 0 ? k - L->window + 1 : 0;
        if (need0 < s0 || k > R + need0) {  // overwritten in the saved ring, or more than this cache holds
            k = 0;
            break;
        }
        uint8_t *base[4];
        size_t row[4];
        const int na = layer_arrays(L, base, row);
        for (int a = 0; a < na && ok; a++)
            for (int hk = 0; hk < L->n_kv && ok; hk++) {
                uint8_t *hb = base[a] + (size_t)hk * R * row[a];
                ok = _fseeki64(f, (int64_t)(need0 - s0) * (int64_t)row[a], SEEK_CUR) == 0;
                for (int p = need0; p < k && ok;) {
                    const int slot = p % R, cnt = k - p < R - slot ? k - p : R - slot;
                    ok = fread(hb + (size_t)slot * row[a], row[a], (size_t)cnt, f) == (size_t)cnt;
                    p += cnt;
                }
                if (ok) ok = _fseeki64(f, (int64_t)(h.n - k) * (int64_t)row[a], SEEK_CUR) == 0;
            }
    }
    fclose(f);
    return ok ? k : -1;
}

void model_free(model *m) {
    for (uint32_t il = 0; il < m->hp.n_layer; il++) {
        _aligned_free(m->L[il].k_cache);
        _aligned_free(m->L[il].v_cache);
        _aligned_free(m->L[il].kq);
        _aligned_free(m->L[il].vq);
        _aligned_free(m->L[il].kd);
        _aligned_free(m->L[il].vd);
    }
    float *bufs[] = {m->x, m->h, m->q, m->k, m->v, m->att, m->a, m->x1, m->mlp_g, m->mlp_u, m->mlp, m->moe_in,
                     m->router_in, m->router_logits, m->eg, m->ed, m->moe, m->logits};
    for (size_t i = 0; i < sizeof bufs / sizeof bufs[0]; i++) _aligned_free(bufs[i]);
    if (m->b) {
        float **bb = (float **)m->b;
        for (size_t i = 0; i < sizeof(struct batch_scratch) / sizeof(float *); i++) _aligned_free(bb[i]);
        free(m->b);
    }
    free((void *)m->tok_text);
    free(m->tok_len);
    psw_close(&m->f);
}

// ---------------------------------------------------------------------------------------------------------------
// dumps (same record format as tools/llama-dump)

static int g_pos;

// Whether the comma-separated list contains the item.
static int list_has(const char *list, const char *item) {
    const size_t ln = strlen(item);
    for (const char *p = strstr(list, item); p; p = strstr(p + 1, item))
        if ((p == list || p[-1] == ',') && (p[ln] == ',' || p[ln] == 0)) return 1;
    return 0;
}

static void dump(model *m, const char *name, int il, const float *d, int64_t ne0, int64_t ne1) {
    if (!m->dump) return;
    char nm[64];
    if (il >= 0) snprintf(nm, sizeof nm, "%s-%d", name, il);
    else snprintf(nm, sizeof nm, "%s", name);
    // PSL_DUMP_ONLY=name1,name2-3,...: only these records, by name (every layer) or name-layer (e.g. activations for
    // an offline study)
    static const char *only = (const char *)1;
    if (only == (const char *)1) only = getenv("PSL_DUMP_ONLY");
    if (only && !list_has(only, name) && !list_has(only, nm)) return;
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
// attention (one token against the cache), flash-decoding style: a task is one KV head and one block of cache rows,
// it reads every K and V row once for all the query heads that share the KV head, and keeps a partial softmax
// (max, sum, weighted V) that the caller merges. The token at position pos sees positions lo .. pos (lo > 0 on
// sliding-window layers), stored in the cache at slot p % ring. The sliding-window ring is longer than the window by
// the largest batch, so that writing a batch of tokens never evicts a position an earlier token of the batch needs.

// the K and V rows of all KV heads of one position into cache slot `slot` (layout [n_kv][kv_len][head_dim])
static void quantize_q8_row(const float *x, int n, int8_t *q, uint16_t *d16, float *d32);

static void kv_write(const layer *L, int slot, const float *k, const float *v) {
    const int hd = L->head_dim;
    if (L->kq) {
        for (int h = 0; h < L->n_kv; h++) {
            const size_t row = (size_t)h * L->kv_len + slot;
            quantize_q8_row(k + (size_t)h * hd, hd, L->kq + row * hd, L->kd + row * (hd / 32), NULL);
            quantize_q8_row(v + (size_t)h * hd, hd, L->vq + row * hd, L->vd + row * (hd / 32), NULL);
        }
        return;
    }
    for (int h = 0; h < L->n_kv; h++) {
        const size_t off = ((size_t)h * L->kv_len + slot) * hd;
        f32_to_f16_row(L->k_cache + off, k + (size_t)h * hd, hd);
        f32_to_f16_row(L->v_cache + off, v + (size_t)h * hd, hd);
    }
}

#define ATT_MAX_TASKS 256
#define ATT_MAX_GROUP 16
#define ATT_VCHUNK 64  // positions per chunk of the weighted sum of the values

static float att_o[ATT_MAX_TASKS][ATT_MAX_GROUP][512];
static float att_m[ATT_MAX_TASKS][ATT_MAX_GROUP], att_l[ATT_MAX_TASKS][ATT_MAX_GROUP];

typedef struct {
    const layer *L;
    const float *q;  // [n_head][hd], already rounded to f16 precision (f16 cache)
    const int8_t *q8;  // 8-bit cache: [T][n_head][hd] quantized, and per token and KV head the scales [hd / 32][group]
    const float *dqT;
    int n_head, lo, n_pos, n_blocks, block;
    int T;  // tokens (8-bit cache), at positions lo + n_pos - 1 .. + T - 1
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
                                                              int ld, int G, int C, int c0, float *o, int accum) {
    float32x4_t acc[16];
    for (int g = 0; g < G; g++)
        for (int c = 0; c < C / 4; c++)
            acc[g * (C / 4) + c] = accum ? vld1q_f32(o + (size_t)g * 512 + c0 + 4 * c) : vdupq_n_f32(0);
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
}

// exp(x) for the softmax (x <= 0): 2^n * p(r) with n = round(x / ln 2), |r| <= ln 2 / 2 and the polynomial of
// Cephes' expf (relative error ~1e-7); exactly 0 below -87 and for -inf
static inline float32x4_t vexpq_f32_(float32x4_t x) {
    const uint32x4_t under = vcltq_f32(x, vdupq_n_f32(-87.0f));
    x = vmaxq_f32(x, vdupq_n_f32(-87.0f));
    const float32x4_t n = vrndnq_f32(vmulq_n_f32(x, 1.44269504088896341f));
    float32x4_t r = vfmsq_f32(x, n, vdupq_n_f32(0.693359375f));
    r = vfmsq_f32(r, n, vdupq_n_f32(-2.12194440e-4f));
    float32x4_t y = vdupq_n_f32(1.9875691500e-4f);
    y = vfmaq_f32(vdupq_n_f32(1.3981999507e-3f), y, r);
    y = vfmaq_f32(vdupq_n_f32(8.3334519073e-3f), y, r);
    y = vfmaq_f32(vdupq_n_f32(4.1665795894e-2f), y, r);
    y = vfmaq_f32(vdupq_n_f32(1.6666665459e-1f), y, r);
    y = vfmaq_f32(vdupq_n_f32(5.0000001201e-1f), y, r);
    y = vfmaq_f32(vaddq_f32(r, vdupq_n_f32(1.0f)), y, vmulq_f32(r, r));
    const int32x4_t e = vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(n), vdupq_n_s32(127)), 23);
    return vreinterpretq_f32_u32(vbicq_u32(vreinterpretq_u32_f32(vmulq_f32(y, vreinterpretq_f32_s32(e))), under));
}

// x[0 .. n) = exp(x - max) in place; returns the max, *sum = the sum of the exponentials
static float softmax_block(float *x, int n, float *sum) {
    float32x4_t mv = vdupq_n_f32(-INFINITY);
    int i = 0;
    for (; i + 4 <= n; i += 4) mv = vmaxq_f32(mv, vld1q_f32(x + i));
    float mx = vmaxvq_f32(mv);
    for (; i < n; i++) mx = x[i] > mx ? x[i] : mx;
    float32x4_t sv = vdupq_n_f32(0);
    const float32x4_t m4 = vdupq_n_f32(mx);
    for (i = 0; i + 4 <= n; i += 4) {
        const float32x4_t e = vexpq_f32_(vsubq_f32(vld1q_f32(x + i), m4));
        vst1q_f32(x + i, e);
        sv = vaddq_f32(sv, e);
    }
    if (i < n) {
        float t[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
        memcpy(t, x + i, sizeof(float) * (n - i));
        const float32x4_t e = vexpq_f32_(vsubq_f32(vld1q_f32(t), m4));
        vst1q_f32(t, e);
        memcpy(x + i, t, sizeof(float) * (n - i));
        sv = vaddq_f32(sv, e);
    }
    *sum = vaddvq_f32(sv);
    return mx;
}

// one KV head over the cache positions lo + t0 .. lo + t0 + nt - 1, for the `group` query heads q (f16-rounded,
// [group][hd]): o[g][0 .. hd) = sum of exp(s - m[g]) * v, l[g] = sum of exp(s - m[g]). s: scratch of group * (nt + 4).
static void attn_block(const layer *L, const float *q, int hk, int group, int lo, int t0, int nt, float *s,
                       float (*o)[512], float *m, float *l) {
    const int hd = L->head_dim, R = L->kv_len, ld = nt + 4;
    const size_t stride = (size_t)hd;  // between consecutive cache rows of one KV head
    const uint16_t *kh = L->k_cache + (size_t)hk * R * hd, *vh = L->v_cache + (size_t)hk * R * hd;
    // the block's slots, in at most two contiguous runs when it wraps around the ring
    int run_off[2], run_slot[2], run_len[2], nr = 1;
    run_off[0] = 0;
    run_slot[0] = (lo + t0) % R;
    run_len[0] = nt < R - run_slot[0] ? nt : R - run_slot[0];
    if (run_len[0] < nt) run_off[1] = run_len[0], run_slot[1] = 0, run_len[1] = nt - run_len[0], nr = 2;
    // scores (attention scale is 1: q_norm and k_norm take its place)
    for (int r = 0; r < nr; r++) {
        const uint16_t *k = kh + (size_t)run_slot[r] * stride;
        float *sr = s + run_off[r];
        const int n = run_len[r];
        int t = 0;
        if (group == 2) {
            for (; t + 4 <= n; t += 4) att_scores(q, k + t * stride, stride, hd, 4, 2, sr + t, ld);
            for (; t < n; t++) att_scores(q, k + t * stride, stride, hd, 1, 2, sr + t, ld);
        } else if (group == 8) {
            for (; t < n; t++) att_scores(q, k + t * stride, stride, hd, 1, 8, sr + t, ld);
        } else {
            for (; t < n; t++)
                for (int g = 0; g < group; g++) sr[g * ld + t] = vec_dot_f32_f16(q + (size_t)g * hd, k + t * stride, hd);
        }
    }
    // partial softmax of the block
    for (int g = 0; g < group; g++) m[g] = softmax_block(s + (size_t)g * ld, nt, &l[g]);
    // weighted sum of the values, by chunks of positions small enough to stay in cache while the column slices of
    // the output pass over them (one pass over a whole long block per slice would read it from memory each time)
    for (int r = 0; r < nr; r++) {
        const uint16_t *v = vh + (size_t)run_slot[r] * stride;
        const float *sr = s + run_off[r];
        const int n = run_len[r];
        if (group == 2 || group == 8) {
            for (int p0 = 0; p0 < n; p0 += ATT_VCHUNK) {
                const int np = n - p0 < ATT_VCHUNK ? n - p0 : ATT_VCHUNK, acc = r > 0 || p0 > 0;
                const uint16_t *vc = v + (size_t)p0 * stride;
                if (group == 2)
                    for (int c0 = 0; c0 < hd; c0 += 32) att_values(vc, stride, np, sr + p0, ld, 2, 32, c0, o[0], acc);
                else
                    for (int c0 = 0; c0 < hd; c0 += 8) att_values(vc, stride, np, sr + p0, ld, 8, 8, c0, o[0], acc);
            }
        } else {
            if (r == 0)
                for (int g = 0; g < group; g++) memset(o[g], 0, sizeof(float) * hd);
            for (int t = 0; t < n; t++)
                for (int g = 0; g < group; g++) vec_mad_f16(o[g], v + t * stride, sr[g * ld + t], hd);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// 8-bit cache (llama.cpp's q8_0 K and V types): per cache row, int8 values [hd] and one f16 scale per 32 of them,
// kept apart ([n_kv][kv_len][hd] and [n_kv][kv_len][hd / 32]) so that rows load as whole vectors. The query is
// quantized the same way (as llama.cpp does for a q8_0 K cache) and the scores are integer dot products (SDOT) per
// block of 32, scaled by both block scales. The weighted sum of the values converts each value once for all the
// query heads that share the KV head.

#define QB 32  // values per quantization block

static int g_qk_mmla = 1;  // global layers' scores with SMMLA (0: SDOT, for A/B tests)
void model_set_qk_mmla(int on) { g_qk_mmla = on; }

// x[n] -> q[n] int8, d[n / QB] (f16 when d16, else f32), as ggml's reference q8_0 quantizer
static void quantize_q8_row(const float *x, int n, int8_t *q, uint16_t *d16, float *d32) {
    for (int b = 0; b < n / QB; b++) {
        const float *xb = x + b * QB;
        float32x4_t mx = vdupq_n_f32(0);
        for (int i = 0; i < QB; i += 4) mx = vmaxq_f32(mx, vabsq_f32(vld1q_f32(xb + i)));
        const float amax = vmaxvq_f32(mx), d = amax / 127.0f, id = d ? 1.0f / d : 0.0f;
        if (d16) {
            const __fp16 h = (__fp16)d;
            memcpy(&d16[b], &h, 2);
        } else {
            d32[b] = (float)(__fp16)d;  // the f16 value, as the cache rows have it
        }
        for (int i = 0; i < QB; i++) q[b * QB + i] = (int8_t)roundf(xb[i] * id);
    }
}

// Scores of 2 cache rows (k0, k1) against 8 query heads (q8 [8][hd], scales dqT [nb][8]): s[g * ld + t + p]
static inline __attribute__((always_inline)) void att_scores_q8_g8(const int8_t *q8, const float *dqT, int hd,
                                                                    const int8_t *k0, const int8_t *k1,
                                                                    const uint16_t *kd0, const uint16_t *kd1, float *s,
                                                                    int ld, int t) {
    const int32x4_t z = vdupq_n_s32(0);
    float32x4_t a0[8], a1[8];
    for (int g = 0; g < 8; g++) a0[g] = a1[g] = vdupq_n_f32(0);
    for (int b = 0; b < hd / QB; b++) {
        const int8x16_t ka0 = vld1q_s8(k0 + b * QB), kb0 = vld1q_s8(k0 + b * QB + 16);
        const int8x16_t ka1 = vld1q_s8(k1 + b * QB), kb1 = vld1q_s8(k1 + b * QB + 16);
        const float32x4_t dlo = vld1q_f32(dqT + b * 8), dhi = vld1q_f32(dqT + b * 8 + 4);
        const float d0 = fp16_to_f32(kd0[b]), d1 = fp16_to_f32(kd1[b]);
        const float32x4_t s0lo = vmulq_n_f32(dlo, d0), s0hi = vmulq_n_f32(dhi, d0);
        const float32x4_t s1lo = vmulq_n_f32(dlo, d1), s1hi = vmulq_n_f32(dhi, d1);
#define Q8G8(g, SV, LN)                                                                                    \
    {                                                                                                      \
        const int8x16_t qa = vld1q_s8(q8 + (g) * hd + b * QB), qb = vld1q_s8(q8 + (g) * hd + b * QB + 16); \
        const int32x4_t i0 = vdotq_s32(vdotq_s32(z, qa, ka0), qb, kb0);                                    \
        const int32x4_t i1 = vdotq_s32(vdotq_s32(z, qa, ka1), qb, kb1);                                    \
        a0[g] = vfmaq_laneq_f32(a0[g], vcvtq_f32_s32(i0), s0##SV, LN);                                     \
        a1[g] = vfmaq_laneq_f32(a1[g], vcvtq_f32_s32(i1), s1##SV, LN);                                     \
    }
        Q8G8(0, lo, 0) Q8G8(1, lo, 1) Q8G8(2, lo, 2) Q8G8(3, lo, 3)
        Q8G8(4, hi, 0) Q8G8(5, hi, 1) Q8G8(6, hi, 2) Q8G8(7, hi, 3)
#undef Q8G8
    }
    for (int g = 0; g < 8; g++) {
        s[g * ld + t] = vaddvq_f32(a0[g]);
        s[g * ld + t + 1] = vaddvq_f32(a1[g]);
    }
}

// Scores of 4 cache rows against 8 query heads with SMMLA (2 heads x 8 bytes times 2 rows x 8 bytes, 32 multiply-adds
// per instruction): qp holds the head pairs interleaved in 8-byte runs, [hd / 8][4 pairs][16], and dqp their scales
// as [hd / QB][4 pairs][dq_a, dq_a, dq_b, dq_b]; s[g * ld + t + p]
static inline __attribute__((always_inline)) void att_scores_q8_g8m(const int8_t *qp, const float *dqp, int hd,
                                                                     const int8_t *const *k, const uint16_t *const *kd,
                                                                     float *s, int ld, int t) {
    float32x4_t f[2][4];
    for (int i = 0; i < 4; i++) f[0][i] = f[1][i] = vdupq_n_f32(0);
    const int32x4_t z = vdupq_n_s32(0);
    for (int b = 0; b < hd / QB; b++) {
        int32x4_t acc[2][4] = {{z, z, z, z}, {z, z, z, z}};
        for (int ks = 0; ks < QB / 8; ks++) {
            const int o = b * QB + ks * 8;
            const int8x16_t B0 = vcombine_s8(vld1_s8(k[0] + o), vld1_s8(k[1] + o));
            const int8x16_t B1 = vcombine_s8(vld1_s8(k[2] + o), vld1_s8(k[3] + o));
            const int8_t *a = qp + (size_t)(o / 8) * 64;
            for (int hp = 0; hp < 4; hp++) {
                const int8x16_t A = vld1q_s8(a + 16 * hp);
                acc[0][hp] = vmmlaq_s32(acc[0][hp], A, B0);
                acc[1][hp] = vmmlaq_s32(acc[1][hp], A, B1);
            }
        }
        const float d0 = fp16_to_f32(kd[0][b]), d1 = fp16_to_f32(kd[1][b]);
        const float d2 = fp16_to_f32(kd[2][b]), d3 = fp16_to_f32(kd[3][b]);
        const float32x4_t p0 = {d0, d1, d0, d1}, p1 = {d2, d3, d2, d3};
        for (int hp = 0; hp < 4; hp++) {
            const float32x4_t dq = vld1q_f32(dqp + (b * 4 + hp) * 4);
            f[0][hp] = vfmaq_f32(f[0][hp], vcvtq_f32_s32(acc[0][hp]), vmulq_f32(dq, p0));
            f[1][hp] = vfmaq_f32(f[1][hp], vcvtq_f32_s32(acc[1][hp]), vmulq_f32(dq, p1));
        }
    }
    for (int pi = 0; pi < 2; pi++)
        for (int hp = 0; hp < 4; hp++) {
            float v[4];
            vst1q_f32(v, f[pi][hp]);
            s[(2 * hp) * ld + t + 2 * pi] = v[0];
            s[(2 * hp) * ld + t + 2 * pi + 1] = v[1];
            s[(2 * hp + 1) * ld + t + 2 * pi] = v[2];
            s[(2 * hp + 1) * ld + t + 2 * pi + 1] = v[3];
        }
}

// Scores of 4 cache rows against 2 query heads (q8 [2][hd], scales dqT [nb][2]): s[g * ld + t + p]
static inline __attribute__((always_inline)) void att_scores_q8_g2(const int8_t *q8, const float *dqT, int hd,
                                                                    const int8_t *const *k, const uint16_t *const *kd,
                                                                    float *s, int ld, int t) {
    const int32x4_t z = vdupq_n_s32(0);
    float32x4_t a[4][2];
    for (int p = 0; p < 4; p++) a[p][0] = a[p][1] = vdupq_n_f32(0);
    for (int b = 0; b < hd / QB; b++) {
        const float dk_[4] = {fp16_to_f32(kd[0][b]), fp16_to_f32(kd[1][b]), fp16_to_f32(kd[2][b]),
                              fp16_to_f32(kd[3][b])};
        const float32x4_t dk = vld1q_f32(dk_);
        const float32x4_t sc0 = vmulq_n_f32(dk, dqT[b * 2]), sc1 = vmulq_n_f32(dk, dqT[b * 2 + 1]);
        const int8x16_t q0a = vld1q_s8(q8 + b * QB), q0b = vld1q_s8(q8 + b * QB + 16);
        const int8x16_t q1a = vld1q_s8(q8 + hd + b * QB), q1b = vld1q_s8(q8 + hd + b * QB + 16);
#define Q8G2(p)                                                                                     \
    {                                                                                               \
        const int8x16_t ka = vld1q_s8(k[p] + b * QB), kb = vld1q_s8(k[p] + b * QB + 16);            \
        a[p][0] = vfmaq_laneq_f32(a[p][0], vcvtq_f32_s32(vdotq_s32(vdotq_s32(z, q0a, ka), q0b, kb)), sc0, p); \
        a[p][1] = vfmaq_laneq_f32(a[p][1], vcvtq_f32_s32(vdotq_s32(vdotq_s32(z, q1a, ka), q1b, kb)), sc1, p); \
    }
        Q8G2(0) Q8G2(1) Q8G2(2) Q8G2(3)
#undef Q8G2
    }
    for (int p = 0; p < 4; p++) {
        s[t + p] = vaddvq_f32(a[p][0]);
        s[ld + t + p] = vaddvq_f32(a[p][1]);
    }
}

// o[g][0 .. hd) (+)= sum over t < np of w[g * ld + t] * v_t, 8 heads, values of rows v (int8, stride hd) with scales vd.
// The products and the sum over the chunk's np <= ATT_VCHUNK positions are in f16 (8 lanes per instruction: values
// are int8, exact in f16, and the weights times the block scale are rounded once); each chunk's sum is then added to
// the f32 outputs. llama.cpp's flash attention keeps the whole sum in f16.
static void att_values_q8_g8(const int8_t *v, const uint16_t *vd, int hd, int np, const float *w, int ld,
                             float (*o)[512], int accum) {
    const int nb = hd / QB;
    // per position and block, the 8 heads' weights times the block scale, in f16
    static _Thread_local float16x8_t cf[ATT_VCHUNK][16];
    for (int t = 0; t < np; t++) {
        float wt_[8];
        for (int g = 0; g < 8; g++) wt_[g] = w[g * ld + t];
        const float32x4_t wlo = vld1q_f32(wt_), whi = vld1q_f32(wt_ + 4);
        for (int b = 0; b < nb; b++) {
            const float d = fp16_to_f32(vd[(size_t)t * nb + b]);
            cf[t][b] = vcombine_f16(vcvt_f16_f32(vmulq_n_f32(wlo, d)), vcvt_f16_f32(vmulq_n_f32(whi, d)));
        }
    }
    for (int c0 = 0; c0 < hd; c0 += 16) {
        const int b = c0 / QB;
        float16x8_t a[8][2];
        for (int g = 0; g < 8; g++) a[g][0] = a[g][1] = vdupq_n_f16(0);
        for (int t = 0; t < np; t++) {
            const int8x16_t v8 = vld1q_s8(v + (size_t)t * hd + c0);
            const float16x8_t v0 = vcvtq_f16_s16(vmovl_s8(vget_low_s8(v8))), v1 = vcvtq_f16_s16(vmovl_high_s8(v8));
            const float16x8_t c = cf[t][b];
#define Q8V16(g)                                       \
    a[g][0] = vfmaq_laneq_f16(a[g][0], v0, c, g); \
    a[g][1] = vfmaq_laneq_f16(a[g][1], v1, c, g);
            Q8V16(0) Q8V16(1) Q8V16(2) Q8V16(3) Q8V16(4) Q8V16(5) Q8V16(6) Q8V16(7)
#undef Q8V16
        }
        for (int g = 0; g < 8; g++)
            for (int h = 0; h < 2; h++) {
                float32x4_t lo = vcvt_f32_f16(vget_low_f16(a[g][h])), hi = vcvt_high_f32_f16(a[g][h]);
                if (accum) {
                    lo = vaddq_f32(lo, vld1q_f32(o[g] + c0 + 8 * h));
                    hi = vaddq_f32(hi, vld1q_f32(o[g] + c0 + 8 * h + 4));
                }
                vst1q_f32(o[g] + c0 + 8 * h, lo);
                vst1q_f32(o[g] + c0 + 8 * h + 4, hi);
            }
    }
}

// the same for 2 heads, by blocks of 32 columns
static void att_values_q8_g2(const int8_t *v, const uint16_t *vd, int hd, int np, const float *w, int ld,
                             float (*o)[512], int accum) {
    const int nb = hd / QB;
    for (int b = 0; b < nb; b++) {
        const int c0 = b * QB;
        float16x8_t a0[4], a1[4];
        for (int c = 0; c < 4; c++) a0[c] = a1[c] = vdupq_n_f16(0);
        for (int t = 0; t < np; t++) {
            const float d = fp16_to_f32(vd[(size_t)t * nb + b]);
            const float16x4_t wv = vcvt_f16_f32(vmulq_n_f32((float32x4_t){w[t], w[ld + t], 0, 0}, d));
            const int8_t *vt = v + (size_t)t * hd + c0;
            const int8x16_t x0 = vld1q_s8(vt), x1 = vld1q_s8(vt + 16);
            const float16x8_t f0 = vcvtq_f16_s16(vmovl_s8(vget_low_s8(x0))), f1 = vcvtq_f16_s16(vmovl_high_s8(x0));
            const float16x8_t f2 = vcvtq_f16_s16(vmovl_s8(vget_low_s8(x1))), f3 = vcvtq_f16_s16(vmovl_high_s8(x1));
            a0[0] = vfmaq_lane_f16(a0[0], f0, wv, 0);
            a0[1] = vfmaq_lane_f16(a0[1], f1, wv, 0);
            a0[2] = vfmaq_lane_f16(a0[2], f2, wv, 0);
            a0[3] = vfmaq_lane_f16(a0[3], f3, wv, 0);
            a1[0] = vfmaq_lane_f16(a1[0], f0, wv, 1);
            a1[1] = vfmaq_lane_f16(a1[1], f1, wv, 1);
            a1[2] = vfmaq_lane_f16(a1[2], f2, wv, 1);
            a1[3] = vfmaq_lane_f16(a1[3], f3, wv, 1);
        }
        for (int c = 0; c < 4; c++)
            for (int g = 0; g < 2; g++) {
                const float16x8_t x = g ? a1[c] : a0[c];
                float32x4_t lo = vcvt_f32_f16(vget_low_f16(x)), hi = vcvt_high_f32_f16(x);
                float *dst = o[g] + c0 + 8 * c;
                if (accum) lo = vaddq_f32(lo, vld1q_f32(dst)), hi = vaddq_f32(hi, vld1q_f32(dst + 4));
                vst1q_f32(dst, lo);
                vst1q_f32(dst + 4, hi);
            }
    }
}

// scores of the 8-bit cache rows k (scales kd) t in [ta, tb) of a run of n rows against the query heads of one token
// (q8 [group][hd], dqT [hd / QB][group]; qp, dqp: the same packed for SMMLA): s[g * ld + t]. ta is a multiple of 4;
// rows past the run's end are padded with copies of its last row (their scores land in the padding or in the next
// run's first columns, which that run then overwrites).
static void att_scores_q8_range(const int8_t *k, const uint16_t *kd, int n, int ta, int tb, const int8_t *q8,
                                const float *dqT, const int8_t *qp, const float *dqp, int hd, int group, float *sr,
                                int ld) {
    const int nb = hd / QB;
    if (group == 8 && g_qk_mmla) {
        for (int t = ta; t < tb; t += 4) {  // 4 rows at a time
            const int8_t *kk[4];
            const uint16_t *dd[4];
            for (int p = 0; p < 4; p++) {
                const int tp = t + p < n ? t + p : n - 1;
                kk[p] = k + (size_t)tp * hd, dd[p] = kd + (size_t)tp * nb;
            }
            att_scores_q8_g8m(qp, dqp, hd, kk, dd, sr, ld, t);
        }
    } else if (group == 8) {
        for (int t = ta; t < tb; t += 2) {  // pairs of rows, an odd last row paired with itself
            const int t1 = t + 1 < n ? t + 1 : t;
            att_scores_q8_g8(q8, dqT, hd, k + (size_t)t * hd, k + (size_t)t1 * hd, kd + (size_t)t * nb,
                             kd + (size_t)t1 * nb, sr, ld, t);
        }
    } else if (group == 2) {
        for (int t = ta; t < tb; t += 4) {
            const int8_t *kk[4];
            const uint16_t *dd[4];
            for (int p = 0; p < 4; p++) {
                const int tp = t + p < n ? t + p : n - 1;
                kk[p] = k + (size_t)tp * hd, dd[p] = kd + (size_t)tp * nb;
            }
            att_scores_q8_g2(q8, dqT, hd, kk, dd, sr, ld, t);
        }
    } else {
        for (int t = ta; t < tb; t++)
            for (int g = 0; g < group; g++) {
                float acc = 0;
                for (int b = 0; b < nb; b++) {
                    int32_t isum = 0;
                    for (int i = 0; i < QB; i++) isum += q8[g * hd + b * QB + i] * k[(size_t)t * hd + b * QB + i];
                    acc += (float)isum * dqT[b * group + g] * fp16_to_f32(kd[(size_t)t * nb + b]);
                }
                sr[g * ld + t] = acc;
            }
    }
}

// o[g] (+)= the weighted sum of the 8-bit value rows v (scales vd) t < np, weights s[g * ld + t]
static void att_values_q8(const int8_t *v, const uint16_t *vd, int hd, int group, int np, const float *sr, int ld,
                          float (*o)[512], int acc) {
    const int nb = hd / QB;
    if (group == 8) att_values_q8_g8(v, vd, hd, np, sr, ld, o, acc);
    else if (group == 2) att_values_q8_g2(v, vd, hd, np, sr, ld, o, acc);
    else {
        if (!acc)
            for (int g = 0; g < group; g++) memset(o[g], 0, sizeof(float) * hd);
        for (int t = 0; t < np; t++)
            for (int g = 0; g < group; g++)
                for (int c = 0; c < hd; c++)
                    o[g][c] += sr[g * ld + t] * fp16_to_f32(vd[(size_t)t * nb + c / QB]) * (float)v[(size_t)t * hd + c];
    }
}

// one token's share of a block of the 8-bit cache: its quantized query heads q8 [group][hd] and dqT [hd / QB][group],
// how many positions it sees from the block's start, its score scratch (group * (nt + 4)) and its partial results
typedef struct {
    const int8_t *q8;
    const float *dqT;
    int nt;
    float *s;
    float (*o)[512];
    float *m, *l;
} att_tok;

#define ATT_MAX_T 4     // tokens per attn_block_q8 call (MTP verification batches)
#define ATT_SCHUNK 256  // positions per chunk of the scores (read once for all the tokens)

// attn_block on the 8-bit cache, for T tokens that see the positions from the same start lo + t0 (consecutive tokens
// of an MTP verification batch; one token in decode): each chunk of cache rows is read once for all of them, and
// each token's arithmetic is exactly the one-token one, so verification reproduces plain decoding bit for bit
static void attn_block_q8(const layer *L, int T, const att_tok *tk, int hk, int group, int lo, int t0) {
    const int hd = L->head_dim, R = L->kv_len, nb = hd / QB;
    const int8_t *kh = L->kq + (size_t)hk * R * hd, *vh = L->vq + (size_t)hk * R * hd;
    const uint16_t *kdh = L->kd + (size_t)hk * R * nb, *vdh = L->vd + (size_t)hk * R * nb;
    int8_t qp[ATT_MAX_T][512 / 8 * 64];
    float dqp[ATT_MAX_T][512 / QB * 16];
    if (group == 8 && g_qk_mmla)  // head pairs interleaved in 8-byte runs, and their scales, for SMMLA
        for (int u = 0; u < T; u++) {
            for (int ks = 0; ks < hd / 8; ks++)
                for (int hp = 0; hp < 4; hp++) {
                    memcpy(qp[u] + ks * 64 + hp * 16, tk[u].q8 + (size_t)(2 * hp) * hd + ks * 8, 8);
                    memcpy(qp[u] + ks * 64 + hp * 16 + 8, tk[u].q8 + (size_t)(2 * hp + 1) * hd + ks * 8, 8);
                }
            for (int b = 0; b < nb; b++)
                for (int hp = 0; hp < 4; hp++) {
                    float *d = dqp[u] + (b * 4 + hp) * 4;
                    d[0] = d[1] = tk[u].dqT[b * 8 + 2 * hp];
                    d[2] = d[3] = tk[u].dqT[b * 8 + 2 * hp + 1];
                }
        }
    // the block's slots, in at most two contiguous runs when it wraps around the ring (the same start for every token,
    // lengths that differ at the end)
    const int slot0 = (lo + t0) % R;
    int len[ATT_MAX_T][2], maxlen[2] = {0, 0};
    for (int u = 0; u < T; u++) {
        len[u][0] = tk[u].nt < R - slot0 ? tk[u].nt : R - slot0;
        len[u][1] = tk[u].nt - len[u][0];
        for (int r = 0; r < 2; r++) maxlen[r] = len[u][r] > maxlen[r] ? len[u][r] : maxlen[r];
    }
    for (int r = 0; r < 2; r++) {
        const int slot = r ? 0 : slot0;
        const int8_t *k = kh + (size_t)slot * hd;
        const uint16_t *kd = kdh + (size_t)slot * nb;
        for (int c = 0; c < maxlen[r]; c += ATT_SCHUNK)
            for (int u = 0; u < T; u++) {
                const int n = len[u][r], ce = c + ATT_SCHUNK < n ? c + ATT_SCHUNK : n;
                if (c < n)
                    att_scores_q8_range(k, kd, n, c, ce, tk[u].q8, tk[u].dqT, qp[u], dqp[u], hd, group,
                                        tk[u].s + (r ? len[u][0] : 0), tk[u].nt + 4);
            }
    }
    for (int u = 0; u < T; u++)
        for (int g = 0; g < group; g++)
            tk[u].m[g] = softmax_block(tk[u].s + (size_t)g * (tk[u].nt + 4), tk[u].nt, &tk[u].l[g]);
    for (int r = 0; r < 2; r++) {
        const int slot = r ? 0 : slot0;
        for (int p0 = 0; p0 < maxlen[r]; p0 += ATT_VCHUNK) {
            const int8_t *vc = vh + (size_t)(slot + p0) * hd;
            const uint16_t *vdc = vdh + (size_t)(slot + p0) * nb;
            for (int u = 0; u < T; u++) {
                const int n = len[u][r];
                if (p0 >= n) continue;
                const int np = n - p0 < ATT_VCHUNK ? n - p0 : ATT_VCHUNK;
                att_values_q8(vc, vdc, hd, group, np, tk[u].s + (r ? len[u][0] : 0) + p0, tk[u].nt + 4, tk[u].o,
                              r > 0 || p0 > 0);
            }
        }
    }
}

// the query heads of one KV head quantized for attn_block_q8: q [group][hd] -> q8 [group][hd], dqT [hd / QB][group]
static void quantize_query(const float *q, int group, int hd, int8_t *q8, float *dqT) {
    float d[512 / QB];
    for (int g = 0; g < group; g++) {
        quantize_q8_row(q + (size_t)g * hd, hd, q8 + (size_t)g * hd, NULL, d);
        for (int b = 0; b < hd / QB; b++) dqT[b * group + g] = d[b];
    }
}

// cache rows [n] of one KV head dequantized to f16 (the tiled prefill attention reads f16 rows)
static void dequant_rows_f16(const int8_t *q, const uint16_t *d, int hd, uint16_t *out) {
    for (int b = 0; b < hd / QB; b++) {
        const float s = fp16_to_f32(d[b]);
        for (int h = 0; h < 2; h++) {
            const int8x16_t v8 = vld1q_s8(q + b * QB + 16 * h);
            const int16x8_t lo = vmovl_s8(vget_low_s8(v8)), hi = vmovl_high_s8(v8);
            const float32x4_t f0 = vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo))), s);
            const float32x4_t f1 = vmulq_n_f32(vcvtq_f32_s32(vmovl_high_s16(lo)), s);
            const float32x4_t f2 = vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi))), s);
            const float32x4_t f3 = vmulq_n_f32(vcvtq_f32_s32(vmovl_high_s16(hi)), s);
            uint16_t *o = out + b * QB + 16 * h;
            vst1q_u16(o, vreinterpretq_u16_f16(vcombine_f16(vcvt_f16_f32(f0), vcvt_f16_f32(f1))));
            vst1q_u16(o + 8, vreinterpretq_u16_f16(vcombine_f16(vcvt_f16_f32(f2), vcvt_f16_f32(f3))));
        }
    }
}

static _Thread_local float *att_ws;
static _Thread_local size_t att_ws_cap;

static void attn_worker(void *arg, int ith, int nth) {
    const attn_job *j = arg;
    const layer *L = j->L;
    const int hd = L->head_dim, n_kv = L->n_kv, group = j->n_head / n_kv, n_tasks = n_kv * j->n_blocks;
    const size_t ss = (size_t)group * (j->block + 4);  // score scratch per token
    if (att_ws_cap < ss * j->T) {
        free(att_ws);
        att_ws_cap = ss * j->T;
        att_ws = (float *)malloc(sizeof(float) * att_ws_cap);
        if (!att_ws) abort();
    }
    for (int task = ith; task < n_tasks; task += nth) {
        const int hk = task / j->n_blocks, b = task % j->n_blocks, t0 = b * j->block;
        if (L->kq) {
            att_tok tk[ATT_MAX_T];
            int T = 0;
            for (int u = 0; u < j->T; u++) {
                const int n_pos = j->n_pos + u, t1 = t0 + j->block < n_pos ? t0 + j->block : n_pos;
                if (t1 <= t0) continue;  // this token's positions end before the block
                const int slot = u * n_tasks + task;
                tk[T++] = (att_tok){j->q8 + ((size_t)u * j->n_head + (size_t)hk * group) * hd,
                                    j->dqT + ((size_t)u * n_kv + hk) * (hd / QB) * group,
                                    t1 - t0,
                                    att_ws + ss * u,
                                    att_o[slot],
                                    att_m[slot],
                                    att_l[slot]};
            }
            attn_block_q8(L, T, tk, hk, group, j->lo, t0);
        } else {
            const int t1 = t0 + j->block < j->n_pos ? t0 + j->block : j->n_pos;
            attn_block(L, j->q + (size_t)hk * group * hd, hk, group, j->lo, t0, t1 - t0, att_ws, att_o[task],
                       att_m[task], att_l[task]);
        }
    }
}

// attention of n consecutive tokens (positions pos0 ..), all in the cache: one task per token and KV head, each over
// all of its positions in one block. q, out: [n][n_head][hd].
typedef struct {
    const layer *L;
    const float *q;
    float *out;
    int n, nh, pos0;
    _Alignas(64) atomic_int next;
} attn_batch_job;

static _Thread_local float *att_s;
static _Thread_local size_t att_s_cap;

static void attn_batch_worker(void *arg, int ith, int nth) {
    (void)ith, (void)nth;
    attn_batch_job *j = arg;
    const layer *L = j->L;
    const int hd = L->head_dim, n_kv = L->n_kv, group = j->nh / n_kv;
    float q16[ATT_MAX_GROUP * 512], m[ATT_MAX_GROUP], l[ATT_MAX_GROUP];
    static _Thread_local float o[ATT_MAX_GROUP][512];
    for (;;) {
        const int task = atomic_fetch_add_explicit(&j->next, 1, memory_order_relaxed);
        if (task >= j->n * n_kv) return;
        // the last tokens see the most positions: hand them out first
        const int t = j->n - 1 - task / n_kv, hk = task % n_kv, pos = j->pos0 + t;
        const int lo = L->swa && pos - L->window + 1 > 0 ? pos - L->window + 1 : 0, n_pos = pos - lo + 1;
        const size_t need = (size_t)group * (n_pos + 4);
        if (att_s_cap < need) {
            free(att_s);
            att_s_cap = need + need / 2;
            att_s = (float *)malloc(sizeof(float) * att_s_cap);
        }
        const float *q = j->q + ((size_t)t * j->nh + (size_t)hk * group) * hd;
        if (L->kq) {
            int8_t q8[ATT_MAX_GROUP * 512];
            float dqT[ATT_MAX_GROUP * 512 / QB];
            quantize_query(q, group, hd, q8, dqT);
            const att_tok tk = {q8, dqT, n_pos, att_s, o, m, l};
            attn_block_q8(L, 1, &tk, hk, group, lo, 0);
        } else {
            for (int i = 0; i < group * hd; i++) q16[i] = (float)(__fp16)q[i];
            attn_block(L, q16, hk, group, lo, 0, n_pos, att_s, o, m, l);
        }
        for (int g = 0; g < group; g++) {
            float *dst = j->out + ((size_t)t * j->nh + (size_t)hk * group + g) * hd;
            const float inv = 1.0f / l[g];
            for (int c = 0; c < hd; c++) dst[c] = o[g][c] * inv;
        }
    }
}

// Tiled batch attention (prompt prefill): a task is one KV head and a tile of consecutive tokens, ATT_TILE_ROWS query
// rows in all (tokens x the query heads sharing the KV head). The cache rows the tile sees are read once per block of
// ATT_KBLK positions for all of its rows, instead of once per token, with an online softmax across blocks. Per-token
// results match attn_batch_worker up to the order of the float sums.
#define ATT_TILE_ROWS 32
#define ATT_KBLK 64

typedef struct {
    const layer *L;
    const float *q;
    float *out;
    int n, nh, pos0, tile_tokens, n_tiles;
    _Alignas(64) atomic_int next;
} attn_tile_job;

typedef struct {
    float q[ATT_TILE_ROWS][512];  // f16-rounded query rows
    float o[ATT_TILE_ROWS][512];  // unnormalized outputs
    float s[ATT_TILE_ROWS][ATT_KBLK];
    float m[ATT_TILE_ROWS], l[ATT_TILE_ROWS];
    int lo[ATT_TILE_ROWS], hi[ATT_TILE_ROWS];  // positions each row sees
    uint16_t vbuf[ATT_KBLK][512];  // 8-bit cache: the current block's V rows in f16
    // 8-bit cache: query rows and the block's K rows quantized, in pairs interleaved by 8-byte runs for SMMLA, with
    // their scales as SMMLA's 2x2 results lay out (row pair: {d0, d0, d1, d1}, key pair: {d0, d1, d0, d1}); the
    // softmax weights in f16, transposed
    int8_t qpk[ATT_TILE_ROWS / 2][512 / 8][16];
    float dqv[ATT_TILE_ROWS / 2][512 / 32][4];
    int8_t kpk[ATT_KBLK / 2][512 / 8][16];
    float dkv[ATT_KBLK / 2][512 / 32][4];
    float16_t pT[ATT_KBLK][ATT_TILE_ROWS];
} attn_tile_buf;

static _Thread_local attn_tile_buf *att_tb;

// scores of 4 query rows against 4 cache rows (f16): s[r][j] = q_r . k_j
static inline void tile_scores_4x4(const float (*q)[512], const uint16_t *const *k, int hd, float (*s)[ATT_KBLK],
                                   int j0) {
    float32x4_t acc[4][4];
    for (int a = 0; a < 4; a++)
        for (int b = 0; b < 4; b++) acc[a][b] = vdupq_n_f32(0);
    for (int i = 0; i < hd; i += 4) {
        float32x4_t kv[4], qv[4];
        for (int b = 0; b < 4; b++) kv[b] = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(k[b] + i)));
        for (int a = 0; a < 4; a++) qv[a] = vld1q_f32(q[a] + i);
        for (int a = 0; a < 4; a++)
            for (int b = 0; b < 4; b++) acc[a][b] = vfmaq_f32(acc[a][b], qv[a], kv[b]);
    }
    for (int a = 0; a < 4; a++)
        for (int b = 0; b < 4; b++) s[a][j0 + b] = vaddvq_f32(acc[a][b]);
}

// o[r][c0 .. c0 + 16) += sum over j of p[r][j] * v_j[c0 .. c0 + 16), 4 rows
static inline void tile_values_4x16(float (*o)[512], const uint16_t *const *v, int nk, const float (*p)[ATT_KBLK],
                                    int c0) {
    float32x4_t acc[4][4];
    for (int a = 0; a < 4; a++)
        for (int c = 0; c < 4; c++) acc[a][c] = vld1q_f32(o[a] + c0 + 4 * c);
    for (int j = 0; j < nk; j++) {
        const float16x8_t h0 = vreinterpretq_f16_u16(vld1q_u16(v[j] + c0));
        const float16x8_t h1 = vreinterpretq_f16_u16(vld1q_u16(v[j] + c0 + 8));
        const float32x4_t v0 = vcvt_f32_f16(vget_low_f16(h0)), v1 = vcvt_high_f32_f16(h0);
        const float32x4_t v2 = vcvt_f32_f16(vget_low_f16(h1)), v3 = vcvt_high_f32_f16(h1);
        for (int a = 0; a < 4; a++) {
            const float w = p[a][j];
            acc[a][0] = vfmaq_n_f32(acc[a][0], v0, w);
            acc[a][1] = vfmaq_n_f32(acc[a][1], v1, w);
            acc[a][2] = vfmaq_n_f32(acc[a][2], v2, w);
            acc[a][3] = vfmaq_n_f32(acc[a][3], v3, w);
        }
    }
    for (int a = 0; a < 4; a++)
        for (int c = 0; c < 4; c++) vst1q_f32(o[a] + c0 + 4 * c, acc[a][c]);
}

// 8-bit cache: scores of 8 query rows (row pairs rp0 .. rp0 + 3) against 4 cache rows (key pairs kp0, kp0 + 1) with
// SMMLA, 32 multiply-adds per instruction; integer sums per block of 32, then times both scales
static inline __attribute__((always_inline)) void tile_scores_q8_8x4(const attn_tile_buf *B, int nb, int rp0, int kp0,
                                                                      float (*s)[ATT_KBLK]) {
    float32x4_t f[4][2];
    for (int a = 0; a < 4; a++) f[a][0] = f[a][1] = vdupq_n_f32(0);
    const int32x4_t z = vdupq_n_s32(0);
    for (int b = 0; b < nb; b++) {
        int32x4_t acc[4][2] = {{z, z}, {z, z}, {z, z}, {z, z}};
        for (int ks = 4 * b; ks < 4 * b + 4; ks++) {
            const int8x16_t B0 = vld1q_s8(B->kpk[kp0][ks]), B1 = vld1q_s8(B->kpk[kp0 + 1][ks]);
            for (int a = 0; a < 4; a++) {
                const int8x16_t A = vld1q_s8(B->qpk[rp0 + a][ks]);
                acc[a][0] = vmmlaq_s32(acc[a][0], A, B0);
                acc[a][1] = vmmlaq_s32(acc[a][1], A, B1);
            }
        }
        const float32x4_t k0 = vld1q_f32(B->dkv[kp0][b]), k1 = vld1q_f32(B->dkv[kp0 + 1][b]);
        for (int a = 0; a < 4; a++) {
            const float32x4_t d = vld1q_f32(B->dqv[rp0 + a][b]);
            f[a][0] = vfmaq_f32(f[a][0], vcvtq_f32_s32(acc[a][0]), vmulq_f32(d, k0));
            f[a][1] = vfmaq_f32(f[a][1], vcvtq_f32_s32(acc[a][1]), vmulq_f32(d, k1));
        }
    }
    for (int a = 0; a < 4; a++)
        for (int c = 0; c < 2; c++) {
            const int r = 2 * (rp0 + a), jj = 2 * (kp0 + c);
            vst1_f32(s[r] + jj, vget_low_f32(f[a][c]));
            vst1_f32(s[r + 1] + jj, vget_high_f32(f[a][c]));
        }
}

// o[r0 + g][c0 .. c0 + 16) += sum over j < nk of pT[j][r0 + g] * v_j[c0 .. c0 + 16), 8 rows; the products and the
// block's sum in f16 (as the one-token 8-bit path), then added to the f32 outputs
static inline __attribute__((always_inline)) void tile_values_f16_8x16(attn_tile_buf *B, int nk, int r0, int c0) {
    float16x8_t a[8][2];
    for (int g = 0; g < 8; g++) a[g][0] = a[g][1] = vdupq_n_f16(0);
    for (int jj = 0; jj < nk; jj++) {
        const float16x8_t p = vld1q_f16(B->pT[jj] + r0);
        const float16x8_t v0 = vreinterpretq_f16_u16(vld1q_u16(B->vbuf[jj] + c0));
        const float16x8_t v1 = vreinterpretq_f16_u16(vld1q_u16(B->vbuf[jj] + c0 + 8));
#define TV16(g)                                   \
    a[g][0] = vfmaq_laneq_f16(a[g][0], v0, p, g); \
    a[g][1] = vfmaq_laneq_f16(a[g][1], v1, p, g);
        TV16(0) TV16(1) TV16(2) TV16(3) TV16(4) TV16(5) TV16(6) TV16(7)
#undef TV16
    }
    for (int g = 0; g < 8; g++)
        for (int h = 0; h < 2; h++) {
            float *dst = B->o[r0 + g] + c0 + 8 * h;
            vst1q_f32(dst, vaddq_f32(vld1q_f32(dst), vcvt_f32_f16(vget_low_f16(a[g][h]))));
            vst1q_f32(dst + 4, vaddq_f32(vld1q_f32(dst + 4), vcvt_high_f32_f16(a[g][h])));
        }
}

// one tile task on the 8-bit cache: the query rows quantized like the K rows (as the one-token path does), scores with
// SMMLA on the int8 rows, values from the block's rows dequantized to f16
static void attn_tile_task_q8(const attn_tile_job *j, attn_tile_buf *B, int tile, int hk) {
    const layer *L = j->L;
    const int hd = L->head_dim, nb = hd / QB, group = j->nh / L->n_kv, R_ring = L->kv_len;
    const int t0 = tile * j->tile_tokens;
    const int nt = j->n - t0 < j->tile_tokens ? j->n - t0 : j->tile_tokens;
    const int R = nt * group, Rp = (R + 7) & ~7;  // rows, padded to 8 with copies of the last one
    int kmin = INT32_MAX, kmax = 0;
    for (int r = 0; r < Rp; r++) {
        const int rr = r < R ? r : R - 1, t = t0 + rr / group, g = rr % group, pos = j->pos0 + t;
        int8_t q8[512];
        float d[512 / QB];
        quantize_q8_row(j->q + ((size_t)t * j->nh + (size_t)hk * group + g) * hd, hd, q8, NULL, d);
        for (int ks = 0; ks < hd / 8; ks++) memcpy(B->qpk[r >> 1][ks] + 8 * (r & 1), q8 + 8 * ks, 8);
        for (int b = 0; b < nb; b++) B->dqv[r >> 1][b][2 * (r & 1)] = B->dqv[r >> 1][b][2 * (r & 1) + 1] = d[b];
        B->lo[r] = L->swa && pos - L->window + 1 > 0 ? pos - L->window + 1 : 0;
        B->hi[r] = pos;
        B->m[r] = -INFINITY, B->l[r] = 0;
        memset(B->o[r], 0, sizeof(float) * hd);
        kmin = B->lo[r] < kmin ? B->lo[r] : kmin;
        kmax = pos > kmax ? pos : kmax;
    }
    for (int kb = kmin; kb <= kmax; kb += ATT_KBLK) {
        const int nk = kmax - kb + 1 < ATT_KBLK ? kmax - kb + 1 : ATT_KBLK, nkp = (nk + 3) & ~3;
        for (int jj = 0; jj < nkp; jj++) {  // padded with copies of the last row
            const size_t row = (size_t)hk * R_ring + (size_t)((kb + (jj < nk ? jj : nk - 1)) % R_ring);
            const int8_t *kr = L->kq + row * hd;
            const uint16_t *kd = L->kd + row * nb;
            for (int ks = 0; ks < hd / 8; ks++) memcpy(B->kpk[jj >> 1][ks] + 8 * (jj & 1), kr + 8 * ks, 8);
            for (int b = 0; b < nb; b++)
                B->dkv[jj >> 1][b][jj & 1] = B->dkv[jj >> 1][b][2 + (jj & 1)] = fp16_to_f32(kd[b]);
            if (jj < nk) dequant_rows_f16(L->vq + row * hd, L->vd + row * nb, hd, B->vbuf[jj]);
        }
        for (int r0 = 0; r0 < Rp; r0 += 8)
            for (int j0 = 0; j0 < nkp; j0 += 4) tile_scores_q8_8x4(B, nb, r0 >> 1, j0 >> 1, B->s);
        // online softmax: masked and padding positions get weight 0, the running outputs are rescaled to the new max
        for (int r = 0; r < Rp; r++) {
            float *sr = B->s[r];
            const int a = B->lo[r] - kb, b = B->hi[r] - kb;  // visible: a <= jj <= b
            float mx = -INFINITY;
            for (int jj = 0; jj < nkp; jj++) {
                if (jj < a || jj > b || jj >= nk) sr[jj] = -INFINITY;
                mx = sr[jj] > mx ? sr[jj] : mx;
            }
            if (mx == -INFINITY) {
                for (int jj = 0; jj < nk; jj++) B->pT[jj][r] = 0;
                continue;
            }
            const float mnew = mx > B->m[r] ? mx : B->m[r];
            const float sc = expf(B->m[r] - mnew);
            float32x4_t sv = vdupq_n_f32(0);
            for (int jj = 0; jj < nkp; jj += 4) {
                const float32x4_t e = vexpq_f32_(vsubq_f32(vld1q_f32(sr + jj), vdupq_n_f32(mnew)));
                sv = vaddq_f32(sv, e);
                const float16x4_t h = vcvt_f16_f32(e);
                B->pT[jj][r] = vget_lane_f16(h, 0), B->pT[jj + 1][r] = vget_lane_f16(h, 1);
                B->pT[jj + 2][r] = vget_lane_f16(h, 2), B->pT[jj + 3][r] = vget_lane_f16(h, 3);
            }
            if (sc != 1.0f) vec_scale(B->o[r], sc, hd);
            B->l[r] = B->l[r] * sc + vaddvq_f32(sv);
            B->m[r] = mnew;
        }
        for (int r0 = 0; r0 < Rp; r0 += 8)
            for (int c0 = 0; c0 < hd; c0 += 16) tile_values_f16_8x16(B, nk, r0, c0);
    }
    for (int r = 0; r < R; r++) {
        const int t = t0 + r / group, g = r % group;
        float *dst = j->out + ((size_t)t * j->nh + (size_t)hk * group + g) * hd;
        const float inv = 1.0f / B->l[r];
        for (int c = 0; c < hd; c++) dst[c] = B->o[r][c] * inv;
    }
}

static void attn_tile_worker(void *arg, int ith, int nth) {
    (void)ith, (void)nth;
    attn_tile_job *j = arg;
    const layer *L = j->L;
    const int hd = L->head_dim, n_kv = L->n_kv, group = j->nh / n_kv, R_ring = L->kv_len;
    if (!att_tb) {
        att_tb = (attn_tile_buf *)_aligned_malloc(sizeof(attn_tile_buf), 64);
        if (!att_tb) abort();
    }
    attn_tile_buf *B = att_tb;
    for (;;) {
        const int task = atomic_fetch_add_explicit(&j->next, 1, memory_order_relaxed);
        if (task >= j->n_tiles * n_kv) return;
        // the last tiles see the most positions: hand them out first
        const int tile = j->n_tiles - 1 - task / n_kv, hk = task % n_kv;
        if (L->kq) {
            attn_tile_task_q8(j, B, tile, hk);
            continue;
        }
        const int t0 = tile * j->tile_tokens;
        const int nt = j->n - t0 < j->tile_tokens ? j->n - t0 : j->tile_tokens;
        const int R = nt * group, Rp = (R + 3) & ~3;  // rows, padded to 4 with copies of the last one
        int kmin = INT32_MAX, kmax = 0;
        for (int r = 0; r < Rp; r++) {
            const int rr = r < R ? r : R - 1, t = t0 + rr / group, g = rr % group, pos = j->pos0 + t;
            const float *src = j->q + ((size_t)t * j->nh + (size_t)hk * group + g) * hd;
            for (int i = 0; i < hd; i++) B->q[r][i] = (float)(__fp16)src[i];
            B->lo[r] = L->swa && pos - L->window + 1 > 0 ? pos - L->window + 1 : 0;
            B->hi[r] = pos;
            B->m[r] = -INFINITY, B->l[r] = 0;
            memset(B->o[r], 0, sizeof(float) * hd);
            kmin = B->lo[r] < kmin ? B->lo[r] : kmin;
            kmax = pos > kmax ? pos : kmax;
        }
        for (int kb = kmin; kb <= kmax; kb += ATT_KBLK) {
            const int nk = kmax - kb + 1 < ATT_KBLK ? kmax - kb + 1 : ATT_KBLK, nkp = (nk + 3) & ~3;
            const uint16_t *kp[ATT_KBLK], *vp[ATT_KBLK];
            for (int jj = 0; jj < nkp; jj++) {
                const size_t row = (size_t)hk * R_ring + (size_t)((kb + (jj < nk ? jj : nk - 1)) % R_ring);
                kp[jj] = L->k_cache + row * hd, vp[jj] = L->v_cache + row * hd;
            }
            for (int r0 = 0; r0 < Rp; r0 += 4)
                for (int j0 = 0; j0 < nkp; j0 += 4)
                    tile_scores_4x4((const float (*)[512])B->q[r0], kp + j0, hd, B->s + r0, j0);
            // online softmax: masked positions get weight 0, the running outputs are rescaled to the new maximum
            for (int r = 0; r < Rp; r++) {
                float *s = B->s[r], mx = -INFINITY;
                const int a = B->lo[r] - kb, b = B->hi[r] - kb;  // visible: a <= jj <= b
                for (int jj = 0; jj < nk; jj++)
                    if (jj >= a && jj <= b && s[jj] > mx) mx = s[jj];
                if (mx == -INFINITY) {
                    for (int jj = 0; jj < nk; jj++) s[jj] = 0;
                    continue;
                }
                const float mnew = mx > B->m[r] ? mx : B->m[r];
                const float sc = expf(B->m[r] - mnew);
                float sum = 0;
                for (int jj = 0; jj < nk; jj++) sum += (s[jj] = jj >= a && jj <= b ? expf(s[jj] - mnew) : 0.f);
                if (sc != 1.0f) vec_scale(B->o[r], sc, hd);
                B->l[r] = B->l[r] * sc + sum;
                B->m[r] = mnew;
            }
            for (int r0 = 0; r0 < Rp; r0 += 4)
                for (int c0 = 0; c0 < hd; c0 += 16)
                    tile_values_4x16(B->o + r0, vp, nk, (const float (*)[ATT_KBLK])B->s + r0, c0);
        }
        for (int r = 0; r < R; r++) {
            const int t = t0 + r / group, g = r % group;
            float *dst = j->out + ((size_t)t * j->nh + (size_t)hk * group + g) * hd;
            const float inv = 1.0f / B->l[r];
            for (int c = 0; c < hd; c++) dst[c] = B->o[r][c] * inv;
        }
    }
}

static int g_att_multi = 1;  // verification batches: one attention call for all their tokens (0: one per token)
void model_set_att_multi(int on) { g_att_multi = on; }

static int g_att_tiled = 1;
void model_set_tiled_attention(int on) { g_att_tiled = on; }

static void prof_add(int k);

// blocks of the split-K decode attention over n_pos positions: a count that keeps every thread busy (a multiple of the
// thread count when one is near, since the tasks are dealt out round robin), of a size that is a multiple of 16 and
// at least 64, so that it changes only every 16 x blocks positions (consecutive tokens share it)
static int att_block_size(int n_kv, int n_pos) {
    const int P = pool_size();
    int n_blocks = (2 * P + n_kv - 1) / n_kv;
    for (int nb = n_blocks; nb < n_blocks + P && nb * n_kv <= ATT_MAX_TASKS / ATT_MAX_T; nb++)
        if (nb * n_kv % P == 0) {
            n_blocks = nb;
            break;
        }
    if (n_blocks * n_kv > ATT_MAX_TASKS / ATT_MAX_T) n_blocks = ATT_MAX_TASKS / ATT_MAX_T / n_kv;
    if (n_blocks < 1) n_blocks = 1;
    const int block = ((n_pos + n_blocks - 1) / n_blocks + 15) & ~15;
    return block > 64 ? block : 64;
}

// T consecutive tokens at positions hi .. hi + T - 1 that all see the cached positions from lo; q, out: [T][nh][hd].
// T > 1 (8-bit cache only) reads the cache once for all of them, with each token's result exactly the one T = 1 gives.
void model_attention_n(const layer *L, int nh, int lo, int hi, int T, const float *q, float *out) {
    const int hd = L->head_dim, n_kv = L->n_kv, group = nh / n_kv, n_pos = hi - lo + 1;
    const int block = att_block_size(n_kv, n_pos);
    if (T > 1 && (!L->kq || T > ATT_MAX_T || att_block_size(n_kv, n_pos + T - 1) != block)) {
        for (int u = 0; u < T; u++)
            model_attention_n(L, nh, lo, hi + u, 1, q + (size_t)u * nh * hd, out + (size_t)u * nh * hd);
        return;
    }
    const int n_blocks = (n_pos + T - 1 + block - 1) / block;  // the last token's
    // Q is rounded to f16 like the K cache, as llama.cpp does for the QK product
    static float q16[ATT_MAX_GROUP * 16 * 512];
    static int8_t q8[ATT_MAX_T * ATT_MAX_GROUP * 16 * 512];
    static float dqT[ATT_MAX_T * ATT_MAX_GROUP * 16 * 512 / QB];
    if (L->kq) {  // the 8-bit cache: the query quantized like the K rows, per token and KV head
        for (int u = 0; u < T; u++)
            for (int hk = 0; hk < n_kv; hk++)
                quantize_query(q + ((size_t)u * nh + (size_t)hk * group) * hd, group, hd,
                               q8 + ((size_t)u * nh + (size_t)hk * group) * hd,
                               dqT + ((size_t)u * n_kv + hk) * (hd / QB) * group);
    } else {
        for (int i = 0; i < nh * hd; i++) q16[i] = (float)(__fp16)q[i];
    }
    attn_job aj = {L, q16, q8, dqT, nh, lo, n_pos, n_blocks, block, T};
    prof_add(1);
    pool_run(attn_worker, &aj);
    prof_add(2);
    const int n_tasks = n_kv * n_blocks;
    for (int u = 0; u < T; u++) {
        const int nbu = (n_pos + u + block - 1) / block;  // this token's blocks
        for (int hq = 0; hq < nh; hq++) {
            const int hk = hq / group, g = hq % group, base = u * n_tasks + hk * n_blocks;
            float M = -INFINITY;
            for (int b = 0; b < nbu; b++) M = att_m[base + b][g] > M ? att_m[base + b][g] : M;
            float *o = out + ((size_t)u * nh + hq) * hd, Lsum = 0;
            memset(o, 0, sizeof(float) * hd);
            for (int b = 0; b < nbu; b++) {
                const float w = expf(att_m[base + b][g] - M);
                Lsum += att_l[base + b][g] * w;
                vec_mad_f32(o, att_o[base + b][g], w, hd);
            }
            vec_scale(o, 1.0f / Lsum, hd);
        }
    }
    prof_add(7);
}

// q: [nh][hd] against the cached positions lo .. hi; out: [nh][hd]
void model_attention(const layer *L, int nh, int lo, int hi, const float *q, float *out) {
    model_attention_n(L, nh, lo, hi, 1, q, out);
}

// q: [n_head][hd] at position pos (already in the cache)
static void attention(model *m, const layer *L, int pos, const float *q, float *out) {
    model_attention(L, (int)m->hp.n_head, L->swa && pos - L->window + 1 > 0 ? pos - L->window + 1 : 0, pos, q, out);
}

// ---------------------------------------------------------------------------------------------------------------
// profiling: time per phase of the forward pass, accumulated over calls

static double prof_acc[16];
static uint64_t prof_faults[16], prof_last_faults;
static LARGE_INTEGER prof_last, prof_freq;
static int prof_count_faults;

void model_profile_faults(int on) { prof_count_faults = on; }

static uint64_t page_faults(void) {
    PROCESS_MEMORY_COUNTERS pmc;
    return GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof pmc) ? pmc.PageFaultCount : 0;
}

static void prof_mark(void) {
    if (!prof_freq.QuadPart) QueryPerformanceFrequency(&prof_freq);
    QueryPerformanceCounter(&prof_last);
    if (prof_count_faults) prof_last_faults = page_faults();
}

static void prof_add(int k) {
    LARGE_INTEGER t;
    QueryPerformanceCounter(&t);
    prof_acc[k] += (double)(t.QuadPart - prof_last.QuadPart) / (double)prof_freq.QuadPart;
    prof_last = t;
    if (prof_count_faults) {
        const uint64_t f = page_faults();
        prof_faults[k] += f - prof_last_faults;
        prof_last_faults = f;
    }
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
            fprintf(stderr, "  %-32s %7.2f ms  %5.1f%%  %8.1f page faults\n", names[k], prof_acc[k] * 1e3 / n_tokens,
                    100 * prof_acc[k] / total, (double)prof_faults[k] / n_tokens);
    double prep, idle, mv;
    matvec_stats_get(&prep, &idle, &mv);
    if (mv > 0)
        fprintf(stderr, "  matvec: %.2f ms per token, of which quantizing %.2f, threads waiting for the last %.2f\n",
                mv * 1e3 / n_tokens, prep * 1e3 / n_tokens, idle * 1e3 / n_tokens);
}

void model_profile_reset(void) {
    memset(prof_acc, 0, sizeof prof_acc);
    memset(prof_faults, 0, sizeof prof_faults);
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

        const int slot = pos % L->kv_len;
        kv_write(L, slot, m->k, m->v);
        attention(m, L, pos, m->q, m->att);  // adds its own phases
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
    m->hout = m->h;
    {
        mv_item it = {&m->tok_embd, m->h, m->logits};
        matvec_multi(&it, 1);
            PROF(10);
    }
    if (hp->softcap > 0.f && !m->no_softcap) {
        const float c = hp->softcap;
        for (uint32_t i = 0; i < hp->n_vocab; i++) m->logits[i] = c * tanhf(m->logits[i] / c);
    }
    dump(m, "result_output", -1, m->logits, hp->n_vocab, 1);
    return m->logits;
}

// ---------------------------------------------------------------------------------------------------------------
// batched forward: the same computation as model_forward for n consecutive tokens. The matrix products take all the
// tokens at once (each weight row is read once per batch); the experts take the tokens routed to them, grouped by
// expert. Per-token arithmetic is unchanged, so each token's result matches model_forward up to the order of a few
// float sums.

static void batch_alloc(model *m) {
    const psw_hparams *hp = &m->hp;
    const size_t B = PSL_MAX_BATCH, E = hp->n_embd, HQ = (size_t)hp->n_head * hp->head_dim_full;
    const size_t BK = B * hp->n_expert_used;
    struct batch_scratch *b = (struct batch_scratch *)calloc(1, sizeof *b);
    b->x = alloc_f32(B * E);
    b->h = alloc_f32(B * E);
    b->q = alloc_f32(B * HQ);
    b->k = alloc_f32(B * HQ);
    b->v = alloc_f32(B * HQ);
    b->att = alloc_f32(B * HQ);
    b->a = alloc_f32(B * E);
    b->x1 = alloc_f32(B * E);
    b->mlp_g = alloc_f32(B * hp->n_ff);
    b->mlp_u = alloc_f32(B * hp->n_ff);
    b->mlp = alloc_f32(B * E);
    b->moe_in = alloc_f32(B * E);
    b->router_in = alloc_f32(B * E);
    b->router_logits = alloc_f32(B * hp->n_expert);
    b->moe = alloc_f32(B * E);
    b->eg = alloc_f32(BK * 2 * hp->n_ff_exp);
    b->ed = alloc_f32(BK * E);
    b->logits = alloc_f32((size_t)PSL_MAX_LOGITS * hp->n_vocab);
    m->b = b;
}

// Per-token work of a batch (norms, rope, routing, GEGLU, combining) runs as parallel stages: token t is handled by
// one thread with the same arithmetic as the one-token path, so the results do not depend on the split.
typedef struct {
    model *m;
    struct batch_scratch *b;
    layer *L;
    int n, pos0, all_logits;
} batch_ctx;

typedef void (*stage_fn)(const batch_ctx *c, int t);
static struct {
    stage_fn fn;
    const batch_ctx *c;
} SJ;

static void stage_worker(void *arg, int ith, int nth) {
    (void)arg;
    for (int t = ith; t < SJ.c->n; t += nth) SJ.fn(SJ.c, t);
}

static void run_stage(const batch_ctx *c, stage_fn fn) {
    if (c->n < 8 || pool_size() == 1) {
        for (int t = 0; t < c->n; t++) fn(c, t);
        return;
    }
    SJ.fn = fn;
    SJ.c = c;
    pool_run(stage_worker, NULL);
}

static int b_idx[PSL_MAX_BATCH][16], b_order[PSL_MAX_BATCH * 16];
static float b_wsel[PSL_MAX_BATCH][16];

static void st_attn_norm(const batch_ctx *c, int t) {
    const int E = (int)c->m->hp.n_embd;
    rmsnorm(c->b->h + (size_t)t * E, c->b->x + (size_t)t * E, c->L->attn_norm, E, c->m->hp.rms_eps);
}

static void st_qk(const batch_ctx *c, int t) {
    const psw_hparams *hp = &c->m->hp;
    const layer *L = c->L;
    const int hd = L->head_dim, nkv = L->n_kv, nh = (int)hp->n_head, HQl = nh * hd, HKl = nkv * hd;
    const float eps = hp->rms_eps;
    float *q = c->b->q + (size_t)t * HQl, *k = c->b->k + (size_t)t * HKl, *v = c->b->v + (size_t)t * HKl;
    if (!L->wv.data) memcpy(v, k, sizeof(float) * HKl);  // global layers: V comes from K
    for (int h = 0; h < nh; h++) rmsnorm(q + h * hd, q + h * hd, L->q_norm, hd, eps);
    for (int h = 0; h < nkv; h++) {
        rmsnorm(k + h * hd, k + h * hd, L->k_norm, hd, eps);
        rmsnorm(v + h * hd, v + h * hd, NULL, hd, eps);
    }
    const float base = L->swa ? hp->rope_base_swa : hp->rope_base;
    const float *ff = L->swa ? NULL : c->m->rope_freqs;
    rope_neox(q, nh, hd, c->pos0 + t, base, ff);
    rope_neox(k, nkv, hd, c->pos0 + t, base, ff);
    const int slot = (c->pos0 + t) % L->kv_len;
    kv_write(L, slot, k, v);
}

static void st_post_attn(const batch_ctx *c, int t) {
    const psw_hparams *hp = &c->m->hp;
    const int E = (int)hp->n_embd;
    const float eps = hp->rms_eps, rs = 1.0f / sqrtf((float)E);
    float *a = c->b->a + (size_t)t * E, *x1 = c->b->x1 + (size_t)t * E, *ri = c->b->router_in + (size_t)t * E;
    rmsnorm(a, a, c->L->post_attn_norm, E, eps);
    vec_add(x1, a, c->b->x + (size_t)t * E, E);
    // router input: rmsnorm without weight, / sqrt(n_embd), * router scale
    rmsnorm(ri, x1, NULL, E, eps);
    for (int i = 0; i < E; i++) ri[i] *= rs * c->L->router_scale[i];
}

static void st_route(const batch_ctx *c, int t) {
    const psw_hparams *hp = &c->m->hp;
    const int E = (int)hp->n_embd, n_exp = (int)hp->n_expert, n_used = (int)hp->n_expert_used;
    float probs[256];
    memcpy(probs, c->b->router_logits + (size_t)t * n_exp, sizeof(float) * n_exp);
    softmax(probs, n_exp);
    top_k(probs, n_exp, n_used, b_idx[t]);
    float wsum = 0.f;
    for (int i = 0; i < n_used; i++) wsum += (b_wsel[t][i] = probs[b_idx[t][i]]);
    for (int i = 0; i < n_used; i++) b_wsel[t][i] /= wsum;
    const float *x1 = c->b->x1 + (size_t)t * E;
    rmsnorm(c->b->h + (size_t)t * E, x1, c->L->ffn_norm, E, hp->rms_eps);
    rmsnorm(c->b->moe_in + (size_t)t * E, x1, c->L->pre_ffw_norm_2, E, hp->rms_eps);
}

static void st_geglu(const batch_ctx *c, int t) {
    const psw_hparams *hp = &c->m->hp;
    const int n_used = (int)hp->n_expert_used, n_ffe = (int)hp->n_ff_exp;
    float *g = c->b->mlp_g + (size_t)t * hp->n_ff;
    geglu(g, g, c->b->mlp_u + (size_t)t * hp->n_ff, (int)hp->n_ff);
    for (int i = 0; i < n_used; i++) {  // the token's expert rows
        float *e = c->b->eg + (size_t)b_order[t * n_used + i] * 2 * n_ffe;
        geglu(e, e, e + n_ffe, n_ffe);
    }
}

static void st_combine(const batch_ctx *c, int t) {
    const psw_hparams *hp = &c->m->hp;
    const layer *L = c->L;
    const int E = (int)hp->n_embd, n_used = (int)hp->n_expert_used;
    const float eps = hp->rms_eps;
    struct batch_scratch *b = c->b;
    float *moe = b->moe + (size_t)t * E, *mlp = b->mlp + (size_t)t * E, *a = b->a + (size_t)t * E;
    memset(moe, 0, sizeof(float) * E);
    for (int i = 0; i < n_used; i++) {  // in top-k order, as model_forward
        float *d = b->ed + (size_t)b_order[t * n_used + i] * E;
        vec_scale(d, L->down_exps_scale[b_idx[t][i]], E);
        vec_mad_f32(moe, d, b_wsel[t][i], E);
    }
    rmsnorm(mlp, mlp, L->post_ffw_norm_1, E, eps);
    rmsnorm(moe, moe, L->post_ffw_norm_2, E, eps);
    vec_add(a, mlp, moe, E);
    rmsnorm(a, a, L->post_ffw_norm, E, eps);
    float *x = b->x + (size_t)t * E;
    vec_add(x, a, b->x1 + (size_t)t * E, E);
    vec_scale(x, L->out_scale, E);
}

const float *model_forward_batch(model *m, const int *tokens, int n, int pos0, int all_logits) {
    if (n == 1 && !all_logits) return model_forward(m, tokens[0], pos0);
    if (n > PSL_MAX_BATCH || (all_logits && n > PSL_MAX_LOGITS)) {
        fprintf(stderr, "model_forward_batch: batch of %d too large\n", n);
        exit(1);
    }
    if (!m->b) batch_alloc(m);
    struct batch_scratch *b = m->b;
    const psw_hparams *hp = &m->hp;
    const int E = (int)hp->n_embd, nh = (int)hp->n_head;
    const int n_exp = (int)hp->n_expert, n_used = (int)hp->n_expert_used, n_ffe = (int)hp->n_ff_exp;
    const float eps = hp->rms_eps;
    prof_mark();

    for (int t = 0; t < n; t++) {
        float *x = b->x + (size_t)t * E;
        dequant_row(m->tok_embd.type, m->tok_embd.data + (size_t)tokens[t] * m->tok_embd.row_bytes, x, E);
        vec_scale(x, sqrtf((float)E), E);
    }
    PROF(11);

    static int count[256], start[256];
    static int tok_of[PSL_MAX_BATCH * 16];  // grouped (token, slot) rows: the token of each
    int (*idx)[16] = b_idx, *order = b_order;
    static weight eg[256], ed[256];
    static mv_item it[2 + 256];

    for (int il = 0; il < (int)hp->n_layer; il++) {
        layer *L = &m->L[il];
        const int hd = L->head_dim, HQl = nh * hd;

        const batch_ctx bc = {m, b, L, n, pos0, all_logits};
        // --- attention
        run_stage(&bc, st_attn_norm);
        {
            mv_item qkv[3] = {{&L->wq, b->h, b->q, n}, {&L->wk, b->h, b->k, n}, {&L->wv, b->h, b->v, n}};
            matvec_multi(qkv, L->wv.data ? 3 : 2);
            PROF(0);
        }
        run_stage(&bc, st_qk);
        PROF(1);
        if (n < 5) {  // as in model_forward (MTP verification must match it exactly)
            if (n > 1 && g_att_multi && L->kq && !(L->swa && pos0 + n - 1 - L->window + 1 > 0))  // all see from 0
                model_attention_n(L, nh, 0, pos0, n, b->q, b->att);
            else
                for (int t = 0; t < n; t++) attention(m, L, pos0 + t, b->q + (size_t)t * HQl, b->att + (size_t)t * HQl);
        } else if (g_att_tiled) {
            static attn_tile_job tj;
            const int group = nh / L->n_kv;
            tj.L = L, tj.q = b->q, tj.out = b->att, tj.n = n, tj.nh = nh, tj.pos0 = pos0;
            tj.tile_tokens = ATT_TILE_ROWS / group > 0 ? ATT_TILE_ROWS / group : 1;
            tj.n_tiles = (n + tj.tile_tokens - 1) / tj.tile_tokens;
            atomic_store_explicit(&tj.next, 0, memory_order_relaxed);
            pool_run(attn_tile_worker, &tj);
            if (g_att_tiled == 2) {  // check against one token at a time
                static attn_batch_job aj;
                static float *ref;
                const size_t sz = (size_t)n * nh * hd;
                ref = (float *)realloc(ref, sizeof(float) * sz);
                aj.L = L, aj.q = b->q, aj.out = ref, aj.n = n, aj.nh = nh, aj.pos0 = pos0;
                atomic_store_explicit(&aj.next, 0, memory_order_relaxed);
                pool_run(attn_batch_worker, &aj);
                double md = 0, my = 0;
                for (size_t i = 0; i < sz; i++) {
                    const double d = fabs((double)ref[i] - b->att[i]);
                    md = d > md ? d : md;
                    my = fabs(ref[i]) > my ? fabs(ref[i]) : my;
                }
                fprintf(stderr, "attention check layer %d pos0 %d n %d: max |diff| %.3g, max |y| %.3g\n", il, pos0, n, md, my);
            }
            PROF(2);
        } else {
            static attn_batch_job aj;
            aj.L = L, aj.q = b->q, aj.out = b->att, aj.n = n, aj.nh = nh, aj.pos0 = pos0;
            atomic_store_explicit(&aj.next, 0, memory_order_relaxed);
            pool_run(attn_batch_worker, &aj);
            PROF(2);
        }
        {
            mv_item wo = {&L->wo, b->att, b->a, n};
            matvec_multi(&wo, 1);
            PROF(3);
        }
        run_stage(&bc, st_post_attn);
        {
            mv_item r = {&L->router, b->router_in, b->router_logits, n};
            matvec_multi(&r, 1);
            PROF(4);
        }

        // --- routing: top-k per token, then the (token, slot) pairs grouped by expert
        run_stage(&bc, st_route);  // also the two FFN input norms
        memset(count, 0, sizeof(int) * n_exp);
        for (int t = 0; t < n; t++)
            for (int i = 0; i < n_used; i++) count[idx[t][i]]++;
        for (int e = 0, acc = 0; e < n_exp; e++) start[e] = acc, acc += count[e];
        {
            int fill[256];
            memcpy(fill, start, sizeof(int) * n_exp);
            for (int t = 0; t < n; t++)
                for (int i = 0; i < n_used; i++) order[t * n_used + i] = fill[idx[t][i]]++;  // row of (t, i)
            for (int t = 0; t < n; t++)
                for (int i = 0; i < n_used; i++) tok_of[order[t * n_used + i]] = t;
        }
        PROF(5);
        if (g_stats) {
            const int32_t hdr[3] = {il, n, n_used};
            fwrite(hdr, 4, 3, g_stats);
            for (int t = 0; t < n; t++) fwrite(idx[t], 4, (size_t)n_used, g_stats);
            fwrite(b->moe_in, 4, (size_t)n * E, g_stats);
        }

        // --- dense MLP and experts: gate/up of both in one dispatch, then both down projections
        int n_it = 0;
        it[n_it++] = (mv_item){&L->ffn_gate, b->h, b->mlp_g, n};
        it[n_it++] = (mv_item){&L->ffn_up, b->h, b->mlp_u, n};
        for (int e = 0; e < n_exp; e++) {
            if (!count[e]) continue;
            eg[e] = L->gate_up_exps;
            eg[e].nrows = 2 * n_ffe;
            eg[e].data = L->gate_up_exps.data + (size_t)e * eg[e].nrows * eg[e].row_bytes;
            // the expert reads its tokens' rows of moe_in, quantized once for all experts
            it[n_it++] = (mv_item){&eg[e], b->moe_in, b->eg + (size_t)start[e] * 2 * n_ffe, count[e], 0, 0,
                                   tok_of + start[e]};
        }
        matvec_multi(it, n_it);
        PROF(6);
        run_stage(&bc, st_geglu);
        n_it = 0;
        it[n_it++] = (mv_item){&L->ffn_down, b->mlp_g, b->mlp, n};
        for (int e = 0; e < n_exp; e++) {
            if (!count[e]) continue;
            ed[e] = L->down_exps;
            ed[e].nrows = E;
            ed[e].data = L->down_exps.data + (size_t)e * E * ed[e].row_bytes;
            it[n_it++] = (mv_item){&ed[e], b->eg + (size_t)start[e] * 2 * n_ffe, b->ed + (size_t)start[e] * E, count[e],
                                   2 * n_ffe, E};
        }
        matvec_multi(it, n_it);
        PROF(8);
        run_stage(&bc, st_combine);
        PROF(9);
    }

    const int t0 = all_logits ? 0 : n - 1, n_out = n - t0;
    for (int t = 0; t < n_out; t++) rmsnorm(b->h + (size_t)t * E, b->x + (size_t)(t0 + t) * E, m->output_norm, E, eps);
    m->hout = b->h;
    {
        mv_item lm = {&m->tok_embd, b->h, b->logits, n_out};
        matvec_multi(&lm, 1);
        PROF(10);
    }
    if (hp->softcap > 0.f && !m->no_softcap) {
        const float c = hp->softcap;
        for (size_t i = 0; i < (size_t)n_out * hp->n_vocab; i++) b->logits[i] = c * tanhf(b->logits[i] / c);
    }
    return b->logits;
}
