#include "mtp.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "ops.h"
#include "quants.h"

static weight mtp_weight(mtp *d, const char *name) {
    weight w = {0};
    const psw_tensor *t = psw_find(&d->f, name);
    if (!t) {
        fprintf(stderr, "mtp: missing tensor %s\n", name);
        exit(1);
    }
    w.type = (int)t->type;
    w.ncols = (int64_t)t->ne[0];
    w.nrows = (int64_t)(t->ne[1] * t->ne[2] * t->ne[3]);
    w.row_bytes = row_bytes(w.type, w.ncols);
    w.data = psw_data(&d->f, t);
    return w;
}

static const float *mtp_f32(mtp *d, const char *name) {
    const weight w = mtp_weight(d, name);
    if (w.type != PSW_F32) {
        fprintf(stderr, "mtp: %s: expected F32\n", name);
        exit(1);
    }
    return (const float *)w.data;
}

static float *buf(size_t n) {
    float *p = (float *)_aligned_malloc(n * sizeof(float), 64);
    if (!p) {
        fprintf(stderr, "mtp: out of memory\n");
        exit(1);
    }
    memset(p, 0, n * sizeof(float));
    return p;
}

int mtp_load(mtp *d, const char *path, const model *target) {
    memset(d, 0, sizeof *d);
    if (psw_open(&d->f, path) != 0) return -1;
    d->hp = d->f.hdr->hp;
    const psw_hparams *hp = &d->hp, *th = &target->hp;
    d->n_embd_target = (int)hp->reserved0;  // embedding_length_out
    if (d->n_embd_target != (int)th->n_embd || hp->n_layer > MTP_MAX_LAYERS || hp->n_vocab != th->n_vocab) {
        fprintf(stderr, "mtp: %s does not match the target model\n", path);
        return -1;
    }
    // the target layers whose caches the head reads: its last sliding-window layer and its last global layer
    int last_swa = -1, last_full = -1;
    for (int il = 0; il < (int)th->n_layer; il++) {
        if (th->is_swa[il]) last_swa = il;
        else last_full = il;
    }
    d->tok_embd = mtp_weight(d, "token_embd.weight");
    d->head = d->tok_embd;
    d->n_out = (int)hp->n_vocab;
    d->pre_proj = mtp_weight(d, "nextn.pre_projection.weight");
    d->post_proj = mtp_weight(d, "nextn.post_projection.weight");
    d->output_norm = mtp_f32(d, "output_norm.weight");
    d->rope_freqs = mtp_f32(d, "rope_freqs.weight");
    char nm[PSW_NAME_LEN];
    int max_q = 0;
    for (uint32_t il = 0; il < hp->n_layer; il++) {
        mtp_layer *L = &d->L[il];
#define W(field, suffix) snprintf(nm, sizeof nm, "blk.%u." suffix, il), L->field = mtp_weight(d, nm)
#define F(field, suffix) snprintf(nm, sizeof nm, "blk.%u." suffix, il), L->field = mtp_f32(d, nm)
        W(wq, "attn_q.weight");
        W(wo, "attn_output.weight");
        W(ffn_gate, "ffn_gate.weight");
        W(ffn_up, "ffn_up.weight");
        W(ffn_down, "ffn_down.weight");
        F(attn_norm, "attn_norm.weight");
        F(q_norm, "attn_q_norm.weight");
        F(post_attn_norm, "post_attention_norm.weight");
        F(ffn_norm, "ffn_norm.weight");
        F(post_ffw_norm, "post_ffw_norm.weight");
        L->out_scale = *mtp_f32(d, (snprintf(nm, sizeof nm, "blk.%u.layer_output_scale.weight", il), nm));
#undef W
#undef F
        L->swa = hp->is_swa[il];
        L->head_dim = (int)(L->swa ? hp->head_dim_swa : hp->head_dim_full);
        L->n_head = (int)hp->n_head;
        L->target_layer = L->swa ? last_swa : last_full;
        const layer *T = &target->L[L->target_layer];
        if (T->head_dim != L->head_dim || L->n_head % T->n_kv || L->wq.nrows != (int64_t)L->n_head * L->head_dim) {
            fprintf(stderr, "mtp: layer %u does not match target layer %d\n", il, L->target_layer);
            return -1;
        }
        if (L->wq.nrows > max_q) max_q = (int)L->wq.nrows;
    }
    const size_t E = hp->n_embd, ET = (size_t)d->n_embd_target;
    d->xh = buf(2 * ET);
    d->x = buf(E);
    d->h = buf(E);
    d->q = buf(max_q);
    d->att = buf(max_q);
    d->a = buf(E);
    d->x1 = buf(E);
    d->g = buf(hp->n_ff);
    d->u = buf(hp->n_ff);
    d->mlp = buf(E);
    d->logits = buf(hp->n_vocab);
    return 0;
}

void mtp_free(mtp *d) {
    float *b[] = {d->xh, d->x, d->h, d->q, d->att, d->a, d->x1, d->g, d->u, d->mlp, d->logits};
    for (size_t i = 0; i < sizeof b / sizeof b[0]; i++) _aligned_free(b[i]);
    free(d->out_ids);
    _aligned_free(d->head_buf);
    psw_close(&d->f);
}

int mtp_set_vocab(mtp *d, const int *ids, int n) {
    const weight *te = &d->tok_embd;
    if (n <= 0 || n > te->nrows) return -1;
    uint8_t *hb = (uint8_t *)_aligned_malloc((size_t)n * te->row_bytes, 64);
    int *oi = (int *)malloc(sizeof(int) * (size_t)n);
    if (!hb || !oi) return -1;
    for (int i = 0; i < n; i++) {
        if (ids[i] < 0 || ids[i] >= te->nrows) return -1;
        oi[i] = ids[i];
        memcpy(hb + (size_t)i * te->row_bytes, te->data + (size_t)ids[i] * te->row_bytes, te->row_bytes);
    }
    free(d->out_ids);
    _aligned_free(d->head_buf);
    d->out_ids = oi;
    d->head_buf = hb;
    d->head = *te;
    d->head.nrows = n;
    d->head.data = hb;
    d->n_out = n;
    return 0;
}

const float *mtp_step(mtp *d, const model *target, int token, int pos0, const float *h_in, float *h_next) {
    const psw_hparams *hp = &d->hp;
    const int E = (int)hp->n_embd, ET = d->n_embd_target;
    const float eps = hp->rms_eps;

    // input: [target embedding * sqrt(n_embd_target), h] -> pre-projection
    const weight *te = &target->tok_embd;
    dequant_row(te->type, te->data + (size_t)token * te->row_bytes, d->xh, ET);
    vec_scale(d->xh, sqrtf((float)ET), ET);
    memcpy(d->xh + ET, h_in, sizeof(float) * ET);
    {
        mv_item it = {&d->pre_proj, d->xh, d->x};
        matvec_multi(&it, 1);
    }

    for (int il = 0; il < (int)hp->n_layer; il++) {
        const mtp_layer *L = &d->L[il];
        const layer *T = &target->L[L->target_layer];
        const int hd = L->head_dim, nh = L->n_head;

        rmsnorm(d->h, d->x, L->attn_norm, E, eps);
        {
            mv_item it = {&L->wq, d->h, d->q};
            matvec_multi(&it, 1);
        }
        for (int h = 0; h < nh; h++) rmsnorm(d->q + h * hd, d->q + h * hd, L->q_norm, hd, eps);
        rope_neox(d->q, nh, hd, pos0, L->swa ? hp->rope_base_swa : hp->rope_base, L->swa ? NULL : d->rope_freqs);
        // the target cache holds positions < pos0; a sliding-window query at pos0 sees pos0 - window + 1 onwards
        const int lo = T->swa && pos0 - T->window + 1 > 0 ? pos0 - T->window + 1 : 0;
        model_attention(T, nh, lo, pos0 - 1, d->q, d->att);
        {
            mv_item it = {&L->wo, d->att, d->a};
            matvec_multi(&it, 1);
        }
        rmsnorm(d->a, d->a, L->post_attn_norm, E, eps);
        vec_add(d->x1, d->a, d->x, E);

        rmsnorm(d->h, d->x1, L->ffn_norm, E, eps);
        {
            mv_item it[2] = {{&L->ffn_gate, d->h, d->g}, {&L->ffn_up, d->h, d->u}};
            matvec_multi(it, 2);
        }
        geglu(d->g, d->g, d->u, (int)hp->n_ff);
        {
            mv_item it = {&L->ffn_down, d->g, d->mlp};
            matvec_multi(&it, 1);
        }
        rmsnorm(d->mlp, d->mlp, L->post_ffw_norm, E, eps);
        vec_add(d->x, d->mlp, d->x1, E);
        vec_scale(d->x, L->out_scale, E);
    }

    rmsnorm(d->h, d->x, d->output_norm, E, eps);
    mv_item it[2] = {{&d->head, d->h, d->logits}, {&d->post_proj, d->h, h_next}};
    matvec_multi(it, 2);
    return d->logits;
}
