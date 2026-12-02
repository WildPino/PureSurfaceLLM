// Gemma 4 assistant: the multi-token-prediction draft head of Gemma 4 26B-A4B (4 small layers, hidden 1024).
//
// It has no KV cache of its own: its query-only attention reads the target's cache (sliding-window layers read the
// target's last sliding-window layer, the global layer the target's last global layer). A draft step takes the last
// accepted token at position pos0 and a target-width state h: the target's post-final-norm hidden state of the
// position before pos0 for the first step, the head's own h_next afterwards. Every step of one draft uses the same
// pos0 and sees the target cache up to pos0 - 1.
#pragma once
#include "gemma4.h"

#define MTP_MAX_LAYERS 8

typedef struct {
    weight wq, wo, ffn_gate, ffn_up, ffn_down;
    const float *attn_norm, *q_norm, *post_attn_norm, *ffn_norm, *post_ffw_norm;
    float out_scale;
    int swa, head_dim, n_head;
    int target_layer;  // the target layer whose cache this layer attends over
} mtp_layer;

typedef struct {
    psw_file f;
    psw_hparams hp;
    int n_embd_target;
    weight tok_embd;  // the head's LM head (tied)
    weight head;      // the LM head the draft uses: tok_embd, or a copy of the rows of a reduced vocabulary
    int n_out;        // rows of head
    int *out_ids;     // token id of each row of head (NULL: row i is token i)
    uint8_t *head_buf;
    weight pre_proj, post_proj;
    const float *output_norm, *rope_freqs;
    mtp_layer L[MTP_MAX_LAYERS];
    float *xh, *x, *h, *q, *att, *a, *x1, *g, *u, *mlp, *logits;
} mtp;

int mtp_load(mtp *d, const char *path, const model *target);
void mtp_free(mtp *d);
// Restricts the draft to the tokens ids[0..n) (FR-Spec): the head's LM head, 151 of its 236 MB, shrinks to those rows.
// The output stays exact (the main model verifies every draft); only tokens outside the set can no longer be drafted.
int mtp_set_vocab(mtp *d, const int *ids, int n);
// One draft step: returns the head's logits [n_out] for the token after `token` (row i is token mtp_token(d, i)), and
// writes h_next [n_embd_target] (the state for the next step, may alias h_in).
const float *mtp_step(mtp *d, const model *target, int token, int pos0, const float *h_in, float *h_next);
static inline int mtp_token(const mtp *d, int i) { return d->out_ids ? d->out_ids[i] : i; }
