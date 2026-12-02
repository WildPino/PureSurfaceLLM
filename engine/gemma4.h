// Gemma 4 26B-A4B decode (one token at a time), see docs/05-runtime.md for the computation.
#pragma once
#include <stdint.h>
#include <stdio.h>

#include "psw.h"

typedef struct {
    int type;
    int64_t ncols, nrows;
    size_t row_bytes;
    const uint8_t *data;
} weight;

typedef struct {
    weight wq, wk, wv, wo;  // wv.data == NULL on global layers (V is derived from K)
    const float *attn_norm, *q_norm, *k_norm, *post_attn_norm;
    weight ffn_gate, ffn_up, ffn_down;  // dense MLP
    const float *ffn_norm, *post_ffw_norm_1, *pre_ffw_norm_2, *post_ffw_norm_2, *post_ffw_norm;
    weight router;                       // F32 [n_expert][n_embd]
    const float *router_scale;
    weight gate_up_exps, down_exps;      // [n_expert] x (2*n_ff_exp rows) and [n_expert] x (n_embd rows)
    const float *down_exps_scale;        // [n_expert]
    float out_scale;
    int swa, n_kv, head_dim, kv_len;     // kv_len: ring size (window) or max context
    uint16_t *k_cache, *v_cache;         // f16 [kv_len][n_kv][head_dim], as llama.cpp's default KV type
} layer;

typedef struct {
    psw_file f;
    psw_hparams hp;
    weight tok_embd;  // also the LM head
    const float *output_norm, *rope_freqs;
    layer L[PSW_MAX_LAYERS];
    int max_ctx;
    // scratch
    float *x, *h, *q, *k, *v, *att, *a, *x1, *mlp_g, *mlp_u, *mlp, *moe_in, *router_in, *router_logits;
    float *eg, *ed, *moe, *logits;
    // vocab (pointers into the mapped file)
    const char **tok_text;
    uint32_t *tok_len;
    FILE *dump;  // when set, intermediate tensors are written in the llama-dump record format
    int prefetch;  // issue PrefetchVirtualMemory for the selected experts right after the router
} model;

int model_load(model *m, const char *path, int max_ctx);
void model_free(model *m);
// Runs one token at position pos (positions must be fed in order from 0) and returns the logits [n_vocab].
const float *model_forward(model *m, int token, int pos);
void model_profile_print(int n_tokens);  // time per phase, accumulated since the last reset
void model_profile_reset(void);
