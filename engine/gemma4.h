// Gemma 4 26B-A4B decode (one token at a time), see docs/05-runtime.md for the computation.
#pragma once
#include <stdint.h>
#include <stdio.h>

#include "psw.h"

#define PSL_MAX_BATCH 512  // most tokens per model_forward_batch call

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
    int swa, n_kv, head_dim, window;     // window: positions seen by a token (max context on global layers)
    int kv_len;                          // cache rows: window + PSL_MAX_BATCH on sliding-window layers, else max context
    uint16_t *k_cache, *v_cache;         // f16 [n_kv][kv_len][head_dim] (each head contiguous), as llama.cpp's KV type
    int8_t *kq, *vq;                     // or the 8-bit cache (model_set_kv_q8): int8 [n_kv][kv_len][head_dim]
    uint16_t *kd, *vd;                   // and its f16 scales, one per 32 values [n_kv][kv_len][head_dim / 32]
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
    const float *hout;  // post-final-norm hidden states of the last forward call, one row per returned logits row
    // vocab (pointers into the mapped file)
    const char **tok_text;
    uint32_t *tok_len;
    struct batch_scratch *b;  // buffers of model_forward_batch, allocated on first use
    FILE *dump;  // when set, intermediate tensors are written in the llama-dump record format
    int prefetch;  // issue PrefetchVirtualMemory for the selected experts right after the router
    int no_softcap;  // skip the final tanh softcap (monotonic: the argmax does not change), when only the argmax is used
} model;

// KV cache type of the models loaded from now on: f16 (0, llama.cpp's default) or 8-bit (1, llama.cpp's q8_0; the
// default here)
void model_set_kv_q8(int on);
void model_set_qk_mmla(int on);    // 8-bit cache, global layers: scores with SMMLA (1, default) or SDOT (0)
void model_set_att_multi(int on);  // MTP verification: one attention call per batch (1, default) or per token (0)
// Activation statistics (offline quantization studies): for every layer of every batched forward pass, writes
// int32 layer, n tokens, n_used; int32 expert ids [n][n_used]; float32 expert input (ffn_norm_2 output) [n][n_embd]
void model_set_stats(FILE *f);
int model_load(model *m, const char *path, int max_ctx);
void model_free(model *m);
// Prompt cache: the KV cache of positions 0 .. n - 1, which ran the tokens tokens[0 .. n), saved to a file.
int model_state_save(const model *m, const char *path, const int *tokens, int n);
// Loads a state saved by model_state_save, as far as it serves a prompt tokens[0 .. n): returns k, the number of
// leading positions now in the cache (the prompt continues at position k; k < n, so the last prompt token always runs
// and gives the logits), 0 when nothing can be reused (no file, another model or cache type, different first tokens),
// -1 on a read error. The sliding-window layers keep only their last window + PSL_MAX_BATCH positions, so a saved
// state serves prompts that share all but its last ~PSL_MAX_BATCH tokens or more.
int model_state_load(model *m, const char *path, const int *tokens, int n);
// Runs one token at position pos (positions must be fed in order from 0) and returns the logits [n_vocab].
const float *model_forward(model *m, int token, int pos);
// Runs n tokens (n <= PSL_MAX_BATCH) at positions pos0 .. pos0 + n - 1, as one batch: every weight is read once for
// the whole batch. Returns the logits of the last token, or of all n tokens ([n][n_vocab], n <= PSL_MAX_LOGITS) when
// all_logits is set.
#define PSL_MAX_LOGITS 8
const float *model_forward_batch(model *m, const int *tokens, int n, int pos0, int all_logits);
// Post-final-norm hidden state [n_embd] behind logits row i of the last forward call (the MTP head's input).
static inline const float *model_hidden(const model *m, int i) { return m->hout + (size_t)i * m->hp.n_embd; }
// Attention of nh query heads q [nh][head_dim] against the cached positions lo .. hi of layer L, into out.
void model_attention(const layer *L, int nh, int lo, int hi, const float *q, float *out);
// the same for T <= 4 consecutive tokens at positions hi .. hi + T - 1 (q, out: [T][nh][hd]): one cache read for all of
// them on the 8-bit cache, each token's result exactly the one-token one
void model_attention_n(const layer *L, int nh, int lo, int hi, int T, const float *q, float *out);
void model_profile_print(int n_tokens);  // time per phase, accumulated since the last reset
void model_profile_reset(void);
void model_profile_faults(int on);  // also count page faults per phase
// batched prefill attention by tiles of tokens (1, the default), one token at a time (0, for A/B tests), or both with
// the difference printed (2)
void model_set_tiled_attention(int on);
