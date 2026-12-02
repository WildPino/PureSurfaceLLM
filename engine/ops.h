// Small vector operations and the matrix-vector dispatcher.
#pragma once
#include <stdint.h>

#include "gemma4.h"

typedef struct {
    const weight *w;
    const float *x;    // [n][ldx], ldx >= w->ncols
    float *y;          // [n][ldy], ldy >= w->nrows
    int n;             // number of input rows (tokens); 0 means 1
    int64_t ldx, ldy;  // row strides of x and y; 0 means w->ncols / w->nrows
    const int *rows;   // when set, token t reads row rows[t] of x (its quantized copy is shared with other items)
} mv_item;

// y_t = W x_t for every item and token, all rows of all items split across the thread pool in one dispatch.
void matvec_multi(const mv_item *items, int n);
// Selects the row kernels: 0 = reference (dequantize + float dot), 1 = NEON with int8 activations.
void matvec_set_mode(int mode);
// --profile: time spent in matvec_multi quantizing activations, waiting for the slowest thread, and in total (seconds,
// reset by each get)
void matvec_stats(int on);
void matvec_stats_get(double *prep, double *idle, double *total);

float vec_dot_f32(const float *a, const float *b, int n);
float vec_dot_f32_f16(const float *a, const uint16_t *b, int n);
void vec_mad_f16(float *y, const uint16_t *x, float s, int n);  // y += s * x
void f32_to_f16_row(uint16_t *dst, const float *src, int n);
void vec_mad_f32(float *y, const float *x, float s, int n);  // y += s * x
void vec_scale(float *x, float s, int n);
void vec_add(float *y, const float *a, const float *b, int n);
void rmsnorm(float *out, const float *in, const float *w, int n, float eps);  // w may be NULL
void softmax(float *x, int n);
void geglu(float *out, const float *gate, const float *up, int n);  // gelu_tanh(gate) * up
// NEOX-style RoPE over n_head heads of head_dim, rotating all head_dim dims; freq_factors may be NULL.
void rope_neox(float *x, int n_head, int head_dim, int pos, float base, const float *freq_factors);
