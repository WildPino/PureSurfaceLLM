// Quantized block formats (bit-compatible with ggml) and reference (scalar) kernels.
#pragma once
#include <stddef.h>
#include <stdint.h>

#define QK_K 256
#define QK8_0 32
#define QK4_NL 32

typedef struct { uint16_t d; int8_t qs[QK8_0]; } block_q8_0;                                  // 34 bytes
typedef struct { uint16_t d, dmin; uint8_t scales[12]; uint8_t qh[QK_K / 8]; uint8_t qs[QK_K / 2]; } block_q5_K;  // 176
typedef struct { uint8_t ql[QK_K / 2]; uint8_t qh[QK_K / 4]; int8_t scales[QK_K / 16]; uint16_t d; } block_q6_K;  // 210
typedef struct { uint16_t d; uint16_t qs[QK_K / 8]; uint8_t scales[QK_K / 32]; } block_iq2_xs;  // 74
typedef struct { uint16_t d; uint8_t qs[3 * QK_K / 8]; } block_iq3_xxs;                        // 98
typedef struct { uint16_t d; uint8_t qs[QK4_NL / 2]; } block_iq4_nl;                           // 18
typedef block_iq4_nl block_q4_0;  // same layout: values (q - 8) instead of a codebook
// IQ2_KS (ik_llama.cpp): a row is an fp16 scale, then blocks of 256 weights; each 32 weights have a 5-bit scale (low 4
// bits in scales, the 5th in extra bits 8-15, minus 16) and a choice of two 4-value tables (extra bits 0-7)
typedef struct { uint16_t extra; uint8_t scales[QK_K / 64]; uint8_t qs[QK_K / 4]; } block_iq2_ks;  // 70
#define IQ2_KS_ROW_META 2
// IQ2_K (ik_llama.cpp): the 2-bit layout and tables of IQ2_KS, an fp16 scale per block, a 4-bit scale (minus 8) and
// a table choice (extra) per 16 weights
typedef struct { uint16_t d; uint16_t extra; uint8_t scales[QK_K / 32]; uint8_t qs[QK_K / 4]; } block_iq2_k;  // 76

static inline float fp16_to_f32(uint16_t h) {
    __fp16 x;
    __builtin_memcpy(&x, &h, 2);
    return (float)x;
}

int type_block_elems(int type);           // elements per block
size_t type_block_bytes(int type);        // bytes per block
size_t row_bytes(int type, int64_t n);    // bytes of a row of n elements
const char *type_name(int type);

// Dequantize n elements (a multiple of the block size) of a row.
void dequant_row(int type, const void *src, float *dst, int64_t n);

// Reference dot product of one quantized row with float activations.
float dot_row_ref(int type, const void *row, const float *x, int64_t n);
