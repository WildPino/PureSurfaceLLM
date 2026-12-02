// Fast row kernels (NEON, int8 activations). kernel_rows returns 0 when a weight type has no fast kernel, and the
// caller falls back to the reference path.
#pragma once
#include <stdint.h>

#include "ops.h"

void kernel_prepare(const mv_item *items, int n);
int kernel_rows(const mv_item *it, int64_t r0, int64_t r1);
// Batches of 5 tokens or more use the SMMLA GEMM (1, the default); 0: the row kernels like smaller batches; 2: the GEMM
// decodes its weight panels and skips the products (results are wrong: --gemm-bench timing only).
void kernel_set_gemm(int on);
void kernel_set_tile8(int on);
