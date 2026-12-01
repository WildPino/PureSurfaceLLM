// Fast row kernels (NEON, int8 activations). kernel_rows returns 0 when a weight type has no fast kernel, and the
// caller falls back to the reference path.
#pragma once
#include <stdint.h>

#include "ops.h"

void kernel_prepare(const mv_item *items, int n);
int kernel_rows(const weight *w, const float *x, float *y, int64_t r0, int64_t r1);
