#pragma once
#include "gemma4.h"

void run_kernel_bench(model *m, int reps);
void run_gemm_check(model *m);
void run_gemm_bench(model *m);
void run_peak_bench(void);
void run_att_bench(model *m);
void run_att_bench_all(model *m, int depth);
